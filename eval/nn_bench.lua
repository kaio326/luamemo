-- eval/nn_bench.lua — a timing harness that cannot lie quietly (plan Phase 2.2).
--
-- Runs named variants (shell commands) in ALTERNATING order for at least 5 rounds, optionally pinned to
-- one CPU list with taskset, and reports the median and the min–max of each variant, with the paired
-- ratio against a baseline. It exists because the spike showed how easily a benchmark misleads: a filter
-- hid a segfault, a run measured nothing, timings ran under load. So:
--   * a child that exits non-zero, times out, prints nothing or prints no metric FAILS THE RUN (exit 1,
--     naming the variant, the round, the exit code and the last lines of stderr);
--   * it refuses to start when the 1-minute load average is above --max-load (default 1.5); --force runs
--     anyway and labels every number "contended";
--   * the machine, kernel, LuaJIT, compiler and git commit are recorded next to the numbers.
--
--   luajit eval/nn_bench.lua --variant NAME=COMMAND [--variant ...] [options]
--     --rounds N        rounds, at least 5 (default 5); each round runs every variant once, in an order
--                       rotated by one place per round, so no variant always goes first
--     --cpu LIST        pin each child with `taskset -c LIST` (recorded; unpinned runs say so)
--     --metric M        what a run is measured by: "last" (default: the last number on the last line of
--                       stdout), "wall" (seconds of wall time), or a Lua pattern with ONE capture applied
--                       to stdout (the last match wins)
--     --series PATTERN  one run yields several named values: a Lua pattern with TWO captures (label,
--                       number) applied to every line of stdout; each label is its own row
--     --same PATTERN    what a run must reproduce: a Lua pattern with ONE capture applied to every line of stdout
--                       (the last match wins), e.g. a digest of what it computed; a run where it does not match, or a round where it
--                       differs from the variant's first round, fails the run. Each variant's value is in the result
--                       (`same`), for the caller to compare across variants
--     --baseline NAME   the variant the ratio is taken against (default: the first)
--     --timeout S       kill a child after S seconds (above 0, fractions allowed; needs `timeout`, or
--                       `gtimeout` on macOS); a child killed this way fails the run
--     --max-load X      load-average limit (default 1.5);   --force  run anyway, labelled contended
--     --out FILE        write the result as JSON (checked for writability before the rounds start);   --quiet  no table
--   Exit: 0 all good · 1 a run failed · 2 usage error (bad arguments, a missing tool, an --out that cannot be
--   written; nothing ran) · 3 refused because of load.
--
-- Environment: NN_BENCH_LOAD=<number> replaces the load average (the tests use it; real runs never set it).

package.path = "./?.lua;./?/init.lua;" .. package.path
local json = require("luamemo.json")
local socket = require("socket")
local util = require("luamemo.util")
local lib = require("eval.lib")

local M = {}
M.MIN_ROUNDS = 5

local EXIT_FAIL, EXIT_USAGE, EXIT_LOAD = 1, 2, 3

-- ---------------------------------------------------------------------------
-- Small helpers
-- ---------------------------------------------------------------------------
--- Run a shell command, capture stdout and stderr in temp files → { code, stdout, stderr, wall }.
--- The exit code comes from the shell, so a signal shows as 128 + signal (139 = segmentation fault).
function M.run_child(cmd)
    local out, err = os.tmpname(), os.tmpname()
    local t0 = socket.gettime()
    local p = io.popen(("( %s ) >%s 2>%s; echo @@EXIT=$?"):format(cmd, util.shell_quote(out), util.shell_quote(err)))
    local line = p and p:read("*a") or ""
    if p then p:close() end
    local wall = socket.gettime() - t0
    local res = {
        code = tonumber(line:match("@@EXIT=(%d+)")) or 127,
        stdout = util.read_file(out) or "", stderr = util.read_file(err) or "", wall = wall,
    }
    os.remove(out); os.remove(err)
    return res
end

local function sh_first_line(cmd)
    local r = M.run_child(cmd)
    return r.code == 0 and (r.stdout:match("([^\n]+)") or "") or nil
end

local function tail_lines(s, n)
    local lines = {}
    for l in (s or ""):gmatch("[^\n]+") do lines[#lines + 1] = l end
    local from = math.max(1, #lines - n + 1)
    return table.concat(lines, "\n", from, #lines)
end

-- ---------------------------------------------------------------------------
-- Statistics
-- ---------------------------------------------------------------------------
M.median = lib.median

--- median, min, max and the spread (max − min) as a fraction of the median.
function M.summarise(values)
    local med = M.median(values)
    local lo, hi = math.huge, -math.huge
    for _, v in ipairs(values) do lo = math.min(lo, v); hi = math.max(hi, v) end
    return { n = #values, median = med, min = lo, max = hi, spread = med ~= 0 and (hi - lo) / math.abs(med) or 0 }
end

-- ---------------------------------------------------------------------------
-- Reading a metric from a child's stdout
-- ---------------------------------------------------------------------------
--- → { [label] = number } or nil, "why". `spec`: { metric = "last" | "wall" | pattern, series = pattern }.
function M.read_metric(stdout, wall, spec)
    if spec.series then
        local found, order = {}, {}
        for line in stdout:gmatch("[^\n]+") do
            local label, num = line:match(spec.series)
            if label and tonumber(num) then
                label = util.trim(label)
                if found[label] == nil then order[#order + 1] = label end
                found[label] = tonumber(num)
            end
        end
        if #order == 0 then return nil, "no line of stdout matched --series" end
        return found, nil, order
    end
    local metric = spec.metric or "last"
    if metric == "wall" then return { [""] = wall }, nil, { "" } end
    local value
    if metric == "last" then
        local last
        for line in stdout:gmatch("[^\n]+") do if line:find("%S") then last = line end end
        if last then
            for num in last:gmatch("[-+]?%d+%.?%d*[eE]?[-+]?%d*") do value = tonumber(num) or value end
        end
    else
        for cap in stdout:gmatch(metric) do value = tonumber(cap) or value end
    end
    if not value then return nil, "no number found in stdout (metric " .. metric .. ")" end
    return { [""] = value }, nil, { "" }
end

-- ---------------------------------------------------------------------------
-- Load and environment
-- ---------------------------------------------------------------------------
function M.load_average()
    local forced = tonumber(os.getenv("NN_BENCH_LOAD") or "")
    if forced then return forced end
    local f = io.open("/proc/loadavg")
    if f then local s = f:read("*l") or ""; f:close(); return tonumber(s:match("^(%S+)")) end
    local out = sh_first_line("sysctl -n vm.loadavg 2>/dev/null")   -- macOS: "{ 1.20 1.10 1.05 }"
    return out and tonumber(out:match("([%d%.]+)")) or nil
end

local function cpu_model()
    local f = io.open("/proc/cpuinfo")
    if f then
        for l in f:lines() do
            local m = l:match("^model name%s*:%s*(.+)$")
            if m then f:close(); return m end
        end
        f:close()
    end
    return sh_first_line("sysctl -n machdep.cpu.brand_string 2>/dev/null") or "unknown"
end

function M.environment(cpu)
    local jit_ver = (jit and jit.version) or _VERSION
    local commit = sh_first_line("git rev-parse --short HEAD 2>/dev/null")
    local dirty = commit and (sh_first_line("git status --porcelain --untracked-files=no 2>/dev/null | head -1") or "") ~= ""
    return {
        cpu = cpu_model(), kernel = sh_first_line("uname -sr") or "unknown", luajit = jit_ver,
        compiler = sh_first_line("cc --version 2>/dev/null | head -1") or "none",
        git_commit = commit and (commit .. (dirty and "+dirty" or "")) or "none",
        pinned = cpu or false, date = os.date("!%Y-%m-%dT%H:%M:%SZ"),
    }
end

-- ---------------------------------------------------------------------------
-- The benchmark
-- ---------------------------------------------------------------------------
--- opts: variants = { {name, cmd} … }, rounds, cpu, metric, series, same, baseline, timeout, max_load, force,
--- log (function for progress lines). → result table, or nil, exit code, message.
function M.run(opts)
    local variants = opts.variants or {}
    if #variants == 0 then return nil, EXIT_USAGE, "give at least one --variant NAME=COMMAND" end
    local rounds = opts.rounds or M.MIN_ROUNDS
    if rounds < M.MIN_ROUNDS then
        return nil, EXIT_USAGE, ("--rounds %d is too few: a single timing spreads 7–21 %% of its median, so at least %d rounds are required")
            :format(rounds, M.MIN_ROUNDS)
    end
    local names = {}
    for _, v in ipairs(variants) do
        if names[v.name] then return nil, EXIT_USAGE, "two variants are named " .. v.name end
        names[v.name] = true
    end
    local baseline = opts.baseline or variants[1].name
    if not names[baseline] then return nil, EXIT_USAGE, "--baseline " .. baseline .. " is not a variant" end
    local max_load = opts.max_load or 1.5
    local log = opts.log or function() end

    local load0 = M.load_average()
    local contended = false
    if load0 and load0 > max_load then
        if not opts.force then
            return nil, EXIT_LOAD, ("load average %.2f is above %.2f: the machine is not quiet. Wait, or pass --force to run and label the numbers contended")
                :format(load0, max_load)
        end
        contended = true
    end
    local prefix = ""
    if opts.cpu then
        if not sh_first_line("command -v taskset") then return nil, EXIT_USAGE, "--cpu needs taskset, which is not installed" end
        prefix = "taskset -c " .. util.shell_quote(opts.cpu) .. " "
    end
    if opts.timeout then
        if not (opts.timeout > 0) then return nil, EXIT_USAGE, "--timeout wants a number of seconds above 0" end
        -- GNU timeout, or Homebrew's gtimeout on macOS; both take a fractional DURATION
        local tool = sh_first_line("command -v timeout || command -v gtimeout")
        if not tool or tool == "" then return nil, EXIT_USAGE, "--timeout needs `timeout` (or `gtimeout`), which is not installed" end
        prefix = prefix .. ("%s %s "):format(util.shell_quote(tool), ("%.17g"):format(opts.timeout))
    end

    local series = {}           -- key -> { variant, label, values = {…} }
    local key_order = {}
    local same = {}             -- variant -> what its runs reproduce (opts.same)
    local loads = { load0 }
    local spec = { metric = opts.metric, series = opts.series }
    for r = 1, rounds do
        for k = 0, #variants - 1 do
            local v = variants[((r - 1 + k) % #variants) + 1]           -- rotate the start each round
            local res = M.run_child(prefix .. "sh -c " .. util.shell_quote(v.cmd))
            local function fail(why)
                return nil, EXIT_FAIL, ("variant %s failed in round %d: %s\n%s"):format(v.name, r, why,
                    tail_lines(res.stderr ~= "" and res.stderr or res.stdout, 8))
            end
            if res.code == 124 and opts.timeout then return fail("timed out after " .. opts.timeout .. " s (exit 124)") end
            if res.code ~= 0 then return fail("exit code " .. res.code .. (res.code > 128 and (" (signal " .. res.code - 128 .. ")") or "")) end
            if not res.stdout:find("%S") then return fail("stdout is empty: it measured nothing") end
            local values, err, order = M.read_metric(res.stdout, res.wall, spec)
            if not values then return fail(err) end
            for _, label in ipairs(order) do
                local key = v.name .. (label ~= "" and (": " .. label) or "")
                if not series[key] then
                    if r > 1 then return fail(("label '%s' appeared only in round %d"):format(label, r)) end
                    series[key] = { variant = v.name, label = label, values = {} }
                    key_order[#key_order + 1] = key
                end
                local s = series[key]
                if #s.values ~= r - 1 then return fail("label '" .. label .. "' printed twice or skipped a round") end
                s.values[r] = values[label]
            end
            for key, s in pairs(series) do
                if s.variant == v.name and #s.values < r then return fail("label '" .. s.label .. "' is missing from stdout") end
            end
            if opts.same then
                local got
                for line in res.stdout:gmatch("[^\n]+") do got = line:match(opts.same) or got end
                if not got then return fail("no line of stdout matched --same") end
                if same[v.name] == nil then same[v.name] = got
                elseif same[v.name] ~= got then
                    return fail(("its output changed between rounds (--same): %s, then %s"):format(same[v.name], got))
                end
            end
            log(("round %d/%d  %-24s %s"):format(r, rounds, v.name, tostring(values[order[1]])))
        end
        local l = M.load_average(); loads[#loads + 1] = l
        if l and l > max_load then contended = true end
    end

    -- Paired ratio: in each round, a series over the baseline's series with the same label (or the same position
    -- when the baseline has one row); the median of the per-round ratios and their range.
    local result_rows = {}
    for _, key in ipairs(key_order) do
        local s = series[key]
        local row = { name = key, variant = s.variant, label = s.label, values = s.values, stats = M.summarise(s.values) }
        local base_key = baseline .. (s.label ~= "" and (": " .. s.label) or "")
        if not series[base_key] then                                          -- a baseline with one row serves all
            local rows_of_baseline = {}
            for _, k in ipairs(key_order) do if series[k].variant == baseline then rows_of_baseline[#rows_of_baseline + 1] = k end end
            base_key = #rows_of_baseline == 1 and rows_of_baseline[1] or nil
        end
        if base_key and base_key ~= key then
            local ratios = {}
            for r = 1, rounds do
                local b = series[base_key].values[r]
                if b == 0 then ratios = nil; break end                         -- no ratio over a zero
                ratios[r] = s.values[r] / b
            end
            if ratios then row.ratio = M.summarise(ratios); row.ratio_against = base_key end
        end
        result_rows[#result_rows + 1] = row
    end
    return {
        rounds = rounds, order = "rotated each round", baseline = baseline, metric = opts.series and "series" or (opts.metric or "last"),
        contended = contended, max_load = max_load, load = loads, environment = M.environment(opts.cpu),
        rows = result_rows, same = opts.same and same or nil,
    }
end

--- A table for people.
function M.format(result)
    local out = {}
    local e = result.environment
    out[#out + 1] = ("%s | %s | %s | cc: %s | commit %s | %s"):format(e.cpu, e.kernel, e.luajit, e.compiler, e.git_commit,
        e.pinned and ("pinned to CPU " .. e.pinned) or "NOT pinned")
    out[#out + 1] = ("%d rounds, order rotated; load before/after rounds: %s%s"):format(result.rounds,
        table.concat((function() local t = {} for i, l in ipairs(result.load) do t[i] = ("%.2f"):format(l) end return t end)(), " "),
        result.contended and "   ** CONTENDED: the machine was not quiet **" or "")
    local width = 7
    for _, row in ipairs(result.rows) do width = math.max(width, #row.name) end
    out[#out + 1] = ("%-" .. width .. "s %12s %24s %7s   %s"):format("variant", "median", "min – max", "spread", "ratio vs baseline (median, range)")
    for _, row in ipairs(result.rows) do
        local st = row.stats
        local ratio = row.ratio and ("%.2f (%.2f – %.2f)"):format(row.ratio.median, row.ratio.min, row.ratio.max) or "-"
        out[#out + 1] = (("%-" .. width .. "s %12.4g %11.4g – %-10.4g %6.1f%%   %s")):format(row.name, st.median, st.min, st.max, st.spread * 100, ratio)
    end
    if result.same then
        local names = {}
        for name in pairs(result.same) do names[#names + 1] = name end
        table.sort(names)
        for _, name in ipairs(names) do out[#out + 1] = ("reproduced by %s in every round: %s"):format(name, result.same[name]) end
    end
    return table.concat(out, "\n")
end

-- ---------------------------------------------------------------------------
-- Command line
-- ---------------------------------------------------------------------------
function M.parse_args(argv)
    local o = { variants = {} }
    local i = 1
    local function value() i = i + 1; return argv[i] end
    while argv[i] do
        local a = argv[i]
        if a == "--variant" then
            local spec = value() or ""
            local name, cmd = spec:match("^([^=]+)=(.+)$")
            if not name then return nil, "--variant wants NAME=COMMAND, got: " .. spec end
            o.variants[#o.variants + 1] = { name = name, cmd = cmd }
        elseif a == "--rounds" then o.rounds = tonumber(value() or "")
            if not o.rounds then return nil, "--rounds wants a number" end
        elseif a == "--cpu" then o.cpu = value()
        elseif a == "--metric" then o.metric = value()
        elseif a == "--series" then o.series = value()
        elseif a == "--same" then o.same = value()
            if not o.same or not o.same:find("%(") then return nil, "--same wants a Lua pattern with one capture" end
        elseif a == "--baseline" then o.baseline = value()
        elseif a == "--timeout" then o.timeout = tonumber(value() or "")
            if not o.timeout or o.timeout <= 0 then return nil, "--timeout wants a number of seconds above 0" end
        elseif a == "--max-load" then o.max_load = tonumber(value() or "")
            if not o.max_load then return nil, "--max-load wants a number" end
        elseif a == "--out" then o.out = value()
            if not o.out or o.out == "" then return nil, "--out wants a file path" end
        elseif a == "--force" then o.force = true
        elseif a == "--quiet" then o.quiet = true
        else return nil, "unknown argument: " .. a end
        i = i + 1
    end
    return o
end

function M.main(argv)
    io.stdout:setvbuf("line")
    io.stderr:setvbuf("line")
    local o, err = M.parse_args(argv)
    if not o then io.stderr:write("nn_bench: " .. err .. "\n"); return EXIT_USAGE end
    o.log = o.quiet and nil or function(l) io.stderr:write(l .. "\n") end
    -- --out is written once, after the run succeeded, by opening the path itself ("w"): the system follows a link or a
    -- descriptor to what it names, and an existing file is overwritten in place (its inode and mode kept). Before the
    -- rounds the path is only checked, never created or changed: an existing one must open for appending (then closed
    -- untouched); a new one — or the file a dangling link names — needs a writable directory, and a link that cannot be
    -- followed (a missing directory on the way, a loop) is refused (exit 2). Not atomic: a crash while these few KB are
    -- written can leave a partial file.
    local function cannot(why, code) io.stderr:write("nn_bench: cannot write " .. o.out .. ": " .. tostring(why) .. "\n"); return code end
    if o.out then
        if util.is_dir(o.out) then return cannot("Is a directory", EXIT_USAGE) end
        if util.exists_path(o.out) then
            local probe, ferr = io.open(o.out, "a")
            if not probe then return cannot(ferr, EXIT_USAGE) end
            probe:close()
        else
            -- (where the file will be created: for a dangling link, the directory of the name it points at)
            local where = o.out
            if util.is_symlink(o.out) then
                where = util.canonical(o.out)
                if not where then return cannot("a link that cannot be followed (a missing directory, or a loop)", EXIT_USAGE) end
            end
            local dir = where:match("^(.*)/[^/]*$") or "."
            if dir == "" then dir = "/" end
            if not (util.is_dir(dir) and util.is_writable(dir)) then return cannot("no writable directory " .. dir, EXIT_USAGE) end
        end
    end
    local result, code, msg = M.run(o)
    if not result then
        io.stderr:write("nn_bench: " .. msg .. "\n"); return code
    end
    if o.out then
        local outf, ferr = io.open(o.out, "w")
        if not outf then return cannot(ferr, EXIT_FAIL) end
        local wok, werr = outf:write(json.encode(result) .. "\n")
        local cok, cerr = outf:close()
        if not wok or not cok then return cannot(werr or cerr, EXIT_FAIL) end
    end
    if not o.quiet then print(M.format(result)) end
    return 0
end

-- Run as a script (not when a test requires it: test_nn_bench.lua also ends in "nn_bench.lua").
if arg and arg[0] and (arg[0] == "nn_bench.lua" or arg[0]:match("[/\\]nn_bench%.lua$")) then os.exit(M.main(arg)) end
return M
