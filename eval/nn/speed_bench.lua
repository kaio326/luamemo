-- eval/nn/speed_bench.lua — the G-SPEED harness (plan 7.9): the own engine against llama.cpp, or one version of the
-- own engine against another, on real GGUF files, timed so that it cannot lie quietly (eval/nn_bench.lua runs every
-- group: at least 5 rounds, the variants' order rotated each round, a failed or silent run fails the whole run).
--
-- Every run is a fresh process that loads its model, computes once untimed, then times its work and prints what it
-- measured (eval/nn/speed_run.lua for the own engine, `llama_ref gen-speed / embed-speed` for llama.cpp: the same
-- arguments, the same computation, the same lines): wall time and the process's CPU time over the timed part, its
-- peak RSS, and a digest of what it computed. Both engines get the same token ids (tokenized here, once, by the
-- model's own tokenizer in luamemo — llama.cpp's id for id; a file with no vocabulary is fed the input as ids).
--
-- Kinds (each at every thread count):
--   step    the step prompt (inputs/prompt.txt), then --steps greedy tokens: generation tok/s, CPU ms a token, and the
--           short prompt's tok/s (its own row: a prompt of a few tokens is another kernel path than a long one)
--   prompt  the long text (inputs/long.txt) as one prompt, one token after it: prompt tok/s, its CPU ms
--   embed   a BERT file over the texts of inputs/embed.txt: "short" (lines of 6–38 ids, the first 100) and "long"
--           (pieces of 198–254 ids, the first 25), [CLS] … [SEP] added: ms a text, CPU ms a text
--   every kind: peak RSS (MB)
--
-- Two modes:
--   compare (default)  ours, and with --llama-ref PATH llama.cpp with flash attention off ("off": the arithmetic the
--                      engine reproduces, D17) and on ("on": llama.cpp's default). Tables per kind and file: each
--                      engine's median (min–max), ours over llama.cpp paired by round, the rounds ours was ahead, and
--                      the gate form (each engine at its own best thread count). Whether ours computed what "off"
--                      computed (the digests) is reported per group; --expect-same makes a difference fail the run
--                      (true where D17 holds: llama.cpp's x86-64 AVX-512 build; not on ARM or AVX2 builds).
--   --a REPO --b REPO  before/after: the own engine of two checkouts (each runs its own eval/nn/speed_run.lua), each
--                      with its library (--a-lib / --b-lib, as --lib; default the built one). The no-regression gate
--                      of plan 7.9: the digests of A and B must be equal (the same output), and a metric of B is
--                      flagged when its median paired ratio to A's (better > 1) is below 0.98 with at most 2 rounds of
--                      5 ahead; flagged groups are run once more, and a flag that holds is a REGRESSION. Exit 4 on a
--                      regression or a different output.
--
--   luajit eval/nn/speed_bench.lua [--llama NAME=GGUF]… [--bert NAME=GGUF]… [options]
--     --inputs DIR        prompt.txt, long.txt, embed.txt (default eval/fixtures/speed)
--     --steps N           generated tokens of a step run (default 64)
--     --kv KIND           the KV cache of the step and prompt runs, every engine's: f16 (default), f32 or q8_0 (K in
--                         Q8_0, V in F16; llama.cpp's flash attention on takes another path for it)
--     --threads LIST      thread counts, e.g. 1,2,4 (default 1,2,4)
--     --kinds LIST        of step, prompt, embed (default all three)
--     --rounds N          at least 5 (default 5)
--     --pin auto|none     auto (default where taskset and Linux's CPU topology are there): a run with T threads is
--                         pinned to T CPUs of T different cores (core 0 left out while the count allows: it takes
--                         most interrupts); --cpus T=LIST sets one count's CPUs by hand
--     --llama-ref PATH    llama_ref (eval/nn/llama_ref.sh builds it): adds the variants off and on (compare mode)
--     --lib PATH          the own engine's library in compare mode (default: nnkern/build.sh's place), or "pure" for the
--                         pure-Lua kernels, "exact" or "exact:PATH" for the library's exact code (kernels.lua's
--                         k.exact: another code than the shipped one on arm64 only)
--     --expect-same       compare mode: ours must compute what llama.cpp "off" computes (exit 4 otherwise)
--     --max-load X        a group starts only below this 1-minute load (default 1.5); --wait-load S waits up to S
--                         seconds for it before each group (default 0); --force runs anyway, labelled contended
--     --timeout S         one run's limit (default 900)
--     --out FILE          everything as JSON (every round's every value, the digests, the verdicts)
-- Exit: 0 · 1 a run failed · 2 usage · 3 the machine was not quiet (see --max-load) · 4 a check failed (see above).

package.path = "./?.lua;./?/init.lua;" .. package.path
local bench = require("eval.nn_bench")
local speed_run = require("eval.nn.speed_run")
local util = require("luamemo.util")
local json = require("luamemo.json")
local q = util.shell_quote

local M = {}
M.SHORT = { n = 100, min = 6, max = 38 }      -- the short texts: lines of 6–38 ids ([CLS] / [SEP] not counted)
M.LONG = { n = 25, min = 198, max = 254 }     -- the long texts: pieces of 198–254 ids
M.FLAG_RATIO, M.FLAG_AHEAD = 0.98, 2          -- a metric is flagged below this paired median with at most this many
                                              -- rounds ahead (plan 7.9's no-regression gate)
local EXIT_FAIL, EXIT_USAGE, EXIT_CHECK = 1, 2, 4   -- (3, the machine not quiet, is nn_bench's code, passed on)
M.LUA = (arg and arg[-1]) or "luajit"         -- the interpreter running this: each run of ours uses it too

-- ---------------------------------------------------------------------------
-- Inputs: one set of token ids for every engine
-- ---------------------------------------------------------------------------
local function read_file(path)
    local s = util.read_file(path)
    if not s then error("cannot read " .. path, 0) end
    return s
end
M.read_file = read_file

--- An option's value NAME=PATH → { name, path }
function M.name_path(option, value)
    local name, path = value:match("^([^=]+)=(.+)$")
    if not name then error(option .. " wants NAME=PATH, got: " .. value, 0) end
    return { name = name, path = path }
end

local function vocabulary_free(g) return g:get("tokenizer.ggml.model") == "none" end

-- what speed_run's parser (parse_ids, parse_texts) makes of the input, or an error with its reason
local function parsed(parse, s, what)
    local list, why = parse(s, what)
    if not list then error(why, 0) end
    return list
end

--- A Llama-family file's ids of `text`: its tokenizer with BOS/EOS as the file says and control tokens parsed (as
--- llama_ref generate and lmgen_complete2 tokenize); a file with no vocabulary takes the text as ids.
function M.llama_ids(g, text, what)
    if vocabulary_free(g) then return parsed(speed_run.parse_ids, text, what) end
    local tok = assert(require("luamemo.nn.bpe").from_gguf(g))
    return tok:encode(text, { add_special = true, parse_special = true })
end

--- A BERT file's texts → { { name, texts = { {ids…}, … } }, … }: the short and the long set (see the header), from the
--- lines of `text` through the file's WordPiece; a file with no vocabulary: one set "ids", the lines as ids.
function M.bert_sets(g, text)
    if vocabulary_free(g) then
        return { { name = "ids", texts = parsed(speed_run.parse_texts, text, "embed.txt") } }
    end
    return M.text_sets(assert(require("luamemo.nn.wordpiece").from_gguf(g)), text)
end

--- The short and the long set from the lines of `text` through `tok` (tok:ids(line, limit), tok.cls_id, tok.sep_id).
function M.text_sets(tok, text)
    local function wrap(ids, n)
        local o = { tok.cls_id }
        for k = 1, n do o[#o + 1] = ids[k] end
        o[#o + 1] = tok.sep_id
        return o
    end
    local short, long, acc = {}, {}, {}
    for line in text:gmatch("[^\n]+") do
        local ids = tok:ids(line, 510)
        if #ids >= M.SHORT.min and #ids <= M.SHORT.max and #short < M.SHORT.n then short[#short + 1] = wrap(ids, #ids) end
        for _, id in ipairs(ids) do acc[#acc + 1] = id end
        if #acc >= M.LONG.min and #long < M.LONG.n then
            long[#long + 1] = wrap(acc, math.min(#acc, M.LONG.max))
            acc = {}
        end
    end
    return { { name = "short", texts = short }, { name = "long", texts = long } }
end

local function write_ids(path, lists)
    local f = assert(io.open(path, "w"))
    for _, ids in ipairs(lists) do f:write(table.concat(ids, " "), "\n") end
    f:close()
end

-- ---------------------------------------------------------------------------
-- CPU pinning
-- ---------------------------------------------------------------------------
local function parse_list(s)   -- "0-3,8,10-11" → { 0, 1, 2, 3, 8, 10, 11 }
    local out = {}
    for part in (s or ""):gmatch("[^,%s]+") do
        local a, b = part:match("^(%d+)%-(%d+)$")
        if a then for c = tonumber(a), tonumber(b) do out[#out + 1] = c end
        elseif tonumber(part) then out[#out + 1] = tonumber(part) end
    end
    return out
end

--- One CPU per physical core, in the order of the CPUs' numbers (Linux: the first CPU of each sibling list) → list,
--- or nil when the topology cannot be read.
function M.core_cpus()
    local online = util.read_file("/sys/devices/system/cpu/online")
    if not online then return nil end
    local seen, cores = {}, {}
    for _, cpu in ipairs(parse_list(online)) do
        local sib = util.read_file(("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list"):format(cpu))
        if not sib then return nil end
        sib = util.trim(sib)
        if not seen[sib] then seen[sib] = true; cores[#cores + 1] = cpu end
    end
    return #cores > 0 and cores or nil
end

--- The CPUs a run of t threads is pinned to (auto): t CPUs of t cores, core 0 left out while there are more cores
--- than t → "2,4" or nil (more threads than cores: not pinned).
function M.auto_cpus(cores, t)
    if not cores or t > #cores then return nil end
    local from = t < #cores and 2 or 1
    local pick = {}
    for k = from, from + t - 1 do pick[#pick + 1] = tostring(cores[k]) end
    return table.concat(pick, ",")
end

-- ---------------------------------------------------------------------------
-- What a group's runs measured
-- ---------------------------------------------------------------------------
-- metric: name, how it is made from a run's labels, and whether more is better
local METRICS = {
    step = {
        { name = "tok/s", main = true, more = true, f = function(v) return v.step_tokens / v.step_ms * 1e3 end },
        { name = "short prompt tok/s", more = true, f = function(v) return v.prompt_tokens / v.prompt_ms * 1e3 end },
        { name = "CPU ms/token", more = false, f = function(v) return v.step_cpu_ms / v.step_tokens end },
        { name = "RSS MB", more = false, f = function(v) return v.rss_kb / 1024 end },
    },
    prompt = {
        { name = "tok/s", main = true, more = true, f = function(v) return v.prompt_tokens / v.prompt_ms * 1e3 end },
        { name = "CPU ms", more = false, f = function(v) return v.prompt_cpu_ms end },
        { name = "RSS MB", more = false, f = function(v) return v.rss_kb / 1024 end },
    },
    embed = {
        { name = "ms/text", main = true, more = false, f = function(v) return v.embed_ms / v.texts end },
        { name = "CPU ms/text", more = false, f = function(v) return v.embed_cpu_ms / v.texts end },
        { name = "RSS MB", more = false, f = function(v) return v.rss_kb / 1024 end },
    },
}
M.METRICS = METRICS

--- nn_bench's result → { [variant] = { [metric name] = { per-round values } } } for the group's kind.
function M.metric_values(result, kind)
    local raw = {}   -- variant → round → label → value
    for _, row in ipairs(result.rows) do
        raw[row.variant] = raw[row.variant] or {}
        for r, v in ipairs(row.values) do
            raw[row.variant][r] = raw[row.variant][r] or {}
            raw[row.variant][r][row.label] = v
        end
    end
    local out = {}
    for variant, rounds in pairs(raw) do
        out[variant] = {}
        for _, m in ipairs(METRICS[kind]) do
            local vals = {}
            for r, labels in ipairs(rounds) do vals[r] = m.f(labels) end
            out[variant][m.name] = vals
        end
    end
    return out
end

--- Paired comparison of `other` against `ref`, round by round, as "how much better" (> 1: other is better):
--- other / ref when more is better, ref / other when less is → { median, min, max, ahead (rounds > 1), n }.
function M.paired(ref, other, more)
    local r = {}
    for k = 1, math.min(#ref, #other) do
        local a, b = ref[k], other[k]
        r[k] = more and b / a or a / b
    end
    local s = bench.summarise(r)
    local ahead = 0
    for _, x in ipairs(r) do if x > 1 then ahead = ahead + 1 end end
    s.ahead = ahead
    return s
end

--- The no-regression rule on one paired comparison: flagged when its median is below FLAG_RATIO with at most
--- FLAG_AHEAD rounds ahead.
function M.flagged(p) return p.median < M.FLAG_RATIO and p.ahead <= M.FLAG_AHEAD end

-- ---------------------------------------------------------------------------
-- Running
-- ---------------------------------------------------------------------------
local function sleep(s) os.execute("sleep " .. tonumber(s)) end

--- Run one group through nn_bench → result | nil, code, message.
local function run_group(o, g)
    if o.wait_load and o.wait_load > 0 then
        local waited = 0
        while waited < o.wait_load do
            local l = bench.load_average()
            if not l or l <= o.max_load then break end
            sleep(10); waited = waited + 10
        end
    end
    return bench.run({
        variants = g.variants, rounds = o.rounds, cpu = g.cpu, series = "^@@ (%S+) ([%d%.]+)$",
        same = "^@@digest (%x+)$", timeout = o.timeout, max_load = o.max_load, force = o.force,
        log = o.log,
    })
end

--- --lib / --a-lib / --b-lib's value → speed_run's --kernels (nil: the default), its --lib (nil: the built one)
function M.lib_choice(lib)
    if lib == "pure" or lib == "exact" then return lib end
    local exact = lib and lib:match("^exact:(.+)$")
    if exact then return "exact", exact end
    return nil, lib
end

--- A run of the engine in the checkout `repo`, as a command.
function M.ours_cmd(repo, lib, cmd, model, ids, n, t, kv)
    local c = { q(M.LUA), q(repo .. "/eval/nn/speed_run.lua"), cmd, q(model), q(ids) }
    if n then c[#c + 1] = tostring(n) end
    c[#c + 1] = "--threads " .. t
    if kv then c[#c + 1] = "--kv " .. kv end
    local kind, path = M.lib_choice(lib)
    if kind then c[#c + 1] = "--kernels " .. kind end
    if path then c[#c + 1] = "--lib " .. q(path) end
    return table.concat(c, " ")
end

local function ref_cmd(ref, fa, cmd, model, ids, n, t, kv)
    local c = { q(ref), cmd, q(model), q(ids) }
    if n then c[#c + 1] = tostring(n) end
    c[#c + 1] = ("--threads %d --fa %s"):format(t, fa)
    if kv then c[#c + 1] = "--kv " .. kv end
    return table.concat(c, " ")
end

--- The groups to run: every (file, kind, set) at every thread count, each with its variants' commands.
function M.plan_groups(o, dir)
    local gguf = require("luamemo.nn.gguf")
    local groups = {}
    local inputs = {}
    local function input(name) inputs[name] = inputs[name] or read_file(o.inputs .. "/" .. name); return inputs[name] end
    local function variants(cmd, model, ids, n, t)
        local kv = cmd == "gen-speed" and o.kv or nil   -- (an embedding has no cache)
        if o.ab then
            return { { name = "before", cmd = M.ours_cmd(o.a, o.a_lib, cmd, model, ids, n, t, kv) },
                     { name = "after", cmd = M.ours_cmd(o.b, o.b_lib, cmd, model, ids, n, t, kv) } }
        end
        local v = { { name = "ours", cmd = M.ours_cmd(o.repo, o.lib, cmd, model, ids, n, t, kv) } }
        if o.llama_ref then
            v[2] = { name = "off", cmd = ref_cmd(o.llama_ref, "off", cmd, model, ids, n, t, kv) }
            v[3] = { name = "on", cmd = ref_cmd(o.llama_ref, "on", cmd, model, ids, n, t, kv) }
        end
        return v
    end
    local function add(file, kind, set, cmd, model, ids, n)
        for _, t in ipairs(o.threads) do
            groups[#groups + 1] = { file = file, kind = kind, set = set, threads = t, cpu = o.cpus[t],
                                    variants = variants(cmd, model, ids, n, t) }
        end
    end
    local kv_label = o.kv and ("KV " .. o.kv) or nil   -- (in the tables and the JSON, as an embedding's text set is)
    for _, f in ipairs(o.llama) do
        local g = assert(gguf.open(f.path))
        if o.kinds.step then
            local p = ("%s/%s.prompt.ids"):format(dir, f.name)
            write_ids(p, { M.llama_ids(g, input("prompt.txt"), "prompt.txt") })
            add(f.name, "step", kv_label, "gen-speed", f.path, p, o.steps)
        end
        if o.kinds.prompt then
            local p = ("%s/%s.long.ids"):format(dir, f.name)
            write_ids(p, { M.llama_ids(g, input("long.txt"), "long.txt") })
            add(f.name, "prompt", kv_label, "gen-speed", f.path, p, 1)
        end
    end
    for _, f in ipairs(o.bert) do
        if o.kinds.embed then
            local g = assert(gguf.open(f.path))
            for _, s in ipairs(M.bert_sets(g, input("embed.txt"))) do
                if #s.texts == 0 then error(("embed.txt gave %s no %s texts"):format(f.name, s.name), 0) end
                local p = ("%s/%s.%s.ids"):format(dir, f.name, s.name)
                write_ids(p, s.texts)
                add(f.name, "embed", s.name, "embed-speed", f.path, p, nil)
            end
        end
    end
    return groups
end

-- the run's variants in the tables' order, then the one judged and the one it is judged against (nil: nothing is)
local function roles(o)
    if o.ab then return { "before", "after" }, "after", "before" end
    if o.llama_ref then return { "ours", "off", "on" }, "ours", "off" end
    return { "ours" }
end

--- Measure one group and judge it → the group (with .metrics, .digests, .contended) | nil, code, message.
local function measure(o, g)
    local res, code, msg = run_group(o, g)
    if not res then return nil, code, msg end
    g.contended = res.contended
    g.digests = res.same
    g.values = M.metric_values(res, g.kind)
    g.load = res.load
    local _, _, ref = roles(o)
    g.compare = {}
    if ref then
        for name in pairs(g.values) do
            if name ~= ref then
                g.compare[name] = {}
                for _, m in ipairs(METRICS[g.kind]) do
                    local p = M.paired(g.values[ref][m.name], g.values[name][m.name], m.more)
                    p.flagged = o.ab and M.flagged(p) or nil
                    g.compare[name][m.name] = p
                end
            end
        end
    end
    return g
end

-- ---------------------------------------------------------------------------
-- Reporting
-- ---------------------------------------------------------------------------
--- A group's name, "embed minilm, short" (its thread counts share it), and with its threads, "embed minilm, short t2".
local function label(g) return ("%s %s%s"):format(g.kind, g.file, g.set and (", " .. g.set) or "") end
local function label_t(g) return ("%s t%d"):format(label(g), g.threads) end

local function median(vals) return bench.summarise(vals).median end
local function fmt(x) return x >= 100 and ("%.0f"):format(x) or x >= 10 and ("%.1f"):format(x) or ("%.2f"):format(x) end
local function cell(vals)
    local s = bench.summarise(vals)
    return ("%s (%s–%s)"):format(fmt(s.median), fmt(s.min), fmt(s.max))
end
local function ratio(p) return ("%.3f (%d/%d)"):format(p.median, p.ahead, p.n) end

-- The table of one label's groups: a row per thread count and metric. A ratio is "how much better", whichever way the
-- metric goes: > 1 is better, paired by round.
local function table_lines(o, list, out)
    local names = roles(o)
    local head = { "t", "metric", unpack(names) }
    if o.ab then head[#head + 1] = "after vs before (> 1 better; rounds ahead)"; head[#head + 1] = "verdict"
    elseif o.llama_ref then
        head[#head + 1] = "ours vs off (> 1 better; rounds ahead)"; head[#head + 1] = "ours vs on"
    end
    out[#out + 1] = "| " .. table.concat(head, " | ") .. " |"
    out[#out + 1] = "|" .. string.rep("---|", #head)
    for _, g in ipairs(list) do
        for _, m in ipairs(METRICS[g.kind]) do
            local row = { tostring(g.threads), m.name .. (m.more and " ↑" or " ↓") }
            for _, n in ipairs(names) do row[#row + 1] = cell(g.values[n][m.name]) end
            if o.ab then
                local p = g.compare.after[m.name]
                row[#row + 1] = ratio(p)
                row[#row + 1] = p.regression and "**REGRESSION**" or p.flagged and "flagged" or "ok"
            elseif o.llama_ref then
                row[#row + 1] = ratio(g.compare.ours[m.name])
                row[#row + 1] = ratio(M.paired(g.values.on[m.name], g.values.ours[m.name], m.more))
            end
            out[#out + 1] = "| " .. table.concat(row, " | ") .. " |"
        end
    end
end

-- What the variants computed: one digest each, the same in every round (nn_bench checked), and whether they agree.
local function outputs_line(o, list)
    local names, judged, ref = roles(o)
    local parts, differ = {}, {}
    for _, n in ipairs(names) do parts[#parts + 1] = ("%s %s"):format(n, (list[1].digests or {})[n] or "?") end
    local line = "outputs: " .. table.concat(parts, ", ")
    if not ref then return line end
    for _, g in ipairs(list) do
        if g.digests[judged] ~= g.digests[ref] then
            differ[#differ + 1] = ("t%d: %s differs from %s"):format(g.threads, judged, ref)
        end
    end
    if #differ > 0 then return ("%s — **%s**"):format(line, table.concat(differ, "; ")) end
    return ("%s — %s = %s"):format(line, judged, ref)
end

-- The gate form: ours against llama.cpp, each engine at its own best thread count by the main metric.
local function gate_line(list)
    local metrics = METRICS[list[1].kind]
    local main, cpu = nil, metrics[#metrics - 1].name
    for _, m in ipairs(metrics) do if m.main then main = m end end
    local function best(name)
        local bg, bv
        for _, g in ipairs(list) do
            local v = median(g.values[name][main.name])
            if not bv or (main.more and v > bv) or (not main.more and v < bv) then bg, bv = g, v end
        end
        return bg, bv
    end
    local og, ov = best("ours")
    local parts = {}
    for _, n in ipairs({ "off", "on" }) do
        local rg, rv = best(n)
        local function over(metric) return median(og.values.ours[metric]) / median(rg.values[n][metric]) end
        parts[#parts + 1] = ("%s t%d %s → speed %.3f, %s %.2f, RSS %.2f"):format(n, rg.threads, fmt(rv),
            main.more and ov / rv or rv / ov, cpu, over(cpu), over("RSS MB"))
    end
    return ("gate form (each at its best t): ours t%d %s; %s"):format(og.threads, fmt(ov), table.concat(parts, "; "))
end

local function load_line(list)
    local loads, contended = {}, false
    for _, g in ipairs(list) do
        for _, l in ipairs(g.load or {}) do loads[#loads + 1] = l end
        contended = contended or g.contended
    end
    local s = bench.summarise(loads)
    return ("load around the rounds: median %.2f (%.2f–%.2f)%s"):format(s.median, s.min, s.max,
        contended and " — **contended**" or "")
end

--- The run in Markdown: per label a table, what was computed, the gate form (against llama.cpp) and the load.
function M.report(o, groups)
    local out, order, by = {}, {}, {}
    for _, g in ipairs(groups) do
        local key = label(g)
        if not by[key] then by[key] = {}; order[#order + 1] = key end
        table.insert(by[key], g)
    end
    for _, key in ipairs(order) do
        local list = by[key]
        out[#out + 1] = "### " .. key
        table_lines(o, list, out)
        out[#out + 1] = outputs_line(o, list)
        if o.llama_ref then out[#out + 1] = gate_line(list) end
        out[#out + 1] = load_line(list)
        out[#out + 1] = ""
    end
    return table.concat(out, "\n")
end

-- ---------------------------------------------------------------------------
-- Command line
-- ---------------------------------------------------------------------------
function M.parse_args(argv)
    local o = { llama = {}, bert = {}, inputs = "eval/fixtures/speed", steps = 64, threads = { 1, 2, 4 },
                kinds = { step = true, prompt = true, embed = true }, rounds = 5, pin = nil, cpus = {},
                max_load = 1.5, wait_load = 0, timeout = 900, repo = "." }
    local i = 1
    local function value(a)
        i = i + 1
        if argv[i] == nil then error(a .. " needs a value", 0) end
        return argv[i]
    end
    local function number(a, min)
        local v = tonumber(value(a))
        if not v or v < min or v ~= math.floor(v) then error(("%s wants a whole number of %d or more"):format(a, min), 0) end
        return v
    end
    local function named(a) return M.name_path(a, value(a)) end
    while argv[i] do
        local a = argv[i]
        if a == "--llama" then o.llama[#o.llama + 1] = named(a)
        elseif a == "--bert" then o.bert[#o.bert + 1] = named(a)
        elseif a == "--inputs" then o.inputs = value(a)
        elseif a == "--steps" then o.steps = number(a, 1)
        elseif a == "--kv" then o.kv = value(a)
            local kernels = require("luamemo.nn.kernels")
            if not kernels.KV[o.kv] then error(("--kv takes %s, not %s"):format(kernels.names(kernels.KV), o.kv), 0) end
        elseif a == "--threads" then
            o.threads = {}
            for t in value(a):gmatch("[^,]+") do
                local n = tonumber(t)
                if not n or n < 1 or n ~= math.floor(n) then error("--threads wants a list like 1,2,4", 0) end
                o.threads[#o.threads + 1] = n
            end
        elseif a == "--kinds" then
            o.kinds = {}
            for k in value(a):gmatch("[^,]+") do
                if not METRICS[k] then error("--kinds takes step, prompt and embed, not " .. k, 0) end
                o.kinds[k] = true
            end
        elseif a == "--rounds" then o.rounds = number(a, bench.MIN_ROUNDS)
        elseif a == "--pin" then o.pin = value(a)
            if o.pin ~= "auto" and o.pin ~= "none" then error("--pin is auto or none", 0) end
        elseif a == "--cpus" then
            local s = value(a)
            local t, list = s:match("^(%d+)=([%d,%-]+)$")
            if not t then error("--cpus wants T=LIST, e.g. 2=2,4", 0) end
            o.cpus[tonumber(t)] = list
        elseif a == "--llama-ref" then o.llama_ref = value(a)
        elseif a == "--lib" then o.lib = value(a)
        elseif a == "--expect-same" then o.expect_same = true
        elseif a == "--a" then o.a = value(a)
        elseif a == "--b" then o.b = value(a)
        elseif a == "--a-lib" then o.a_lib = value(a)
        elseif a == "--b-lib" then o.b_lib = value(a)
        elseif a == "--max-load" then o.max_load = tonumber(value(a)) or error("--max-load wants a number", 0)
        elseif a == "--wait-load" then o.wait_load = number(a, 0)
        elseif a == "--force" then o.force = true
        elseif a == "--timeout" then o.timeout = tonumber(value(a)) or error("--timeout wants seconds", 0)
        elseif a == "--out" then o.out = value(a)
        else error("unknown argument: " .. a, 0) end
        i = i + 1
    end
    if #o.llama == 0 and #o.bert == 0 then error("give a model: --llama NAME=GGUF or --bert NAME=GGUF", 0) end
    if (o.a == nil) ~= (o.b == nil) then error("--a and --b go together", 0) end
    o.ab = o.a ~= nil
    if o.ab and (o.llama_ref or o.lib or o.expect_same) then
        error("--a / --b compare two versions of the own engine: no --llama-ref, --lib or --expect-same", 0)
    end
    if o.expect_same and not o.llama_ref then error("--expect-same needs --llama-ref", 0) end
    for _, f in ipairs(o.llama) do if not util.exists(f.path) then error("no file " .. f.path, 0) end end
    for _, f in ipairs(o.bert) do if not util.exists(f.path) then error("no file " .. f.path, 0) end end
    if o.llama_ref and not util.exists(o.llama_ref) then error("no llama_ref at " .. o.llama_ref, 0) end
    for _, r in ipairs(o.ab and { o.a, o.b } or {}) do
        if not util.exists(r .. "/eval/nn/speed_run.lua") then error(r .. " has no eval/nn/speed_run.lua", 0) end
    end
    -- pinning: by hand (--cpus), else auto where it can be done
    local have_taskset = (bench.run_child("command -v taskset").stdout or "") ~= ""
    if o.pin ~= "none" then
        local cores = have_taskset and M.core_cpus() or nil
        if o.pin == "auto" and not cores then error("--pin auto needs taskset and Linux's CPU topology", 0) end
        for _, t in ipairs(o.threads) do o.cpus[t] = o.cpus[t] or M.auto_cpus(cores, t) end
    end
    if next(o.cpus) and not have_taskset then error("--cpus needs taskset, which is not installed", 0) end
    return o
end

--- Measure every group → true | nil, code, message.
local function measure_all(o, groups)
    for k, g in ipairs(groups) do
        o.log(("== group %d/%d: %s%s"):format(k, #groups, label_t(g), g.cpu and (" on CPUs " .. g.cpu) or " (not pinned)"))
        local res, code, msg = measure(o, g)
        if not res then return nil, code, msg end
    end
    return true
end

--- Before/after: a flagged group is measured once more, and a metric flagged both times is a regression → the list of
--- regressions, a line each | nil, code, message.
local function recheck_flagged(o, groups)
    local failed = {}
    for _, g in ipairs(groups) do
        local first, any = g.compare.after, false
        for _, p in pairs(first) do any = any or p.flagged end
        if any then
            o.log("== again (flagged): " .. label_t(g))
            local res, code, msg = measure(o, g)
            if not res then return nil, code, msg end
            for _, m in ipairs(METRICS[g.kind]) do
                local p = g.compare.after[m.name]
                p.first = first[m.name]
                p.regression = p.flagged and p.first.flagged or nil
                if p.regression then
                    failed[#failed + 1] = ("%s: %s %.3f (%d/%d ahead), before that %.3f"):format(label_t(g), m.name,
                        p.median, p.ahead, p.n, p.first.median)
                end
            end
        end
    end
    return failed
end

--- The groups whose judged variant computed something else than its reference, a line each.
local function output_differences(o, groups)
    local _, judged, ref = roles(o)
    local differs = {}
    for _, g in ipairs(ref and groups or {}) do
        if g.digests[ref] ~= g.digests[judged] then
            differs[#differs + 1] = ("%s: %s %s, %s %s"):format(label_t(g), judged, g.digests[judged], ref, g.digests[ref])
        end
    end
    return differs
end

--- Everything as JSON into o.out → true | nil, why.
local function write_json(o, groups, env, failed, differs)
    local f, ferr = io.open(o.out, "w")
    if not f then return nil, "cannot write " .. o.out .. ": " .. tostring(ferr) end
    local slim = {}
    for k, g in ipairs(groups) do
        local vs = {}
        for _, v in ipairs(g.variants) do vs[#vs + 1] = v.name end
        slim[k] = { file = g.file, kind = g.kind, set = g.set, threads = g.threads, cpu = g.cpu, variants = vs,
                    values = g.values, digests = g.digests, compare = g.compare, load = g.load, contended = g.contended }
    end
    f:write(json.encode({ environment = env, rounds = o.rounds, steps = o.steps, mode = o.ab and "ab" or "compare",
                          groups = slim, regressions = failed, differs = differs }), "\n")
    f:close()
    return true
end

--- Plan and measure in a temporary directory, then removed → groups, regressions | nil, code, message.
local function run_all(o)
    local dir = util.trim(bench.run_child("mktemp -d").stdout or "")
    if dir == "" or not util.is_dir(dir) then return nil, EXIT_FAIL, "cannot make a temp directory" end
    local function finish(...) os.execute("rm -rf " .. q(dir)); return ... end
    local planned, groups = pcall(M.plan_groups, o, dir)
    if not planned then return finish(nil, EXIT_USAGE, tostring(groups)) end
    local ok, code, msg = measure_all(o, groups)
    if not ok then return finish(nil, code, msg) end
    if not o.ab then return finish(groups, {}) end
    local failed
    failed, code, msg = recheck_flagged(o, groups)
    if not failed then return finish(nil, code, msg) end
    return finish(groups, failed)
end

function M.main(argv)
    io.stdout:setvbuf("line")
    io.stderr:setvbuf("line")
    local function stop(code, why) io.stderr:write("speed_bench: " .. tostring(why) .. "\n"); return code end
    local ok, o = pcall(M.parse_args, argv)
    if not ok then return stop(EXIT_USAGE, o) end
    o.log = function(l) io.stderr:write(l .. "\n") end
    local groups, failed, why = run_all(o)
    if not groups then return stop(failed, why) end
    local differs = output_differences(o, groups)

    print(M.report(o, groups))
    local env = bench.environment(nil)
    print(("%s | %s | %s | commit %s | %d rounds a group, order rotated"):format(env.cpu, env.kernel, env.luajit,
        env.git_commit, o.rounds))
    local code = 0
    if #failed > 0 then
        print("**REGRESSION** (flagged twice):\n  " .. table.concat(failed, "\n  ")); code = EXIT_CHECK
    end
    if #differs > 0 then
        if o.ab or o.expect_same then
            print("**OUTPUTS DIFFER**:\n  " .. table.concat(differs, "\n  ")); code = EXIT_CHECK
        else
            print("outputs that differ from llama.cpp off (not checked: no --expect-same):\n  " .. table.concat(differs, "\n  "))
        end
    end
    if o.out then
        local written, werr = write_json(o, groups, env, failed, differs)
        if not written then return stop(EXIT_FAIL, werr) end
    end
    return code
end

-- Run as a script (not when a test requires it), as eval/nn_bench.lua decides it
if arg and arg[0] and (arg[0] == "speed_bench.lua" or arg[0]:match("[/\\]speed_bench%.lua$")) then os.exit(M.main(arg)) end
return M
