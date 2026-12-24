-- eval/tests/test_nn_bench.lua — the bench harness (eval/nn_bench.lua, plan Phase 2.2) cannot lie quietly:
-- a failing child, an empty stdout, a missing metric, too few rounds and a loaded machine are all refused,
-- and the order of the variants alternates.
--
-- Run: luajit eval/tests/run.lua --only nn_bench   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn_bench")
local check, section = T.check, T.section
local B = require("eval.nn_bench")
local json = require("luamemo.json")
local q = require("luamemo.util").shell_quote

local LUA_BIN = H.lua_bin()
local n_tmp = 0
local function tmp() n_tmp = n_tmp + 1; return H.tmp_path(("nn_bench_%d_%d"):format(os.time() % 100000, n_tmp)) end
-- The exit code of a shell command (LuaJIT's os.execute returns the raw wait status: exit 3 is 768).
local function exit_of(cmd) local _, code = H.sh(cmd); return code end
local function read(path) return H.slurp(path) or "" end
local function write(path, s) H.write_file(path, s) end

-- A quiet machine for every run, in this process and in the command lines (NN_BENCH_LOAD): the real load average
-- depends on whatever else is running, and a test must not.
B.load_average = function() return 0.1 end
local QUIET = "NN_BENCH_LOAD=0.1 "

local function run(variants, extra)
    local o = { variants = variants, rounds = 5 }
    for k, v in pairs(extra or {}) do o[k] = v end
    return B.run(o)
end

section("statistics", function()
    check("median of an odd count", B.median({ 3, 1, 2 }) == 2)
    check("median of an even count", B.median({ 4, 1, 3, 2 }) == 2.5)
    local s = B.summarise({ 8, 10, 12, 10, 10 })
    check("summary: median, min, max", s.median == 10 and s.min == 8 and s.max == 12, s.median)
    check("summary: spread is (max-min)/median", math.abs(s.spread - 0.4) < 1e-9, s.spread)
end)

section("reading a metric from stdout", function()
    local v = B.read_metric("warming up 1\nrun took 12.5 ms\n", 9, { metric = "last" })
    check("last: the last number of the last line", v and v[""] == 12.5, v and v[""])
    check("last: ignores trailing blank lines", (B.read_metric("7\n\n  \n", 9, { metric = "last" }) or {})[""] == 7)
    check("wall: the wall time, not the output", (B.read_metric("abc", 3.25, { metric = "wall" }) or {})[""] == 3.25)
    check("pattern: the last match wins", (B.read_metric("t=1\nt=2\nt=3\n", 0, { metric = "t=(%d+)" }) or {})[""] == 3)
    local none, why = B.read_metric("nothing numeric here\n", 0, { metric = "last" })
    check("no number is an error, not a zero", none == nil and why and why:find("no number"), why)
    local s, _, order = B.read_metric("alpha   1.5 GMAC/s\nbeta 2.5 GMAC/s\nnoise\n", 0, { series = "^(.-)%s+([%d%.]+)%s+GMAC/s" })
    check("series: one value per label, in order", s and s.alpha == 1.5 and s.beta == 2.5 and order[1] == "alpha" and order[2] == "beta")
end)

section("a healthy run: medians, spread, ratio, alternating order", function()
    local log = tmp()
    local a = ("echo a >> %s; echo 10"):format(q(log))
    local b = ("echo b >> %s; echo 20"):format(q(log))
    local res, code, msg = run({ { name = "a", cmd = a }, { name = "b", cmd = b } })
    check("it ran", res ~= nil, tostring(code) .. " " .. tostring(msg))
    if not res then return end
    check("two rows", #res.rows == 2)
    check("a: median 10, spread 0", res.rows[1].stats.median == 10 and res.rows[1].stats.spread == 0)
    check("b: ratio against a is 2", res.rows[2].ratio and res.rows[2].ratio.median == 2 and res.rows[2].ratio.min == 2)
    check("the baseline row has no ratio", res.rows[1].ratio == nil)
    local order = read(log):gsub("%s+", "")
    check("5 rounds x 2 variants ran", #order == 10, order)
    check("the order alternates each round (a first, then b first, …)", order == "abbaabbaab", order)
    check("the environment is recorded", res.environment.cpu ~= "" and res.environment.kernel ~= "" and res.environment.luajit ~= ""
        and res.environment.git_commit ~= nil and res.environment.pinned == false)
    check("an unpinned run says so in the table", B.format(res):find("NOT pinned", 1, true) ~= nil)
    os.remove(log)
end)

section("the noise of a real metric is reported, not hidden", function()
    local counter = tmp(); local f = io.open(counter, "w"); f:write("0"); f:close()
    -- a variant whose value climbs 10, 12, 14 … : min and max must show it
    local cmd = ("n=$(cat %s); n=$((n+1)); echo $n > %s; echo $((8 + 2 * n))"):format(q(counter), q(counter))
    local res = run({ { name = "climb", cmd = cmd } })
    local st = res and res.rows[1].stats
    check("median 14, min 10, max 18", st and st.median == 14 and st.min == 10 and st.max == 18, st and st.median)
    os.remove(counter)
end)

section("a failed child fails the run", function()
    -- exit code
    local res, code, msg = run({ { name = "ok", cmd = "echo 1" }, { name = "bad", cmd = "echo 'boom: disk on fire' >&2; echo 5; exit 3" } })
    check("exit 3 fails the run (code 1)", res == nil and code == 1, tostring(code))
    check("the message names the variant, the exit code and stderr", msg and msg:find("bad", 1, true) and msg:find("exit code 3", 1, true)
        and msg:find("disk on fire", 1, true), msg)

    -- a crash on round 3: the harness must not carry on with the rounds that worked
    local counter = tmp(); local f = io.open(counter, "w"); f:write("0"); f:close()
    local cmd = ("n=$(cat %s); n=$((n+1)); echo $n > %s; [ $n -eq 3 ] && kill -SEGV $$; echo 7"):format(q(counter), q(counter))
    res, code, msg = run({ { name = "flaky", cmd = cmd } })
    check("a segfault on round 3 fails the run", res == nil and code == 1)
    check("…and says round 3, signal 11", msg and msg:find("round 3", 1, true) and msg:find("signal 11", 1, true), msg)
    os.remove(counter)

    -- nothing printed
    res, code, msg = run({ { name = "silent", cmd = "true" } })
    check("an empty stdout fails the run", res == nil and code == 1 and msg:find("stdout is empty", 1, true), msg)

    -- printed, but no number
    res, code, msg = run({ { name = "words", cmd = "echo hello" } })
    check("no metric in stdout fails the run", res == nil and code == 1 and msg:find("no number", 1, true), msg)

    -- a command that does not exist
    res, code, msg = run({ { name = "ghost", cmd = "no_such_command_xyz_42" } })
    check("a missing command fails the run (127)", res == nil and code == 1 and msg:find("exit code 127", 1, true), msg)

    -- a timeout: GNU timeout, or gtimeout (macOS); skipped where neither exists
    if exit_of("command -v timeout || command -v gtimeout") ~= 0 then
        check("no timeout / gtimeout installed: the timeout checks are skipped", true)
    else
        res, code, msg = run({ { name = "slow", cmd = "sleep 5; echo 1" } }, { timeout = 1 })
        check("a child past --timeout fails the run", res == nil and code == 1 and msg:find("timed out", 1, true), msg)
        res, code, msg = run({ { name = "slow", cmd = "sleep 5; echo 1" } }, { timeout = 0.5 })
        check("a fractional timeout is a timeout (0.5 s, not 'no limit')", res == nil and code == 1 and msg:find("timed out after 0.5 s", 1, true), msg)
    end
    res, code = run({ { name = "x", cmd = "echo 1" } }, { timeout = 0 })
    check("a timeout of 0 is refused (it would mean no limit)", res == nil and code == 2)
    res, code = run({ { name = "x", cmd = "echo 1" } }, { timeout = -1 })
    check("a negative timeout is refused", res == nil and code == 2)
end)

section("series: one command, several named rows", function()
    local cmd = "echo 'kernel a   2.0 GMAC/s'; echo 'kernel b  4.0 GMAC/s'"
    local res = run({ { name = "k", cmd = cmd } }, { series = "^(.-)%s+([%d%.]+)%s+GMAC/s" })
    check("two rows named variant: label", res and #res.rows == 2 and res.rows[1].name == "k: kernel a" and res.rows[2].name == "k: kernel b",
        res and res.rows[1].name)
    -- a label that disappears in a later round is a failure
    local counter = tmp(); local f = io.open(counter, "w"); f:write("0"); f:close()
    local flaky = ("n=$(cat %s); n=$((n+1)); echo $n > %s; echo 'x 1 GMAC/s'; [ $n -lt 2 ] && echo 'y 2 GMAC/s'; true")
        :format(q(counter), q(counter))
    local r2, code, msg = run({ { name = "f", cmd = flaky } }, { series = "^(.-)%s+([%d%.]+)%s+GMAC/s" })
    check("a label missing from a later round fails the run", r2 == nil and code == 1 and msg:find("missing", 1, true), msg)
    os.remove(counter)
end)

section("same: what every round must reproduce", function()
    local pat = "^digest (%x+)$"
    local res = run({ { name = "a", cmd = "echo 'digest 00ff'; echo 5" }, { name = "b", cmd = "echo 'digest 1234'; echo 6" } },
        { same = pat })
    check("each variant's reproduced value is in the result", res and res.same and res.same.a == "00ff" and res.same.b == "1234",
        res and res.same and res.same.a)
    check("the metric is still read beside it", res and res.rows[1].stats.median == 5, res and res.rows[1].stats.median)
    check("the table names what each variant reproduced", res and B.format(res):find("reproduced by b in every round: 1234", 1, true))
    check("matched on a line of its own, not across lines", (run({ { name = "a", cmd = "echo 'x digest 00ff'; echo 3" } },
        { same = pat })) == nil)
    -- a value that changes between rounds fails the run, naming both values
    local counter = tmp(); write(counter, "0")
    local drift = ("n=$(cat %s); n=$((n+1)); echo $n > %s; [ $n -lt 3 ] && echo 'digest aa' || echo 'digest bb'; echo 1")
        :format(q(counter), q(counter))
    local r2, code, msg = run({ { name = "d", cmd = drift } }, { same = pat })
    check("an output that changes between rounds fails the run", r2 == nil and code == 1
        and msg:find("changed between rounds", 1, true) and msg:find("aa, then bb", 1, true) and msg:find("round 3", 1, true), msg)
    os.remove(counter)
    local r3, code3, msg3 = run({ { name = "n", cmd = "echo 1" } }, { same = pat })
    check("a run that prints no such line fails", r3 == nil and code3 == 1 and msg3:find("matched --same", 1, true), msg3)
    check("without --same the result has none", (run({ { name = "n", cmd = "echo 1" } })).same == nil)
    local o, err = B.parse_args({ "--variant", "a=echo 1", "--same", "digest" })
    check("--same without a capture is refused", o == nil and err:find("one capture", 1, true), err)
    o = B.parse_args({ "--variant", "a=echo 1", "--same", pat })
    check("--same is read", o and o.same == pat)
end)

section("the paired ratio: which baseline row a row is compared with", function()
    local pat = "^(.-)%s+([%d%.]+)%s+GMAC/s"
    -- both variants print the same two labels: each row is compared with the baseline's row of the same label
    local res = run({ { name = "x", cmd = "echo 'kernel a 2 GMAC/s'; echo 'kernel b 10 GMAC/s'" },
                      { name = "y", cmd = "echo 'kernel a 4 GMAC/s'; echo 'kernel b 5 GMAC/s'" } }, { series = pat })
    local rows = {}
    for _, r in ipairs(res and res.rows or {}) do rows[r.name] = r end
    check("y: kernel a is compared with x: kernel a (ratio 2)", rows["y: kernel a"] and rows["y: kernel a"].ratio_against == "x: kernel a"
        and rows["y: kernel a"].ratio.median == 2)
    check("y: kernel b is compared with x: kernel b (ratio 0.5)", rows["y: kernel b"] and rows["y: kernel b"].ratio_against == "x: kernel b"
        and rows["y: kernel b"].ratio.median == 0.5)
    -- a baseline with one row serves every row of the other variant
    res = run({ { name = "base", cmd = "echo 'only 4 GMAC/s'" }, { name = "z", cmd = "echo 'p 8 GMAC/s'; echo 'q 2 GMAC/s'" } }, { series = pat })
    local zrows = {}
    for _, r in ipairs(res and res.rows or {}) do zrows[r.name] = r end
    check("a single-row baseline serves every row of another variant",
        zrows["z: p"] and zrows["z: p"].ratio_against == "base: only" and zrows["z: p"].ratio.median == 2
        and zrows["z: q"] and zrows["z: q"].ratio_against == "base: only" and zrows["z: q"].ratio.median == 0.5)
    -- a baseline with several rows and no row of the same label: no ratio rather than a wrong one
    res = run({ { name = "x", cmd = "echo 'a 2 GMAC/s'; echo 'b 4 GMAC/s'" }, { name = "y", cmd = "echo 'c 4 GMAC/s'" } }, { series = pat })
    local yc
    for _, r in ipairs(res and res.rows or {}) do if r.name == "y: c" then yc = r end end
    check("no same-label row in a several-row baseline: no ratio", yc and yc.ratio == nil)
    -- a baseline value of 0: no ratio over a zero
    res = run({ { name = "zero", cmd = "echo 0" }, { name = "one", cmd = "echo 1" } })
    check("a baseline of 0 gives no ratio (never inf or nan)", res and res.rows[2].ratio == nil)
    -- a label that appears only from round 2 on fails the run (its rounds would not line up)
    local counter = tmp(); write(counter, "0")
    local late = ("n=$(cat %s); n=$((n+1)); echo $n > %s; echo 'a 1 GMAC/s'; [ $n -ge 2 ] && echo 'b 2 GMAC/s'; true")
        :format(q(counter), q(counter))
    local r2, code, msg = run({ { name = "f", cmd = late } }, { series = pat })
    check("a label that first appears in round 2 fails the run", r2 == nil and code == 1 and msg:find("appeared only in round 2", 1, true), msg)
    os.remove(counter)
end)

section("refusals before anything runs", function()
    local res, code = run({ { name = "a", cmd = "echo 1" } }, { rounds = 4 })
    check("fewer than 5 rounds is a usage error", res == nil and code == 2)
    res, code = run({}, {})
    check("no variants is a usage error", res == nil and code == 2)
    res, code = run({ { name = "a", cmd = "echo 1" }, { name = "a", cmd = "echo 2" } })
    check("two variants with one name is a usage error", res == nil and code == 2)
    res, code = run({ { name = "a", cmd = "echo 1" } }, { baseline = "nope" })
    check("an unknown baseline is a usage error", res == nil and code == 2)

    B.load_average = function() return 3.2 end
    res, code = run({ { name = "a", cmd = "echo 1" } })
    check("a loaded machine is refused (code 3)", res == nil and code == 3)
    res, code = run({ { name = "a", cmd = "echo 1" } }, { force = true })
    check("--force runs and labels the numbers contended", res and res.contended == true and B.format(res):find("CONTENDED", 1, true) ~= nil)
    res = run({ { name = "a", cmd = "echo 1" } }, { max_load = 5 })
    check("a limit above the load runs, not contended", res and res.contended == false)
    B.load_average = function() return 0.1 end
end, function() B.load_average = function() return 0.1 end end)

section("pinning", function()
    local has_taskset = exit_of("command -v taskset >/dev/null 2>&1") == 0
    if not has_taskset then check("taskset not installed: pinning skipped", true); return end
    local res = run({ { name = "a", cmd = "echo 1" } }, { cpu = "0" })
    check("--cpu runs under taskset and records the CPU", res and res.environment.pinned == "0")
    local res2, code, msg = run({ { name = "p", cmd = "grep Cpus_allowed_list /proc/self/status | tr -dc '0-9\\n' | head -1" } }, { cpu = "0" })
    check("the child really sees one CPU", res2 and res2.rows[1].stats.median == 0, msg or (res2 and res2.rows[1].stats.median))
end)

section("the command line", function()
    local out = tmp()
    local base = ("%s eval/nn_bench.lua --quiet --variant %s"):format(LUA_BIN, q("a=echo 4"))
    local rc = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(out) .. " 2>/dev/null")
    check("exit 0 on success", rc == 0, rc)
    local ok, data = pcall(json.decode, read(out))
    check("--out wrote JSON with the rows and the environment", ok and data.rows and data.rows[1].stats.median == 4 and data.environment.luajit, tostring(data))
    os.remove(out)
    check("exit 1 when a variant fails", exit_of(("%s%s eval/nn_bench.lua --rounds 5 --variant %s 2>/dev/null"):format(QUIET, LUA_BIN, q("x=exit 9"))) == 1)
    check("exit 2 on too few rounds", exit_of(QUIET .. base .. " --rounds 3 2>/dev/null") == 2)
    check("exit 2 on an unknown flag", exit_of(QUIET .. base .. " --frobnicate 2>/dev/null") == 2)
    -- an --out that cannot be written is found before any round runs
    local marker = tmp()
    local code = exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out /nonexistent/dir/r.json --variant %s")
        :format(QUIET, LUA_BIN, q("m=touch " .. marker .. "; echo 1")))
    check("an unwritable --out: exit 2 and nothing ran", code == 2 and not io.open(marker), code)
    local out_dir = tmp()
    os.execute("mkdir -p " .. q(out_dir))
    local dcode = exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out %s --variant %s")
        :format(QUIET, LUA_BIN, q(out_dir), q("m=touch " .. marker .. "; echo 1")))
    check("a directory as --out: exit 2 and nothing ran", dcode == 2 and not io.open(marker), dcode)
    os.remove(marker)
    check("--timeout 0 on the command line: exit 2", exit_of(QUIET .. base .. " --rounds 5 --timeout 0") == 2)
    check("exit 3 when the load is above the limit",
        exit_of("NN_BENCH_LOAD=9 " .. base .. " --rounds 5 2>/dev/null") == 3)
    check("--force overrides it",
        exit_of("NN_BENCH_LOAD=9 " .. base .. " --rounds 5 --force 2>/dev/null") == 0)

    -- pre-existing --out is never truncated or deleted on exit 1 / 2 / 3; fresh --out leaves no file on exit 1
    local kept = tmp()
    write(kept, '{"prior":true}\n')
    check("exit 3 (load refusal) leaves pre-existing --out intact",
        exit_of("NN_BENCH_LOAD=9 " .. base .. " --rounds 5 --out " .. q(kept) .. " 2>/dev/null") == 3 and read(kept) == '{"prior":true}\n')
    check("exit 2 (usage error) leaves pre-existing --out intact",
        exit_of(QUIET .. base .. " --rounds 3 --out " .. q(kept) .. " 2>/dev/null") == 2 and read(kept) == '{"prior":true}\n')
    check("exit 1 (failing variant) leaves pre-existing --out intact",
        exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out %s --variant %s 2>/dev/null")
            :format(QUIET, LUA_BIN, q(kept), q("x=exit 9"))) == 1 and read(kept) == '{"prior":true}\n')
    -- exit 0 overwrites pre-existing --out and preserves its mode (including write-only 0200)
    local util = require("luamemo.util")
    os.execute("chmod 0200 " .. q(kept))
    local inode_before = util.stat(kept, "inode")
    local ow_code = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(kept) .. " 2>/dev/null")
    local ow_mode = H.mode(kept)
    local inode_after = util.stat(kept, "inode")
    os.execute("chmod 0600 " .. q(kept))
    local ow_ok, ow_data = pcall(json.decode, read(kept))
    check("exit 0 overwrites pre-existing 0200 --out cleanly and preserves its mode",
        ow_code == 0 and ow_mode == "200" and ow_ok and ow_data and ow_data.rows and ow_data.rows[1].stats.median == 4,
        ("code=%s mode=%s"):format(tostring(ow_code), tostring(ow_mode)))
    check("…in place: the same file (inode), not a new one", inode_before and inode_after and inode_before == inode_after,
        ("%s -> %s"):format(tostring(inode_before), tostring(inode_after)))
    os.remove(kept)
    -- a new --out in a directory that does not exist, or cannot be written: refused before anything runs
    local nmarker = tmp()
    check("a new --out in a missing directory: exit 2 and nothing ran",
        exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out %s --variant %s 2>/dev/null"):format(QUIET, LUA_BIN, q(out_dir .. "/no/such/dir/r.json"),
            q("m=touch " .. nmarker .. "; echo 1"))) == 2 and not util.exists_path(nmarker))
    os.remove(nmarker)
    -- an existing path that cannot be written (a read-only /proc file, unwritable even for root): refused before running
    if util.exists_path("/proc/version") then
        local rmarker = tmp()
        check("an existing --out that cannot be written: exit 2 and nothing ran",
            exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out /proc/version --variant %s 2>/dev/null"):format(QUIET, LUA_BIN,
                q("m=touch " .. rmarker .. "; echo 1"))) == 2 and not util.exists_path(rmarker))
        os.remove(rmarker)
    else
        check("no /proc here (macOS): the unwritable-path check is skipped", true)
    end

    -- a symlinked --out: the file it names is written, the link stays a link, the target keeps its mode
    local target, link = out_dir .. "/target.json", out_dir .. "/link.json"
    H.write_file(target, "old\n"); os.execute("chmod 0640 " .. q(target))
    os.execute(("ln -s %s %s"):format(q("target.json"), q(link)))
    local lcode = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(link) .. " 2>/dev/null")
    local lok, ldata = pcall(json.decode, read(link))
    check("a symlinked --out writes the file it names and the link stays a link",
        lcode == 0 and util.is_symlink(link) and lok and ldata and ldata.rows ~= nil and read(target) == read(link), lcode)
    check("…and the target keeps its mode (not the link's 0777)", H.mode(target) == "640", H.mode(target))
    os.remove(link); os.remove(target)
    -- a dangling link: the file it names is created on success, nothing at all on failure; the link stays
    local made = out_dir .. "/made.json"
    os.execute(("ln -s %s %s"):format(q("made.json"), q(link)))
    local fcodeL = exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out %s --variant %s 2>/dev/null"):format(QUIET, LUA_BIN, q(link), q("x=exit 9")))
    check("a dangling symlinked --out and a failed run: exit 1 and no file is created", fcodeL == 1 and not util.exists_path(made) and util.is_symlink(link), fcodeL)
    local dcode = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(link) .. " 2>/dev/null")
    local dok, ddata = pcall(json.decode, read(made))
    check("a dangling symlinked --out and a run that succeeds: the file it names holds the result, the link stays",
        dcode == 0 and util.is_symlink(link) and dok and type(ddata) == "table" and ddata.rows ~= nil, dcode)
    os.remove(link); os.remove(made)
    -- a chain of links (one relative, one absolute) is followed to the end
    local chain1, chain2 = out_dir .. "/c1.json", out_dir .. "/c2.json"
    os.execute(("ln -s %s %s && ln -s %s %s"):format(q("c2.json"), q(chain1), q(out_dir .. "/end.json"), q(chain2)))
    local ccode = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(chain1) .. " 2>/dev/null")
    local cok, cdata = pcall(json.decode, read(out_dir .. "/end.json"))
    check("a chain of links writes the file at its end, both links stay", ccode == 0 and cok and type(cdata) == "table"
        and util.is_symlink(chain1) and util.is_symlink(chain2), ccode)
    os.remove(chain1); os.remove(chain2); os.remove(out_dir .. "/end.json")
    -- links that cannot be followed are refused before any round runs, and nothing is created
    local function refused_before_running(out, label)
        local marker = tmp()
        local rout, rcode = H.sh(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out %s --variant %s"):format(QUIET, LUA_BIN, q(out), q("m=touch " .. marker .. "; echo 1")))
        check(label .. ": exit 2, 'cannot write', and nothing ran", rcode == 2 and rout:find("cannot write", 1, true) ~= nil and not util.exists_path(marker), rout)
        os.remove(marker)
    end
    local loop1, loop2 = out_dir .. "/l1", out_dir .. "/l2"
    os.execute(("ln -s %s %s && ln -s %s %s"):format(q("l2"), q(loop1), q("l1"), q(loop2)))
    refused_before_running(loop1, "a symlink loop")
    check("…both links left as they were", util.is_symlink(loop1) and util.is_symlink(loop2))
    os.remove(loop1); os.remove(loop2)
    local into_missing = out_dir .. "/into_missing"
    os.execute(("ln -s %s %s"):format(q(out_dir .. "/no/such/dir/r.json"), q(into_missing)))
    refused_before_running(into_missing, "a dangling link into a missing directory")
    os.remove(into_missing)
    local to_dir = out_dir .. "/to_dir"   -- a dangling link to a directory not made yet: no file can be written there
    os.execute(("ln -s %s %s"):format(q("results/"), q(to_dir)))
    refused_before_running(to_dir, "a dangling link to a directory (its target ends in /)")
    os.remove(to_dir)
    -- a directory this user cannot write to (root writes everywhere, so this runs where the suite is not root, as in CI)
    if H.sh("id -u") ~= "0" then
        local ro = out_dir .. "/ro"
        os.execute("mkdir -p " .. q(ro) .. " && chmod 0555 " .. q(ro))
        refused_before_running(ro .. "/new.json", "a new --out in a directory this user cannot write")
        local link_ro = out_dir .. "/link_ro"
        os.execute(("ln -s %s %s"):format(q(ro .. "/new.json"), q(link_ro)))
        refused_before_running(link_ro, "a dangling link into a directory this user cannot write")
        os.remove(link_ro); os.execute("chmod 0755 " .. q(ro) .. " && rm -rf " .. q(ro))
    else
        check("running as root (writes everywhere): the unwritable-directory checks run in CI, as a normal user", true)
    end
    -- a link target with a trailing space is that name, not the name without it
    local spaced, near = out_dir .. "/w.json ", out_dir .. "/w.json"
    H.write_file(near, "keep\n")
    os.execute(("ln -s %s %s"):format(q("w.json "), q(out_dir .. "/ls")))
    local scode = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(out_dir .. "/ls") .. " 2>/dev/null")
    local sok, sdata = pcall(json.decode, read(spaced))
    check("a link to 'w.json ' writes 'w.json ' and leaves 'w.json' alone", scode == 0 and sok and type(sdata) == "table" and read(near) == "keep\n", scode)
    os.remove(out_dir .. "/ls"); os.remove(spaced); os.remove(near)

    -- a descriptor is written through, in place (on Linux /dev/fd/3 is a link into /proc, on macOS a device): the
    -- result lands in the file the descriptor has open, the same file (inode)
    local fd_file = out_dir .. "/fd.json"
    H.write_file(fd_file, "")
    local fd_inode = util.stat(fd_file, "inode")
    local fcode3 = exit_of(QUIET .. base .. " --rounds 5 --out /dev/fd/3 3>" .. q(fd_file) .. " 2>/dev/null")
    local fok, fdata = pcall(json.decode, read(fd_file))
    check("--out /dev/fd/3 writes through the descriptor into the same file",
        fcode3 == 0 and util.stat(fd_file, "inode") == fd_inode and fok and type(fdata) == "table" and fdata.rows ~= nil, fcode3)
    -- …also through a link to it, and spelled /proc/<pid>/fd/N or /proc/thread-self/fd/N (Linux)
    os.execute(("ln -s /dev/fd/3 %s"):format(q(out_dir .. "/l3")))
    H.write_file(fd_file, "")
    local l3code = exit_of(QUIET .. base .. " --rounds 5 --out " .. q(out_dir .. "/l3") .. " 3>" .. q(fd_file) .. " 2>/dev/null")
    local l3ok, l3data = pcall(json.decode, read(fd_file))
    check("a link to /dev/fd/3 writes into the descriptor's file (the same inode)",
        l3code == 0 and util.stat(fd_file, "inode") == fd_inode and l3ok and type(l3data) == "table", l3code)
    os.remove(out_dir .. "/l3")
    if util.is_dir("/proc/self/fd") then
        for _, spelling in ipairs({ "/proc/$$/fd/3", "/proc/thread-self/fd/3" }) do
            H.write_file(fd_file, "")
            local pcode = exit_of(("bash -c %s"):format(q(("exec 3>%s; %s --rounds 5 --out %s 2>/dev/null"):format(q(fd_file), QUIET .. base, spelling))))
            local pok, pdata = pcall(json.decode, read(fd_file))
            check(("--out %s writes into the caller's file, the same inode"):format(spelling),
                pcode == 0 and util.stat(fd_file, "inode") == fd_inode and pok and type(pdata) == "table", pcode)
        end
    else
        check("no /proc here (macOS): the /proc spellings are skipped", true)
    end
    os.remove(fd_file)
    -- a link to /dev/stdout while stdout is a pipe: the result goes down the pipe
    os.execute(("ln -s /dev/stdout %s"):format(q(out_dir .. "/lo")))
    local piped, pcode2 = H.sh(QUIET .. base .. " --rounds 5 --out " .. q(out_dir .. "/lo") .. " | cat")
    check("a link to /dev/stdout with stdout a pipe: the result goes down the pipe", piped:find('"rows"', 1, true) ~= nil, piped)
    os.remove(out_dir .. "/lo")
    -- a write that fails (a full device) is a failed run, not a silent success
    if util.exists_path("/dev/full") then
        local fullo, fullc = H.sh(QUIET .. base .. " --rounds 5 --out /dev/full")
        check("--out /dev/full: exit 1 with 'cannot write'", fullc == 1 and fullo:find("cannot write", 1, true) ~= nil, fullo)
    else
        check("no /dev/full here (macOS): the failed-write check is skipped", true)
    end

    -- empty --out is refused before running and leaves no temp file in CWD
    local m2 = tmp()
    local pwd_p = assert(io.popen("pwd")); local repo_dir = pwd_p:read("*l"); pwd_p:close()
    local eout, ecode = H.sh(("cd %s && LUA_PATH=%s %s%s %s/eval/nn_bench.lua --quiet --rounds 5 --out '' --variant %s")
        :format(q(out_dir), q(H.repo_lua_path(repo_dir)), QUIET, LUA_BIN, q(repo_dir), q("m=touch " .. m2 .. "; echo 1")))
    local cwd_left = H.sh("ls -A " .. q(out_dir))
    check("empty --out: exit 2, nothing ran, and no temp file in CWD", ecode == 2 and not io.open(m2) and cwd_left == "",
        ("code=%s left=%s out=%s"):format(tostring(ecode), cwd_left, eout:sub(1, 300)))
    os.remove(m2)

    local fail_out = out_dir .. "/fail.json"
    local fcode = exit_of(("%s%s eval/nn_bench.lua --quiet --rounds 5 --out %s --variant %s 2>/dev/null")
        :format(QUIET, LUA_BIN, q(fail_out), q("x=exit 9")))
    local leftover = H.sh("ls -A " .. q(out_dir))
    check("exit 1 with a fresh --out leaves no output or temp file behind", fcode == 1 and leftover == "", leftover)
    os.execute("rm -rf " .. q(out_dir))
end)

T.finish()
