-- eval/tests/test_runner.lua — eval/tests/run.lua gives every test file /dev/null as its stdin: a file that runs a hook
-- reading its stdin to the end (as Claude Code's hooks do) would otherwise wait for the runner's own — forever when the
-- suite is started with an open pipe there, as an agent's tool or a CI step can start it (test_cli and
-- test_session_brief hung to their timeout that way). The runner is run here on a test file whose "interpreter" is a
-- stand-in that reads its stdin to the end, with the runner's stdin a pipe nobody closes.
--
--   luajit eval/tests/run.lua --only runner

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("runner")
local check, section = T.check, T.section
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.tmp_path("runner_" .. (os.time() % 100000))
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))

section("a test file never waits for the runner's stdin", function()
    -- (the stand-in reads its stdin to the end, then passes; run on the real test file it is given, it ignores it)
    local fake = base .. "/reads-stdin"
    H.write_file(fake, "#!/bin/sh\ncat >/dev/null\necho '[PASS] read stdin to the end'\n")
    assert(os.execute("chmod +x " .. q(fake)))
    local fifo = base .. "/stdin"
    -- (the runner's stdin is a pipe a background `sleep 10` holds open, then closes: a file reading the runner's stdin
    -- would wait for those 10 s — past --timeout 5 where a timeout command exists, past the "< 5 s" check below
    -- where none does — so a regression fails instead of hanging. The writer's output goes nowhere, so a passing run
    -- does not wait for it.)
    local cmd = ("mkfifo %s && (sleep 10 > %s 2>/dev/null &) && %s eval/tests/run.lua --only pure --lua %s --timeout 5 < %s")
        :format(q(fifo), q(fifo), q(H.lua_bin()), q(fake), q(fifo))
    local t0 = os.time()
    local out, code = H.sh("sh -c " .. q(cmd))
    local secs = os.time() - t0
    check("with an open pipe as the runner's stdin, a file that reads its stdin finishes at once (no TIMEOUT)",
        code == 0 and out:find("ok%s+test_pure") ~= nil and not out:find("TIMEOUT", 1, true) and secs < 5, out)
end)

section("a test file never runs outside the runner", function()
    -- Every test file stops at once unless the runner started it (eval/tests/_isolated.lua): run on its own it would
    -- read the checkout's .luamemorc and the real data directory, and write into the person's memory database.
    -- (first thing: before the file loads any other module or runs any command — a guard reached after the file has
    -- opened a database comes too late)
    -- guards: the modules that count as the guard in that file (a test file may load the harness, which loads it first)
    local function guard_late(path, guards)
        local text = (H.slurp(path) or ""):gsub("%-%-[^\n]*", "")   -- (comments aside)
        local g = math.huge
        for _, name in ipairs(guards) do g = math.min(g, text:find('require("' .. name .. '")', 1, true) or math.huge) end
        local first = math.huge
        for _, pat in ipairs({ "require%s*%(?%s*[\"']", "os%.execute", "io%.popen", "dofile", "loadfile" }) do
            local at = text:find(pat)
            while at and at == g do at = text:find(pat, at + 1) end
            first = math.min(first, at or math.huge)
        end
        return g == math.huge or first < g
    end
    local late = {}
    for f in (H.sh("ls eval/tests/test_*.lua")):gmatch("[^\n]+") do
        if guard_late(f, { "eval.tests._harness", "eval.tests._isolated" }) then late[#late + 1] = f:match("[^/]+$") end
    end
    check("every eval/tests/test_*.lua loads the guard before any other module or command", #late == 0, table.concat(late, ", "))
    check("the harness loads it before any other module or command",
        not guard_late("eval/tests/_harness.lua", { "eval.tests._isolated" }))
    -- (run as a person would: no runner's mark, a HOME of its own — nothing may be written into it)
    local home = base .. "/direct-home"
    assert(os.execute("mkdir -p " .. q(home)))
    for _, f in ipairs({ "eval/tests/test_pure.lua", "eval/tests/test_core.lua" }) do
        local out, code = H.sh(("env -u LUAMEMO_TEST_RUNNER HOME=%s XDG_DATA_HOME= XDG_CONFIG_HOME= %s %s"):format(
            q(home), q(H.lua_bin()), q(f)))
        local written = H.sh("ls -A " .. q(home))
        check(f .. " run on its own: stops (exit 2), says to use the runner, writes nothing",
            code == 2 and out:find("eval/tests/run.lua", 1, true) ~= nil and written == "", ("exit %s · %s · wrote: %s"):format(
                tostring(code), out:sub(1, 120), written))
    end
end)

os.execute("rm -rf " .. q(base))
T.finish()
