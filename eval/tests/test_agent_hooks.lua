-- eval/tests/test_agent_hooks.lua
-- Phase 23.2 — the Claude Code hooks that make luamemo the agent's memory without the agent
-- having to remember to: user_prompt.sh (UserPromptSubmit → memo sense, in the background) and
-- block_file_memory.sh (PreToolUse → no file memory in a project that uses luamemo), both run
-- the way Claude Code runs them (JSON on stdin), and the plugin's hooks.json that wires them.
-- Run: luajit eval/tests/run.lua --only agent_hooks

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("Agent hooks")
local check, section, finish = T.check, T.section, T.finish
local json = require("luamemo.json")
local q = require("luamemo.util").shell_quote

local REPO = (H.sh("pwd"))
local BLOCK, PROMPT = REPO .. "/hooks/claude/block_file_memory.sh", REPO .. "/hooks/claude/user_prompt.sh"
local base = os.tmpname(); os.remove(base)
os.execute(("mkdir -p %q"):format(base))
local function path(...) return base .. "/" .. table.concat({ ... }, "/") end
local put = H.write_file

-- ---------------------------------------------------------------------------
section("block_file_memory.sh: no file memory in a project that uses luamemo", function()
    local with_rc, without_rc, home = path("withrc"), path("norc"), path("home")
    os.execute(("mkdir -p %q %q %q %q"):format(with_rc .. "/a/b", without_rc, home .. "/proj", home .. "/.config"))
    put(with_rc .. "/.luamemorc", "# luamemo\n")
    put(home .. "/.luamemorc", "# the user's own\n")
    local MEM = "/root/.claude/projects/-some-project/memory/note.md"
    local function run(input, extra_env)
        return H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q %s sh %q"):format(q(json.encode(input)), home,
            H.sys_path(), extra_env or "", BLOCK))
    end
    local function decision(out) return (((json.decode(out) or {}).hookSpecificOutput) or {}).permissionDecision end
    local out, code = run({ tool_name = "Write", cwd = with_rc, tool_input = { file_path = MEM } })
    check("a write under .claude/projects/*/memory/ in a project with a .luamemorc: denied, with the luamemo tools named",
        code == 0 and decision(out) == "deny" and out:find("memory_write", 1, true) ~= nil and out:find("memory_sense", 1, true) ~= nil, out)
    check("… from a subdirectory of the project too", decision((run({ cwd = with_rc .. "/a/b", tool_input = { file_path = MEM } }))) == "deny")
    check("… and an edit of a notebook there", decision((run({ cwd = with_rc, tool_input = { notebook_path = MEM } }))) == "deny")
    check("… the project is CLAUDE_PROJECT_DIR when Claude Code names it",
        decision((run({ cwd = without_rc, tool_input = { file_path = MEM } }, "CLAUDE_PROJECT_DIR=" .. q(with_rc)))) == "deny")
    local silent, scode = run({ cwd = without_rc, tool_input = { file_path = MEM } })
    check("a project without a .luamemorc keeps Claude Code's own memory: allowed, nothing printed", scode == 0 and silent == "", silent)
    local s2, c2 = run({ cwd = home .. "/proj", tool_input = { file_path = MEM } })
    check("the user's own ~/.luamemorc does not make every project a luamemo project", c2 == 0 and s2 == "", s2)
    local s3, c3 = run({ cwd = with_rc, tool_input = { file_path = with_rc .. "/src/x.lua" } })
    check("any other file is allowed, nothing printed", c3 == 0 and s3 == "", s3)
    local s4, c4 = run({ cwd = with_rc, tool_input = { file_path = "/root/.claude/projects/-p/memory-archive/a.md" } })
    check("a directory that only starts with 'memory' is not the memory directory", c4 == 0 and s4 == "", s4)
    local s5, c5 = H.sh(("printf 'not json' | env -i HOME=%q PATH=%q sh %q"):format(home, H.sys_path(), BLOCK))
    check("input that is no JSON: allowed, exit 0", c5 == 0 and s5 == "", s5)
end)

-- ---------------------------------------------------------------------------
section("user_prompt.sh: what the user says reaches memory, in the background", function()
    local luamemo = require("luamemo")
    assert(pcall(luamemo.setup, { embedder_local = "hash", embed_dim = 384, skip_embed_probe = true }))
    local db = require("luamemo.db")
    local SCOPE = "repo:agenthooks"
    local proj, home, bare = path("prompt-proj"), path("prompt-home"), path("prompt-bare")
    os.execute(("mkdir -p %q %q %q"):format(proj, home .. "/.config/luamemo", bare))
    put(proj .. "/.luamemorc", ("# luamemo\nMEMO_DB=%q\nMEMO_SCOPE=%s\nMEMO_EMBEDDER=hash\n"):format(os.getenv("MEMO_DB"), SCOPE))
    H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
    local transcript = path("transcript.jsonl")
    local w = assert(io.open(transcript, "w"))
    w:write(json.encode({ type = "user", message = { role = "user", content = "Fix the cache." } }), "\n")
    w:write(json.encode({ type = "assistant", message = { role = "assistant", content = {
        { type = "text", text = "I rewrote cache.lua with sed -i." }, { type = "tool_use", id = "t1", name = "Bash", input = {} } } } }), "\n")
    w:close()
    local lua_dir = H.lua_dir()
    local function hook(prompt, dir)
        local input = json.encode({ session_id = "s1", transcript_path = transcript, cwd = dir or proj, prompt = prompt })
        local t0 = os.time()
        local out, code = H.sh(("cd %q && printf '%%s' %s | env -i HOME=%q PATH=%q MEMO_LUA=%q CLAUDE_PROJECT_DIR=%q bash %q"):format(
            dir or proj, q(input), home, lua_dir .. ":" .. H.sys_path(), H.lua_bin(), dir or proj, PROMPT))
        return out, code, os.time() - t0
    end
    local function signals() return tonumber(db.value("SELECT count(*) FROM lm_reinforcements WHERE scope = ?", SCOPE)) or 0 end
    local function memories() return tonumber(db.value("SELECT count(*) FROM lm_memories WHERE scope = ?", SCOPE)) or 0 end
    local function wait_for(n)
        for _ = 1, 100 do
            if signals() >= n then return true end
            os.execute("sleep 0.2")
        end
        return false
    end
    db.run("DELETE FROM lm_reinforcements WHERE scope = ?", SCOPE)
    db.run("DELETE FROM lm_memories WHERE scope = ?", SCOPE)
    -- the memory the user's rule is about
    luamemo.write({ scope = SCOPE, kind = "decision", title = "Editing repository files",
        body = "Repository files are edited with the Edit tool, never with sed." })

    -- the prompts that are no signal: a question, a slash command, a tiny one
    for _, p in ipairs({ "How do I run the tests?", "/clear everything and start over", "ok" }) do
        local out, code = hook(p)
        check("a prompt that says no rule (" .. p:sub(1, 20) .. "…): exit 0, nothing printed", code == 0 and out == "", out)
    end
    local out, code, secs = hook("Never edit repository files with sed, always use the Edit tool.")
    check("a rule: the hook returns at once with nothing printed (the work is in the background)", code == 0 and out == "" and secs <= 2,
        ("code=%s secs=%s out=%s"):format(tostring(code), tostring(secs), out))
    check("… and the rule is recorded on the memory it is about", wait_for(1))
    os.execute("sleep 2")
    check("… once (the prompts that say no rule recorded nothing), and no memory is stored: saving a rule is the agent's call",
        signals() == 1 and memories() == 1, ("signals=%d memories=%d"):format(signals(), memories()))

    local out2, code2 = hook("Never edit repository files with sed, always use the Edit tool.")
    os.execute("sleep 3")
    check("the same prompt again records nothing more", code2 == 0 and out2 == "" and signals() == 1, signals())

    -- no luamemo in the project: nothing to find, nothing printed, nothing recorded anywhere we can see
    local out3, code3 = hook("Never edit repository files with sed, always use the Edit tool, from now on.", bare)
    os.execute("sleep 2")
    check("a directory without a .luamemorc: exit 0, nothing printed, nothing recorded", code3 == 0 and out3 == "" and signals() == 1, signals())
    db.run("DELETE FROM lm_reinforcements WHERE scope = ?", SCOPE)
    db.run("DELETE FROM lm_memories WHERE scope = ?", SCOPE)
end)

-- ---------------------------------------------------------------------------
section("user_prompt.sh: the nudge (MEMO_SENSE_NUDGE) — one line for the agent when a message may settle something", function()
    local trigger = require("luamemo.sensing.trigger")
    local proj, home = path("nudge-proj"), path("nudge-home")
    os.execute(("mkdir -p %q %q"):format(proj, home .. "/.config/luamemo"))
    local rc = ("# luamemo\nMEMO_DB=%q\nMEMO_SCOPE=repo:nudgetest\nMEMO_EMBEDDER=hash\n"):format(os.getenv("MEMO_DB"))
    put(proj .. "/.luamemorc", rc .. "MEMO_SENSE_NUDGE=true\n")
    H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
    -- the agent's last message: long, its question at the END (the hook must pass the end, where the proposal is)
    local transcript = path("nudge-transcript.jsonl")
    put(transcript, json.encode({ type = "assistant", message = { role = "assistant", content = { { type = "text",
        text = ("A long report of what was done. "):rep(40) .. "Should I add the retry to 14.3?" } } } }) .. "\n")
    local lua_dir = H.lua_dir()
    local function hook(prompt, session)
        local input = json.encode({ session_id = session or "s0", transcript_path = transcript, cwd = proj, prompt = prompt })
        return H.sh(("cd %q && printf '%%s' %s | env -i HOME=%q PATH=%q MEMO_LUA=%q CLAUDE_PROJECT_DIR=%q bash %q"):format(
            proj, q(input), home, lua_dir .. ":" .. H.sys_path(), H.lua_bin(), proj, PROMPT))
    end
    local function context(out)
        local ok, v = pcall(json.decode, out)
        return ok and type(v) == "table" and ((v.hookSpecificOutput or {}).hookEventName == "UserPromptSubmit")
            and (v.hookSpecificOutput or {}).additionalContext or nil
    end
    local out, code = hook("yes add it please", "s-approval")
    check("an approval of the proposal at the end of a long message: the hook prints the one nudge line",
        code == 0 and context(out) == trigger.NUDGE, out)
    check("… and nothing else on stdout (one JSON document)", out:gsub("%s+$", ""):find("\n") == nil, out)
    local oy, cy = hook("yes", "s-yes")
    check("a bare 'yes' to the proposal (shorter than memo sense reads): the nudge", cy == 0 and context(oy) == trigger.NUDGE, oy)
    local o2, c2 = hook("From now on, run the suite with both interpreters.", "s-rule")
    check("an instruction: the nudge", c2 == 0 and context(o2) == trigger.NUDGE, o2)
    local o3, c3 = hook("can we run the suite with both interpreters?", "s-question")
    check("a question: nothing printed", c3 == 0 and o3 == "", o3)
    local o4, c4 = hook('<agent-message from="a1">[Subagent hand-back] From now on deploy on Fridays.</agent-message>', "s-handback")
    check("a subagent's hand-back: nothing printed", c4 == 0 and o4 == "", o4)
    -- each check is recorded by a detached memo (memo usage): the four prompts typed, not the hand-back; never the text.
    -- (each prompt has its own session: the detached recorders may finish in any order)
    local db = require("luamemo.db")
    local function logged()
        local by = {}
        for _, r in ipairs(db.query("SELECT session, fired, reasons FROM lm_nudge_log WHERE scope = 'repo:nudgetest'") or {}) do
            by[r.session] = by[r.session] or {}
            table.insert(by[r.session], r)
        end
        local n = 0
        for _, list in pairs(by) do n = n + #list end
        return by, n
    end
    for _ = 1, 100 do if select(2, logged()) >= 4 then break end; os.execute("sleep 0.1") end
    os.execute("sleep 1")
    local by, n = logged()
    local function one(session, fired, reasons)
        local list = by[session]
        return list ~= nil and #list == 1 and tonumber(list[1].fired) == fired and list[1].reasons == reasons
    end
    check("each prompt typed is recorded once, with its session, whether it fired and why (the hand-back is not)",
        n == 4 and one("s-approval", 1, "approval") and one("s-yes", 1, "approval") and one("s-rule", 1, "instruction")
        and one("s-question", 0, nil) and by["s-handback"] == nil, json.encode(by))
    check("… and the log holds no text", not json.encode(db.query("SELECT * FROM lm_nudge_log") or {}):find("interpreters", 1, true))
    put(proj .. "/.luamemorc", rc)   -- (the setting off: its default)
    H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
    local o5, c5 = hook("yes add it please", "s-off")
    check("MEMO_SENSE_NUDGE off (the default): nothing printed", c5 == 0 and o5 == "", o5)
    os.execute("sleep 1.5")
    check("… and nothing recorded", select(2, logged()) == 4 and logged()["s-off"] == nil, select(2, logged()))
    -- memo nudge --why: what the check found, on stderr (stdout keeps the hook answer alone)
    local function why(prompt)
        local turns = json.encode({ { role = "user", text = prompt } })
        return (H.sh(("cd %q && (printf '%%s' %s | env -i HOME=%q PATH=%q MEMO_LUA=%q bash %q nudge --why >/dev/null)"):format(
            proj, q(turns), home, lua_dir .. ":" .. H.sys_path(), H.lua_bin(), REPO .. "/cli/memo")))
    end
    check("--why with the setting off: 'off'", why("From now on X.") == "why: off", why("From now on X."))
    put(proj .. "/.luamemorc", rc .. "MEMO_SENSE_NUDGE=true\n")
    H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
    check("--why with it on: the reasons, 'none', or 'not checked' (nothing the person typed)",
        why("From now on X.") == "why: instruction" and why("What is the time?") == "why: none"
        and why("<task-notification>x</task-notification>") == "why: not checked",
        why("From now on X.") .. " | " .. why("What is the time?"))
    local nudge, util = require("luamemo.cli.nudge"), require("luamemo.util")
    local cmd = nudge.record_command("s 1", true, { "approval", "fact" })
    check("the detached recorder: memo nudge --record with what the check found, started as a detached memo (no stdin, "
        .. "nothing printed, not waited for)",
        cmd == util.detached_memo({ "nudge", "--record", "--fired", "1", "--session", "'s 1'", "--reasons", "'approval,fact'" })
        and cmd:sub(1, 1) == "(" and cmd:sub(-#"9>&- &)") == "9>&- &)", cmd)
    check("… a quiet check, no session: --fired 0 and nothing else",
        nudge.record_command(nil, false, {}) == util.detached_memo({ "nudge", "--record", "--fired", "0" }))
    -- the recorder refuses what the check could not have found, and keeps only the trigger's words of the reasons
    local function record(args)
        H.sh(("cd %q && env -i HOME=%q PATH=%q MEMO_LUA=%q bash %q nudge --record %s </dev/null"):format(
            proj, home, lua_dir .. ":" .. H.sys_path(), H.lua_bin(), REPO .. "/cli/memo", args))
    end
    local function count(session)
        return tonumber(db.value("SELECT count(*) FROM lm_nudge_log WHERE session = ?", session))
    end
    record("--session r-none"); record("--fired 2 --session r-two"); record("--fired yes --session r-yes")
    record("--fired 1 --session r-ok --reasons " .. q("approval,x y,fact,approval;drop"))
    check("--record without --fired 0|1 stores nothing", count("r-none") == 0 and count("r-two") == 0 and count("r-yes") == 0)
    check("… a valid one is stored at once, its reasons the trigger's only",
        count("r-ok") == 1 and db.value("SELECT reasons FROM lm_nudge_log WHERE session = 'r-ok'") == "approval,fact",
        db.value("SELECT reasons FROM lm_nudge_log WHERE session = 'r-ok'"))
    put(proj .. "/.luamemorc", "# luamemo\n" .. ("MEMO_DB=%q\nMEMO_EMBEDDER=hash\n"):format(os.getenv("MEMO_DB")))
    H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
    record("--fired 1 --session r-noscope")
    check("… and nothing without a project scope (MEMO_SCOPE)", count("r-noscope") == 0)
end)

-- ---------------------------------------------------------------------------
section("the hooks' calls to memo, observed (a stub memo records them)", function()
    local proj, home, bare, copies = path("obs-proj"), path("obs-home"), path("obs-bare"), path("obs-copies")
    os.execute(("mkdir -p %q %q %q %q"):format(proj, home, bare, copies))
    put(proj .. "/.luamemorc", "# luamemo\n")
    local stub, log = path("obs-memo"), path("obs-memo.log")
    put(stub, '#!/bin/sh\n{ echo "ARGS: $*"; echo "SKIP_PROBE: ${MEMO_SKIP_EMBED_PROBE:-}"; echo "STDIN: $(cat)"; echo "---"; } >> "$MEMO_STUB_LOG"\n'
        .. '[ "$1" = brief ] && printf "=== LUAMEMO ===\\nstub brief\\n=== END ==="\nexit 0\n')
    os.execute(("chmod +x %q && cp %q/*.sh %q/"):format(stub, REPO .. "/hooks/claude", copies))   -- (copies: no cli/memo beside them)
    local transcript = path("obs-transcript.jsonl")
    put(transcript, json.encode({ type = "assistant", message = { role = "assistant", content = { { type = "text", text = "I used sed -i." } } } }) .. "\n")
    local function env(extra) return ("env -i HOME=%q PATH=%q MEMO_STUB_LOG=%q MEMO_BIN=%q %s"):format(home, "/usr/bin:/bin", log, stub, extra or "") end
    local function calls() local t = H.slurp(log) or ""; return select(2, t:gsub("%-%-%-\n", "")), t end
    local function wait_calls(n) for _ = 1, 100 do if (calls()) >= n then return true end; os.execute("sleep 0.1") end end

    os.remove(log)
    for _, p in ipairs({ "/clear everything now", "ok", "" }) do
        H.sh(("printf '%%s' %s | %s bash %q"):format(q(json.encode({ prompt = p, transcript_path = transcript, cwd = proj })), env(), copies .. "/user_prompt.sh"))
    end
    H.sh(("printf '%%s' %s | %s bash %q"):format(q(json.encode({ prompt = "Never edit files with sed, ever.", transcript_path = transcript, cwd = bare })),
        env(), copies .. "/user_prompt.sh"))
    H.sh(("printf '%%s' %s | %s bash %q"):format(q(json.encode({ prompt = "Never edit files with sed, ever.", transcript_path = transcript,
        cwd = proj, session_id = "sess-42" })), env(), copies .. "/user_prompt.sh"))
    check("the prompt hook calls memo three times: not for a slash command, an empty prompt, or a directory without a .luamemorc",
        wait_calls(3))
    os.execute("sleep 0.5")
    local n, text = calls()
    check("… `memo nudge` for the tiny prompt (no session: no --session) and for the full one (with its session), "
        .. "`memo sense` for the full one only; each with the embedder probe off, the assistant's words and the prompt on stdin",
        n == 3 and text:find("ARGS: nudge\n", 1, true) ~= nil and text:find("ARGS: nudge --session sess-42\n", 1, true) ~= nil
        and select(2, text:gsub("ARGS: sense\n", "")) == 1 and text:find('"text":"ok"', 1, true) ~= nil
        and select(2, text:gsub("SKIP_PROBE: true", "")) == 3
        and select(2, text:gsub("I used sed %-i%.", "")) == 3 and select(2, text:gsub("Never edit files with sed, ever%.", "")) == 2, text)

    os.remove(log)
    local out = H.sh(("printf '%%s' %s | %s bash %q"):format(q(json.encode({ cwd = proj })), env(), copies .. "/session_start.sh"))
    local ctx = ((((json.decode(out) or {}).hookSpecificOutput) or {}).additionalContext) or ""
    local n2, text2 = calls()
    check("session_start.sh: the brief wrapped as additionalContext, memo called as `brief` with the embedder probe off",
        ctx:find("stub brief", 1, true) ~= nil and n2 == 1 and text2:find("ARGS: brief\n", 1, true) ~= nil and text2:find("SKIP_PROBE: true", 1, true) ~= nil, out)
    os.remove(log)
    local none = H.sh(("printf '%%s' %s | %s bash %q"):format(q(json.encode({ cwd = bare })), env(), copies .. "/session_start.sh"))
    local plugin = H.sh(("printf '%%s' %s | %s bash %q"):format(q(json.encode({ cwd = bare })), env("LUAMEMO_ANY_PROJECT=1"), copies .. "/session_start.sh"))
    check("… nothing in a directory without a .luamemorc, unless the plugin asks (LUAMEMO_ANY_PROJECT)",
        none == "" and plugin:find("stub brief", 1, true) ~= nil, none .. "|" .. plugin)

    -- the transcript hooks use the memo the installer pinned, though no memo is on PATH
    os.remove(log)
    H.sh(("printf '%%s' %s | %s MEMO_SCOPE=repo:obs bash %q"):format(q(json.encode({ session_id = "s1", transcript_path = transcript })), env(),
        copies .. "/pre_compact.sh"))
    local n3, text3 = calls()
    check("pre_compact.sh: saves through the pinned MEMO_BIN (memo is not on PATH)", n3 == 1 and text3:find("ARGS: write --scope repo:obs", 1, true) ~= nil
        and text3:find("ASSISTANT: I used sed -i.", 1, true) ~= nil, text3)

    -- the guard: a Claude Code config directory elsewhere; a project file that is a link to ~/.luamemorc is not a project
    local cfg = path("obs-cfg")
    local function deny(file, cwd, extra)
        local o = H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q %s sh %q"):format(q(json.encode({ cwd = cwd, tool_input = { file_path = file } })),
            home, H.sys_path(), extra or "", copies .. "/block_file_memory.sh"))
        return (((json.decode(o) or {}).hookSpecificOutput) or {}).permissionDecision == "deny"
    end
    check("the guard also denies $CLAUDE_CONFIG_DIR/projects/*/memory/*, and only with that variable set",
        deny(cfg .. "/projects/-p/memory/n.md", proj, "CLAUDE_CONFIG_DIR=" .. q(cfg)) and not deny(cfg .. "/projects/-p/memory/n.md", proj)
        and not deny(cfg .. "/projects/-p/notes/n.md", proj, "CLAUDE_CONFIG_DIR=" .. q(cfg)))
    put(home .. "/.luamemorc", "# the user's own\n")
    local linked = path("obs-linked"); os.execute(("mkdir -p %q && ln -s %q %q/.luamemorc"):format(linked, home .. "/.luamemorc", linked))
    check("a project's .luamemorc that is a link to ~/.luamemorc does not make it a luamemo project (memo's own rule)",
        not deny("/root/.claude/projects/-p/memory/n.md", linked) and deny("/root/.claude/projects/-p/memory/n.md", proj))
    check("a write with no 'memory' in it is allowed without jq even being there",
        H.sh(("printf '%%s' %s | env -i HOME=%q PATH=/nonexistent /bin/sh %q"):format(q(json.encode({ cwd = proj, tool_input = { file_path = "/x/a.lua" } })),
            home, copies .. "/block_file_memory.sh")) == "")
end)

-- ---------------------------------------------------------------------------
-- guard_live_db.sh: a command or a write that names one of luamemo's databases asks the person first (on 2026-12-02
-- an ad-hoc `luajit -e …` made the live database a script's argument, and the script truncated it).
local GUARD = REPO .. "/hooks/claude/guard_live_db.sh"
section("guard_live_db.sh: naming a luamemo database asks first", function()
    local home = path("guard-home")
    local function decide(input, env)
        local out = H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q %s sh %q"):format(q(json.encode(input)), home,
            H.sys_path(), env or "", GUARD))
        local d = json.decode(out ~= "" and out or "{}") or {}
        return ((d.hookSpecificOutput or {}).permissionDecision) or "allow", out
    end
    local function bash(cmd) return { tool_name = "Bash", tool_input = { command = cmd } } end
    local data = home .. "/.local/share/luamemo"
    for label, cmd in pairs({
        ["the incident's command"] = "luajit -e 'x' real.jsonl " .. data .. "/proj-e1e31762.db " .. data .. "/other-3dc5f61c.db",
        ["~/"] = "cp ~/.local/share/luamemo/proj-e1e31762.db /tmp/x",
        ["$HOME/"] = "sqlite3 $HOME/.local/share/luamemo/notes.db .tables",
        ["${HOME}/"] = "cat ${HOME}/.local/share/luamemo/notes.db",
        ["a -wal"] = "truncate -s 0 ~/.local/share/luamemo/proj-e1e31762.db-wal",
        ["a -shm"] = "rm ~/.local/share/luamemo/proj-e1e31762.db-shm",
        ["a backup"] = "sqlite3 ~/.local/share/luamemo/backups/proj-e1e31762-20261203-000732.db 'DELETE FROM x'",
        ["a bare <name>-<hash>.db after cd"] = "cd ~/.local/share/luamemo && rm proj-e1e31762.db",
        ["the whole directory"] = "rm -rf ~/.local/share/luamemo",
        ["everything in it"] = "rm ~/.local/share/luamemo/*",
        ["a find over it"] = "find ~/.local/share/luamemo -name '*' -delete",
        ["the directory alone"] = "ls ~/.local/share/luamemo",
        ["a plain database name in it"] = "cat ~/.local/share/luamemo/notes.db",
        ["eval-data/.. back out of the exclusion"] = "cat ~/.local/share/luamemo/eval-data/../notes.db",
        ["eval-data/, then .. elsewhere in the command"] = "cd ~/.local/share/luamemo/eval-data/ && rm -rf ../*",
        ["eval-data/ with a brace expansion that leaves it"] = "cat ~/.local/share/luamemo/eval-data/{../proj.db,x}",
        ["a brace expansion: eval-data/ beside a live database, no .."] =
            "cat {~/.local/share/luamemo/eval-data/x.db,~/.local/share/luamemo/proj.db}",
        ["eval-data/ and a live database joined by ':' (one name to the regex)"] =
            "P=~/.local/share/luamemo/eval-data/a.db:~/.local/share/luamemo/notes.db; IFS=:; rm -f $P",
        ["eval-data/ climbed out of with $(dirname \"$PWD\")"] =
            "cd ~/.local/share/luamemo/eval-data/ && cd \"$(dirname \"$PWD\")\" && rm -f *.db",
        ["eval-data/ climbed out of in a file's name"] = "cd ~/.local/share/luamemo/eval-data/ && rm -f \"$(dirname \"$PWD\")\"/notes.db",
        ["find -execdir from eval-data/ (runs in its parent)"] =
            "find ~/.local/share/luamemo/eval-data/ -maxdepth 0 -execdir sh -c \"rm -f *.db\" \\;",
        ["eval-data/ itself, a cd target"] = "cd ~/.local/share/luamemo/eval-data/ && ls",
        -- (each way out of eval-data/ on its own: the command has that one and no other)
        ["eval-data/ left through $( )"] =
            "rm -f $(echo ~/.local/share/luamemo/eval-data/x.db | sed s,eval-data/x,notes,)",
        ["eval-data/ left through backquotes"] =
            "rm -f `echo ~/.local/share/luamemo/eval-data/x.db | sed s,eval-data/x,notes,`",
        ["eval-data/ left through $PWD"] =
            "cd ~/.local/share/luamemo/eval-data/x && echo $PWD | sed s,/eval-data/x,, | xargs -I D rm -f D/notes.db",
        ["eval-data/ left through dirname"] =
            "dirname ~/.local/share/luamemo/eval-data/x | xargs dirname | xargs -I D rm -f D/luamemo/notes.db",
        ["eval-data/ left through cd -"] = "cd ~/.local/share/luamemo/eval-data/x && cd - && rm -f *.db",
        ["eval-data/ left through popd"] = "pushd ~/.local/share/luamemo/eval-data/x && popd && rm -f *.db",
        -- (the exception needs a command of plain words: whatever in the command line can build another path asks)
        ["two paths joined for IFS=Z"] =
            "P=$HOME/.local/share/luamemo/eval-data/a.dbZ$HOME/.local/share/luamemo/notes.db; IFS=Z; rm -f $P",
        ["an eval-data/ path rewritten through a pipe"] = "echo ~/.local/share/luamemo/eval-data/x.db | sed s,eval-data/x,notes, | xargs rm -f",
        ["an eval-data/ path cut by ${…%…}"] = "P=~/.local/share/luamemo/eval-data/x; rm -f ${P%/eval-data/x}/notes.db",
        ["a script given an eval-data/ path"] =
            "python3 -c 'import os,sys; os.remove(sys.argv[1].rsplit(\"/\",2)[0]+\"/notes.db\")' ~/.local/share/luamemo/eval-data/x/y",
        ["an eval-data/ name in quotes"] = "ls '~/.local/share/luamemo/eval-data/x.db'",
        ["an eval-data/ name on one of several lines"] = "cd ~/.local/share/luamemo/eval-data/x\ncd -\nrm -f notes.db",
        ['"$HOME"/ (quoted)'] = 'rm -rf "$HOME"/.local/share/luamemo',
        ["${XDG_DATA_HOME:-…}/ (the default expansion)"] = "rm -rf ${XDG_DATA_HOME:-$HOME/.local/share}/luamemo",
        ['"$XDG_DATA_HOME"/ (quoted)'] = 'cat "$XDG_DATA_HOME"/luamemo/notes.db',
        ["another home's"] = "cat /home/other/.local/share/luamemo/notes.db",
    }) do
        local d, out = decide(bash(cmd))
        check("asks: " .. label, d == "ask", out)
    end
    local d1, out1 = decide(bash("cp /data/luamemo-old/notes.db /tmp/x"), "XDG_DATA_HOME=/data")
    check("passes: a file in $XDG_DATA_HOME outside its luamemo directory (another name that starts with it)", d1 == "allow", out1)
    local d2, out2 = decide(bash("cat /data/luamemo/notes.db"), "XDG_DATA_HOME=/data")
    check("asks: the data directory as $XDG_DATA_HOME sets it", d2 == "ask", out2)
    local d2s, out2s = decide(bash("cat /data/luamemo/notes.db"), "XDG_DATA_HOME=/data//")
    check("asks: … even when $XDG_DATA_HOME ends with slashes", d2s == "ask", out2s)
    local d3, out3 = decide(bash("cat $XDG_DATA_HOME/luamemo/notes.db"), "XDG_DATA_HOME=/data")
    check("asks: $XDG_DATA_HOME/luamemo written as a variable", d3 == "ask", out3)
    -- (a redirection or a separator ends a name: an eval-data/ file and a live database are two names, not one)
    for label, cmd in pairs({
        ["> over a live database"] = "cat $XDG_DATA_HOME/luamemo/eval-data/x.db>$XDG_DATA_HOME/luamemo/notes.db",
        ["a script's output > over it"] = "luajit conv.lua $XDG_DATA_HOME/luamemo/eval-data/in.db>$XDG_DATA_HOME/luamemo/notes.db",
        ["; then < from it"] = "cat $XDG_DATA_HOME/luamemo/eval-data/x.db;cat<$XDG_DATA_HOME/luamemo/notes.db",
    }) do
        local d, out = decide(bash(cmd), "XDG_DATA_HOME=/data")
        check("asks: an eval-data/ file, then " .. label, d == "ask", out)
    end
    for label, cmd in pairs({
        ["eval-data's benchmark database"] = "ls ~/.local/share/luamemo/eval-data/bench-100k.db",
        ["a benchmark run on an eval-data/ database"] = "MEMO_DB=~/.local/share/luamemo/eval-data/golden/x.db luajit eval/golden_run.lua",
        ["a test run"] = "luajit eval/tests/run.lua --only cli",
        ["a scratch database"] = "MEMO_DB=/tmp/scratch/doc.db memo doctor",
        ["memo backup"] = "memo backup",
        ["no .db at all"] = "git status",
        ["another directory whose name starts like it"] = "ls ~/.local/share/luamemo-website/x",
        ["a name that only starts like a database's"] = "cat proj-e1e31762.dbfoo",
    }) do
        local d, out = decide(bash(cmd))
        check("passes: " .. label, d == "allow", out)
    end
    local dw = decide({ tool_name = "Write", tool_input = { file_path = data .. "/proj-e1e31762.db", content = "x" } })
    check("asks: the Write tool aimed at a database", dw == "ask")
    local dn = decide({ tool_name = "NotebookEdit", tool_input = { notebook_path = data .. "/notes.db", new_source = "x" } })
    check("asks: NotebookEdit aimed at one (notebook_path)", dn == "ask")
    local dc = decide({ tool_name = "Write", tool_input = { file_path = "/work/USAGE.md", content = "see ~/.local/share/luamemo/proj-e1e31762.db" } })
    check("passes: a write whose CONTENT names a database — only the path is judged", dc == "allow")
    -- (luamemo's JSON writes "/" as "\/", as JSON may; Claude Code writes it plain: both are read)
    local plain_slashes = H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q sh %q"):format(
        q('{"tool_name":"Bash","tool_input":{"command":"rm -rf ~/.local/share/luamemo"}}'), home, H.sys_path(), GUARD))
    check("asks: the same command with its slashes written plain", plain_slashes:find('"ask"', 1, true) ~= nil, plain_slashes)
    for _, xdg in ipairs({ "/data", "/data//" }) do
        local raw = H.sh(("printf '%%s' %s | env -i HOME=%q XDG_DATA_HOME=%q PATH=%q sh %q"):format(
            q('{"tool_name":"Bash","tool_input":{"command":"cat /data/luamemo/notes.db"}}'), home, xdg, H.sys_path(), GUARD))
        check("asks: $XDG_DATA_HOME's directory, slashes written plain (XDG_DATA_HOME=" .. xdg .. ")",
            raw:find('"ask"', 1, true) ~= nil, raw)
    end
    local _, two = decide(bash("cat ~/.local/share/luamemo/a.db>~/.local/share/luamemo/b.db"))
    check("the reason names each file on its own (a redirection ends a name)", two:find("~/.local/share/luamemo/a.db ", 1, true) ~= nil
        and two:find("~/.local/share/luamemo/b.db)", 1, true) ~= nil and not two:find("a.db>", 1, true), two)
    local _, why = decide(bash("cp ~/.local/share/luamemo/proj-e1e31762.db /tmp/x"))
    check("the reason names the file and what to use instead", why:find("proj-e1e31762.db", 1, true) ~= nil
        and why:find("memo backup", 1, true) ~= nil, why)
    local _, wal = decide(bash("truncate -s 0 ~/.local/share/luamemo/proj-e1e31762.db-wal"))
    local _, shm = decide(bash("cd /x && rm other-3dc5f61c.db-shm"))
    local _, plain = decide(bash("rm ~/.local/share/luamemo/notes.db-wal"))   -- (in the directory, not named like a project's)
    check("… the exact file: its -wal or -shm, not just the database's name", wal:find("proj-e1e31762.db-wal", 1, true) ~= nil
        and shm:find("other-3dc5f61c.db-shm", 1, true) ~= nil and plain:find("notes.db-wal", 1, true) ~= nil,
        wal .. " / " .. shm .. " / " .. plain)
    -- (a PATH of its own: cat and sed and the rest, but jq only as the test wants it — none, or a stand-in that leaves a mark)
    local bin = path("guard-bin")
    os.execute(("mkdir -p %q"):format(bin))
    for _, tool in ipairs({ "cat", "sed", "grep", "awk", "sort", "head", "tr", "touch" }) do
        local at = H.sh("command -v " .. tool)
        os.execute(("ln -sf %q %q"):format(at, bin .. "/" .. tool))
    end
    local nojq = H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q /bin/sh %q; echo rc=$?"):format(
        q(json.encode(bash("cat ~/.local/share/luamemo/proj-e1e31762.db"))), home, bin, GUARD))
    check("without jq (cat there, so the hook reaches its jq check) it passes and never fails the session", nojq == "rc=0", nojq)
    local mark = path("jq-ran")
    put(bin .. "/jq", ("#!/bin/sh\ntouch %q\nexec %q \"$@\"\n"):format(mark, H.sh("command -v jq")))
    os.execute(("chmod 755 %q"):format(bin .. "/jq"))
    local function ran_jq(input)
        os.remove(mark)
        H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q /bin/sh %q"):format(q(json.encode(input)), home, bin, GUARD))
        return H.sh(("test -e %q && echo yes"):format(mark)) == "yes"
    end
    check("an ordinary edit (its text says db.open, .db) starts no jq — before every edit, it costs a shell's case",
        not ran_jq({ tool_name = "Edit", tool_input = { file_path = "/work/x.lua", old_string = "db.open(path) -- a.db", new_string = "db.open(p)" } }))
    check("(control) a command that names the directory does start it", ran_jq(bash("ls ~/.local/share/luamemo")))
end)

-- ---------------------------------------------------------------------------
section("the plugin's hooks.json wires both", function()
    local hooks = (json.decode(H.slurp(REPO .. "/hooks/hooks.json") or "{}") or {}).hooks or {}
    local function command(event) return (((hooks[event] or {})[1] or {}).hooks or {})[1] end
    local up, pre = command("UserPromptSubmit"), command("PreToolUse")
    check("UserPromptSubmit runs hooks/claude/user_prompt.sh through bash", up and up.type == "command"
        and up.command:find("hooks/claude/user_prompt.sh", 1, true) ~= nil and up.command:find("^bash ") ~= nil)
    check("PreToolUse (Write|Edit|NotebookEdit) runs hooks/claude/block_file_memory.sh through bash",
        pre and hooks.PreToolUse[1].matcher == "Write|Edit|NotebookEdit" and pre.command:find("hooks/claude/block_file_memory.sh", 1, true) ~= nil
        and pre.command:find("^bash ") ~= nil)
    check("both have a short timeout (the session never waits on them)", up and pre and (up.timeout or 99) <= 10 and (pre.timeout or 99) <= 10)
    local guard = ((hooks.PreToolUse or {})[2] or {})
    local gh = (guard.hooks or {})[1] or {}
    check("PreToolUse (Bash|Write|Edit|NotebookEdit) runs hooks/claude/guard_live_db.sh through bash, short timeout",
        guard.matcher == "Bash|Write|Edit|NotebookEdit" and tostring(gh.command):find("hooks/claude/guard_live_db.sh", 1, true) ~= nil
        and tostring(gh.command):find("^bash ") ~= nil and (gh.timeout or 99) <= 10, gh.command)
    -- SessionStart is the installer's script too, told it is the plugin's (a project without a .luamemorc gets the brief)
    local ss = command("SessionStart")
    check("SessionStart runs hooks/claude/session_start.sh through bash with LUAMEMO_ANY_PROJECT=1", ss and ss.type == "command"
        and ss.command:find("^LUAMEMO_ANY_PROJECT=1 bash ") ~= nil and ss.command:find("hooks/claude/session_start.sh", 1, true) ~= nil, ss and ss.command)
    local bare = path("plugin-bare"); os.execute(("mkdir -p %q"):format(bare))
    local stub = path("plugin-stub-memo"); put(stub, "#!/bin/sh\necho 'plugin stub brief'\n"); os.execute(("chmod 755 %q"):format(stub))
    local sout = H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q CLAUDE_PLUGIN_ROOT=%q MEMO_BIN=%q sh -c %s"):format(q(json.encode({ cwd = bare })),
        path("home"), H.sys_path(), REPO, stub, q(ss and ss.command or "true")))
    check("the plugin's SessionStart command line injects the brief in a directory without a .luamemorc",
        sout:find("plugin stub brief", 1, true) ~= nil, sout)
    -- run the plugin's own command line, as Claude Code does
    local proj = path("plugin-proj"); os.execute(("mkdir -p %q"):format(proj)); put(proj .. "/.luamemorc", "# x\n")
    local input = json.encode({ cwd = proj, tool_input = { file_path = "/root/.claude/projects/-p/memory/n.md" } })
    local out = H.sh(("printf '%%s' %s | env -i HOME=%q PATH=%q CLAUDE_PLUGIN_ROOT=%q sh -c %s"):format(q(input), path("home"), H.sys_path(), REPO,
        q(pre and pre.command or "true")))
    check("the plugin's PreToolUse command line denies a memory-file write in a project with a .luamemorc",
        ((((json.decode(out) or {}).hookSpecificOutput) or {}).permissionDecision) == "deny", out)
end)

os.execute(("rm -rf %q"):format(base))
finish()
