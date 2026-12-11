-- luamemo.cli.nudge — `memo nudge`: the Claude Code prompt hook's reminder (plan Phase 1.3).
--
-- stdin: the turns the hook relays, a JSON array of {role, text} (the agent's last message, then what the person
-- typed). When MEMO_SENSE_NUDGE is on and the person's message may settle something worth keeping
-- (luamemo.sensing.trigger), prints the hook answer that adds ONE line to the agent's context:
--   {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "<trigger.NUDGE>"}}
-- Otherwise prints nothing. Always exits 0 (a hook must never block a prompt). No database, no embedder: the run is
-- memo's start-up (a few tens of milliseconds) and the check (well under a millisecond).
-- --why: also print on stderr what the check found: "off", "not checked" (nothing the person typed), "none", or the
-- reasons it fired for.
-- --session ID: the conversation's id. With the setting on, every check is recorded for memo usage (lm_nudge_log: the
-- time, the project's scope (MEMO_SCOPE), the session, whether it fired and why — never the text) by a memo started
-- detached (`memo nudge --record --session ID --fired 0|1 [--reasons LIST]`, which reads no stdin and checks
-- nothing), so the prompt never waits for the database. Nothing is recorded with the setting off.

local typed = require("luamemo.sensing.typed")
local util  = require("luamemo.util")

local M = {}

--- The person's last message and the agent's message just before it → text, prev | nil
local function last_exchange(turns)
    if type(turns) ~= "table" then return nil end
    for i = #turns, 1, -1 do
        local t = turns[i]
        if type(t) == "table" and typed.is_user(t.role) and type(t.text) == "string" then
            for j = i - 1, 1, -1 do
                local a = turns[j]
                if type(a) == "table" and a.role == "assistant" and type(a.text) == "string" then return t.text, a.text end
            end
            return t.text, nil
        end
    end
    return nil
end

--- The check → nil (the setting off, or no prompt a person typed: harness text such as a subagent's hand-back, or a
--- prompt with pasted text — luamemo.sensing.typed) | fired (boolean), why (the reasons, a list)
function M.check(turns, cfg)
    if not (cfg and cfg.sense_nudge == true) then return nil end
    local text, prev = last_exchange(turns)
    if not text then return nil end
    return require("luamemo.sensing.trigger").check(text, prev)
end

--- The hook's answer for these turns → the answer table | nil, then M.check's fired and why
function M.answer(turns, cfg)
    local fired, why = M.check(turns, cfg)
    if not fired then return nil, fired, why end
    return { hookSpecificOutput = { hookEventName = "UserPromptSubmit",
        additionalContext = require("luamemo.sensing.trigger").NUDGE } }, fired, why
end

--- Record one check (db: luamemo.db, set up; at: µs, default now) → true | nil, err
function M.record(db, scope, session, fired, why, at)
    if type(scope) ~= "string" or scope == "" then return nil, "no scope" end
    return db.run("INSERT INTO lm_nudge_log (scope, session, fired, reasons, created_at) VALUES (?, ?, ?, ?, ?)",
        scope, (type(session) == "string" and session ~= "") and session or nil, fired and 1 or 0,
        (why and #why > 0) and table.concat(why, ",") or nil, at or util.now_us())
end

--- The shell command that records a check, detached (a memo of its own: the hook does not wait for it)
function M.record_command(session, fired, why)
    local words = { "nudge", "--record", "--fired", fired and "1" or "0" }
    if type(session) == "string" and session ~= "" then
        words[#words + 1] = "--session"; words[#words + 1] = util.shell_quote(session)
    end
    if why and #why > 0 then words[#words + 1] = "--reasons"; words[#words + 1] = util.shell_quote(table.concat(why, ",")) end
    return util.detached_memo(words)
end

local function why_text(cfg, fired, why)
    if not (cfg and cfg.sense_nudge == true) then return "off" end
    if fired == nil then return "not checked" end
    return fired and table.concat(why, ",") or "none"
end

function M.run(argv)
    local o = { why = false, record = false }
    local i = 1
    while argv and i <= #argv do
        local a = argv[i]
        if a == "--why" then o.why = true
        elseif a == "--record" then o.record = true
        elseif a == "--session" or a == "--fired" or a == "--reasons" then o[a:sub(3)] = argv[i + 1]; i = i + 1
        else io.stderr:write("memo nudge: unknown arg: " .. tostring(a) .. "\n"); os.exit(0) end
        i = i + 1
    end
    local ok, err = pcall(function()
        local cfg = require("luamemo.cli._common").config_from_env({ warn = false })
        local scope = util.env("MEMO_SCOPE")
        if o.record then   -- (the detached half: what the hook's check found, recorded)
            if not scope or (o.fired ~= "0" and o.fired ~= "1") then return end
            local why = {}
            local known = require("luamemo.sensing.trigger").REASONS   -- (the trigger's reasons only)
            for r in (o.reasons or ""):gmatch("[^,]+") do if known[r] then why[#why + 1] = r end end
            cfg.skip_embed_probe = true
            require("luamemo").setup(cfg)
            assert(M.record(require("luamemo.db"), scope, o.session, o.fired == "1", why))
            return
        end
        local json = require("luamemo.json")
        local okd, turns = pcall(json.decode, io.read("*a") or "")
        local answer, fired, why = M.answer(okd and turns or nil, cfg)
        if o.why then io.stderr:write("why: " .. why_text(cfg, fired, why) .. "\n") end
        if answer then io.write(json.encode(answer), "\n"); io.stdout:flush() end
        if fired ~= nil and scope then os.execute(M.record_command(o.session, fired, why)) end
    end)
    if not ok and o.why then io.stderr:write("memo nudge: " .. tostring(err) .. "\n") end
    os.exit(0)
end

return M
