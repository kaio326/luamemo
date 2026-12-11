-- luamemo.sensing.typed — what a person typed, apart from what the harness put in a user turn.
--
-- An agent harness submits more than the person's words as "user" turns: a subagent's hand-back, a background task's
-- notification, a slash command's expansion, a reminder of its own, the file the IDE has open. None of it is the
-- person grading the agent, so none of it may count as a correction, a rule or praise (plan Phase 1.1, F4: 48 of the
-- first 64 sensing events of this repository came from hand-backs and notifications, and lifted a status note to the
-- core tier). One rule for every reader of turns: luamemo.sensing (the hook, `memo sense`, memory_sense) and the golden
-- set of owner turns (eval/golden_turns.lua).

local util = require("luamemo.util")

local M = {}

-- A user turn that BEGINS with one of these (after the wrappers below are removed) was put there by the harness.
M.MACHINE_PREFIXES = {
    "<agent-message", "<task-notification", "<command-name>", "<command-message>",
    "<local-command", "<user-prompt-submit-hook>", "<bash-input>", "<bash-stdout>",
    "[SYSTEM NOTIFICATION", "[Request interrupted", "[Subagent hand-back", "Caveat:", "This session is being continued",
}

-- Blocks the harness adds around or beside the person's words: removed, the rest is judged. One left open (cut off)
-- runs to the end of the text, wherever it starts (a reminder after the person's words is removed as well).
M.WRAPPERS = { "ide_opened_file", "ide_selection", "ide_diagnostics", "system-reminder" }

-- s without one wrapper's blocks: `<tag …>` up to the first `</tag>` after it; one with no `</tag>` runs to the end.
-- Plain finds, each starting where the last stopped: time in step with the length however many openers there are (a
-- pattern per opener rescanned the rest of the text: 100 000 characters of unclosed openers took 2 s).
local function unwrap(s, tag)
    local open, close = "<" .. tag, "</" .. tag .. ">"
    local out, pos = {}, 1
    while true do
        local i = s:find(open, pos, true)
        local gt = i and s:find(">", i + #open, true)
        if not gt then break end   -- (no opener left, or one never finished: no block)
        out[#out + 1] = s:sub(pos, i - 1)
        local j = s:find(close, gt + 1, true)
        if not j then return table.concat(out) end
        pos = j + #close
    end
    out[#out + 1] = s:sub(pos)
    return table.concat(out)
end

-- Pasted text is not the person's words, and a turn holding it is not judged at all (what is theirs around a paste
-- cannot be told apart from the paste once the turn is flattened).
local PASTED = "<pasted_content"

--- text(s) → what the person typed (wrappers removed, trimmed) | nil: not a string, empty, pasted, or the harness's.
function M.text(s)
    if type(s) ~= "string" then return nil end
    if s:find(PASTED, 1, true) then return nil end
    for _, tag in ipairs(M.WRAPPERS) do s = unwrap(s, tag) end
    s = util.trim(s)
    if s == "" then return nil end
    for _, p in ipairs(M.MACHINE_PREFIXES) do
        if s:sub(1, #p) == p then return nil end
    end
    return s
end

--- is_user(role) → is a turn with this role the person's? (user, human, or no role at all)
function M.is_user(role)
    return role == nil or role == "user" or role == "human"
end
local is_user = M.is_user

--- turns(list) → a new list: each user turn (a string, or role user / human / none) replaced by what the person typed,
--- or left out when nothing of it is theirs; assistant turns as they are. Not a table → an empty list.
function M.turns(list)
    local out = {}
    if type(list) ~= "table" then return out end
    for _, t in ipairs(list) do
        if type(t) == "string" then
            local typed = M.text(t)
            if typed then out[#out + 1] = { role = "user", text = typed } end
        elseif type(t) == "table" then
            if is_user(t.role) then
                local typed = M.text(t.text)
                if typed then out[#out + 1] = { role = t.role or "user", text = typed } end
            else
                out[#out + 1] = t
            end
        end
    end
    return out
end

return M
