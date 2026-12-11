-- luamemo.sensing.trigger — does what the person just typed settle something worth keeping? (plan Phase 1, 2026-12-09)
--
-- The agent in the session judges what to keep: it sees the whole conversation. This only decides, cheaply and
-- without a model, whether to remind it (the hook's one-line nudge): a turn that may SETTLE something — the person
-- approves what the agent proposed, gives an instruction or a rule, states a fact or a change, names a reference.
-- The owner's rule decides the rest: "generally questions are not worth keeping but the results that come off of them
-- might be" — a question on its own never fires (its result is the agent's to keep, once there is one).
--
-- Pure: no database, no embedder, no settings; about 0.1 ms a turn (the golden set's median: `luajit
-- eval/golden_turns.lua report` times it), in time that grows in step with the text's length. Only what the person typed is read
-- (luamemo.sensing.typed): a subagent's hand-back or a task notification never fires.

local typed = require("luamemo.sensing.typed")
local util  = require("luamemo.util")

local M = {}

-- The one line the hook adds to the agent's context when the trigger fires (MEMO_SENSE_NUDGE): short, because it is
-- paid for in tokens each time; the agent decides whether there is anything to save.
M.NUDGE = "luamemo: this message may settle something worth keeping (a decision, rule, fact or reference). "
    .. "If it does, save the result with memory_write, not the question."
-- What it costs each time, estimated at about four characters a token (English text; memo usage reports it)
M.NUDGE_TOKENS = math.ceil(#M.NUDGE / 4)

-- ── Sentences ──────────────────────────────────────────────────────────────────
-- Words that may open a sentence before what it says ("ok, so always …", "and the key is in").
local LEAD_INS = { ok = true, okay = true, so = true, ["and"] = true, but = true, also = true, well = true, now = true,
    ["then"] = true, btw = true, please = true, hey = true, hi = true, oh = true }

-- A sentence that opens with one of these asks (when it is not a statement by its "?" alone).
local ASKING = {}
for w in ([[what how why where when which who whom whose is are was were can could should would will shall does did
    has have had may might isn't aren't doesn't didn't can't won't wouldn't shouldn't any anything]]):gmatch("%S+") do
    ASKING[w] = true
end
-- "do" asks only before its subject ("do you …", "do we …"); before anything else it is an instruction ("do not ever
-- …", "do use tabs", "do it this way"). A singular subject takes "does", so after "do" a singular pronoun or "a" / "an"
-- starts what is to be done ("do it", "do something about …", "do a full run"); a determiner whose noun may be plural
-- stays a subject's start ("do the tests pass") — except "its", "his" and "her", which also stand alone or as an object
-- ("do his first", "do her a favour") and are read as what is to be done.
local DO_SUBJECTS = {}
for w in ([[i you we they these those there the my our your their any people]]):gmatch("%S+") do
    DO_SUBJECTS[w] = true
end

-- does a sentence (lower case, lead-ins removed) open as a question?
local function opens_asking(low)
    local first, second = low:match("^([%a']+)%s*([%a']*)")
    if first == "do" then return DO_SUBJECTS[second] == true end
    return first ~= nil and ASKING[first] == true
end

-- the sentences of a text, each { text (lower case, lead-ins removed), asks (bool) }
local function sentences(text)
    local out = {}
    -- a sentence ends at . ! ? or ; followed by a space or the end, or at a line break: "memo.lua", "0.5.4" and a URL
    -- stay whole. A "?" is kept to know the sentence asked.
    local s = (text:gsub("\r", "") .. "\n"):gsub("([%.!%?;])%s+", "%1\n")
    for line in s:gmatch("([^\n]*)\n") do
        local low = util.trim(line:lower())
        local asks = low:sub(-1) == "?"
        low = low:gsub("[%.!%?;]+$", "")
        low = low:gsub("^%d+[%)%.]%s*", "")   -- (a numbered item: "2. yes", "3) and then")
        while true do
            local w, rest = low:match("^(%a+)[%s,]+(.*)$")
            if not (w and LEAD_INS[w]) then break end
            low = rest
        end
        if low:find("%a") then
            out[#out + 1] = { text = low, asks = asks or opens_asking(low) }
        end
    end
    return out
end
M._sentences = sentences   -- (tests)

-- ── What settles something ─────────────────────────────────────────────────────
-- A rule or an instruction that holds beyond this turn, in any wording (Lua patterns on lower case).
-- (every pattern starts at a word: "let's" must not be found in "deletes")
M.INSTRUCTION = {
    "%f[%a]always%f[%A]", "%f[%a]never%f[%A]", "%f[%a]from now on", "%f[%a]going forward", "%f[%a]from here on",
    "%f[%a]generally%f[%A]", "%f[%a]in general%f[%A]", "%f[%a]as a rule%f[%A]", "%f[%a]by default%f[%A]",
    "%f[%a]make sure%f[%A]", "%f[%a]remember to%f[%A]", "%f[%a]remember that%f[%A]", "%f[%a]keep in mind%f[%A]",
    "%f[%a]don'?t ever%f[%A]", "%f[%a]do not ever%f[%A]", "%f[%a]must%f[%A]", "%f[%a]have to%f[%A]",
    "%f[%a]need to%f[%A]", "%f[%a]should%f[%A]", "%f[%a]prefer%f[%A]", "%f[%a]i want%f[%A]", "%f[%a]i'd like%f[%A]",
    "%f[%a]i would like%f[%A]", "%f[%a]i don'?t want%f[%A]", "%f[%a]i do not want%f[%A]", "%f[%a]let'?s%f[%A]",
    "%f[%a]we use%f[%A]", "%f[%a]we don'?t use%f[%A]", "%f[%a]instead of%f[%A]", "%f[%a]rather than%f[%A]",
    "%f[%a]as detailed as%f[%A]", "%f[%a]as possible%f[%A]",
}
-- A fact or a change of state the person reports (what is true now).
M.FACT = {
    "^i %a+ed%f[%A]", "^i'?ve %a+ed%f[%A]", "^i have %a+ed%f[%A]",   -- "i connected …", "i've installed …", "i have added …"
    "^we %a+ed%f[%A]", "^we'?ve %a+ed%f[%A]", "^we have %a+ed%f[%A]",
    "%f[%a]is in$", "%f[%a]is done$", "%f[%a]is set$", "%f[%a]is ready$", "%f[%a]is installed", "%f[%a]is fixed",
    "%f[%a]is gone", "%f[%a]is merged", "%f[%a]is live", "%f[%a]is up%f[%A]", "%f[%a]is down%f[%A]",
    "%f[%a]are in$", "%f[%a]are done$", "%f[%a]it works", "%f[%a]it worked", "%f[%a]now works",
    "%f[%a]my %a+ is ", "%f[%a]our %a+ is ", "%f[%a]the %a+ is now ",
}
-- A reference: something to look up again. (A pattern with no fixed first character starts at a word's start
-- (%f): otherwise it is tried from every character of a long word, and a 20 000-character prompt took seconds.)
M.REFERENCE = {
    "https?://", "%f[%a]www%.", "arxiv", "doi%.org", "%f[%w]v%d+%.%d+", "%f[%w]%d+%.%d+%.%d+%f[%W]",
    "%f[%w_%-][%w_%-]+/[%w_%-%.]+%.%a%a%a?%f[%W]", "~/[%w_%-%./]+",
}
-- An answer that approves what the agent proposed, at the start of the turn (lead-ins removed: "please do" is "do").
M.APPROVAL = {
    "^yes%f[%A]", "^yep%f[%A]", "^yeah%f[%A]", "^sure%f[%A]", "^ok%f[%A]", "^okay%f[%A]", "^approved?%f[%A]",
    "^go ahead", "^go for it", "^do$", "^do it%f[%A]", "^do that%f[%A]", "^do so%f[%A]", "^sounds good",
    "^lgtm%f[%A]", "^agreed%f[%A]", "^correct%f[%A]", "^exactly%f[%A]", "^that'?s right", "^proceed%f[%A]",
    "^continue%f[%A]", "^ship it",
}
-- The agent's message asked or proposed something (what an approval answers). Found anywhere in its last
-- PROPOSED_TAIL characters (substrings: "propose" also finds "proposed").
M.PROPOSED = {
    "%?", "should i ", "shall i ", "do you want", "want me to", "would you like", "say go", "say if you want",
    "if you approve", "your call", "decision for you", "recommend", "propose",
}
-- (the end of a message is where it asks: the hook relays the agent's last 500 characters)
M.PROPOSED_TAIL = 400

-- The reasons check gives (a set)
M.REASONS = { approval = true, instruction = true, fact = true, reference = true }

--- counts (reason → how many) → "approval 2, fact 1" (sorted) | "" (none): how memo usage and the golden report show them
function M.reasons_text(counts)
    local list = {}
    for reason, k in pairs(counts or {}) do list[#list + 1] = ("%s %d"):format(reason, k) end
    table.sort(list)
    return table.concat(list, ", ")
end

local function any(list, s)
    for _, p in ipairs(list) do if s:find(p) then return true end end
    return false
end

--- check(text, prev_assistant) → nil when nothing of `text` is what the person typed (luamemo.sensing.typed: not a
--- string, empty, pasted, the harness's) | fires (bool), why (a list of reasons: "approval" — it opens with one and
--- the end of `prev_assistant`, the agent's message the person answered (may be nil), asked or proposed something —,
--- "instruction", "fact", "reference"; empty when it does not fire).
function M.check(text, prev_assistant)
    local said = typed.text(text)
    if not said then return nil end
    local why = {}
    local ss = sentences(said)
    if #ss == 0 then return false, why end
    local seen = {}
    local function add(r) if not seen[r] then seen[r] = true; why[#why + 1] = r end end

    -- an approval: the turn opens with one, and the agent had asked or proposed something
    if any(M.APPROVAL, ss[1].text) and type(prev_assistant) == "string"
        and any(M.PROPOSED, prev_assistant:sub(-M.PROPOSED_TAIL):lower()) then
        add("approval")
    end
    -- the rest only in sentences that state, never in one that asks
    for _, s in ipairs(ss) do
        if not s.asks then
            if any(M.INSTRUCTION, s.text) then add("instruction") end
            if any(M.FACT, s.text) then add("fact") end
            if any(M.REFERENCE, s.text) then add("reference") end
        end
    end
    return #why > 0, why
end

return M
