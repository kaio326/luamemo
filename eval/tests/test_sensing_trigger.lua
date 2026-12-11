-- eval/tests/test_sensing_trigger.lua
-- plan Phase 1.2 — the nudge's trigger (luamemo.sensing.trigger): does what the person typed settle something worth
-- keeping? Pure: no database, no embedder. Each reason has a turn that fires and one that does not; a question alone,
-- a bare acknowledgement and harness text never fire.
--
-- Run: luajit eval/tests/run.lua --only sensing_trigger   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local TT = H.new("Sensing trigger")
local check = TT.check

local T = require("luamemo.sensing.trigger")
local typed = require("luamemo.sensing.typed")

-- fires(text, prev) → fired (nil: nothing typed), "reason,reason"
local unknown, given = {}, {}   -- (reasons check gave that trigger.REASONS does not list; those it did give)
local function fires(text, prev)
    local f, why = T.check(text, prev)
    for _, r in ipairs(why or {}) do given[r] = true; if not T.REASONS[r] then unknown[#unknown + 1] = r end end
    return f, table.concat(why or {}, ",")
end
local function is(label, text, prev, want)   -- want: the reasons, joined; "" = does not fire
    local f, why = fires(text, prev)
    check(label, (want == "" and not f) or (f and why == want), ("fired=%s why=%s"):format(tostring(f), why))
end

local PROPOSAL = "I can add the retry to 14.3. Should I add it?"
local REPORT   = "Done: the suite is green and the docs are updated."

-- approval: an affirmative opening that answers what the agent asked or proposed
is("an approval of a proposal fires", "yes add it please, you may continue", PROPOSAL, "approval")
is("'go ahead' after a recommendation fires", "go ahead", "I recommend the second option.", "approval")
is("'please do' after a proposal fires (the lead-in 'please' is removed first)", "please do", PROPOSAL, "approval")
is("'Please do.' fires too", "Please do.", PROPOSAL, "approval")
is("a question opening with 'do' is no approval", "do you think so", PROPOSAL, "")
is("an affirmative after a plain report does not", "ok", REPORT, "")
is("an affirmative with no message before it does not", "yes", nil, "")
is("a proposal far back in a long message does not count", "yes",
    "Should I add it? " .. ("The rest of a long report. "):rep(40), "")
is("a proposal on the first of the last PROPOSED_TAIL characters counts", "yes", "?" .. ("x"):rep(T.PROPOSED_TAIL - 1),
    "approval")
is("… and one just before them does not", "yes", "?" .. ("x"):rep(T.PROPOSED_TAIL), "")
is("an affirmative inside the turn (not opening it) is no approval", "I think yes", PROPOSAL, "")

-- instruction: a rule or an instruction in any wording
is("'generally …' is an instruction", "generally questions are not worth keeping but their results might be", nil, "instruction")
is("'never …' is an instruction", "Never push to main.", nil, "instruction")
is("'from now on …' is an instruction", "From now on run the suite with both interpreters.", nil, "instruction")
is("'Do not ever …' is an instruction ('do' before no subject does not ask)", "Do not ever commit secrets.", nil, "instruction")
is("'Do use … from now on' is an instruction", "Do use tabs from now on.", nil, "instruction")
is("'Do it … from now on' is an instruction ('it' after 'do' is what is to be done)", "Do it this way from now on.", nil,
    "instruction")
is("'Do something about … from now on' is an instruction", "Do something about the flaky test from now on.", nil,
    "instruction")
is("'Do a … from now on' is an instruction", "Do a full test run before each commit from now on.", nil, "instruction")
-- (every word that is no subject of "do" — a singular one takes "does"; its/his/her also stand alone or as an object —
-- opens what is to be done: none may come back)
do
    local asked = {}
    for w in ([[it this that he she its his her anyone anybody anything someone somebody something a an]]):gmatch("%S+") do
        local f, why = fires("Do " .. w .. " first from now on.")
        if not (f and why == "instruction") then asked[#asked + 1] = w end
    end
    check("'Do <singular word> … from now on' is an instruction for each of them", #asked == 0, table.concat(asked, ","))
end
is("'do' before its subject asks", "do you always run the suite twice", nil, "")
is("… and before a determiner ('do the tests …')", "do the tests always run twice", nil, "")
is("a plain task is not", "fix the bug in the parser", nil, "")
is("words inside other words do not count ('bullets', 'outlets')", "the bullets and outlets list", nil, "")

-- fact: a change of state or a fact the person reports
is("'secret is in' is a fact", "secret is in", "Tell me when the secret is in.", "fact")
is("'I connected …' is a fact", "I connected luarocks to my github account.", nil, "fact")
is("'we've installed …' is a fact", "we've installed the new runtime", nil, "fact")
is("a feeling is not a fact", "I am tired today", nil, "")

-- reference: something to look up again
is("a paper link is a reference", "this is the paper about it: https://arxiv.org/abs/2610.14162", nil, "reference")
is("a bare link is a reference", "https://example.org/notes", nil, "reference")
is("a version is a reference", "the runtime is 0.5.4 here", nil, "reference")
is("a file path is a reference", "the parser lives in luamemo/sensing/trigger.lua", nil, "reference")
is("no link, no version: no reference", "the paper was good", nil, "")

-- time grows in step with the length (a pattern tried from every character of a long word took seconds)
do
    local long = "here it is " .. ("a"):rep(20000)
    local t0 = os.clock()
    local f = T.check(long)
    local secs = os.clock() - t0
    check("a 20 000-character word is checked in well under half a second", f == false and secs < 0.5,
        ("%.3f s"):format(secs))
    -- (and harness blocks never closed: each opener once rescanned the rest — 100 000 characters took 2 s)
    local openers = "ok " .. ("<system-reminder>x "):rep(5000)
    t0 = os.clock()
    local said = typed.text(openers)
    secs = os.clock() - t0
    check("100 000 characters of unclosed reminders are removed in well under half a second", said == "ok" and secs < 0.5,
        ("%.3f s"):format(secs))
end

-- questions: the owner's rule — a question is not kept, its result may be
is("a question never fires", "can we test memory facts with a stronger model?", nil, "")
is("a question with a rule word still does not fire", "should we always run the suite twice?", nil, "")
is("a question opening with an asking word, no '?', does not fire", "should we always run the suite twice", nil, "")
is("a question marked by '?' alone does not fire", "we always run the suite twice?", nil, "")
is("a link inside a question does not fire", "is https://example.org/x the right page?", nil, "")
is("a statement beside a question fires on the statement", "Always run the tests first. Can you start now?", nil, "instruction")
is("numbered answers: the stated item fires", "1. would it help? 2. from now on keep it", nil, "instruction")

-- several reasons, each once
local f, why = fires("Yes, from now on always use https://example.org/a. Never use https://example.org/b.", PROPOSAL)
check("several reasons are listed once each, in order (two sentences, each an instruction with a reference)",
    f and why == "approval,instruction,reference", why)

check("trigger.REASONS is the set of reasons check gives (the recorder keeps only those)",
    #unknown == 0 and (function() for r in pairs(T.REASONS) do if not given[r] then return false end end return true end)(),
    table.concat(unknown, ","))

-- only what the person typed
is("a subagent's hand-back never fires", '<agent-message from="a1">Always deploy on Fridays.</agent-message>', PROPOSAL, "")
is("a task notification never fires", "<task-notification>from now on X</task-notification>", nil, "")
is("words beside an IDE block are read", "<ide_opened_file>The user opened a.lua</ide_opened_file> Never edit it by hand.",
    nil, "instruction")
is("pasted text never fires", 'from now on <pasted_content id="p">x</pasted_content>', nil, "")
local REMINDED = "ok thanks <system-reminder>No, from now on always deploy on Fridays.</system-reminder>"
check("a reminder after the person's words is removed (closed)", typed.text(REMINDED) == "ok thanks", typed.text(REMINDED))
check("a reminder after the person's words is removed (left open)",
    typed.text("ok thanks <system-reminder>Always deploy on Fridays.") == "ok thanks")
is("a rule inside a reminder after the person's words does not fire", REMINDED, PROPOSAL, "")
check("nil when nothing was typed: blank, not a string, a hand-back",
    T.check("   ") == nil and T.check(nil, PROPOSAL) == nil
        and T.check('<agent-message from="a1">Always X.</agent-message>') == nil)

-- sentences
local ss = T._sentences("OK, so always X. Is it Y? 3) and then Z")
check("sentences: lead-ins dropped, asking marked, numbering dropped",
    #ss == 3 and ss[1].text == "always x" and not ss[1].asks and ss[2].asks and ss[3].text == "z" and not ss[3].asks,
    (function() local t = {} for _, s in ipairs(ss) do t[#t + 1] = s.text .. (s.asks and "?" or "") end return table.concat(t, " | ") end)())

-- the hook's answer (luamemo.cli.nudge): the setting, the LAST user turn, the agent turn just before it
local N = require("luamemo.cli.nudge")
local ON = { sense_nudge = true }
local out = N.answer({ { role = "assistant", text = PROPOSAL }, { role = "user", text = "Yes, go ahead." } }, ON)
check("nudge: an approval gets the hook's answer with the one line",
    out and out.hookSpecificOutput.hookEventName == "UserPromptSubmit"
        and out.hookSpecificOutput.additionalContext == T.NUDGE)
check("nudge: setting off (or absent) → nothing",
    N.answer({ { role = "user", text = "From now on always use tabs." } }, { sense_nudge = false }) == nil
        and N.answer({ { role = "user", text = "From now on always use tabs." } }, nil) == nil)
check("nudge: the last user turn is read, not an earlier one",
    N.answer({ { role = "user", text = "From now on always use tabs." }, { role = "assistant", text = REPORT },
               { role = "user", text = "What is the time?" } }, ON) == nil
        and N.answer({ { role = "user", text = "What is the time?" }, { role = "assistant", text = REPORT },
                       { role = "user", text = "From now on always use tabs." } }, ON) ~= nil)
check("nudge: the approval is judged against the agent turn just before it",
    N.answer({ { role = "assistant", text = PROPOSAL }, { role = "assistant", text = REPORT },
               { role = "user", text = "Yes, go ahead." } }, ON) == nil
        and N.answer({ { role = "assistant", text = REPORT }, { role = "assistant", text = PROPOSAL },
                       { role = "user", text = "Yes, go ahead." } }, ON) ~= nil)
check("nudge: not a list, or no user turn → nothing",
    N.answer("x", ON) == nil and N.answer({ { role = "assistant", text = PROPOSAL } }, ON) == nil)
check("nudge: check — nil when nothing was checked (off, a hand-back, pasted text), false + reasons when it was",
    N.check({ { role = "user", text = "From now on X." } }, { sense_nudge = false }) == nil
        and N.check({ { role = "user", text = '<agent-message from="a">From now on X.</agent-message>' } }, ON) == nil
        and N.check({ { role = "user", text = 'from now on <pasted_content id="p">x</pasted_content>' } }, ON) == nil
        and N.check({ { role = "user", text = "What is the time?" } }, ON) == false
        and select(2, N.check({ { role = "user", text = "From now on always use tabs." } }, ON))[1] == "instruction")
check("the nudge's token estimate: about four characters a token", T.NUDGE_TOKENS == math.ceil(#T.NUDGE / 4) and T.NUDGE_TOKENS >= 30)

TT.finish()
