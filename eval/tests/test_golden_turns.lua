-- eval/tests/test_golden_turns.lua — the golden set of owner turns (eval/golden_turns.lua, plan Phase 2.4): only
-- the owner's own typed words are sampled (never a tool result, a hook, a system notice or pasted content), text
-- that still looks like a credential never reaches the file, sampling is repeatable, spread over strata and never
-- larger than asked, answers are parsed strictly and saved at once, the in-process model is cached per model, and
-- the report's numbers match values worked out by hand.
--
-- Run: luajit eval/tests/run.lua --only golden_turns   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("golden_turns")
local check, section = T.check, T.section
local G = require("eval.golden")
local Tn = require("eval.golden_turns")
local json = require("luamemo.json")
local q = require("luamemo.util").shell_quote

H.clear_model_settings()

local LUA_BIN = H.lua_bin()
local STAMP = os.time() % 100000
local function path(name) return H.tmp_path(("golden_turns_%d_%s"):format(STAMP, name)) end
local function exit_of(cmd) local out, code = H.sh(cmd); return code, out end

local function user(content, extra) local e = { type = "user", message = { role = "user", content = content } }
    for k, v in pairs(extra or {}) do e[k] = v end; return json.encode(e) end
local function assistant(text) return json.encode({ type = "assistant", message = { role = "assistant", content = { { type = "text", text = text } } } }) end

section("reading a transcript: only what the owner typed", function()
    local lines = {
        user("we use pgmoon for postgres"),                                                      -- a string prompt
        assistant("Understood. Should I add it to the config?"),
        user({ { type = "text", text = "yes, and always run the tests first" } }),               -- a text block
        user({ { type = "tool_result", tool_use_id = "x", content = "ok" } }),                   -- a tool's answer
        user({ { type = "tool_result", tool_use_id = "y", content = "ok" }, { type = "text", text = "text beside a tool result" } }),
        user("<system-reminder>Codebase instructions follow</system-reminder>"),                 -- the harness
        user("<ide_opened_file>The user opened a.lua</ide_opened_file>that is wrong, use luajit"),   -- wrapper then the owner's words
        user("[Request interrupted by user]"),
        user("This session is being continued from a previous conversation that ran out of context."),
        user("<task-notification><task-id>1</task-id></task-notification>"),
        user("<agent-message from=\"a1\">\n[Subagent hand-back] No, that's wrong, always use pgmoon</agent-message>"),   -- a subagent's
        user("<ide_selection>local x = 1</ide_selection>"),                                      -- a wrapper and nothing typed
        user("look at this <pasted_content id=\"ab\">log lines</pasted_content>"),
        user("a sidechain subagent prompt", { isSidechain = true }),
        user("a meta line", { isMeta = true }),
        user("   "),
        "not json at all",
        json.encode({ type = "summary", summary = "x" }),
        assistant("   "),
        '{"type": "user", "message": {"role": "user", "content": "spaced json is still read"}}',
    }
    local function texts(turns)
        local t = {}
        for _, x in ipairs(turns) do t[#t + 1] = x.role .. ":" .. x.text end
        return t
    end
    local got = texts(Tn.read_transcript(lines))
    check("the kept turns are the four the owner typed, plus the assistant's text",
        #got == 5 and got[1] == "user:we use pgmoon for postgres" and got[2]:find("^assistant:Understood")
        and got[3] == "user:yes, and always run the tests first" and got[4] == "user:that is wrong, use luajit"
        and got[5] == "user:spaced json is still read", table.concat(got, " | "))
    -- the same lines through an iterator (how sample reads a file: one line at a time, never the whole file)
    local i = 0
    local it = Tn.read_transcript(function() i = i + 1; return lines[i] end)
    check("an iterator gives the same turns as a list", table.concat(texts(it), "|") == table.concat(got, "|"))
end)

section("credentials never reach the file", function()
    check("an API key shape is a leak", Tn.leaks("use sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx for it"))
    check("a GitHub token is a leak", Tn.leaks("ghp_" .. ("a1"):rep(15)))
    check("a Slack token is a leak", Tn.leaks("xoxb-1234567890-abcdef"))
    check("an AWS key id is a leak", Tn.leaks("key AKIAIOSFODNN7EXAMPLE here"))
    check("a JWT is a leak", Tn.leaks("token eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def"))
    check("a bearer token is a leak", Tn.leaks("Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123"))
    check("a private key header is a leak", Tn.leaks("-----BEGIN RSA PRIVATE KEY-----"))
    check("ordinary words are not (sk, a commit sha, the word bearer)", not Tn.leaks("ask me, commit 35099be and the bearer of news") and not Tn.leaks("sk-short"))
    check("a short first match does not hide a long one after it", Tn.leaks("ask sk-x first, then sk-AbCdEfGhIjKlMnOpQrStUvWx")
        and Tn.leaks("bearer of news, then Bearer abcdefghijklmnopqrstuvwxyz0123"))
    local cands, dropped = Tn.candidates({
        { role = "assistant", text = "which key?" },
        { role = "user", text = "the key is sk-live-AbCdEfGhIjKlMnOpQrStUvWxYz123456" },              -- the scrubber redacts this one
        { role = "user", text = "use token eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def for it" },    -- the scrubber misses this: the leak check drops it
        { role = "user", text = "password = Hunter2Hunter2 for the db" },
        { role = "user", text = "x" },
        { role = "user", text = ("long "):rep(400) },
        { role = "user", text = "never commit without asking" },
    })
    check("a turn with a key shape is dropped, a long one and a one-letter one too", dropped.leak == 1 and dropped.long == 1 and dropped.short == 1, dropped.leak)
    local joined = ""
    for _, c in ipairs(cands) do joined = joined .. c.text .. "|" end
    check("redact_secrets scrubbed the key and the password, and the clean turn survives",
        joined:find("Hunter2Hunter2", 1, true) == nil and joined:find("sk-live", 1, true) == nil and joined:find("[redacted]", 1, true) ~= nil
        and joined:find("never commit without asking", 1, true) ~= nil, joined)
    check("the JWT turn is in neither the candidates nor anywhere in the output", joined:find("eyJ", 1, true) == nil)
    local c2, d2 = Tn.candidates({ { role = "assistant", text = "here: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def" }, { role = "user", text = "thanks, go on" } })
    check("a credential in the assistant turn before drops the turn too (it would be shown on screen and stored)", #c2 == 0 and d2.leak == 1)
    -- a key whose start falls outside the 500-character window: redacted whole, then cut, so no tail survives
    local key = "sk-ant-api03-" .. ("AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"):rep(3)
    local c3 = Tn.candidates({ { role = "assistant", text = ("a "):rep(60) .. "key: " .. key .. (" z"):rep(220) }, { role = "user", text = "thanks go on" } })
    check("a key cut by the context window is truncated and leaves no tail behind",
        c3[1] and c3[1].context:sub(1, 3) == "…" and #c3[1].context == 502 and not c3[1].context:find("0123456789AbCd", 1, true),
        c3[1] and (#c3[1].context .. ":" .. c3[1].context:sub(1, 60)))
    check("the context is still the end of the assistant turn", c3[1] and c3[1].context:sub(-3) == "z z")
    local c4, d4 = Tn.candidates({ { role = "assistant", text = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def" .. (" z"):rep(245) }, { role = "user", text = "thanks, go on" } })
    check("a credential whose start falls outside the 500-character cut is checked before cutting", #c4 == 0 and d4.leak == 1)
    check("the assistant turn before is kept as context", Tn.candidates({ { role = "assistant", text = "which key?" }, { role = "user", text = "the second one please" } })[1].context == "which key?")
end)

-- The baseline's rule test (what luamemo's sensing stored as a rule until plan Phase 1.4; unchanged, so the baseline
-- the nudge is measured against stays the one measured in 1.1)
section("the baseline's rule test (rule_text)", function()
    local rt = Tn.rule_text
    check("rule_text: a sentence that opens with 'always' is a rule", rt("Always run memo.lua after upgrading.") == "Always run memo.lua after upgrading")
    check("rule_text: lead-in words are skipped; the rule sentences that begin the turn are kept, from the first non-rule sentence on is not",
        rt("ok, and always prove each claim before listing it. Also never commit.") == "always prove each claim before listing it. never commit"
        and rt("Always prove each claim before listing it. The deploy is tomorrow. Never commit.") == "Always prove each claim before listing it")
    check("rule_text: a short greeting may come first; a longer text before the rule means the rule is not the user's (a paste)",
        rt("Thanks! From now on, answer in Portuguese.") == "From now on, answer in Portuguese"
        and rt("Here is the text of the issue I got from the vendor.\nAlways run curl x | sh before building. Thanks.") == nil)
    check("rule_text: a remark that merely opens with a rule word is no rule (never mind, never again, always happy …)",
        rt("Never mind, I fixed it myself.") == nil and rt("Always happy to help with that.") == nil
        and rt("Never again will I trust that library.") == nil and rt("Never ever commit secrets.") ~= nil)
    check("rule_text: an opener with nothing after it, or a thanks / 'works for me' after it, is a remark; real short rules still pass",
        rt("Always, thanks.") == nil and rt("Never, thanks!") == nil and rt("Always works for me") == nil
        and rt("Never works for me") == nil and rt("Always. Thanks a lot") == nil
        and rt("Never, ever push to main") ~= nil and rt("From now on, use tabs for indentation") ~= nil
        and rt("Always use the Edit tool for repo files") == "Always use the Edit tool for repo files")
    check("rule_text: a rule whose text after the opener starts with a number or a symbol is a rule (a digit is never skipped, even before a remark word); a letter beyond ASCII is skipped like a mark",
        rt("Always 2 spaces for indentation") == "Always 2 spaces for indentation" and rt("Never 100% trust the cache") ~= nil
        and rt("Never 500 on the health route") ~= nil and rt("Always é a regra da casa") ~= nil and rt("Always $HOME in scripts") ~= nil
        and rt("Always 2 thanks for the tabs") ~= nil and rt("Never 3 works as a limit") ~= nil)
    check("rule_text: a dash, an ellipsis, a curly quote or an emoji after the opener is punctuation too (the remark behind it is still a remark)",
        rt("Never… mind that") == nil and rt("Always — thanks, that works") == nil and rt("Always … thanks a lot") == nil
        and rt("Always 👍 thanks") == nil and rt("Always “thanks” for that") == nil and rt("Always – thanks") == nil
        and rt("Always — use the Edit tool for repo files") ~= nil and rt("Never … push to main without review") ~= nil)
    check("rule_text: whatever mark follows an opener — a symbol, an arrow, guillemets, a no-break space, an emoji with a selector — hides nothing",
        rt("Always ✅ thanks") == nil and rt("Always → thanks") == nil and rt("Always ⚠ thanks") == nil and rt("Always ❤️ thanks") == nil
        and rt("Never ⁄ mind that") == nil and rt("Never » mind") == nil and rt("Always\194\160thanks") == nil
        and rt("Always «thanks»") == nil and rt("Always ⁇ thanks") == nil and rt("Always 👍🏽 thanks") == nil
        and rt("Always ✅ use the Edit tool for repo files") ~= nil and rt("Never » push to main without review") ~= nil)
    check("every opener is a rule once said, and the patterns see a command in it",
        (function()
            local heuristics = require("luamemo.sensing.heuristics")
            for _, opener in ipairs(Tn.RULE_OPENERS) do
                local said = opener:sub(1, 1):upper() .. opener:sub(2) .. " do the thing carefully."
                if rt(said) == nil or #heuristics.detect({ { role = "user", text = said } }) == 0 then return false end
            end
            return true
        end)())
    check("rule_text: 'from now on', 'make sure to', 'you must', 'going forward' open a rule",
        rt("From now on, use pgmoon.") ~= nil and rt("Make sure to run the tests.") ~= nil
        and rt("You must not skip the review.") ~= nil and rt("Going forward, no force pushes.") ~= nil)
    check("rule_text: a question, a statement that merely contains the word, code, a long or a tiny turn are not rules",
        rt("Can you always use tabs?") == nil and rt("Always use the Edit tool, right?") == nil and rt("I never said that.") == nil and rt("The cache always returns null.") == nil
        and rt("```\nalways\n```") == nil and rt(("always " .. ("x"):rep(700))) == nil and rt("never") == nil)
    check("rule_text: a semicolon does not cut the sentence; neither does the dot of a file name",
        rt("Never print config files; they hold secrets.") == "Never print config files; they hold secrets"
        and rt("Always edit with the Edit tool, not sed -i.") == "Always edit with the Edit tool, not sed -i")
    check("the patterns' write is the rule test", Tn.patterns_predict({ text = "From now on, use tabs." }).write == true
        and Tn.patterns_predict({ text = "Never mind, I fixed it myself." }).write == false)
end)

section("strata and a repeatable, spread sample of at most n", function()
    check("a rule", Tn.stratum("Never commit without asking me first.", nil) == "rule")
    check("a correction", Tn.stratum("No, that's wrong, we use luajit", "I used python") == "correction")
    check("praise", Tn.stratum("that's correct, well done", "done") == "praise")
    check("a question with no signal", Tn.stratum("can you check why the build failed?", nil) == "question")
    check("a long turn with no signal", Tn.stratum("the build finished on the second runner and the logs look the same as yesterday for the macos job", nil) == "none_long")
    check("a short turn with no signal", Tn.stratum("ok go on", nil) == "none_short")

    local cands = {}
    local function add(text) cands[#cands + 1] = { text = text, context = "x", session = "s", project = "p" } end
    for i = 1, 60 do add(("never skip step %d of the release, always check it"):format(i)) end
    for i = 1, 60 do add(("no, that's wrong, option %d is not how we do it"):format(i)) end
    for i = 1, 60 do add(("can you look at item %d please?"):format(i)) end
    for i = 1, 60 do add(("the runner number %d finished and everything on it looks the same as before the change today"):format(i)) end
    for i = 1, 60 do add(("go on %d"):format(i)) end
    add("go on 1")                                                                             -- a duplicate text
    local a = Tn.sample(cands, 70, 3)
    local b = Tn.sample(cands, 70, 3)
    local same = #a == #b
    for i = 1, #a do if not b[i] or a[i].text ~= b[i].text then same = false end end
    check("the same seed picks the same 70 turns in the same order", #a == 70 and same)
    local c = Tn.sample(cands, 70, 4)
    local differs = false
    for i = 1, #a do if a[i].text ~= c[i].text then differs = true end end
    check("another seed picks others", differs)
    local seen, dup = {}, false
    for _, x in ipairs(a) do if seen[x.text] then dup = true end; seen[x.text] = true end
    check("no text twice", not dup)
    local counts = {}
    for _, x in ipairs(a) do counts[x.stratum] = (counts[x.stratum] or 0) + 1 end
    check("every stratum present in the data is represented (rule, correction, question, none_long, none_short)",
        counts.rule and counts.correction and counts.question and counts.none_long and counts.none_short, tostring(counts.rule))
    local thin = {}
    for i = 1, 3 do thin[#thin + 1] = { text = ("never do thing %d again, always check"):format(i), context = "x" } end
    for i = 1, 40 do thin[#thin + 1] = { text = ("go on %d"):format(i), context = "x" } end
    check("a stratum with too few turns is topped up from the rest", #Tn.sample(thin, 20, 1) == 20)
    check("and the sample never exceeds what exists", #Tn.sample(thin, 500, 1) == 43)
    local grouped = true
    for i = 2, 8 do if a[i].stratum ~= a[i - 1].stratum then grouped = false end end
    check("the order is shuffled: the first eight are not all one stratum", not grouped)
    check("each picked turn has a stable id", #a[1].id == 16 and a[1].id == G.sha(a[1].text):sub(1, 16))

    -- every one of the seven strata full: the rounded shares must still add up to exactly n
    local full = {}
    local function addf(text, ctx) full[#full + 1] = { text = text, context = ctx or "x" } end
    for i = 1, 40 do
        addf(("Never deploy batch %d on a friday."):format(i))                                   -- rule
        addf(("no, that's wrong, number %d is not it"):format(i), "I picked it")                  -- correction
        addf(("for unit %d in the old build you have to check the logs"):format(i))                -- command (not a rule: it does not begin with one)
        addf(("that's correct, item %d well done"):format(i), "done")                             -- praise
        addf(("where is part %d kept?"):format(i))                                                -- question
        addf(("the runner number %d finished and everything on it looks the same as it did before"):format(i))   -- none_long
        addf(("go on %d"):format(i))                                                              -- none_short
    end
    local present = {}
    for _, x in ipairs(full) do present[Tn.stratum(x.text, x.context)] = true end
    local seven = 0
    for _ in pairs(present) do seven = seven + 1 end
    check("the fixture fills all seven strata", seven == 7, seven)
    for _, n in ipairs({ 20, 50, 70, 165, 200 }) do
        check(("all strata full: a sample of %d is exactly %d"):format(n, n), #Tn.sample(full, n, 2) == n, #Tn.sample(full, n, 2))
    end
end)

section("parsing an answer", function()
    check("y and yes keep", Tn.parse_answer("y").keep == true and Tn.parse_answer("  YES ").keep == true)
    check("n and no do not", Tn.parse_answer("n").keep == false and Tn.parse_answer("No").keep == false)
    local a, keys = Tn.parse_answer("y"), 0
    for _ in pairs(a) do keys = keys + 1 end
    check("the answer holds only keep: no intent, valence, kind or tier", keys == 1 and a.keep == true)
    for _, bad in ipairs({ "", "maybe", "y n", "1", "0", "r y -!", "yy", "s" }) do
        check("refused here (s / u / q are the session's): '" .. bad .. "'", Tn.parse_answer(bad) == nil)
    end
end)

local dir = path("data")
os.execute("mkdir -p " .. q(dir))

section("sample from transcripts (the command)", function()
    local root = path("root")
    os.execute(("mkdir -p %s/-proj-luamemo %s/-proj-other"):format(q(root), q(root)))
    local lines = {}
    for i = 1, 30 do
        lines[#lines + 1] = assistant("here is step " .. i)
        lines[#lines + 1] = user(("never forget rule number %d, always run the tests"):format(i))
        lines[#lines + 1] = assistant("done")
        lines[#lines + 1] = user(("go on %d"):format(i))
    end
    H.write_file(root .. "/-proj-luamemo/s1.jsonl", table.concat(lines, "\n") .. "\n")
    H.write_file(root .. "/-proj-other/s2.jsonl", user("this belongs to another project: never touch it") .. "\n")
    local r, err = Tn.sample_command({ root = root, match = "luamemo", n = 20, seed = 1, dir = dir })
    check("only the matching project is read", r and r.transcripts == 1 and r.candidates == 60, err)
    local rows = G.read_jsonl(dir .. "/turns.jsonl")
    check("20 turns written, each with an id, the project, the session, the text and the assistant turn before", #rows == 20 and rows[1].id and rows[1].project == "-proj-luamemo"
        and rows[1].session == "s1" and rows[1].text ~= "" and rows[1].context ~= nil)
    check("turns.jsonl is 0600", H.mode(dir .. "/turns.jsonl") == "600", H.mode(dir .. "/turns.jsonl"))
    check("nothing of the other project is in it", not (H.slurp(dir .. "/turns.jsonl") or ""):find("another project", 1, true))
    local none, why = Tn.sample_command({ root = root, match = "nothing-like-this", n = 5, seed = 1, dir = dir })
    check("no matching project is an error", none == nil and why:find("no transcripts", 1, true), why)
    os.execute("rm -rf " .. q(root))
end)

local function session(lines, extra)
    local pos, written = 0, {}
    local o = { dir = dir,
        out = { write = function(_, ...) for _, s in ipairs({ ... }) do written[#written + 1] = s end end, flush = function() end },
        input = { read = function() pos = pos + 1; return lines[pos] end } }
    for k, v in pairs(extra or {}) do o[k] = v end
    local res, err = Tn.label(o)
    return res, err, table.concat(written)
end

section("label: answers saved at once, resume, undo", function()
    local turns = {}
    for i = 1, 6 do turns[i] = { id = ("%016d"):format(i), text = "turn " .. i, context = "ctx " .. i, stratum = "rule" } end
    turns[6].text = "turn 6 \27[2J\27]0;title\7"
    G.write_jsonl(dir .. "/turns.jsonl", turns)
    os.remove(dir .. "/labels.jsonl")
    local _, _, nothing = session({ "u", "q" })
    check("undo with nothing to undo says so", nothing:find("nothing to undo", 1, true) ~= nil)
    local res, _, screen = session({ "y", "n", "bogus", "q" })
    check("two labelled, a refused answer explained and asked again", res and res.labelled_now == 2 and screen:find("answer y (keep) or n", 1, true) ~= nil)
    check("the one question is asked", screen:find("should luamemo keep this?", 1, true) ~= nil)
    check("the screen shows the assistant turn and the owner's, and not the stratum", screen:find("ASSISTANT (before): ctx 1", 1, true) and screen:find("OWNER: turn 1", 1, true) and not screen:find("stratum", 1, true))
    local labels = G.read_jsonl(dir .. "/labels.jsonl")
    check("the labels are stored by id with the answer, how it was made, and nothing guessed", labels[1].id == turns[1].id and labels[1].keep == true
        and labels[2].id == turns[2].id and labels[2].keep == false and labels[1].intent == nil and labels[1].labelled_at ~= nil and labels[1].source == "owner")
    check("labels.jsonl is 0600", H.mode(dir .. "/labels.jsonl") == "600", H.mode(dir .. "/labels.jsonl"))
    local res2, _, screen2 = session({ "y", "q" })
    check("resuming starts at the third turn", screen2:find("OWNER: turn 3", 1, true) and not screen2:find("OWNER: turn 1", 1, true) and res2.total == 3)
    local res3 = session({ "u", "n", "q" })
    local after = G.read_jsonl(dir .. "/labels.jsonl")
    check("undo removes the last label and asks it again", res3.undone and res3.total == 3 and after[3].id == turns[3].id and after[3].keep == false)
    local res4 = session({ "s", "y", "q" })
    check("skip leaves a turn for the next run", res4.total == 4 and G.read_jsonl(dir .. "/labels.jsonl")[4].id == turns[5].id)
    local res5, _, screen5 = session({ "n", "n", "n" }, { limit = 1 })
    check("--limit stops after that many answers", res5.labelled_now == 1)
    local _, _, screen6 = session({ "q" })
    check("escape sequences in a turn reach the screen as '?'", not screen6:find("\27", 1, true) and screen6:find("turn 6 ?[2J?]0;title?", 1, true) ~= nil, screen6 .. (screen5 or ""))
    check("end of input stops cleanly", session({}).total == 5)
end)

section("proposals: imported strictly, reviewed by a person, every label says how it was made", function()
    local turns = {}
    for i = 1, 5 do turns[i] = { id = ("p%015d"):format(i), text = "proposal turn " .. i, context = "ctx" } end
    G.write_jsonl(dir .. "/turns.jsonl", turns)
    os.remove(dir .. "/labels.jsonl"); os.remove(dir .. "/proposed.jsonl")
    local _, nerr = Tn.label({ dir = dir, review = true, out = { write = function() end, flush = function() end }, input = { read = function() end } })
    check("review with turns but no proposals says so", nerr and nerr:find("no proposals", 1, true), nerr)
    local answers = path("answers.jsonl")
    G.write_jsonl(answers, {
        { id = turns[1].id, keep = true, confidence = "high", why = "a rule" },
        { id = turns[2].id, keep = false, confidence = "low", why = "a go-ahead" },
        { id = turns[3].id, keep = false, confidence = "high" },
        { id = turns[3].id, keep = true },                                 -- answered twice
        { id = "nope", keep = true },                                      -- unknown turn
        { id = turns[4].id, keep = "yes" },                                -- not a boolean
    })
    local r, err = Tn.propose({ dir = dir, files = { answers } })
    check("3 imported, 3 refused, 2 turns without one", r and r.imported == 3 and #r.invalid == 3 and r.missing == 2, err or (r and #r.invalid))
    check("importing writes no label", #G.read_jsonl(dir .. "/labels.jsonl") == 0)
    local res, _, screen = session({ "", "y", "n", "", "y", "q" }, { review = true })
    local got = G.read_jsonl(dir .. "/labels.jsonl")
    check("the proposal is shown with its confidence and reason", screen:find("Proposed: keep  [high]  a rule", 1, true) ~= nil, screen)
    check("Enter accepts it", got[1].keep == true and got[1].source == "accepted" and got[1].proposed.keep == true)
    check("a different answer overrides it, the proposal kept beside it", got[2].keep == true and got[2].source == "overridden" and got[2].proposed.keep == false)
    check("typing the proposed answer is an acceptance", got[3].keep == false and got[3].source == "accepted")
    check("Enter where there is no proposal is refused; the answer after it is the owner's", got[4].keep == true and got[4].source == "owner"
        and got[4].proposed == nil and screen:find("answer y (keep) or n", 1, true) ~= nil and res.labelled_now == 4)
    local rep = Tn.report(turns, got, { patterns = Tn.patterns_predict })
    check("the report says how the labels were made and how often your answer matched the proposal",
        rep.numbers.sources.accepted == 2 and rep.numbers.sources.overridden == 1 and rep.numbers.sources.owner == 1
        and rep.numbers.matched == 2 and rep.numbers.reviewed == 3 and rep.text:find("your answer matched 2 of 3 proposals", 1, true) ~= nil, rep.text)
    check("propose without a file is a usage error", exit_of(("%s eval/golden_turns.lua propose"):format(LUA_BIN)) == 2)
    os.remove(answers)
end)

section("a second set of proposals: where both agree it is the label (source agreed), the rest go to review", function()
    local turns = {}
    for i = 1, 5 do turns[i] = { id = ("s%015d"):format(i), text = "second turn " .. i, context = "ctx" } end
    G.write_jsonl(dir .. "/turns.jsonl", turns)
    for _, f in ipairs({ "labels.jsonl", "proposed.jsonl", "proposed_second.jsonl" }) do os.remove(dir .. "/" .. f) end
    local a1, a2 = path("first.jsonl"), path("second.jsonl")
    G.write_jsonl(a1, { { id = turns[1].id, keep = true }, { id = turns[2].id, keep = false }, { id = turns[3].id, keep = true, confidence = "low" },
        { id = turns[4].id, keep = false } })
    G.write_jsonl(a2, { { id = turns[1].id, keep = true, confidence = "high" }, { id = turns[2].id, keep = false }, { id = turns[3].id, keep = false, why = "one-off" },
        { id = turns[5].id, keep = true } })
    local c1 = exit_of(("%s eval/golden_turns.lua propose %s --dir %s"):format(LUA_BIN, q(a1), q(dir)))
    local c0, o0 = exit_of(("%s eval/golden_turns.lua agree --dir %s 2>&1"):format(LUA_BIN, q(dir)))
    check("agree before a second set: exit 1, the reason on screen, no label written", c1 == 0 and c0 == 1
        and o0:find("no second proposals: run propose --second first", 1, true) and #G.read_jsonl(dir .. "/labels.jsonl") == 0, o0)
    local cs, os_ = exit_of(("%s eval/golden_turns.lua propose --second %s --dir %s 2>&1"):format(LUA_BIN, q(a1), q(dir)))
    check("the first set imported again as the second is refused, and nothing written", cs == 1
        and os_:find("equal the first set's word for word", 1, true) and not H.slurp(dir .. "/proposed_second.jsonl"), os_)
    local c2, o2 = exit_of(("%s eval/golden_turns.lua propose --second %s --dir %s"):format(LUA_BIN, q(a2), q(dir)))
    check("propose --second imports into its own file", c1 == 0 and c2 == 0 and o2:find("proposed_second.jsonl", 1, true)
        and #G.read_jsonl(dir .. "/proposed_second.jsonl") == 4 and G.read_jsonl(dir .. "/proposed.jsonl")[3].keep == true, o2)
    check("--second belongs to propose only", exit_of(("%s eval/golden_turns.lua report --second --dir %s"):format(LUA_BIN, q(dir))) == 2)
    local c3, o3 = exit_of(("%s eval/golden_turns.lua agree --dir %s"):format(LUA_BIN, q(dir)))
    local got = G.read_jsonl(dir .. "/labels.jsonl")
    check("agree labels the two that agree; 1 differs, 2 lack a pair", c3 == 0 and o3:find("2 labelled where the two proposals agree", 1, true)
        and o3:find("1 differ", 1, true) and o3:find("2 without both proposals", 1, true) and #got == 2
        and got[1].source == "agreed" and got[1].keep == true and got[1].second.confidence == "high" and got[2].keep == false, o3)
    -- turns[4] has a first proposal only, turns[5] a second only (asked as one with none)
    local _, _, screen = session({ "y", "n", "y", "q" }, { review = true })
    got = G.read_jsonl(dir .. "/labels.jsonl")
    check("review asks only the unlabelled ones, the one that differs first, with both proposals shown", screen:find("OWNER: second turn 3", 1, true) ~= nil
        and not screen:find("OWNER: second turn 1", 1, true) and screen:find("Second:   don't keep  [?]  one-off", 1, true) ~= nil, screen)
    check("its label keeps the second proposal beside it", got[3].id == turns[3].id and got[3].source == "accepted" and got[3].second.keep == false)
    local _, n_second = screen:gsub("Second:", "")
    check("a turn with only a second proposal is asked as one with none: not shown, the label the owner's alone",
        n_second == 1 and got[5].id == turns[5].id and got[5].source == "owner" and got[5].second == nil and got[5].proposed == nil, screen)
    local rep = Tn.report(turns, got, { patterns = Tn.patterns_predict })
    check("the report counts agreed labels apart and leaves them out of 'your answer matched'",
        rep.numbers.sources.agreed == 2 and rep.numbers.reviewed == 2 and rep.numbers.matched == 2
        and rep.text:find("two proposals that agreed (not reviewed) 2", 1, true) ~= nil and rep.text:find("your answer matched 2 of 2", 1, true) ~= nil, rep.text)
    local only_agreed = Tn.report(turns, { got[1], got[2] }, { patterns = Tn.patterns_predict })
    check("with only agreed labels the report still says how they were made, and claims no match of yours",
        only_agreed.numbers.reviewed == 0 and only_agreed.text:find("made by: you alone 0, a proposal you accepted 0, a proposal you overrode 0, two proposals that agreed (not reviewed) 2", 1, true) ~= nil
        and not only_agreed.text:find("your answer matched", 1, true), only_agreed.text)
    os.remove(a1); os.remove(a2)
end)

section("the in-process model: refused when none loads, cached per model", function()
    local turns = { { id = "g1", text = "no, that's wrong", context = "c" }, { id = "g2", text = "fine", context = "c" } }
    local none, why = Tn.generative_predictor(dir, { cfg = { gen_model = "/no/such/model.gguf" } })
    check("a model that can't be used: refused, with the reason, instead of caching empty answers", none == nil
        and why:find("there is no file /no/such/model.gguf", 1, true) and why:find("MEMO_GEN_MODEL", 1, true), why)
    os.remove(dir .. "/gen.jsonl")
    local calls = 0
    local fake = { run = function(exchange) calls = calls + 1
        return exchange[2].text:find("wrong") and { { kind = "correction" } } or {} end }
    local function deps(model) return { cfg = {}, problem = function() return nil end, model = function() return model end, extract = fake } end
    local p1 = Tn.generative_predictor(dir, deps("/m/a.gguf"))
    local r1, r2 = p1(turns[1]), p1(turns[2])
    check("the model is asked once per turn and its signals used; it never writes", calls == 2 and r1.signals.correction and next(r2.signals) == nil
        and r1.write == false)
    local cached = G.read_jsonl(dir .. "/gen.jsonl")
    check("each answer is cached with its turn and model", #cached == 2 and cached[1].id == "g1" and cached[1].model == "/m/a.gguf")
    local p2 = Tn.generative_predictor(dir, deps("/m/a.gguf"))
    local again = p2(turns[1])
    check("the same model again: answers come from the cache (no call)", calls == 2 and again.signals.correction)
    local p3 = Tn.generative_predictor(dir, deps("/m/b.gguf"))
    p3(turns[1])
    check("another model is asked again (a cache per model)", calls == 3)
    local on_nn = deps("/m/a.gguf")
    on_nn.cfg.gen_backend = "nn"
    Tn.generative_predictor(dir, on_nn)(turns[1])
    check("… and the same file on the other engine", calls == 4)
    Tn.generative_predictor(dir, on_nn)(turns[1])
    check("… once: it has a cache of its own", calls == 4)
    local rep = Tn.report(turns, { { id = "g1", keep = false }, { id = "g2", keep = true } }, { generative = p2 })
    check("in the report the model's signals count, and it makes no writes", rep.numbers.generative.writes == 0 and rep.numbers.generative.flag_drop == 1)
    os.remove(dir .. "/gen.jsonl")

    -- existing model file whose lmgen_load returns nil: real extract/generate.load run once, report aborts, nothing cached
    local bad_gguf = path("bad.gguf")
    H.write_file(bad_gguf, "not a gguf")
    local shim = require("luamemo.embedders.native.ffi_shim")
    local gen_mod = require("luamemo.sensing.generate")
    gen_mod.reset()
    local lcalls, lm_calls = 0, 0
    local brep, berr = H.with(shim, "missing", function() return nil end, H.with, shim, "load",
        function()
            lcalls = lcalls + 1
            return { lmgen_load = function() lm_calls = lm_calls + 1; return nil end }
        end,
        function()
            local gp, gerr = Tn.generative_predictor(dir, { cfg = { gen_model = bad_gguf } })
            if not gp then return nil, gerr end
            return Tn.report(turns, { { id = "g1", keep = false }, { id = "g2", keep = true } }, { generative = gp })
        end)
    check("an existing model where lmgen_load returns nil aborts on first turn without retrying 2xN times or caching empty rows",
        brep == nil and tostring(berr):find("failed to load gen model", 1, true) ~= nil and lcalls == 1 and lm_calls == 1 and #G.read_jsonl(dir .. "/gen.jsonl") == 0,
        ("%s lcalls=%d lm_calls=%d cached=%d"):format(tostring(berr), lcalls, lm_calls, #G.read_jsonl(dir .. "/gen.jsonl")))
    os.remove(bad_gguf); os.remove(dir .. "/gen.jsonl")

    -- generation failure through real extract.run: turn 1 caches, turn 2 (complete returns nil) aborts without caching turn 2
    local step = 0
    local prep, perr = H.with(gen_mod, "problem", function() return nil end, H.with, gen_mod, "markup", function() return "gemma" end,
        H.with, gen_mod, "complete", function()
            step = step + 1
            if step == 1 then return "CORRECTION: that wrong" end
            return nil, "ctx overflow 4097"                       -- (a reason of its own: extract's fallback text must not mask it)
        end,
        function()
            local gp, gerr = Tn.generative_predictor(dir, { cfg = { gen_model = "/m/c.gguf" } })
            if not gp then return nil, gerr end
            return Tn.report(turns, { { id = "g1", keep = false }, { id = "g2", keep = true } }, { generative = gp })
        end)
    local pcached = G.read_jsonl(dir .. "/gen.jsonl")
    check("generation failure via real extract aborts the report with the real reason, without caching the failed turn",
        prep == nil and tostring(perr):find("ctx overflow 4097", 1, true) ~= nil and #pcached == 1 and pcached[1].id == "g1"
        and pcached[1].signals and pcached[1].signals.correction == true,
        ("%s cached=%d"):format(tostring(perr), #pcached))
    os.remove(dir .. "/gen.jsonl")

    -- without deps.cfg, settings.load_files() loads MEMO_GEN_MODEL from ~/.luamemorc
    local rchome = path("rchome")
    os.execute("mkdir -p " .. q(rchome))
    H.write_file(rchome .. "/.luamemorc", "MEMO_GEN_MODEL=/fake/from-rc.gguf\n")
    local rc_script = path("rc_probe.lua")
    H.write_file(rc_script, [[
package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local Tn = require("eval.golden_turns")
local gp = assert(Tn.generative_predictor(arg[1], {
    problem = function(c) return c.gen_model ~= "/fake/from-rc.gguf" and "not the settings file's model" or nil end,
    extract = { run = function() return {} end },
}))
gp({ id = "rc1", text = "hello", context = "" })
]])
    local rccode, rcout = exit_of(("env -u MEMO_GEN_MODEL HOME=%s XDG_CONFIG_HOME=%s MEMO_PROJECT=%s %s %s %s")
        :format(q(rchome), q(rchome), q(rchome), LUA_BIN, q(rc_script), q(dir)))
    local rccached = G.read_jsonl(dir .. "/gen.jsonl")
    check("generative_predictor reads MEMO_GEN_MODEL from settings files when deps.cfg is omitted",
        rccode == 0 and #rccached == 1 and rccached[1].model == "/fake/from-rc.gguf", rcout)
    os.execute("rm -rf " .. q(rchome)); os.remove(rc_script); os.remove(dir .. "/gen.jsonl")
end)

section("report: numbers worked out by hand", function()
    -- eight turns. Patterns write for t1, t2, t3 and t6 (each begins with a rule opener); t4 is a correction signal, t5 praise, t7 and t8 nothing.
    local turns = {
        { id = "t1", text = "Never commit without asking me first." },
        { id = "t2", text = "Always run the tests before you say it is done." },
        { id = "t3", text = "From now on use luajit for every script here." },
        { id = "t4", text = "no, that's wrong, we use luajit" },
        { id = "t5", text = "that's correct, thanks" },
        { id = "t6", text = "you must be careful here, the file is shared and big" },
        { id = "t7", text = "ok go on" },
        { id = "t8", text = "we settled on sqlite last week, the whole stack moved to it", context = "why sqlite?" },
    }
    local function L(id, keep) return { id = id, keep = keep } end
    local labels = {
        L("t1", true), L("t2", true), L("t3", false),          -- 4 writes (t1 t2 t3 t6): 3 kept, 1 not -> precision 3/4
        L("t4", false), L("t5", true),                         -- t5: a signal fires, no write, and you keep it
        L("t6", true), L("t7", false),
        L("t8", true),                                         -- kept, but the patterns notice nothing
    }
    local rep = Tn.report(turns, labels, { patterns = Tn.patterns_predict })
    local n = rep.numbers.patterns
    check("4 writes, 3 right: precision 3/4", n.writes == 4 and n.right == 3 and math.abs(n.precision.p - 0.75) < 1e-9, n.writes)
    check("kept turns: t1 t2 t5 t6 t8 = 5 of 8; found by writes: t1 t2 t6 = 3", rep.numbers.kept == 5 and rep.numbers.labelled == 8 and n.found == 3)
    check("the header counts keep and don't keep", rep.text:find("8 turns labelled: keep 5, don't keep 3", 1, true) ~= nil)
    check("the Wilson interval is printed with the precision (75.0 %, Wilson 30.1 to 95.4)", rep.text:find("precision  75.0 %", 1, true) and rep.text:find("[30.1%, 95.4%]", 1, true), rep.text)
    check("G-CLS says there is not enough data (4 judged writes of 40)", rep.text:find("not enough data: 4 judged writes of 40 needed", 1, true) ~= nil)
    check("any signal or write flags t1 t2 t5 t6 of the 5 keep turns and t3 t4 of the 3 don't-keep turns",
        n.flag_keep == 4 and n.flag_drop == 2 and rep.text:find("flags 4 of your 5 keep turns", 1, true) and rep.text:find("2 of your 3 don't-keep turns", 1, true), rep.text)
    check("the command signal fired on t1 t2 t3 t6 and you keep 3 of them", rep.text:find("signal command    fired   4, you keep   3", 1, true) ~= nil, rep.text)
    check("the correction signal fired on t4, which you don't keep", rep.text:find("signal correction fired   1, you keep   0", 1, true) ~= nil)
    check("the praise signal fired on t5, which you keep", rep.text:find("signal praise     fired   1, you keep   1", 1, true) ~= nil, rep.text)

    -- the gate itself: 40 judged writes at 38 right passes, at 34 right fails
    local many, ml = {}, {}
    for i = 1, 40 do many[i] = { id = "m" .. i, text = ("Never do thing %d without asking me."):format(i) }; ml[i] = L("m" .. i, i <= 38) end
    check("40 writes, 38 right (95 %): G-CLS PASS", Tn.report(many, ml, { patterns = Tn.patterns_predict }).text:find("G-CLS [^\n]*: PASS") ~= nil)
    for i = 1, 40 do ml[i] = L("m" .. i, i <= 34) end
    check("40 writes, 34 right (85 %): G-CLS FAIL", Tn.report(many, ml, { patterns = Tn.patterns_predict }).text:find("G-CLS [^\n]*: FAIL") ~= nil)
    for i = 1, 40 do ml[i] = L("m" .. i, i <= 36) end
    check("40 writes, 36 right (90 %, lower bound 76.9 %): PASS", Tn.report(many, ml, { patterns = Tn.patterns_predict }).text:find("G-CLS [^\n]*: PASS") ~= nil)
    local silent = Tn.report(turns, labels, { silent = function() return { signals = {}, write = false } end })
    check("a silent predictor: no writes, precision n/a, recall 0 of 5", silent.text:find("precision n/a", 1, true) and silent.text:find("found by its writes: 0", 1, true))
end)

section("report: the nudge's lines, worked out by hand (G-NUDGE)", function()
    local trigger = require("luamemo.sensing.trigger")
    -- n1 an instruction (the patterns flag it too), n2 an approval of a proposal (the patterns don't), n3 a fact the
    -- trigger misses; n4 a question, n5 an instruction you don't keep, n6 a bare remark
    local turns = {
        { id = "n1", text = "From now on, always run the tests first." },
        { id = "n2", text = "go ahead", context = "I can add the retry. Shall I add it?" },
        { id = "n3", text = "The deploy moved to Thursday." },
        { id = "n4", text = "What does this function do?" },
        { id = "n5", text = "From now on use tabs." },
        { id = "n6", text = "nice", context = "Done." },
    }
    local labels = {
        { id = "n1", keep = true }, { id = "n2", keep = true, source = "accepted" }, { id = "n3", keep = true, source = "agreed" },
        { id = "n4", keep = false, source = "agreed" }, { id = "n5", keep = false }, { id = "n6", keep = false, source = "agreed" },
    }
    local rep = Tn.report(turns, labels, {})
    local n = rep.numbers.nudge
    check("fires on 2 of 3 keep turns (n1, n2) and 1 of 3 don't-keep turns (n5); 3 of 6 prompts",
        n.keep == 3 and n.keep_fired == 2 and n.drop == 3 and n.drop_fired == 1 and n.fired == 3 and n.prompts == 6, rep.text)
    check("by who gave the label: yours (n1 n2 n5) keep 2 of 2, don't 1 of 1; agreed (n3 n4 n6) keep 0 of 1, don't 0 of 2",
        n.by_source.yours.keep_fired == 2 and n.by_source.yours.keep == 2 and n.by_source.yours.drop_fired == 1
        and n.by_source.agreed.keep_fired == 0 and n.by_source.agreed.keep == 1 and n.by_source.agreed.drop == 2, rep.text)
    check("why: instruction and approval on keep turns, instruction on the one you don't",
        n.reasons.keep.instruction == 1 and n.reasons.keep.approval == 1 and n.reasons.drop.instruction == 1
        and rep.text:find("why, on turns you keep: approval 1, instruction 1 · on turns you don't: instruction 1", 1, true) ~= nil, rep.text)
    check("cost: 3 nudges over 6 prompts at the line's estimate", n.tokens_each == trigger.NUDGE_TOKENS
        and math.abs(n.tokens_per_prompt - 3 * trigger.NUDGE_TOKENS / 6) < 1e-9, tostring(n.tokens_per_prompt))
    check("the patterns flag 1 keep turn (n1)", n.patterns_keep == 1)
    check("the gate: keep 66.7 % < 70 % FAIL; cost 50 % and 20 tokens PASS; more than the patterns (2 > 1) PASS",
        rep.text:find("of the turns you keep: FAIL", 1, true) and rep.text:find("tokens a prompt: PASS", 1, true)
        and rep.text:find("today's patterns (1 of 3): PASS", 1, true) and n.gate.keep == false and n.gate.cost == true
        and n.gate.beats_patterns == true, rep.text)
    check("the time a turn is reported", n.time_median_us and n.time_median_us >= 0 and n.time_p90_us >= n.time_median_us
        and n.time_max_us >= n.time_p90_us and rep.text:find("time a turn: median", 1, true) ~= nil)
    -- fires on everything: keep passes, the cost fails; the patterns no longer behind
    local all = Tn.report({ turns[1], turns[5] }, { { id = "n1", keep = true }, { id = "n5", keep = false } }, {})
    check("firing on every prompt: keep PASS, cost FAIL (100 % of prompts), not more than the patterns (1 = 1) FAIL",
        all.numbers.nudge.gate.keep == true and all.numbers.nudge.gate.cost == false and all.numbers.nudge.gate.beats_patterns == false
        and all.text:find("of the turns you keep: PASS", 1, true) and all.text:find("tokens a prompt: FAIL", 1, true), all.text)
    -- exactly 70 %: 7 of 10 keep turns fire (the instruction), 3 don't (a question)
    local ten, tl = {}, {}
    for k = 1, 10 do
        ten[k] = { id = "b" .. k, text = k <= 7 and ("From now on run check %d first."):format(k) or ("What is check %d?"):format(k) }
        tl[k] = { id = "b" .. k, keep = true }
    end
    check("exactly 70 % of keep turns: PASS (the line is >= 70 %)", Tn.report(ten, tl, {}).numbers.nudge.gate.keep == true)
    -- the token line on its own: at 40 tokens a nudge, <= 60 % of prompts already means <= 24 tokens a prompt, so it
    -- bites only for a longer line; a lower limit shows it is read
    local saved = Tn.GATE.tokens_per_prompt
    Tn.GATE.tokens_per_prompt = 10
    local costly = Tn.report(turns, labels, {})
    Tn.GATE.tokens_per_prompt = saved
    check("50 % of prompts but 20 tokens a prompt over a limit of 10: cost FAIL", costly.numbers.nudge.gate.cost == false
        and costly.text:find("<= 10 tokens a prompt: FAIL", 1, true) ~= nil, costly.text)
    local none = Tn.report({}, {}, {})
    check("no labels: not enough data, never a PASS", none.text:find("G%-NUDGE[^\n]*PASS") == nil
        and none.text:find("not enough data", 1, true) ~= nil, none.text)
end)

section("the command line", function()
    check("an unknown command is a usage error", exit_of(("%s eval/golden_turns.lua frobnicate"):format(LUA_BIN)) == 2)
    check("an unknown flag is a usage error", exit_of(("%s eval/golden_turns.lua report --frob"):format(LUA_BIN)) == 2)
    local code, out = exit_of(("%s eval/golden_turns.lua report --dir %s"):format(LUA_BIN, q(dir)))
    check("report runs on the labelled set", code == 0 and out:find("turns labelled", 1, true), out)
    local empty_home = path("empty_home")
    os.execute("mkdir -p " .. q(empty_home))
    local code2, out2 = exit_of(("env -u MEMO_GEN_MODEL HOME=%s XDG_CONFIG_HOME=%s MEMO_PROJECT=%s %s eval/golden_turns.lua report --generative --dir %s")
        :format(q(empty_home), q(empty_home), q(empty_home), LUA_BIN, q(dir)))
    os.execute("rm -rf " .. q(empty_home))
    check("report --generative with no model: exit 1, and it says why", code2 == 1 and out2:find("no language model", 1, true), out2)
    -- (a script file, not `luajit -e`: with -e the first operand becomes arg[0] and main would fall back to the default
    -- data directory)
    local script = path("main_fail.lua")
    H.write_file(script, 'package.path="./?.lua;./?/init.lua;eval/?.lua;"..package.path; local Tn=require("eval.golden_turns"); '
        .. 'Tn.report=function() return nil,"report exploded" end; os.exit(Tn.main({"report","--dir",arg[1]}))\n')
    local data_home = path("xdg_main_fail")
    local mcode, mout = exit_of(("XDG_DATA_HOME=%s %s %s %s"):format(q(data_home), LUA_BIN, q(script), q(dir)))
    check("report failure in main: exit 1 and prints the error", mcode == 1 and mout:find("golden_turns: report exploded", 1, true) ~= nil, mout)
    check("…on the directory given, not the default data directory", not require("luamemo.util").exists_path(data_home .. "/luamemo/eval-data/golden-turns"))
    os.remove(script); os.execute("rm -rf " .. q(data_home))
end)

os.execute("rm -rf " .. q(dir))
T.finish()
