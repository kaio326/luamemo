-- eval/golden_turns.lua — the golden set of user TURNS (plan Phase 2.4): real turns of the owner with the assistant
-- turn before each, each judged by the owner with one question, "should luamemo keep this?", and the baseline of
-- today's patterns on them. The labels are a TEST set for the nudge of plan Phase 1 (luamemo.sensing.trigger), never
-- training data; the report also gives the G-CLS numbers ("at least 40 judged writes, precision >= 0.90, Wilson lower
-- bound >= 0.75") and the nudge's G-NUDGE lines.
--
-- Real conversation text is scrubbed with util.redact_secrets, a turn that still looks like a credential is dropped,
-- and everything is written under the data directory (default ~/.local/share/luamemo/eval-data/golden-turns, files
-- 0600), never in the repository.
--
--   luajit eval/golden_turns.lua sample [--root ~/.claude/projects] [--match luamemo] [--n 200] [--seed 1]
--       reads the Claude Code transcripts (*.jsonl) of the projects whose folder name contains --match, keeps the
--       owner's own typed turns, and picks at most n spread over strata (a rule, a correction, a command, praise, a
--       question, a long and a short turn with no signal) → turns.jsonl. The same seed gives the same turns.
--   luajit eval/golden_turns.lua label [--limit N]
--       shows a turn and the assistant turn before it and asks ONE question: should luamemo keep this?  y / n
--       Answer by your own judgement (not "is it a strong signal?"): the labels must be able to show a score wrong.
--       Also: s skip, u undo, q quit. Every answer is saved at once.
--   luajit eval/golden_turns.lua propose ANSWERS.jsonl
--       imports answers prepared by someone else on the same blind screen ({"id", "keep", "confidence", "why"} per
--       turn) → proposed.jsonl; a malformed or repeated answer is refused and listed. A proposal is never a label.
--   luajit eval/golden_turns.lua review [--limit N]
--       the label screen with the proposal shown: Enter (or typing the same answer) accepts it, the other answer
--       overrides it. Every label records how it was made: "owner" (label), "accepted" or "overridden" (review), with
--       the proposal kept beside it.
--   luajit eval/golden_turns.lua propose --second ANSWERS.jsonl
--       a second, independent set of proposals (made on its own blind screen) → proposed_second.jsonl; refused when
--       more than half of its answers to turns the first set also answered equal the first set's word for word (a
--       copy, whole or in large part, is no second opinion; independent sets share only a few).
--   luajit eval/golden_turns.lua agree
--       where both proposals give the same keep, it becomes the label with source "agreed": nobody reviewed it, and
--       both proposals are kept beside it. Everything else waits for review, which shows the second proposal too
--       where both exist.
--   luajit eval/golden_turns.lua report [--generative]
--       today's patterns against your labels: the writes they would make judged by you (precision and recall with
--       95 % Wilson intervals), how many of your keep and don't-keep turns any signal flags, each signal's share of
--       keep turns, how the labels were made, and the gate numbers; then the nudge: how often it fires on the turns
--       you keep and on those you don't (by who gave the label), why, on how many prompts and at what cost in tokens,
--       its time a turn, and the G-NUDGE lines that labels can answer. --generative also runs the in-process language
--       model (MEMO_GEN_MODEL, from the environment or the settings files) and stops when none loads; its answers are
--       cached in gen.jsonl per model and engine (MEMO_GEN_BACKEND), so a run can stop and resume and a new one is asked.
--
--   --dir DIR  the data directory (tests use it).      Exit: 0 done · 1 a step failed · 2 usage.

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local G = require("eval.golden")
local util = require("luamemo.util")
local json = require("luamemo.json")
local heuristics = require("luamemo.sensing.heuristics")

local M = {}
local USAGE, FAIL = 2, 1

local function paths(dir) return { turns = dir .. "/turns.jsonl", labels = dir .. "/labels.jsonl", gen = dir .. "/gen.jsonl",
    proposed = dir .. "/proposed.jsonl", second = dir .. "/proposed_second.jsonl" } end

--- The exchange every judge of a turn sees — the strata, the patterns and the model alike: the assistant turn before
--- it, then the owner's.
function M.exchange(text, context)
    return { { role = "assistant", text = context or "" }, { role = "user", text = text } }
end

-- ---------------------------------------------------------------------------
-- Reading transcripts
-- ---------------------------------------------------------------------------
-- What the owner typed in a user message, apart from what the harness put there: luamemo's own rule
-- (luamemo.sensing.typed), so the golden set and sensing read the same words.
local typed = require("luamemo.sensing.typed")

-- A message's text, or nil: no text, or a tool's answer (a person never typed a message holding one).
local function message_text(content)
    if type(content) == "string" then return content end
    if type(content) ~= "table" then return nil end
    local parts = {}
    for _, b in ipairs(content) do
        if type(b) == "table" then
            if b.type == "tool_result" then return nil end
            if b.type == "text" and type(b.text) == "string" then parts[#parts + 1] = b.text end
        end
    end
    return #parts > 0 and table.concat(parts, "\n") or nil
end

--- The lines of one transcript (a list, or an iterator such as io.lines(path), so a large file is never held whole)
--- → list of { role, text } in order: the owner's typed turns and the assistant's text. Only lines that can hold a
--- user or assistant record are decoded (most of a transcript is other records).
function M.read_transcript(lines)
    local next_line = lines
    if type(lines) == "table" then
        local i = 0
        next_line = function() i = i + 1; return lines[i] end
    end
    local turns = {}
    for line in next_line do
        if line:find('"type"%s*:%s*"user"') or line:find('"type"%s*:%s*"assistant"') then
            local ok, e = pcall(json.decode, line)
            if ok and type(e) == "table" and (e.type == "user" or e.type == "assistant") and not e.isSidechain and not e.isMeta
                and type(e.message) == "table" then
                local text = message_text(e.message.content)
                if text and e.type == "user" then
                    text = typed.text(text)
                    if text then turns[#turns + 1] = { role = "user", text = text } end
                elseif text and text:find("%S") then
                    turns[#turns + 1] = { role = "assistant", text = text }
                end
            end
        end
    end
    return turns
end

--- Does a text still look like a credential after redaction? (such a turn is dropped, not trusted to the scrubber)
local function long_run(text, prefix, class, min)
    local init = 1
    while true do
        local _, e = text:find(prefix, init)
        if not e then return false end
        local run = text:match("^" .. class .. "+", e + 1)
        if run and #run >= min then return true end
        init = e + 1
    end
end

function M.leaks(text)
    return long_run(text, "sk%-", "[%w_%-]", 20)                  -- API keys (OpenAI / Anthropic style)
        or long_run(text, "gh[pousr]_", "%w", 20)                 -- GitHub tokens
        or long_run(text, "xox[abpr]%-", "[%w%-]", 10)            -- Slack
        or long_run(text, "AKIA", "[%u%d]", 16)                   -- AWS access key ids
        or long_run(text, "eyJ", "[%w_%-]", 20)                   -- JWTs
        or long_run(text, "[Bb]earer%s+", "[%w%._%-]", 20)        -- bearer tokens
        or text:find("PRIVATE KEY%-%-%-%-%-") ~= nil
end

local function tail(s, n) return #s <= n and s or ("…" .. s:sub(#s - n + 2)) end

--- Candidates of one transcript: each owner turn with the assistant text just before it → list of { text, context }
--- and the counts dropped. Both texts are redacted WHOLE before the context is cut to its end, and checked for a
--- credential whole, so a key whose start falls outside the window can neither survive the scrubber nor hide from
--- the check.
function M.candidates(turns, opts)
    opts = opts or {}
    local max_chars, ctx_chars = opts.max_chars or 1500, opts.context_chars or 500
    local out, prev = {}, nil
    local dropped = { long = 0, short = 0, leak = 0 }
    for _, t in ipairs(turns) do
        if t.role == "assistant" then prev = t.text
        elseif t.role == "user" then
            local text = util.redact_secrets(t.text)
            local ctx = prev and util.redact_secrets(prev) or nil
            if #text > max_chars then dropped.long = dropped.long + 1
            elseif #text < 2 then dropped.short = dropped.short + 1
            elseif M.leaks(text) or (ctx and M.leaks(ctx)) then dropped.leak = dropped.leak + 1
            else
                out[#out + 1] = { text = text, context = ctx and tail(ctx, ctx_chars) or nil }
            end
            prev = nil
        end
    end
    return out, dropped
end

-- ---------------------------------------------------------------------------
-- Standing rules: the rule test luamemo's sensing stored rules by until plan Phase 1.4 (2026-12-10), kept here
-- unchanged as the BASELINE the nudge is measured against ("today's patterns": what they flagged or would have
-- written) and to spread the sample. luamemo itself no longer stores a rule on its own.
-- The test is strict — a stored rule nobody gave is worse than a missed one: the turn must be short, with no question
-- and no pasted code, and it must BEGIN with the rule (a sentence that opens with the rule's words, after a few lead-in
-- words; at most a short greeting before it) — a line of a longer text the user pasted is not theirs. What follows an
-- opener decides too: "never mind" and "always happy to help" are no rule.
-- ---------------------------------------------------------------------------
M.RULE_OPENERS = { "always", "never", "from now on", "going forward", "make sure", "remember to", "you must",
    "you have to", "you should always", "you should never", "do not ever", "don't ever" }
local LEAD_INS = { please = true, ok = true, okay = true, also = true, ["and"] = true, so = true, now = true,
    btw = true, but = true, ["then"] = true, yes = true, yeah = true, well = true }
-- (the word after an opener that makes it a remark, not a rule; an opener with no word after it — "Always." — is one too)
local NOT_A_RULE_AFTER = { mind = true, again = true, been = true, happy = true, glad = true, fine = true, welcome = true,
    was = true, were = true, said = true, meant = true, knew = true, thought = true, did = true,
    thanks = true, thank = true, cheers = true, ok = true, okay = true, works = true, worked = true, sounds = true,
    looks = true }
M.RULE_MAX_CHARS = 600
M.RULE_MAX_SENTENCES = 3
local GREETING_WORDS = 3   -- (a sentence this short before the rule — "Thanks!", "Got it." — is skipped)

-- A sentence without its lead-in words ("ok, and always …"), in its own case and in lower case
local function opening(s)
    local low = s:lower()
    while true do
        local lead = low:match("^(%a+)[%s,]+")
        if not (lead and LEAD_INS[lead]) then break end
        local cut = #low:match("^%a+[%s,]+")
        s, low = s:sub(cut + 1), low:sub(cut + 1)
    end
    return s, low
end

local function states_a_rule(low)
    for _, opener in ipairs(M.RULE_OPENERS) do
        if low:sub(1, #opener) == opener and not low:sub(#opener + 1, #opener + 1):match("%a") then
            -- What follows the opener, past everything that is not an ASCII letter or digit — spaces, ASCII punctuation, and
            -- any multibyte mark (dashes, ellipsis, quotes, arrows, emoji, a no-break space): "Always, thanks" -> "thanks".
            -- Nothing left: a remark. An ASCII word of the deny list: a remark. Anything else is the rule's own text, a digit
            -- included ("Always 2 spaces", "Never 100% trust it"); a letter beyond ASCII is skipped like a mark, which only
            -- matters when the word after it is a remark word.
            local rest = low:sub(#opener + 1):match("^[^%w]*(.*)$")
            if rest == "" then return false end
            return not NOT_A_RULE_AFTER[rest:match("^(%a+)") or ""]
        end
    end
    return false
end

--- rule_text(text) -> the rule sentences that begin the turn (joined by ". ") | nil
function M.rule_text(text)
    if type(text) ~= "string" or #text < 12 or #text > M.RULE_MAX_CHARS then return nil end
    if text:find("?", 1, true) or text:find("```", 1, true) then return nil end
    local rules = {}
    -- (sentences end at ". ", "! " or a line break: not at the dot of memo.lua)
    local normalized = text:gsub("\r", ""):gsub("([%.!])%s+", "%1\n")
    for sentence in (normalized .. "\n"):gmatch("([^\n]+)\n") do
        local s, low = opening(sentence:gsub("^[%s%p]+", ""):gsub("[%s%.!\"]+$", ""))
        if states_a_rule(low) then
            rules[#rules + 1] = s
            if #rules >= M.RULE_MAX_SENTENCES then break end
        elseif #rules > 0 then break                                            -- (the rule ended)
        elseif select(2, s:gsub("%S+", "")) > GREETING_WORDS then return nil end   -- (it does not begin with one)
    end
    if #rules == 0 then return nil end
    return table.concat(rules, ". ")
end

-- ---------------------------------------------------------------------------
-- Strata and sampling
-- ---------------------------------------------------------------------------
M.STRATA = { "rule", "correction", "command", "praise", "question", "none_long", "none_short" }
M.QUOTA = { rule = 30, correction = 30, command = 20, praise = 25, question = 25, none_long = 35, none_short = 35 }

--- The stratum of a turn by today's patterns (used only to spread the sample: the labels are the owner's).
function M.stratum(text, context)
    if M.rule_text(text) then return "rule" end
    local best
    for _, ev in ipairs(heuristics.detect(M.exchange(text, context))) do
        if not best or ev.confidence > best.confidence then best = ev end
    end
    if best then return best.kind end                                     -- correction | command | praise
    if text:find("?", 1, true) then return "question" end
    local _, words = text:gsub("%S+", "")
    return words >= 12 and "none_long" or "none_short"
end

--- Each stratum's share of n by QUOTA, rounded so the shares add up to n exactly (largest remainder).
local function shares(n)
    local total = 0
    for _, s in ipairs(M.STRATA) do total = total + M.QUOTA[s] end
    local out, rest, sum = {}, {}, 0
    for i, s in ipairs(M.STRATA) do
        local exact = M.QUOTA[s] / total * n
        out[s] = math.floor(exact); sum = sum + out[s]
        rest[#rest + 1] = { s = s, frac = exact - out[s], i = i }
    end
    table.sort(rest, function(a, b) if a.frac ~= b.frac then return a.frac > b.frac end return a.i < b.i end)
    for k = 1, n - sum do out[rest[k].s] = out[rest[k].s] + 1 end
    return out
end

--- cands: list of { text, context, session, project }. → at most n of them, spread over the strata by QUOTA, the
--- shortfall of a thin stratum filled from the others; the same seed gives the same turns. A text seen twice is kept
--- once.
function M.sample(cands, n, seed)
    local seen, by = {}, {}
    for _, s in ipairs(M.STRATA) do by[s] = {} end
    for _, c in ipairs(cands) do
        local key = G.sha(c.text)
        if not seen[key] then
            seen[key] = true
            c.stratum = M.stratum(c.text, c.context)
            by[c.stratum][#by[c.stratum] + 1] = c
        end
    end
    local rng = G.rng(seed)
    local want = shares(n)
    local picked, left = {}, {}
    for _, s in ipairs(M.STRATA) do
        for i, c in ipairs(G.shuffle(by[s], rng)) do
            if i <= want[s] then picked[#picked + 1] = c else left[#left + 1] = c end
        end
    end
    left = G.shuffle(left, rng)
    for i = 1, #left do
        if #picked >= n then break end
        picked[#picked + 1] = left[i]
    end
    for _, c in ipairs(picked) do c.id = G.sha(c.text):sub(1, 16) end
    -- an order that does not group by stratum, so the labeller cannot tell what the patterns thought
    return G.shuffle(picked, rng)
end

-- ---------------------------------------------------------------------------
-- sample (command)
-- ---------------------------------------------------------------------------
local function list_transcripts(root, match)
    local files = {}
    local p = io.popen(("find %s -mindepth 2 -maxdepth 2 -name '*.jsonl' 2>/dev/null | sort"):format(util.shell_quote(root)))
    for f in p:lines() do
        local folder = f:match("([^/]+)/[^/]+$") or ""
        if not match or folder:find(match, 1, true) then files[#files + 1] = f end
    end
    p:close()
    return files
end

function M.sample_command(o)
    local files = list_transcripts(o.root, o.match)
    if #files == 0 then return nil, "no transcripts under " .. o.root .. (o.match and (" for projects matching " .. o.match) or "") end
    local cands, dropped, users = {}, { long = 0, short = 0, leak = 0 }, 0
    for _, f in ipairs(files) do
        local turns = M.read_transcript(io.lines(f))
        local project, session = f:match("([^/]+)/[^/]+$"), f:match("([^/]+)%.jsonl$")
        local c, d = M.candidates(turns)
        for k, v in pairs(d) do dropped[k] = dropped[k] + v end
        for _, x in ipairs(c) do x.session = session; x.project = project; cands[#cands + 1] = x end
        for _, t in ipairs(turns) do if t.role == "user" then users = users + 1 end end
    end
    local picked = M.sample(cands, o.n, o.seed)
    local rows, counts = {}, {}
    for _, c in ipairs(picked) do
        rows[#rows + 1] = { id = c.id, session = c.session, project = c.project, text = c.text, context = c.context, stratum = c.stratum }
        counts[c.stratum] = (counts[c.stratum] or 0) + 1
    end
    G.write_jsonl(paths(o.dir).turns, rows)
    return { transcripts = #files, users = users, candidates = #cands, picked = #rows, strata = counts, dropped = dropped }
end

-- ---------------------------------------------------------------------------
-- Answers, proposals, the label screen
-- ---------------------------------------------------------------------------
--- "y" | "n" (s / u / q are the session's) → { keep = bool } | nil, why.
function M.parse_answer(text)
    local keep = ({ y = true, yes = true, n = false, no = false })[util.trim(text):lower()]
    if keep == nil then return nil, "answer y (keep) or n (don't keep); or s skip, u undo, q quit" end
    return { keep = keep }
end

function M.propose(o)
    local p = paths(o.dir)
    local turns = G.read_jsonl(p.turns)
    if #turns == 0 then return nil, "no turns: run sample first" end
    return G.import_proposals(o.files[1], turns, "id", o.second and p.second or p.proposed, function(a)
        if type(a.keep) ~= "boolean" then return nil, "keep is not true or false" end
        return { keep = a.keep, confidence = a.confidence, why = a.why }
    end, { first_path = o.second and p.proposed or nil })
end

-- The label screen of this set (G.label_session's spec), shared by label / review and agree → spec | nil, why
local function screen_spec(dir)
    local p = paths(dir)
    local turns = G.read_jsonl(p.turns)
    if #turns == 0 then return nil, "no turns: run sample first" end
    return {
        items = turns, key = "id", labels_path = p.labels, proposed_path = p.proposed, second_path = p.second,
        prompt = "should luamemo keep this? y / n",
        show = function(t, say)
            if t.context then say("ASSISTANT (before): " .. t.context:gsub("%s+", " ")) end
            say("OWNER: " .. t.text)
        end,
        describe = function(prop) return prop.keep and "keep" or "don't keep" end,
        parse = function(text) return M.parse_answer(text) end,
        from_proposal = function(prop) return { keep = prop.keep } end,
        same = function(a, prop) return a.keep == prop.keep end,
        record = function(_, a) return { keep = a.keep } end,
        summary = function(prop) return { keep = prop.keep, confidence = prop.confidence } end,
    }
end

function M.label(o)
    local spec, err = screen_spec(o.dir)
    if not spec then return nil, err end
    return G.label_session(o, spec)
end

--- Where the first and the second proposals give the same keep, it becomes the label (source "agreed"); the rest are
--- left for review. → G.agree's result | nil, why
function M.agree(o)
    local spec, err = screen_spec(o.dir)
    if not spec then return nil, err end
    return G.agree(spec)
end

-- ---------------------------------------------------------------------------
-- report: today's patterns against the owner's labels
-- ---------------------------------------------------------------------------
--- The patterns' reading of one turn: { signals = { kind = true }, write = bool } (write: what sensing stored as a
--- rule until plan Phase 1.4 — the baseline, M.rule_text).
function M.patterns_predict(turn)
    local signals = {}
    for _, ev in ipairs(heuristics.detect(M.exchange(turn.text, turn.context))) do signals[ev.kind] = true end
    return { signals = signals, write = M.rule_text(turn.text) ~= nil }
end

local function pct(x) return ("%5.1f %%"):format(x * 100) end
local function interval(k, n)
    local w = G.wilson(k, n)
    return ("%s [%s, %s]"):format(pct(w.p), (pct(w.lo):gsub("%s", "")), (pct(w.hi):gsub("%s", ""))), w
end

--- predictors: { name = function(turn) -> { signals, write } | nil, why }. → { text, numbers } | nil, why.
function M.report(turns, labels, predictors)
    local by_id = {}
    for _, t in ipairs(turns) do by_id[t.id] = t end
    local rows = {}
    for _, l in ipairs(labels) do if by_id[l.id] then rows[#rows + 1] = { turn = by_id[l.id], gold = l } end end
    local out, nums = {}, {}
    local function say(fmt, ...) out[#out + 1] = fmt:format(...) end

    local kept = 0
    for _, r in ipairs(rows) do if r.gold.keep then kept = kept + 1 end end
    local dropped = #rows - kept
    say("%d turns labelled: keep %d, don't keep %d", #rows, kept, dropped)
    nums.labelled, nums.kept = #rows, kept
    -- How the labels were made: a proposal accepted is not the same evidence as the owner's own answer, and two
    -- proposals that agreed are no answer of the owner's at all (so they stay out of "your answer matched").
    -- numbers.reviewed / numbers.matched: labels the owner gave with a proposal on screen, and how many of them equal
    -- that proposal; numbers.sources.agreed: labels the two proposals made with nobody reviewing them.
    local golds = {}
    for i, r in ipairs(rows) do golds[i] = r.gold end
    local src = G.sources(golds)
    local reviewed, matched = 0, 0
    for _, r in ipairs(rows) do
        if r.gold.proposed and r.gold.source ~= "agreed" then
            reviewed = reviewed + 1; if r.gold.proposed.keep == r.gold.keep then matched = matched + 1 end
        end
    end
    if reviewed > 0 or src.agreed > 0 then
        local match_note = ""
        if reviewed > 0 then
            match_note = (" (your answer matched %d of %d proposals: %s)"):format(matched, reviewed, (interval(matched, reviewed)))
        end
        say("  %s%s", G.describe_sources(src, "you"), match_note)
    end
    nums.sources, nums.matched, nums.reviewed = src, matched, reviewed

    local names = {}
    for k in pairs(predictors) do names[#names + 1] = k end
    table.sort(names)
    for _, name in ipairs(names) do
        local predict = predictors[name]
        local preds = {}
        for i, r in ipairs(rows) do
            local p, perr = predict(r.turn)
            if not p then return nil, ("predictor %s failed on turn %s: %s"):format(name, tostring(r.turn.id), tostring(perr)) end
            preds[i] = p
        end
        say("")
        say("== %s ==", name)

        -- The writes it would make, judged by the owner (G-CLS is about these).
        local writes, right, found = 0, 0, 0
        for i, r in ipairs(rows) do
            if preds[i].write then writes = writes + 1; if r.gold.keep then right = right + 1 end end
            if r.gold.keep and preds[i].write then found = found + 1 end
        end
        local p_text, w = interval(right, writes)
        say("writes: %d would be made; you keep %d of them: precision %s", writes, right, writes > 0 and p_text or "n/a")
        say("turns you keep: %d; found by its writes: %d, recall %s", kept, found, kept > 0 and (interval(found, kept)) or "n/a")
        nums[name] = { writes = writes, right = right, precision = writes > 0 and w or nil, found = found }

        local enough = writes >= 40
        say("G-CLS (judged writes >= 40, precision >= 0.90, Wilson lower bound >= 0.75): %s",
            not enough and ("not enough data: %d judged writes of 40 needed"):format(writes)
            or ((w.p >= 0.90 and w.lo >= 0.75) and "PASS" or "FAIL"))

        -- Anything it notices (a write or any signal): how much of what you keep it flags, and how much of what you don't.
        -- This is the baseline the strength score of plan Phase 1 has to beat.
        local flag_keep, flag_drop = 0, 0
        for i, r in ipairs(rows) do
            if preds[i].write or next(preds[i].signals) ~= nil then
                if r.gold.keep then flag_keep = flag_keep + 1 else flag_drop = flag_drop + 1 end
            end
        end
        say("any signal or write: flags %d of your %d keep turns (%s) and %d of your %d don't-keep turns (%s)",
            flag_keep, kept, kept > 0 and (interval(flag_keep, kept)) or "n/a", flag_drop, dropped, dropped > 0 and (interval(flag_drop, dropped)) or "n/a")
        nums[name].flag_keep, nums[name].flag_drop = flag_keep, flag_drop

        -- Each signal: of the turns it fired on, how many you keep
        for _, kind in ipairs({ "correction", "command", "praise" }) do
            local fired, hit = 0, 0
            for i, r in ipairs(rows) do
                if preds[i].signals[kind] then fired = fired + 1; if r.gold.keep then hit = hit + 1 end end
            end
            say("signal %-10s fired %3d, you keep %3d: %s", kind, fired, hit, fired > 0 and (interval(hit, fired)) or "n/a")
        end
    end
    say("")
    nums.nudge = M.nudge_report(rows, say)
    return { text = table.concat(out, "\n"), numbers = nums }
end

-- ---------------------------------------------------------------------------
-- The nudge (plan Phase 1, G-NUDGE): luamemo.sensing.trigger on each labelled turn, with the assistant turn before it
-- (the end of it, as the hook passes it). The gate's lines on labels: it fires on >= 70 % of the turns you keep; it
-- fires on <= 60 % of prompts and costs <= 30 tokens a prompt on average; it flags more of the turns you keep than
-- today's patterns do (any signal or write). The writes after a nudge are judged in the soak (memo usage --json).
-- ---------------------------------------------------------------------------
M.GATE = { keep_rate = 0.70, prompt_rate = 0.60, tokens_per_prompt = 30 }
M.TIME_RUNS = 20   -- (the trigger is timed this many times a turn: one run is too short for os.clock)

--- rows: { turn, gold } as M.report builds them; say(fmt, …) appends a line → the numbers
function M.nudge_report(rows, say)
    local trigger = require("luamemo.sensing.trigger")
    local lib = require("eval.lib")
    local function tally() return { keep = 0, keep_fired = 0, drop = 0, drop_fired = 0 } end
    local function bump(t, keep, fired)
        if keep then t.keep = t.keep + 1 else t.drop = t.drop + 1 end
        if fired then
            if keep then t.keep_fired = t.keep_fired + 1 else t.drop_fired = t.drop_fired + 1 end
        end
    end
    -- the totals are a tally kept in n itself; n.by_source holds one tally per label source ("yours", "agreed")
    local n = tally()
    n.by_source, n.reasons, n.fired, n.prompts, n.patterns_keep = {}, { keep = {}, drop = {} }, 0, #rows, 0
    local times = {}
    -- (who gave the label: you — alone, or a proposal you accepted or overrode — or two proposals that agreed, unreviewed)
    local function group(gold) return gold.source == "agreed" and "agreed" or "yours" end
    for _, r in ipairs(rows) do
        local fired, why = trigger.check(r.turn.text, r.turn.context)
        local t0 = os.clock()
        for _ = 1, M.TIME_RUNS do trigger.check(r.turn.text, r.turn.context) end
        times[#times + 1] = (os.clock() - t0) / M.TIME_RUNS * 1e6
        local g = group(r.gold)
        n.by_source[g] = n.by_source[g] or tally()
        bump(n, r.gold.keep, fired)
        bump(n.by_source[g], r.gold.keep, fired)
        if fired then
            n.fired = n.fired + 1
            local side = r.gold.keep and n.reasons.keep or n.reasons.drop
            for _, reason in ipairs(why) do side[reason] = (side[reason] or 0) + 1 end
        end
        if r.gold.keep then
            local p = M.patterns_predict(r.turn)
            if p.write or next(p.signals) ~= nil then n.patterns_keep = n.patterns_keep + 1 end
        end
    end
    n.tokens_each = trigger.NUDGE_TOKENS
    n.tokens_per_prompt = #rows > 0 and n.fired * trigger.NUDGE_TOKENS / #rows or 0
    n.time_median_us, n.time_p90_us, n.time_max_us = lib.median(times), lib.percentile(times, 90), lib.percentile(times, 100)

    local function rate(k, total) return total > 0 and ((interval(k, total)):gsub("^%s+", "")) or "n/a" end
    local function reasons(t)
        local s = trigger.reasons_text(t)
        return s ~= "" and s or "none"
    end
    say("== nudge (luamemo.sensing.trigger) ==")
    say("fires on the turns you keep: %d of %d, %s · on those you don't: %d of %d, %s",
        n.keep_fired, n.keep, rate(n.keep_fired, n.keep), n.drop_fired, n.drop, rate(n.drop_fired, n.drop))
    for _, g in ipairs({ "yours", "agreed" }) do
        local s = n.by_source[g]
        if s then
            say("  %-7s keep %d of %d (%s) · don't keep %d of %d (%s)",
                g == "yours" and "yours:" or "agreed:", s.keep_fired, s.keep, rate(s.keep_fired, s.keep),
                s.drop_fired, s.drop, rate(s.drop_fired, s.drop))
        end
    end
    say("  why, on turns you keep: %s · on turns you don't: %s", reasons(n.reasons.keep), reasons(n.reasons.drop))
    say("fires on %d of %d prompts (%s) · about %d tokens a nudge, %.1f a prompt on average",
        n.fired, #rows, rate(n.fired, #rows), n.tokens_each, n.tokens_per_prompt)
    if n.time_median_us then
        say("time a turn: median %.0f µs, 90th percentile %.0f µs, slowest %.0f µs", n.time_median_us, n.time_p90_us, n.time_max_us)
    end
    local keep_rate = n.keep > 0 and n.keep_fired / n.keep or 0
    local prompt_rate = #rows > 0 and n.fired / #rows or 0
    n.gate = {
        keep = n.keep > 0 and keep_rate >= M.GATE.keep_rate,
        cost = #rows > 0 and prompt_rate <= M.GATE.prompt_rate and n.tokens_per_prompt <= M.GATE.tokens_per_prompt,
        beats_patterns = n.keep_fired > n.patterns_keep,
    }
    local function verdict(ok, any) return not any and "not enough data" or (ok and "PASS" or "FAIL") end
    say("G-NUDGE fires on >= %d %% of the turns you keep: %s", M.GATE.keep_rate * 100, verdict(n.gate.keep, n.keep > 0))
    say("G-NUDGE cost: fires on <= %d %% of prompts and <= %d tokens a prompt: %s", M.GATE.prompt_rate * 100,
        M.GATE.tokens_per_prompt, verdict(n.gate.cost, #rows > 0))
    say("G-NUDGE flags more of the turns you keep than today's patterns (%d of %d): %s", n.patterns_keep, n.keep,
        verdict(n.gate.beats_patterns, n.keep > 0))
    say("G-NUDGE the agent's writes after a nudge (precision >= 0.90, Wilson lower bound >= 0.75, >= 40 judged): "
        .. "judged in the soak — memo usage --json lists them")
    return n
end

--- The in-process model as a predictor → predict, or nil, why when it can't be used (`problem(cfg)` says why). The
--- returned `predict(turn)` returns `{ signals, write }`, or nil, why when loading or generation fails on
--- an uncached turn. The model comes from MEMO_GEN_MODEL or the settings files (as memo reads them); answers are cached
--- in gen.jsonl by turn AND model (with its engine), so a run can stop and resume, and a different one is asked again. `deps`
--- (tests): { cfg, problem, model, extract } replace the real config, llm.problem, llm.model and
--- luamemo.sensing.extract.
function M.generative_predictor(dir, deps)
    deps = deps or {}
    local llm = require("luamemo.llm")
    local cfg = deps.cfg
    if not cfg then
        require("luamemo.settings").load_files()
        cfg = require("luamemo.cli._common").config_from_env({ warn = false })
    end
    local problem = (deps.problem or llm.problem)(cfg)
    if problem then
        return nil, "the language model can't be used: " .. problem .. " — memo config set MEMO_GEN_MODEL … takes "
            .. "gemma-4-E2B or the path of an instruct .gguf"
    end
    local model = tostring((deps.model or llm.model)(cfg))
    -- (the two engines' answers for one .gguf differ now and then, where two tokens are almost as likely)
    if llm.is_gguf(model) and llm.setting(cfg, "gen_backend") == "nn" then model = model .. " (MEMO_GEN_BACKEND=nn)" end
    local extract = deps.extract or require("luamemo.sensing.extract")
    local cache, path = {}, paths(dir).gen
    for _, row in ipairs(G.read_jsonl(path)) do
        if row.model == model then cache[row.id] = row.signals end
    end
    return function(turn)
        local sig = cache[turn.id]
        if not sig then
            local evs, rerr = extract.run(M.exchange(turn.text, turn.context), cfg)
            if rerr then return nil, rerr end
            sig = {}
            for _, ev in ipairs(evs) do sig[ev.kind] = true end
            G.append_jsonl(path, { id = turn.id, model = model, signals = sig })
            cache[turn.id] = sig
        end
        return { signals = sig, write = false }                              -- the model finds signals; only the patterns write
    end
end

-- ---------------------------------------------------------------------------
-- Command line
-- ---------------------------------------------------------------------------
local COMMANDS = { sample = true, label = true, review = true, propose = true, agree = true, report = true }

function M.parse_args(argv)
    local cmd = argv[1]
    if not COMMANDS[cmd] then return nil, "the first argument is sample, label, review, propose, agree or report" end
    local o = { cmd = cmd, root = (os.getenv("HOME") or "") .. "/.claude/projects", match = "luamemo", n = 200, seed = 1, files = {} }
    local i = 2
    local function value() i = i + 1; return argv[i] end
    while argv[i] do
        local a = argv[i]
        if a == "--root" then o.root = value()
        elseif a == "--match" then o.match = value()
        elseif a == "--n" then o.n = tonumber(value() or "")
        elseif a == "--seed" then o.seed = tonumber(value() or "")
        elseif a == "--limit" then o.limit = tonumber(value() or "")
        elseif a == "--dir" then o.dir = value()
        elseif a == "--generative" then o.generative = true
        elseif a == "--second" and cmd == "propose" then o.second = true
        elseif cmd == "propose" and a:sub(1, 2) ~= "--" then o.files[#o.files + 1] = a
        else return nil, "unknown argument: " .. a end
        i = i + 1
    end
    if not (o.n and o.seed) then return nil, "--n and --seed take numbers" end
    if cmd == "propose" and #o.files ~= 1 then return nil, "propose needs one answers file" end
    return o
end

function M.main(argv)
    io.stdout:setvbuf("line"); io.stderr:setvbuf("line")
    local o, err = M.parse_args(argv)
    if not o then io.stderr:write("golden_turns: " .. err .. "\n"); return USAGE end
    o.dir = o.dir or G.data_dir("golden-turns")
    util.private_dir(o.dir)
    o.out, o.input = io.stdout, io.stdin
    local function fail(e) io.stderr:write("golden_turns: " .. tostring(e) .. "\n"); return FAIL end
    if o.cmd == "sample" then
        local r, e = M.sample_command(o)
        if not r then return fail(e) end
        print(("%d transcripts, %d owner turns, %d usable candidates; dropped: %d too long, %d too short, %d looked like a credential"):format(
            r.transcripts, r.users, r.candidates, r.dropped.long, r.dropped.short, r.dropped.leak))
        local parts = {}
        for _, s in ipairs(M.STRATA) do parts[#parts + 1] = ("%s %d"):format(s, r.strata[s] or 0) end
        print(("picked %d into %s: %s"):format(r.picked, paths(o.dir).turns, table.concat(parts, ", ")))
    elseif o.cmd == "propose" then
        local r, e = M.propose(o)
        if not r then return fail(e) end
        print(("%d proposals imported into %s; %d turns without one; %d answers refused"):format(r.imported,
            r.path, r.missing, #r.invalid))
        for _, why in ipairs(r.invalid) do print("  refused " .. why) end
    elseif o.cmd == "agree" then
        local r, e = M.agree(o)
        if not r then return fail(e) end
        print(G.agree_summary(r))
    elseif o.cmd == "label" or o.cmd == "review" then
        o.review = o.cmd == "review"
        local r, e = M.label(o)
        if not r then return fail(e) end
        print(("\nlabelled %d now; %d in total, %d to go. Rerun to resume."):format(r.labelled_now, r.total, r.remaining))
    else
        local p = paths(o.dir)
        local preds = { patterns = M.patterns_predict }
        if o.generative then
            local gen, e = M.generative_predictor(o.dir)
            if not gen then return fail(e) end
            preds.generative = gen
        end
        local rep, rerr = M.report(G.read_jsonl(p.turns), G.read_jsonl(p.labels), preds)
        if not rep then return fail(rerr) end
        print(rep.text)
    end
    return 0
end

-- Run as a script (not when a test requires it).
if arg and arg[0] and (arg[0] == "golden_turns.lua" or arg[0]:match("[/\\]golden_turns%.lua$")) then os.exit(M.main(arg)) end
return M
