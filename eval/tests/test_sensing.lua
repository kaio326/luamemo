-- eval/tests/test_sensing.lua
-- Phase 9 — signal capture. Section 1: heuristic detector (pure, no DB).
-- (Section 2 — the orchestrator — is DB-backed and appended below.)
--
-- Run: luajit eval/tests/run.lua --only sensing   (only through the runner: it sets a new MEMO_DB per file)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
require("eval.tests._isolated")   -- (only through eval/tests/run.lua: never the real settings or data)

local pass, fail = 0, 0
local function check(l, ok, d) if ok then io.write("[PASS] " .. l .. "\n"); pass = pass + 1
    else io.write("[FAIL] " .. l .. (d and (" — " .. d) or "") .. "\n"); fail = fail + 1 end end
local function header(s) io.write(string.format("\n=== %s ===\n", s)) end

-- =========================================================================
header("Section 1 — heuristic signal detection")

local H = require("luamemo.sensing.heuristics")

local function first_of(turns, kind)
    for _, e in ipairs(H.detect(turns)) do if e.kind == kind then return e end end
end

-- corrections -> mistake
local c = first_of({ { role = "user", text = "No, we don't use luadbi here, we use pgmoon." } }, "correction")
check("detects a correction", c ~= nil and c.event_type == "mistake", c and c.event_type)
check("correction carries the turn text", c and c.text:find("pgmoon", 1, true) ~= nil)
check("'that's wrong' is a correction", first_of({ "that's wrong, the tier is derived from importance" }, "correction") ~= nil)
check("'not how we do it' is a correction", first_of({ "that is not how we handle migrations" }, "correction") ~= nil)

-- commands -> direct_command
local cmd = first_of({ { role = "user", text = "Always run memo migrate after upgrading." } }, "command")
check("detects a command", cmd ~= nil and cmd.event_type == "direct_command", cmd and cmd.event_type)
check("'never' is a command", first_of({ "never commit without asking" }, "command") ~= nil)

-- praise -> praise
local pr = first_of({ { role = "user", text = "Yes, exactly right — that's the hybrid union." } }, "praise")
check("detects praise", pr ~= nil and pr.event_type == "praise", pr and pr.event_type)

-- assistant turns are ignored
check("assistant turns are NOT scanned",
    #H.detect({ { role = "assistant", text = "No, that's wrong and incorrect." } }) == 0)

-- neutral text -> nothing
check("neutral text yields no signal",
    #H.detect({ { role = "user", text = "Can you show me the search function?" } }) == 0)

-- multi-turn conversation: one correction + one command
local convo = {
    { role = "user",      text = "How do we store secrets?" },
    { role = "assistant", text = "In a DB table." },
    { role = "user",      text = "No, that's wrong — secrets live in an encrypted JSON file, never a table." },
    { role = "assistant", text = "Understood." },
    { role = "user",      text = "Always use the encrypted file going forward." },
}
local evs = H.detect(convo)
local kinds = {}; for _, e in ipairs(evs) do kinds[e.kind] = true end
check("multi-turn: finds both correction and command", kinds.correction and kinds.command,
    table.concat((function() local t = {} for k in pairs(kinds) do t[#t+1]=k end return t end)(), ","))
-- Dedup: a single turn with TWO correction phrases yields exactly ONE correction event.
local dbl = H.detect({ { role = "user", text = "No, that's wrong and incorrect — we don't do that." } })
local n_corr = 0; for _, e in ipairs(dbl) do if e.kind == "correction" then n_corr = n_corr + 1 end end
check("at most one event per (turn,kind)", n_corr == 1, "corrections=" .. n_corr)

-- =========================================================================
header("Section 2 — orchestrator: signals → reinforcements (idempotent, single writer)")

local db      = require("luamemo.db")
local memory  = require("luamemo")
local sensing = require("luamemo.sensing")

memory.setup({ embedder_local = "hash", embed_dim = 384, skip_embed_probe = true })

local SCOPE = "sensingtest"
local function wipe()
    db.run("DELETE FROM lm_reinforcements WHERE scope = ?", SCOPE)
    db.run("DELETE FROM lm_memories WHERE scope = ?", SCOPE)
end
local function reinf_count()
    return tonumber((db.value("SELECT count(*) FROM lm_reinforcements WHERE scope = ?", SCOPE))) or -1
end
wipe()

local ids = {}
for _, m in ipairs({
    { t = "db client", b = "Postgres access uses pgmoon, not luadbi." },
    { t = "secrets",   b = "Secrets live in an encrypted JSON file, never a DB table." },
    { t = "hybrid",    b = "Hybrid search unions vector-nearest and top-FTS candidates." },
}) do
    local row = memory.write({ scope = SCOPE, kind = "fact", title = m.t, body = m.b, importance = 1.0 })
    ids[m.t] = row and row.id
end

-- A conversation correcting the pgmoon memory.
local convo = {
    { role = "user",      text = "How do we talk to Postgres?" },
    { role = "assistant", text = "Using luadbi." },
    { role = "user",      text = "No, that's wrong — we use pgmoon, not luadbi." },
}
local res = sensing.process(SCOPE, convo, {})
check("orchestrator recorded a reinforcement", res.recorded >= 1,
    string.format("recorded=%d skipped=%d signals=%d", res.recorded, res.skipped, res.signals))
local rf = db.query("SELECT memory_id, event_type FROM lm_reinforcements WHERE scope = ? ORDER BY id", SCOPE)
check("reinforcement landed on the CORRECT memory (db client)",
    rf and rf[1] and tonumber(rf[1].memory_id) == ids["db client"],
    rf and rf[1] and tostring(rf[1].memory_id) or "none")
check("event_type is 'mistake' (a correction)", rf and rf[1] and rf[1].event_type == "mistake",
    rf and rf[1] and rf[1].event_type)

-- Idempotency: re-processing the same conversation records nothing new.
local before = reinf_count()
local res2 = sensing.process(SCOPE, convo, {})
check("re-processing is idempotent (recorded 0)", res2.recorded == 0, tostring(res2.recorded))
check("no duplicate reinforcement after re-run", reinf_count() == before, tostring(reinf_count()))

-- A directive lands as direct_command on the resolved memory.
local n0 = reinf_count()
sensing.process(SCOPE, { { role = "user", text = "Always use pgmoon for Postgres going forward." } }, {})
local cmd = db.query("SELECT event_type FROM lm_reinforcements WHERE scope = ? "
    .. "AND event_type = 'direct_command' LIMIT 1", SCOPE)
check("a directive is recorded as direct_command", cmd and #cmd > 0 and reinf_count() > n0)

-- Misattribution guard: a correction about something NOT in the store records nothing.
local off = sensing.process(SCOPE,
    { { role = "user", text = "No, the quarterly payroll tax deadline you gave is wrong." } },
    { min_similarity = 0.3 })
check("unrelated correction does not misattribute", off.recorded == 0, tostring(off.recorded))

-- Uses the single canonical writer: all rows have valid event_types.
local bad = db.value("SELECT count(*) FROM lm_reinforcements WHERE scope = ? "
    .. "AND event_type NOT IN ('mistake','reversal','direct_command','praise')", SCOPE)
check("all reinforcements have valid event_types (single writer path)", tonumber(bad) == 0)

-- =========================================================================
header("Section 2b — only what the person typed is sensed (luamemo.sensing.typed)")

local typed = require("luamemo.sensing.typed")
local HANDBACK = '<agent-message from="a1b2">\n[Subagent hand-back] No, that\'s wrong — we use pgmoon, not luadbi.</agent-message>'
check("a subagent's hand-back is not the person's", typed.text(HANDBACK) == nil)
check("a hand-back without its tag is not either", typed.text("[Subagent hand-back] Always use pgmoon.") == nil)
check("a task notification is not", typed.text("<task-notification><task-id>7</task-id>No, that's wrong</task-notification>") == nil)
check("a reminder of the harness is not", typed.text("<system-reminder>Always use X</system-reminder>") == nil)
check("pasted text is not judged", typed.text('see <pasted_content id="x">never do this</pasted_content>') == nil)
check("a wrapper is removed, the words beside it kept",
    typed.text("<ide_opened_file>The user opened a.lua</ide_opened_file> No, that's wrong") == "No, that's wrong")
check("a wrapper with attributes is removed too",
    typed.text('<ide_selection path="a.lua">x = 1</ide_selection>use luajit') == "use luajit")
check("a wrapper left open runs to the end", typed.text("use luajit <ide_selection>x = 1") == "use luajit")
-- (several blocks: each removed, the words before, between and after them kept)
local function is_text(label, s, want) local got = typed.text(s); check(label, got == want, tostring(got)) end
is_text("two blocks of one tag: both removed, the words around them kept",
    "a <ide_selection>x</ide_selection> b <ide_selection>Always X.</ide_selection> c", "a  b  c")
is_text("a closed block, then one left open", "a <system-reminder>x</system-reminder> b <system-reminder>Always y", "a  b")
is_text("two different tags", "a <ide_selection>x</ide_selection> b <system-reminder>y</system-reminder> c", "a  b  c")
is_text("an opener never finished ('>' missing) is no block: the words stay",
    "keep <system-reminder no close", "keep <system-reminder no close")
check("only a wrapper: nothing typed", typed.text("<ide_opened_file>The user opened a.lua</ide_opened_file>") == nil)
check("a marker inside the words is the person's", typed.text("the log shows <task-notification> twice") == "the log shows <task-notification> twice")
check("typed words are kept, trimmed", typed.text("  Always use pgmoon.\n") == "Always use pgmoon.")
check("not a string: nil", typed.text(nil) == nil and typed.text(42) == nil and typed.text("   ") == nil)

local tt = typed.turns({ "<task-notification>x</task-notification>", "we use pgmoon",
    { role = "assistant", text = "<agent-message>kept: an assistant turn is not judged</agent-message>" },
    { role = "user", text = HANDBACK }, { text = "<ide_selection>s</ide_selection>no role" }, 7 })
check("turns: user turns filtered, a string becomes a user turn, assistant turns as they are",
    #tt == 3 and tt[1].role == "user" and tt[1].text == "we use pgmoon" and tt[2].role == "assistant"
    and tt[3].role == "user" and tt[3].text == "no role",
    #tt .. " turns")
check("turns: not a table → empty", #typed.turns(nil) == 0)

local n_hb = reinf_count()
local hb = sensing.process(SCOPE, { { role = "assistant", text = "Using luadbi." }, { role = "user", text = HANDBACK } }, {})
check("a hand-back holding a correction records nothing", hb.recorded == 0 and hb.signals == 0 and reinf_count() == n_hb,
    ("recorded=%d signals=%d"):format(hb.recorded, hb.signals))
local hb_s = sensing.process(SCOPE, { HANDBACK }, {})
check("… nor as a plain string turn", hb_s.signals == 0 and reinf_count() == n_hb)
local wrapped = sensing.process(SCOPE, { { role = "user",
    text = "<ide_opened_file>The user opened the file /x/secrets.lua</ide_opened_file> Never put secrets in a DB table, they live in an encrypted JSON file." } },
    {})
local wr = db.query("SELECT memory_id FROM lm_reinforcements WHERE scope = ? ORDER BY id DESC LIMIT 1", SCOPE)
check("words typed beside a wrapper are sensed, on the memory they are about",
    wrapped.recorded == 1 and wr and wr[1] and tonumber(wr[1].memory_id) == ids["secrets"],
    ("recorded=%d"):format(wrapped.recorded))
local hb_rule = sensing.process(SCOPE, {
    '<agent-message from="c3">Always deploy on Fridays, from now on.</agent-message>' }, {})
check("a hand-back stating a rule is no signal", hb_rule.signals == 0 and hb_rule.recorded == 0)

-- =========================================================================
header("Section 3 — generative extractor: parse + label mapping (pure, no model)")

local extract = require("luamemo.sensing.extract")

local p = extract.parse(
    "CORRECTION: we use pgmoon, not luadbi\n" ..
    "COMMAND: never edit an existing migration\n" ..
    "PRAISE: yes, that's the hybrid union")
local byk = {}; for _, e in ipairs(p) do byk[e.kind] = e end
check("parse: CORRECTION -> mistake",         byk.correction and byk.correction.event_type == "mistake")
check("parse: COMMAND -> direct_command",     byk.command and byk.command.event_type == "direct_command")
check("parse: PRAISE -> praise",              byk.praise and byk.praise.event_type == "praise")
check("parse: correction text preserved",     byk.correction and byk.correction.text:find("pgmoon", 1, true) ~= nil)
check("parse: tagged source=generative",      byk.correction and byk.correction.source == "generative")
check("parse: NONE yields no signals",        #extract.parse("NONE") == 0)
check("parse: empty yields no signals",       #extract.parse("") == 0)
local md = extract.parse('**CORRECTION:** "we use pgmoon"')
check("parse: tolerates markdown/quotes",     md[1] and md[1].text == "we use pgmoon", md[1] and md[1].text)
-- The body carries no chat markup: run wraps it in the model's own format (generate.prompt; test_chat_format checks
-- what run sends for each format).
local body = extract.prompt_body({ "hi" })
check("prompt_body: the instruction and the turn, no chat marker",
    body:find("USER: hi", 1, true) and body:sub(-#"Signals:") == "Signals:" and not body:find("<start_of_turn>", 1, true)
    and not body:find("<|turn>", 1, true) and not body:find("<|im_start|>", 1, true), body)

-- =========================================================================
header("Section 4 — generative sensor in-process (gated on MEMO_GEN_MODEL + LuaJIT)")

local generate = require("luamemo.sensing.generate")
local gcfg = { gen_model = os.getenv("MEMO_GEN_MODEL"), gen_n_ctx = 2048, max_tokens = 160 }
if generate.available(gcfg) then
    local low = gcfg.gen_model:lower()
    local want = low:find("gemma%-4") and "gemma4" or low:find("smollm") and "chatml" or "gemma"
    check("generative: the markup is read from the model's chat template (" .. want .. ")",
        generate.markup(gcfg) == want, generate.markup(gcfg))
    -- memo doctor's read (lmgen_template_of, no weights) says the same — unless this runtime predates it.
    local fname, fhow, fmark = generate.format(gcfg)
    check("generative: the read without the weights agrees (" .. tostring(fmark or fname) .. ")",
        fmark == "unchecked" or fname == want, fhow)
    -- Precision guard — the property that MUST hold for a shared reinforcement signal:
    -- a neutral question yields NO generative signals (no hallucinated reinforcement).
    local neutral = extract.run({ { role = "user", text = "Can you show me where search is defined?" } }, gcfg)
    check("generative: neutral conversation yields no signals", #neutral == 0, "#=" .. #neutral)

    -- Integration + safety: run() executes in-process and EVERY kept signal is grounded
    -- (no meta-commentary) and validly typed. Recall is model-dependent — the 1B default
    -- is precision-first; larger MEMO_GEN_MODEL raises recall. So we assert quality of
    -- whatever survives, not a recall count.
    local out = extract.run({ { role = "user", text = "No, we use pgmoon here, not luadbi." } }, gcfg)
    check("generative: run() returns a signal table", type(out) == "table")
    check("generative: all kept signals grounded & valid-typed", (function()
        for _, e in ipairs(out) do
            if e.text:lower():find("^the user") then return false end
            local et = e.event_type
            if not (et == "mistake" or et == "direct_command" or et == "praise") then return false end
        end
        return true
    end)())
else
    io.write("[SKIP] generative sensor — set MEMO_GEN_MODEL and run under luajit to exercise\n")
end

-- =========================================================================
header("Section 5 — sensing never writes a memory; the note is scrubbed; one search a turn")

local json = require("luamemo.json")
local function count_in(scope) return tonumber(db.value("SELECT COUNT(*) FROM lm_memories WHERE scope = ?", scope)) or 0 end
local CAP = "sensingcapture"
local function wipe_cap()
    db.run("DELETE FROM lm_reinforcements WHERE scope = ?", CAP)
    db.run("DELETE FROM lm_memories WHERE scope = ?", CAP)
end
wipe_cap()
memory.write({ scope = CAP, kind = "fact", title = "db client", body = "Postgres access uses pgmoon, not luadbi.", importance = 1.0 })

local said = { { role = "assistant", text = "I will edit the file with sed." },
               { role = "user", text = "Never edit repository files with sed, always use the Edit tool." } }
-- (the rule is a command signal; no memory is close to it, so nothing records it and nothing stores it: saving a new
-- rule is the agent's call, memory_write — plan Phase 1.4)
local c1 = sensing.process(CAP, said, { capture = true })
check("a stated rule nothing holds stores no memory (an old caller's capture option is ignored)",
    c1.signals >= 1 and count_in(CAP) == 1 and c1.captured == nil and c1.captured_ids == nil, json.encode(c1))

-- the reinforcement note is scrubbed (it is pushed to an org central under the default share mode); a turn with
-- several signals is searched once
memory.write({ scope = CAP, kind = "fact", title = "deploys", body = "Deploys use the blue green switch on friday", importance = 1.0 })
sensing.process(CAP, { { role = "user", text = "Actually, deploys use the token ghp_abcdefghijklmnopqrstuvwxyz0123456789ABCD from now on." } }, {})
local leaked = db.value("SELECT count(*) FROM lm_reinforcements WHERE scope = ? AND note LIKE '%ghp_abcdef%'", CAP)
local noted = db.value("SELECT count(*) FROM lm_reinforcements WHERE scope = ? AND note LIKE '%deploys use the token%'", CAP)
check("a credential in the prompt is not kept in the reinforcement note", tonumber(noted) >= 1 and tonumber(leaked) == 0, tostring(leaked) .. "/" .. tostring(noted))
local store_mod = require("luamemo.store")
local real_search, searches = store_mod.search, 0
store_mod.search = function(...) searches = searches + 1; return real_search(...) end
sensing.process(CAP, { { role = "user", text = "No, that's wrong. From now on always use pgmoon. Exactly like that." } }, {})
store_mod.search = real_search
check("a turn with three signals (a correction, a command, praise) is searched once", searches == 1, tostring(searches))

-- through the Lua operation (what memo sense and memory_sense call), even with an old settings file's sense_capture
local ops_mod = require("luamemo.ops")
local n_before = count_in(CAP)
memory.config.sense_capture = true
local r1 = ops_mod.sense({ turns = { { role = "user", text = "From now on, run the full suite before saying a phase is done." } } }, CAP)
memory.config.sense_capture = nil
check("ops.sense stores no memory", r1 and r1.ok and r1.result.signals >= 1 and r1.result.captured == nil and count_in(CAP) == n_before,
    json.encode(r1))
wipe_cap()

wipe()
io.write(string.format("\n%d passed, %d failed\n", pass, fail))
if fail > 0 then os.exit(1) end
