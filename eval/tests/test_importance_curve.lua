-- eval/tests/test_importance_curve.lua
-- MEMO_IMPORTANCE_CURVE: how a memory's importance counts against how well it matches the question.
-- The score is (vector blend) × importance factor × age decay. The default `bonus` is a factor of at most
-- 1 + MEMO_IMPORTANCE_BONUS, so relevance ranks and importance breaks near-ties, and a relevant org directive comes
-- first (plan Phase 15: on real searches the old `sqrt` let the most important memories win unrelated questions).
-- `linear`, `sqrt` and `log` multiply by the importance itself, kept for comparison.
--   A. the old curves: 0 at 0, 1 at 1, rising, and the spreads the setting's text claimed
--   B. an exact match (importance 0.8) against a weak one (importance 5): linear puts the weak one first; sqrt,
--      log and bonus the exact one; the default is bonus; a name that is not a curve behaves as the default
--   J1–J4. the jobs of Phase 15.1 on memories written as in real use: importance never beats a clearly better match
--      (also with a time phrase, where the legs fuse by rank); a relevant directive first, an off-topic one not
--      (tiny scope and with 30 fillers; sqrt and ignore_decay keep their order); a near-tie to the proven memory;
--      decay fades an old copy; the bonus factor and the directive rule's edges
-- Run: luajit eval/tests/run.lua --only importance_curve

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("Importance curve")
local check, section, finish = T.check, T.section, T.finish

local luamemo = require("luamemo")
local db      = require("luamemo.db")
local store   = require("luamemo.store")

local DIM = 384
local QUERY = "how does the retry backoff work"
local DEFAULTS = require("luamemo.settings").defaults()

-- luamemo.setup keeps what an earlier call set, so every setup names its curve and β (H.setup does the rest)
local function setup(curve, extra)
    H.setup(extra, { importance_curve = curve or DEFAULTS.importance_curve, importance_bonus = DEFAULTS.importance_bonus })
end

section("the curves", function()
    local C = {}
    for name, c in pairs(store.IMPORTANCE_CURVES) do C[name] = c.factor end
    for _, name in ipairs({ "linear", "sqrt", "log" }) do
        local f = C[name]
        check(name .. ": 0 at 0, 1 at 1, rising", f(0) == 0 and math.abs(f(1) - 1) < 1e-12 and f(0.5) < f(1) and f(1) < f(3) and f(3) < f(6))
    end
    check("only bonus lifts a relevant core memory first; the old curves give the order they always gave",
        store.IMPORTANCE_CURVES.bonus.core_first == true and not store.IMPORTANCE_CURVES.sqrt.core_first
        and not store.IMPORTANCE_CURVES.log.core_first and not store.IMPORTANCE_CURVES.linear.core_first)
    local function spread(f) return f(6) / f(0.2) end
    check("the spreads of 0.2 to 6 are 30x, 5.5x and 11x, as the setting says",
        math.abs(spread(C.linear) - 30) < 0.01 and math.abs(spread(C.sqrt) - 5.48) < 0.01 and math.abs(spread(C.log) - 10.7) < 0.1,
        spread(C.linear) .. " " .. spread(C.sqrt) .. " " .. spread(C.log))
end)

-- two memories whose vectors are chosen: A is the question's own vector, B is 0.3 of the way to it
local function unit(v)
    local n = 0
    for i = 1, #v do n = n + v[i] * v[i] end
    n = math.sqrt(n)
    for i = 1, #v do v[i] = v[i] / n end
    return v
end

local function fill(scope)
    db.run("DELETE FROM lm_memories WHERE scope = ?", scope)
    local q = unit(assert(require("luamemo.embed").embed(QUERY)))
    -- a direction orthogonal to q
    local w = {}
    for i = 1, DIM do w[i] = (i == 1) and 1 or 0 end
    local dot = 0
    for i = 1, DIM do dot = dot + w[i] * q[i] end
    for i = 1, DIM do w[i] = w[i] - dot * q[i] end
    unit(w)
    local c, s = 0.3, math.sqrt(1 - 0.09)
    local b = {}
    for i = 1, DIM do b[i] = c * q[i] + s * w[i] end
    local res = store.write_many({
        { scope = scope, title = "exact", body = "zzz alpha", importance = 0.8, embedding = q },
        { scope = scope, title = "weak", body = "zzz omega", importance = 5, embedding = b },
    }, { dedup_strategy = "append" })
    for _, r in ipairs(res) do assert(r.row, r.error) end
end

local function first(curve, scope)
    setup(curve)
    local rows = luamemo.search({ scope = scope, query = QUERY, limit = 2, skip_feedback = true, skip_temporal = true, skip_observations = true })
    return rows and rows[1] and rows[1].title, rows
end

section("which memory comes first", function()
    setup("linear")
    local scope = "repo:curve"
    fill(scope)
    local top = first("linear", scope)
    check("linear: the weak match with importance 5 beats the exact match with 0.8", top == "weak", top)
    local t2 = first("sqrt", scope)
    check("sqrt: the exact match comes first", t2 == "exact", t2)
    local t3 = first("log", scope)
    check("log: the exact match comes first", t3 == "exact", t3)
    local tb = first("bonus", scope)
    check("bonus: the exact match comes first", tb == "exact", tb)
    check("the default is bonus (measured on real searches: RETRIEVAL_TUNING.md)", require("luamemo.settings").defaults().importance_curve == "bonus")
    local t5 = first("nonsense", scope)
    check("a name that is not a curve: the default curve, not the odd one out", t5 == "exact", t5)
end)

-- The jobs ranking must do (plan Phase 15.1, J1–J4), on memories written as in real use, with the default `bonus`.
local function w(t) t.dedup_strategy = "append"; return assert(luamemo.write(t)) end
local function search(q, scopes, extra)
    local a = { scopes = scopes, query = q, limit = 5, skip_feedback = true, skip_observations = true }
    for k, v in pairs(extra or {}) do a[k] = v end
    return luamemo.search(a) or {}
end
local function titles(q, scopes, extra)
    local out = {}
    for i, r in ipairs(search(q, scopes, extra)) do out[i] = r.title end
    return out
end
local function clear(...) for _, s in ipairs({ ... }) do db.run("DELETE FROM lm_memories WHERE scope = ?", s) end end

section("J1: importance never beats a clearly better match — also when the question names a time", function()
    setup()
    clear("repo:j1")
    H.filler_memories("repo:j1", 30)
    w({ scope = "repo:j1", title = "owner rules", body = "General rules about how we work: never touch the staging server on Fridays; review, tests and releases.", importance = 7 })
    w({ scope = "repo:j1", title = "staging port", body = "This month we moved the staging server to port 2222.", importance = 1 })
    local plain = titles("which port does the staging server use", { "repo:j1" }, { skip_temporal = true })
    check("a plain question: the better match (importance 1) before the important one (7)", plain[1] == "staging port", table.concat(plain, " | "))
    local timed = titles("what port did the staging server move to this month", { "repo:j1" })
    -- a time phrase fuses the legs by rank (scores near 0.02): an amount ADDED for importance would win there
    check("a question naming a time: still the better match first", timed[1] == "staging port", table.concat(timed, " | "))
end)

section("J2: a relevant core memory (an org directive) comes first; an off-topic one does not jump", function()
    local function directives(n, fillers_last)
        setup()
        clear("org:j2", "repo:j2")
        if not fillers_last then H.filler_memories("repo:j2", n) end
        w({ scope = "org:j2", title = "deploy rule", body = "Deployment must go through the release pipeline.", importance = 1.0, tier = 3 })
        w({ scope = "org:j2", title = "naming rule", body = "Branch names use the ticket number and a short slug.", importance = 1.0, tier = 3 })
        w({ scope = "repo:j2", title = "deploy note", body = "Deployment uses the staging server first.", importance = 3 })
        if fillers_last then H.filler_memories("repo:j2", n) end
    end
    for _, case in ipairs({ { 0 }, { 30 }, { 120, true } }) do
        directives(case[1], case[2])
        if case[1] == 120 then
            -- (H.filler_memories' promise, where it is used at its largest: no two fillers share three of their words —
            -- to hash, a bag of words, they would be near-duplicates, the background this case needs is distinct notes)
            local bodies, worst = {}, 0
            for _, r in ipairs(db.query("SELECT body FROM lm_memories WHERE scope = 'repo:j2' AND title LIKE 'background note %'") or {}) do
                local set = {}
                for word in tostring(r.body):match(": (.*)$"):gmatch("%a+") do set[word] = true end
                bodies[#bodies + 1] = set
            end
            for a = 1, #bodies do for b = a + 1, #bodies do
                local s = 0
                for word in pairs(bodies[a]) do if bodies[b][word] then s = s + 1 end end
                if s > worst then worst = s end
            end end
            check("120 fillers: every one says something of its own (no two share three words)", #bodies == 120 and worst <= 2,
                ("%d fillers, at most %d words shared"):format(#bodies, worst))
        end
        for _, q in ipairs({ "deployment staging", "deployment staging this month" }) do
            -- with 120 fillers written last, the date leg of "this month" returns the newest — fillers the vector and
            -- text legs never offered — and they must neither be lifted nor drag the floor down
            local t = titles(q, { "org:j2", "repo:j2" }, (q:find("month") and {} or { skip_temporal = true }))
            local label = ("%d fillers, %q"):format(case[1], q)
            check(label .. ": the note matches better (it names staging), the directive still comes first", t[1] == "deploy rule", table.concat(t, " | "))
            check(label .. ": the off-topic directive stays behind both", t[1] ~= "naming rule" and t[2] ~= "naming rule", table.concat(t, " | "))
        end
    end
    directives(30)
    -- the rule reads every candidate before the limit cuts them: a limit of 1 does not drop the directive
    for _, q in ipairs({ "deployment staging", "deployment staging this month" }) do
        local one = titles(q, { "org:j2", "repo:j2" }, { limit = 1, skip_temporal = not q:find("month") })
        check(("limit 1, %q: the relevant directive, not the note the score puts first"):format(q), one[1] == "deploy rule" and #one == 1, table.concat(one, " | "))
    end
    setup("sqrt")
    local old = titles("deployment staging", { "org:j2", "repo:j2" }, { skip_temporal = true })
    check("MEMO_IMPORTANCE_CURVE=sqrt keeps the old order (the note with importance 3 first: tier never counted)", old[1] == "deploy note", table.concat(old, " | "))
    setup()
    local sim = titles("deployment staging", { "org:j2", "repo:j2" }, { skip_temporal = true, ignore_decay = true })
    check("ignore_decay ranks by similarity only: no directive moved", sim[1] == "deploy note", table.concat(sim, " | "))
end)

section("J3 and J4: a near-tie goes to the memory proven by use; decay fades an old copy", function()
    setup()
    clear("repo:j3", "repo:j4")
    H.filler_memories("repo:j3", 30)
    w({ scope = "repo:j3", title = "cache plain", body = "The cache is flushed every night by the cron job.", importance = 1 })
    w({ scope = "repo:j3", title = "cache proven", body = "The cache is flushed every night by the cron job at two.", importance = 6, tier = 2 })
    local q3 = "when is the cache flushed by the cron job"
    local t3 = titles(q3, { "repo:j3" }, { skip_temporal = true })
    check("J3: the near-equal memory with more importance comes first", t3[1] == "cache proven", table.concat(t3, " | "))
    setup(nil, { importance_bonus = 0 })
    local t3b = titles(q3, { "repo:j3" }, { skip_temporal = true })
    check("MEMO_IMPORTANCE_BONUS reaches search: at 0 the other one wins (so the bonus decided a real near-tie)",
        t3b[1] == "cache plain", table.concat(t3b, " | "))
    setup()
    H.filler_memories("repo:j4", 30)
    -- the aged copy is written first: a tie broken by the order rows were written would put it on top
    H.at_age(60 * 86400 * 1000000, w, { scope = "repo:j4", title = "aged", body = "Backups run on Sunday and are kept for four weeks.", decay_rate = 0.05 })
    w({ scope = "repo:j4", title = "fresh", body = "Backups run on Sunday and are kept for four weeks.", decay_rate = 0.05 })
    local score = {}
    for _, r in ipairs(search("how long are backups kept", { "repo:j4" }, { skip_temporal = true, limit = 50 })) do score[r.title] = r.score end
    check("J4: the copy 60 days older at decay 0.05 keeps e^(−3) ≈ 5 % of the fresh one's score",
        score.fresh and score.aged and math.abs(score.aged / score.fresh - math.exp(-3)) < 0.01,
        tostring(score.aged) .. " / " .. tostring(score.fresh))
end)

section("the bonus factor and the core rule's fixed numbers", function()
    local B = store.IMPORTANCE_CURVES.bonus.factor
    check("bonus: 1 at importance 0, 1 + β at 10, rising, about a third of β at 1", B(0, 0.1) == 1 and math.abs(B(10, 0.1) - 1.1) < 1e-12
        and B(1, 0.1) < B(3, 0.1) and math.abs(B(1, 0.1) - 1 - 0.1 * math.log(2) / math.log(11)) < 1e-12)
    local function row(t, tier, rel) return { id = t, title = t, tier = tier, relevance = rel } end
    -- the rule as search runs it: the rows to lift chosen over every candidate, then put first
    local function judge(rows)
        local out = store._core_first(rows, store._core_lift(rows))
        local at = {}
        for i, r in ipairs(out) do at[r.title] = i end
        return at
    end
    local function with_fillers(rows, n, rel) for i = 1, n do rows[#rows + 1] = row("n" .. i, 1, rel) end; return rows end
    -- top 3: lifted 3rd, not 4th (margins 0.8 and 0.7 above the floor 0.5: far past 0.2 either way, so only the
    -- position decides)
    check("a core memory third by relevance, well above the floor, comes first (the top 3 are looked at)",
        judge(with_fillers({ row("a", 1, 1.0), row("b", 1, 0.95), row("d", 3, 0.9) }, 10, 0.5)).d == 1)
    check("…fourth by relevance, it stays fourth",
        judge(with_fillers({ row("a", 1, 1.0), row("b", 1, 0.95), row("c", 1, 0.9), row("d", 3, 0.85) }, 10, 0.5)).d == 4)
    -- the margin: 0.25 of the way from the floor (0.5) to the best (1.0) is lifted, 0.15 is not
    check("0.25 of the way from the floor to the best: lifted",
        judge(with_fillers({ row("a", 1, 1.0), row("d", 3, 0.625) }, 10, 0.5)).d == 1)
    check("0.15 of the way: it stays", judge(with_fillers({ row("a", 1, 1.0), row("d", 3, 0.575) }, 10, 0.5)).d == 2)
    -- the floor needs 10 candidates: with 9 it is 0 (lifted), with 10 the median 0.5 blocks it ((0.55 − 0.5) / 0.5 = 0.1)
    check("9 candidates: no floor, a core memory at 0.55 of the best comes first",
        judge(with_fillers({ row("a", 1, 1.0), row("d", 3, 0.55), row("b", 1, 0.54) }, 6, 0.5)).d == 1)
    check("10 candidates: the median is the floor, and the same memory stays",
        judge(with_fillers({ row("a", 1, 1.0), row("d", 3, 0.55), row("b", 1, 0.54) }, 7, 0.5)).d == 2)
    -- an even count: the floor is the lower of the two middle values (0.5 of 0.78 / 0.5 lifts the memory at 0.8;
    -- 0.78 would leave it at (0.8 − 0.78) / 0.22 ≈ 0.09)
    check("10 candidates: the floor is the lower middle value",
        judge(with_fillers({ row("a", 1, 1.0), row("b", 1, 0.9), row("d", 3, 0.8), row("m1", 1, 0.78), row("m2", 1, 0.78) }, 5, 0.5)).d == 1)
    local two = judge(with_fillers({ row("a", 1, 1.0), row("d1", 3, 0.95), row("d2", 3, 0.9) }, 10, 0.5))
    check("two lifted core memories keep their order at the front", two.d1 == 1 and two.d2 == 2 and two.a == 3)
    -- a row the date leg alone found has no relevance: on the 9-candidate edge above, counted it would make the 10th
    -- and its median would block the memory at 0.55
    local dated = with_fillers({ row("a", 1, 1.0), row("d", 3, 0.55), row("b", 1, 0.54) }, 6, 0.5)
    dated[#dated + 1] = { id = "x", title = "x", tier = 1 }
    dated[#dated + 1] = { id = "t", title = "t", tier = 3 }
    local at = judge(dated)
    check("a row the date leg alone found is not counted in the floor (9 candidates still: lifted)", at.d == 1, at.d)
    check("…nor lifted, though tier 3: it keeps its place", at.t == #dated, at.t)
end)

finish()
