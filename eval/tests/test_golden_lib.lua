-- eval/tests/test_golden_lib.lua — the golden-set library (eval/golden.lua, plan Phase 2.3–2.5): sampling is
-- deterministic and stratified, pooling hides who found what, scoring notices a changed memory, the statistics
-- match values worked out by hand, and a gate reports each line (and never calls "not run" a pass).
--
-- Run: luajit eval/tests/run.lua --only golden_lib   (only through the runner; test_golden.lua is another test: the golden fixtures of the CLI and MCP routes)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("golden")
local check, section = T.check, T.section
local G = require("eval.golden")

local n_tmp = 0
local function tmp() n_tmp = n_tmp + 1; return H.tmp_path(("golden_lib_%d_%d"):format(os.time() % 100000, n_tmp)) end

section("identity and seeded randomness", function()
    check("sha256 of the empty string",
        G.sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    check("a memory is identified by title + body", G.memory_sha("a", "b") == G.sha("a\nb") and G.memory_sha("a", "b") ~= G.memory_sha("a", "c"))
    local r1, r2 = G.rng(7), G.rng(7)
    local same = true
    for _ = 1, 20 do if r1(100) ~= r2(100) then same = false end end
    check("the same seed gives the same numbers", same)
    local a, b = G.rng(1), G.rng(2)
    local differ = false
    for _ = 1, 20 do if a(1000) ~= b(1000) then differ = true end end
    check("another seed gives other numbers", differ)
    local list = {}
    for i = 1, 30 do list[i] = i end
    local s1, s2 = G.shuffle(list, G.rng(5)), G.shuffle(list, G.rng(5))
    check("a shuffle is deterministic and a permutation", table.concat(s1, ",") == table.concat(s2, ",") and #s1 == 30
        and table.concat(s1, ",") ~= table.concat(list, ","))
    local sum = 0
    for _, v in ipairs(s1) do sum = sum + v end
    check("…and keeps every element", sum == 465)
    check("the original is untouched", list[1] == 1 and list[30] == 30)
end)

section("sampling real searches", function()
    local t0, searches = 1.7e15, {}
    local function add(q, offset_s) searches[#searches + 1] = { query = q, created_at = t0 + offset_s * 1e6 } end
    -- one burst of six distinct queries in two minutes, then spread-out ones
    for i, q in ipairs({ "alpha one", "beta two", "gamma three", "delta four", "epsilon five", "zeta six" }) do add(q, i * 10) end
    add("alpha one", 70)                                              -- an exact repeat inside the burst
    add("Alpha  one!", 80)                                            -- the same words, other punctuation and case
    add("how does the learned reranker decide to promote a model after probes", 10000)
    add("what is the rule for commits and pushes in this repository now", 20000)
    add("why sqlite", 30000)
    add("x", 40000)                                                   -- too short to be a query
    add("how are tiers derived from importance when a memory is written", 50000)
    add("where is the fold archive grace period kept", 60000)
    add("embedder dimension setting", 70000)
    add("another short one", 80000)
    add("alpha one", 15000)                                           -- repeats of burst queries, in a burst of their own (the cap
    add("Alpha  one!", 15100)                                         -- cannot hide them: only the near-repeat filter drops them)
    add("how do tiers get derived", 90000)                            -- medium (4–7 words)
    add("what does the fold archive do", 100000)
    add("which embedder is the default one", 110000)

    local picked = G.sample_queries(searches, 100, 11)
    local texts = {}
    for _, p in ipairs(picked) do texts[#texts + 1] = p.query end
    local joined = "|" .. table.concat(texts, "|") .. "|"
    -- 3 of the burst + 4 long + 3 medium + 3 short (the exact repeat, the re-punctuated one and "x" are dropped)
    check("13 distinct queries survive the filters", #picked == 13, #picked)
    local burst = 0
    for _, q in ipairs({ "alpha one", "beta two", "gamma three", "delta four", "epsilon five", "zeta six" }) do
        if joined:find("|" .. q .. "|", 1, true) then burst = burst + 1 end
    end
    check("exactly 3 of the 6 burst queries kept", burst == 3, burst)
    check("near-repeats are dropped (exact and re-punctuated)", select(2, joined:gsub("[Aa]lpha", "")) <= 1)
    check("a one-letter query is dropped", not joined:find("|x|", 1, true))
    check("every kept query has a hash", picked[1].qhash == G.query_hash(picked[1].query))
    local again = G.sample_queries(searches, 100, 11)
    local same = #again == #picked
    for i = 1, #picked do if not again[i] or again[i].query ~= picked[i].query then same = false end end
    check("the same seed picks the same queries", same)

    local few = G.sample_queries(searches, 6, 11)
    local bins = { 0, 0, 0 }
    for _, p in ipairs(few) do bins[p.words <= 3 and 1 or (p.words <= 7 and 2 or 3)] = bins[p.words <= 3 and 1 or (p.words <= 7 and 2 or 3)] + 1 end
    check("6 queries are spread over short, medium and long (2 each)", bins[1] == 2 and bins[2] == 2 and bins[3] == 2, table.concat(bins, ","))
    local sorted = true
    for i = 2, #few do if few[i].created_at < few[i - 1].created_at then sorted = false end end
    check("the picked queries come back oldest first", sorted)

    -- partial overlaps at and around the near-repeat threshold (each query far from the others in time)
    local function survivors(list)
        local s = {}
        for i, q in ipairs(list) do s[i] = { query = q, created_at = t0 + i * 1e9 } end
        local out = {}
        for _, p in ipairs(G.sample_queries(s, 100, 1)) do out[p.query] = true end
        return out
    end
    local w = "aa bb cc dd ee ff gg"                                     -- seven shared words
    local kept = survivors({ "how do tiers get derived", "how do the tiers get derived", "how do tiers work",
        w .. " hh ii", w .. " jj", w .. " kk ll" })
    check("5 of 6 words shared (0.83): the later one is a repeat", kept["how do tiers get derived"] and not kept["how do the tiers get derived"])
    check("3 of 6 words shared (0.5): both kept", kept["how do tiers work"] == true)
    check("exactly 0.7 (7 shared of 10 distinct) is a repeat", kept[w .. " hh ii"] and not kept[w .. " jj"])
    check("just under 0.7 (7 of 11) is kept", kept[w .. " kk ll"] == true)
end)

section("pooling hides the systems", function()
    local systems = {
        hash = { q1 = { "m1", "m2", "m3", "m4" }, q2 = { "m9", "m1" } },
        gemma = { q1 = { "m2", "m5", "m1", "m6" }, q2 = { "m9", "m7" } },
    }
    local pools = G.pool(systems, 3, 123)
    check("one pool per query, in query order", #pools == 2 and pools[1].qhash == "q1" and pools[2].qhash == "q2")
    local shas = {}
    for _, e in ipairs(pools[1].entries) do shas[e.sha] = e.found end
    check("q1: the union of both top 3 (m1 m2 m3 m5)", shas.m1 and shas.m2 and shas.m3 and shas.m5 and not shas.m4 and not shas.m6)
    check("a memory found by both systems lists both", #shas.m1 == 2 and #shas.m3 == 1 and shas.m3[1] == "hash" and shas.m5[1] == "gemma")
    local again = G.pool(systems, 3, 123)
    local order1, order2 = {}, {}
    for _, e in ipairs(pools[1].entries) do order1[#order1 + 1] = e.sha end
    for _, e in ipairs(again[1].entries) do order2[#order2 + 1] = e.sha end
    check("the shuffled order is the same on every run", table.concat(order1, ",") == table.concat(order2, ","))
    -- the order must not follow either system's ranking: over many seeds, the first entry varies
    local firsts = {}
    for seed = 1, 40 do firsts[G.pool(systems, 3, seed)[1].entries[1].sha] = true end
    local distinct = 0
    for _ in pairs(firsts) do distinct = distinct + 1 end
    check("which memory comes first varies with the seed (no ranking leaks)", distinct >= 3, distinct)
    check("a query one system never ranked is still pooled", #pools[2].entries == 3)
end)

section("scoring against labels", function()
    local corpus = { m1 = true, m2 = true, m3 = true }
    local rankings = { qa = { "m3", "m1", "m2" }, qb = { "m2", "m3" }, qc = { "m3" } }
    local labels = {
        { qhash = "qa", best = "m1", also = { "m2" } },
        { qhash = "qb", best = "m1", also = {} },
        { qhash = "qc", best = "gone", also = {} },
        { qhash = "qd", none = true },
        { qhash = "qe", best = "m1", also = {} },
    }
    local res = G.score(rankings, labels, corpus)
    check("first acceptable answer sets the rank (m1 at 2, m2 at 3: 2)", res[1].status == "ok" and res[1].rank == 2 and res[1].rank_best == 2)
    check("a best answer not in the list is rank 0 (a miss)", res[2].status == "ok" and res[2].rank == 0 and res[2].rank_best == 0)
    check("a memory edited or deleted since labelling is 'changed', not scored", res[3].status == "changed" and res[3].rank == nil)
    check("a 'none' label is counted, not scored", res[4].status == "none")
    check("a query the system never ranked is 'unranked'", res[5].status == "unranked")
    local also_only = G.score({ qa = { "m2", "m1" } }, { { qhash = "qa", best = "m1", also = { "m2" } } }, corpus)
    check("an 'also' answer ahead of the best counts for rank, not rank_best", also_only[1].rank == 1 and also_only[1].rank_best == 2)
end)

section("metrics and statistics, against values worked out by hand", function()
    check("value: MRR is 1/rank, miss is 0", G.value(4, "MRR") == 0.25 and G.value(0, "MRR") == 0 and G.value(nil, "MRR") == 0)
    check("value: R@k", G.value(3, "R@3") == 1 and G.value(4, "R@3") == 0 and G.value(0, "R@10") == 0)
    local m = G.metrics({ 1, 2, 0, 5 })
    check("R@1 .25  R@3 .5  R@5 .75  R@10 .75", m["R@1"] == 0.25 and m["R@3"] == 0.5 and m["R@5"] == 0.75 and m["R@10"] == 0.75)
    check("MRR (1 + .5 + 0 + .2) / 4", math.abs(m.MRR - 0.425) < 1e-12, m.MRR)
    check("miss rate is 1 - R@10", math.abs(m.miss - 0.25) < 1e-12)

    -- Wilson: values from the plan's gate calibration (4 of 4, 10 of 13, 36 of 40)
    local w = G.wilson(4, 4)
    check("Wilson 4 of 4: lower bound 51.0 %, upper 100 %", math.abs(w.lo * 100 - 51.0) < 0.1 and math.abs(w.hi - 1) < 1e-9, w.lo)
    w = G.wilson(10, 13)
    check("Wilson 10 of 13: 76.9 % [49.7, 91.8]", math.abs(w.p * 100 - 76.9) < 0.05 and math.abs(w.lo * 100 - 49.7) < 0.1 and math.abs(w.hi * 100 - 91.8) < 0.1,
        ("%.1f %.1f %.1f"):format(w.p * 100, w.lo * 100, w.hi * 100))
    w = G.wilson(36, 40)
    check("Wilson 36 of 40: [76.9, 96.0]", math.abs(w.lo * 100 - 76.9) < 0.1 and math.abs(w.hi * 100 - 96.0) < 0.1)

    -- bootstrap
    local zeros = {}
    for i = 1, 30 do zeros[i] = (i % 3 == 0) and 1 or 0 end
    local same = G.bootstrap(zeros, zeros, { resamples = 2000 })
    check("A against A: difference 0 and an interval holding 0", same.mean == 0 and same.lo == 0 and same.hi == 0)
    local worse, better = {}, {}
    for i = 1, 50 do worse[i] = 0; better[i] = (i % 2 == 0) and 1 or 0 end
    local b = G.bootstrap(worse, better, { resamples = 4000, seed = 3 })
    check("a clear gain: mean .5 and an interval above 0", math.abs(b.mean - 0.5) < 1e-12 and b.lo > 0.3 and b.hi < 0.7, ("%.2f [%.2f, %.2f]"):format(b.mean, b.lo, b.hi))
    local rev = G.bootstrap(better, worse, { resamples = 4000, seed = 3 })
    check("the reverse is clearly below 0", rev.hi < 0)
    local b2 = G.bootstrap(worse, better, { resamples = 4000, seed = 3 })
    check("the same seed gives the same interval", b2.lo == b.lo and b2.hi == b.hi)
    local graded_a, graded_b = {}, {}
    for i = 1, 40 do graded_a[i] = 0; graded_b[i] = (i * 7 % 11) / 11 end          -- continuous values: the interval is not discrete
    local g1 = G.bootstrap(graded_a, graded_b, { resamples = 3000, seed = 3 })
    local g2 = G.bootstrap(graded_a, graded_b, { resamples = 3000, seed = 4 })
    check("another seed moves the interval a little, never the mean", g1.mean == g2.mean and (g1.lo ~= g2.lo or g1.hi ~= g2.hi))
    local noisy_a, noisy_b = {}, {}
    for i = 1, 6 do noisy_a[i] = 0; noisy_b[i] = (i == 1) and 1 or 0 end
    local small = G.bootstrap(noisy_a, noisy_b, { resamples = 4000 })
    check("one win in six questions: the interval holds 0 (noise)", small.lo <= 0)
    check("samples of different lengths are refused (either one longer)", not pcall(G.bootstrap, { 1, 2 }, { 1 })
        and not pcall(G.bootstrap, { 1 }, { 1, 2 }))

    local cmp = G.compare({ 1, 0, 3, 0 }, { 1, 2, 3, 4 }, "R@5", { resamples = 500 })
    check("compare turns ranks into the metric first (R@5: 1 0 1 0 -> 1 1 1 1, mean .5)", math.abs(cmp.mean - 0.5) < 1e-12 and cmp.n == 4, cmp.mean)
end)

section("the benchmark result files", function()
    local function write(path, rows, key)
        local f = io.open(path, "w"); f:write(require("luamemo.json").encode({ [key or "per_query"] = rows, overall = {} })); f:close()
    end
    local a, b, c, d = tmp(), tmp(), tmp(), tmp()
    write(a, { { query = "q1", rank = 1 }, { query = "q2", rank = 4 }, { query = "q3" } })
    write(b, { { query = "q1", rank = 2 }, { query = "q2", rank = 1 }, { query = "q3", rank = 9 } })
    write(c, { { query = "q1", rank = 1 }, { query = "other", rank = 1 }, { query = "q3" } })
    write(d, { { gold_id = "g", sample_id = "s", qa_index = 1, rank = 3 } }, "per_question")
    local ranks, keys = G.load_result(a)
    check("a miss (no rank) is 0", ranks[1] == 1 and ranks[2] == 4 and ranks[3] == 0 and #keys == 3)
    local cmp = G.compare_files(a, b, "MRR", { resamples = 500 })
    check("paired over the same questions", cmp and cmp.n == 3 and math.abs(cmp.mean - ((0.5 + 1 + 1 / 9) - (1 + 0.25 + 0)) / 3) < 1e-9, cmp and cmp.mean)
    local bad, why = G.compare_files(a, c, "MRR")
    check("different questions are refused, not compared", bad == nil and why:find("same questions", 1, true), why)
    local none, why2 = G.compare_files(a, "/nonexistent/x.json", "MRR")
    check("a missing file is an error", none == nil and why2 and why2:find("cannot open", 1, true), why2)
    local r = G.load_result(d)
    check("per_question files (LoCoMo) load too", r and r[1] == 3)
    for _, p in ipairs({ a, b, c, d }) do os.remove(p) end
end)

section("gates report every line and never call 'not run' a pass", function()
    local up = { mean = 0.1, lo = 0.02, hi = 0.18 }
    local flat = { mean = 0.0, lo = -0.05, hi = 0.05 }
    local down = { mean = -0.1, lo = -0.18, hi = -0.02 }
    local lines, all = G.gate("G-EMB", { golden_mrr = up, locomo_r10 = up, convomem_r1 = flat, perso_r1 = flat })
    check("G-EMB: the quality lines pass", lines[1].pass == true and lines[2].pass == true and lines[3].pass == true and lines[4].pass == true and lines[5].pass == true)
    check("…but the probe and the cost lines are 'not measured here', so the gate is not passed", lines[6].pass == nil and lines[7].pass == nil and all == false)
    lines = G.gate("G-EMB", { golden_mrr = up, locomo_r10 = flat, convomem_r1 = flat, perso_r1 = flat })
    check("G-EMB: neither LoCoMo R@10 nor ConvoMem R@1 clearly better fails that line", lines[2].pass == false)
    lines = G.gate("G-EMB", { golden_mrr = up, locomo_r10 = down, convomem_r1 = up, perso_r1 = flat })
    check("G-EMB: LoCoMo R@10 clearly worse fails 'not clearly worse'", lines[3].pass == false and lines[2].pass == true)
    lines = G.gate("G-EMB", { golden_mrr = flat, locomo_r10 = up, convomem_r1 = up, perso_r1 = up })
    check("G-EMB: golden MRR must be higher (a mean of 0 fails)", lines[1].pass == false)
    lines = G.gate("G-EMB", { golden_mrr = { mean = 0.1, lo = -0.2, hi = 0.4 } })
    check("G-EMB: a higher mean whose range holds 0 passes 'not clearly worse'", lines[1].pass == true)
    lines = G.gate("G-EMB", { golden_mrr = down })
    check("G-EMB: golden MRR clearly worse fails", lines[1].pass == false)
    local slightly_worse = { mean = -0.02, lo = -0.10, hi = 0.06 }
    lines = G.gate("G-EMB", { golden_mrr = up, locomo_r10 = slightly_worse, convomem_r1 = up, perso_r1 = slightly_worse })
    check("G-EMB: a lower mean whose range reaches 0 is 'not clearly worse' (it passes), as the gate is written",
        lines[3].pass == true and lines[5].pass == true)
    lines = G.gate("G-EMB", { golden_mrr = slightly_worse })
    check("G-EMB: but golden MRR must also be higher, so the same range fails there", lines[1].pass == false)
    lines = G.gate("G-EMB", {})
    check("a comparison that was not run is nil, not false and not true", lines[1].pass == nil and lines[2].pass == nil and lines[3].pass == nil)
    lines, all = G.gate("G-RR", { golden_mrr = up, locomo_r10 = flat })
    check("G-RR: clearly above on golden MRR and not clearly worse on LoCoMo", lines[1].pass == true and lines[2].pass == true and lines[3].pass == nil and all == false)
    lines = G.gate("G-RR", { golden_mrr = { mean = 0.05, lo = -0.01, hi = 0.1 }, locomo_r10 = flat })
    check("G-RR: golden MRR whose range reaches 0 is not 'clearly above'", lines[1].pass == false)
    check("an unknown gate is an error", not pcall(G.gate, "G-NOPE", {}))
    local broken = { error = "the two files do not hold the same questions in the same order" }
    lines = G.gate("G-EMB", { golden_mrr = up, locomo_r10 = broken, convomem_r1 = up, perso_r1 = broken })
    check("a comparison that could not be made FAILS its line (never 'not run', never a pass)",
        lines[3].pass == false and lines[5].pass == false and lines[3].detail:find("ERROR", 1, true) ~= nil)
    check("…and it does not count as 'clearly better' either", G.gate("G-EMB", { locomo_r10 = broken })[2].pass == false)
end)

section("JSON Lines files are private", function()
    local path = tmp()
    G.write_jsonl(path, { { a = 1 }, { b = "x" } })
    G.append_jsonl(path, { c = true })
    local rows = G.read_jsonl(path)
    check("write, append and read back", #rows == 3 and rows[1].a == 1 and rows[2].b == "x" and rows[3].c == true)
    check("the file is 0600", H.mode(path) == "600", H.mode(path))
    os.remove(path)
    local fresh = tmp(); os.remove(fresh)
    G.append_jsonl(fresh, { x = 1 })
    check("a file created by append is 0600 too", H.mode(fresh) == "600", H.mode(fresh))
    H.write_file(fresh, '{"x":1}\nbroken\n')
    check("a corrupt line is an error, not a quietly shorter set", not pcall(G.read_jsonl, fresh))
    os.remove(fresh)
    check("a file that does not exist yet reads as empty", #G.read_jsonl("/nonexistent/none.jsonl") == 0)
end)

section("rankings files and provenance", function()
    local a, b, c = tmp(), tmp(), tmp()
    G.write_json(a, { system = "hash", k = 20, rankings = { q = { "m1" } } })
    G.write_json(b, { system = "hash", rankings = { q = { "m2" } } })
    G.write_json(c, { rankings = {} })
    local list = G.read_rankings_files({ a })
    check("a rankings file is read with its name, rankings and depth", list and list[1].name == "hash" and list[1].k == 20 and list[1].rankings.q[1] == "m1")
    local none, why = G.read_rankings_files({ a, b })
    check("two files for one system name are refused", none == nil and why:find("two rankings files are named hash", 1, true), why)
    local bad, why2 = G.read_rankings_files({ c })
    check("a file without a system name is not a rankings file", bad == nil and why2:find("not a rankings file", 1, true), why2)
    check("a missing file is not a rankings file", G.read_rankings_files({ "/nonexistent/x.json" }) == nil)
    for _, p in ipairs({ a, b, c }) do os.remove(p) end

    local scope, db = G.provenance({ { scope = "repo:x", db = "x.db" }, { scope = "repo:x", db = "x.db" } })
    check("rows from one scope and database give both", scope == "repo:x" and db == "x.db")
    local cs, cw, ck = G.provenance({ { scope = "repo:x" }, { scope = "repo:y" } })
    check("rows from two scopes are refused as conflict", cs == nil and ck == "conflict" and cw:find("more than one scope", 1, true), cw)
    local ds, dw, dk = G.provenance({ { scope = "repo:x", db = "a" }, { scope = "repo:x", db = "b" } }, "labels")
    check("rows from two databases are refused as conflict naming what", ds == nil and dk == "conflict" and dw:find("labels come from more than one database", 1, true), dw)
    local s2, why3, k3 = G.provenance({ { query = "x" } })
    check("rows without a scope say so as missing", s2 == nil and k3 == "missing" and why3:find("which scope", 1, true), why3)

    local cp1, ce1 = G.check_provenance({ { scope = "repo:x" }, { scope = "repo:y" } }, { scope = "repo:x", allow_missing = true })
    check("check_provenance refuses conflicts even when scope and allow_missing are given", cp1 == nil and ce1:find("more than one scope", 1, true), ce1)
    local cp2, ce2 = G.check_provenance({ { query = "x" } }, { scope = "repo:x", allow_missing = true })
    check("check_provenance uses opts.scope when missing and allow_missing", cp2 == "repo:x", ce2)
    local cp3, ce3 = G.check_provenance({ { query = "x" } }, { scope = "repo:x" })
    check("check_provenance refuses missing without allow_missing", cp3 == nil and ce3:find("which scope", 1, true), ce3)
    local cp4, ce4 = G.check_provenance({ { scope = "repo:x", db = "x.db" } }, { scope = "repo:other" })
    check("check_provenance refuses mismatched scope", cp4 == nil and ce4:find("from repo:x, not repo:other", 1, true), ce4)
    local cp5, ce5 = G.check_provenance({ { scope = "repo:x", db = "x.db" } }, { db = "/tmp/other.db" })
    check("check_provenance refuses mismatched db basename", cp5 == nil and ce5:find("from x.db, not other.db", 1, true), ce5)
    check("check_provenance accepts matching db path", G.check_provenance({ { scope = "repo:x", db = "x.db" } }, { scope = "repo:x", db = "/tmp/x.db" }) == "repo:x")
end)

section("two proposals that agree become a label nobody reviewed (source agreed)", function()
    local first, second, labels = tmp() .. ".first.jsonl", tmp() .. ".second.jsonl", tmp() .. ".labels.jsonl"
    -- a tiny screen: items { id, n, v } (n = 0: nothing to choose from; v: the item's version), answers { pick }
    local items = { { id = "a", n = 2 }, { id = "b", n = 2 }, { id = "c", n = 2 }, { id = "d", n = 2 }, { id = "e", n = 0 }, { id = "f", n = 2 },
        { id = "g", n = 2, v = "2" }, { id = "h", n = 2, v = "1" }, { id = "i", n = 2, v = "2" }, { id = "j", n = 2, v = "2" },
        { id = "k", n = 2, v = "2" }, { id = "l", n = 0 } }
    local spec = {
        items = items, key = "id", labels_path = labels, proposed_path = first, second_path = second,
        empty = function(it) return it.n == 0 end,
        signature = function(it) return it.v end,
        from_proposal = function(prop) return { pick = prop.pick } end,
        same = function(a, prop) return a.pick == prop.pick end,
        record = function(_, a) return { pick = a.pick } end,
        summary = function(prop) return { pick = prop.pick, confidence = prop.confidence } end,
    }
    -- g: both made on version 1 of an item now at 2; i: only the second stale; j: only the first; k: neither carries a
    -- signature; l: nothing to choose from, a first proposal only
    G.write_jsonl(first, { { id = "a", pick = 1 }, { id = "b", pick = 2, confidence = "low" }, { id = "c", pick = 1 }, { id = "e", pick = 0 }, { id = "f", pick = 1 },
        { id = "g", pick = 1, sig = "1" }, { id = "h", pick = 2, sig = "1" }, { id = "i", pick = 1, sig = "2" }, { id = "j", pick = 1, sig = "1" },
        { id = "k", pick = 1 }, { id = "l", pick = 0 } })
    local none, nerr = G.agree(spec)
    check("agree without second proposals says so, and labels nothing", none == nil and nerr:find("no second proposals", 1, true)
        and #G.read_jsonl(labels) == 0, nerr)
    G.write_jsonl(second, { { id = "a", pick = 1, confidence = "high" }, { id = "b", pick = 2 }, { id = "c", pick = 2 }, { id = "d", pick = 1 }, { id = "e", pick = 0 }, { id = "f", pick = 1 },
        { id = "g", pick = 1, sig = "1" }, { id = "h", pick = 2, sig = "1" }, { id = "i", pick = 1, sig = "1" }, { id = "j", pick = 1, sig = "2" },
        { id = "k", pick = 1 } })
    G.append_jsonl(labels, { id = "f", pick = 2, source = "owner" })                     -- already labelled: left alone
    local r = assert(G.agree(spec))
    local got = G.read_jsonl(labels)
    check("the three that agree are labelled, the one that differs is listed, the rest counted by reason (stale: either side, or no signature)",
        r.agreed == 3 and #r.differ == 1 and r.differ[1] == "c" and r.unpaired == 1 and r.empty == 2 and r.stale == 4 and r.labelled == 1 and #got == 4,
        ("%d %d %d %d %d %d"):format(r.agreed, #r.differ, r.unpaired, r.empty, r.stale, r.labelled))
    check("an agreed label: the answer, source agreed, both proposals kept beside it",
        got[2].id == "a" and got[2].pick == 1 and got[2].source == "agreed" and got[2].proposed.pick == 1 and got[2].second.confidence == "high"
        and got[3].id == "b" and got[3].source == "agreed" and got[3].proposed.confidence == "low" and got[3].labelled_at ~= nil)
    check("a pair made on the item as it is now is labelled; one made on an older version is not", got[4].id == "h" and got[4].pick == 2)
    check("an owner's label is never replaced, and an item with nothing to choose from is never labelled",
        got[1].pick == 2 and got[1].source == "owner" and not (got[5] or {}).id)
    check("the summary names every reason, and sends nothing-to-choose-from to the pool, not to review",
        G.agree_summary(r) == "3 labelled where the two proposals agree (source agreed); 1 differ, 1 without both proposals and 4 made on an older version of the item wait for review; 2 with nothing to choose from need the pool built again; 1 already labelled",
        G.agree_summary(r))
    check("a set where every item offers a choice (the turns) names no pool", G.agree_summary({ agreed = 1, differ = {}, unpaired = 0, stale = 0, empty = 0, labelled = 0 })
        == "1 labelled where the two proposals agree (source agreed); 0 differ, 0 without both proposals and 0 made on an older version of the item wait for review; 0 already labelled")
    local again = assert(G.agree(spec))
    check("agree again changes nothing (no label twice)", again.agreed == 0 and again.labelled == 4 and #G.read_jsonl(labels) == 4)
    local s = G.sources(G.read_jsonl(labels))
    check("sources count agreed apart from the owner's", s.agreed == 3 and s.owner == 1 and s.accepted == 0 and s.overridden == 0)
    check("sources in words, for whoever reads them", G.describe_sources(s, "the owner")
        == "made by: the owner alone 1, a proposal the owner accepted 0, a proposal the owner overrode 0, two proposals that agreed (not reviewed) 3")

    -- importing: each proposal stamped with its item's signature; a second set that copies most of the first refused
    local answers, p1, p2 = tmp() .. ".answers.jsonl", tmp() .. ".p1.jsonl", tmp() .. ".p2.jsonl"
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "y" } })
    local function check_pick(ans) return { pick = ans.pick, why = ans.why } end
    local imp = assert(G.import_proposals(answers, items, "id", p1, check_pick, { signature = spec.signature }))
    local stamped = G.read_jsonl(p1)
    check("the import says where it wrote, and stamps the signature (none when the item has none)", imp.path == p1 and imp.imported == 2
        and stamped[1].sig == nil and stamped[2].sig == "1")
    local dup, derr = G.import_proposals(answers, items, "id", p2, check_pick, { signature = spec.signature, first_path = p1 })
    check("a second set equal to the first is refused, and nothing written", dup == nil
        and derr:find("2 of the 2 proposals for items both sets answered equal the first set's word for word", 1, true) and not H.slurp(p2), derr)
    items[8].v = "9"                                                    -- h's item changed since the first import
    local moved, merr = G.import_proposals(answers, items, "id", p2, check_pick, { signature = spec.signature, first_path = p1 })
    check("the same answers after the item changed are still a copy (the signature is left out of the comparison)",
        moved == nil and merr and merr:find("2 of the 2", 1, true) and not H.slurp(p2), merr)
    items[8].v = "1"
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "y" }, { id = "b", pick = 2, why = "new" },
        { id = "c", pick = 1, why = "new" } })
    local sup, serr = G.import_proposals(answers, items, "id", p2, check_pick, { signature = spec.signature, first_path = p1 })
    check("a copy of the first with as many answers added is refused: the share counts only items both sets answered",
        sup == nil and serr:find("2 of the 2 proposals for items both sets answered", 1, true) and not H.slurp(p2), serr)
    local p3 = tmp() .. ".p3.jsonl"
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "y" }, { id = "b", pick = 2, why = "z" } })
    assert(G.import_proposals(answers, items, "id", p3, check_pick))
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "y" }, { id = "b", pick = 1, why = "own" } })
    local most, mostr = G.import_proposals(answers, items, "id", p2, check_pick, { first_path = p3 })
    check("most but not all copied is refused too (2 of 3)", most == nil and mostr:find("2 of the 3", 1, true) and not H.slurp(p2), mostr)
    os.remove(p3)
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "y" }, { id = "b", pick = 2, why = "z" }, { id = "c", pick = 1, why = "w" } })
    assert(G.import_proposals(answers, items, "id", p3, check_pick))
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "y" } })
    local part, partr = G.import_proposals(answers, items, "id", p2, check_pick, { first_path = p3 })
    check("items only the first set answered do not dilute the share either (2 copied of the 2 both answered, first set of 4)",
        part == nil and partr:find("2 of the 2 proposals for items both sets answered", 1, true) and not H.slurp(p2), partr)
    os.remove(p3)
    G.write_jsonl(answers, { { id = "a", pick = 1 }, { id = "h", pick = 2 } })
    check("answers that only leave out a field are not copies",
        G.import_proposals(answers, items, "id", p2, check_pick, { signature = spec.signature, first_path = p1 }) ~= nil and #G.read_jsonl(p2) == 2)
    os.remove(p2)
    G.write_jsonl(answers, { { id = "a", pick = 1, why = "x" }, { id = "h", pick = 2, why = "another reason" } })
    check("half or fewer copied is imported (here one answer differs only in its reason)",
        G.import_proposals(answers, items, "id", p2, check_pick, { signature = spec.signature, first_path = p1 }) ~= nil and #G.read_jsonl(p2) == 2)
    for _, p in ipairs({ answers, p1, p2 }) do os.remove(p) end
    os.remove(second)
    check("agree without the first proposals says so", select(2, G.agree({ items = items, key = "id", labels_path = labels,
        proposed_path = tmp() .. ".missing.jsonl", second_path = second })):find("no proposals", 1, true) ~= nil)
    for _, p in ipairs({ first, labels }) do os.remove(p) end
end)

section("data directories", function()
    local d = G.data_dir("golden-turns")
    check("a named set lives under eval-data/<name>, 0700", d:find("/eval%-data/golden%-turns$") ~= nil and H.mode(d) == "700", d)
    check("the default is eval-data/golden", G.data_dir():find("/eval%-data/golden$") ~= nil)
end)

T.finish()
