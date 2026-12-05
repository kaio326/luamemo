-- eval/tests/test_golden_label.lua — the labelling tool (eval/golden_label.lua, plan Phase 2.3): sampling is
-- repeatable, pooling hides the systems and reads the corpus the queries came from, answers are parsed strictly and
-- saved at once, a session can stop and resume, proposals are imported strictly and reviewed by a person, and every
-- label records where it came from.
--
-- Run: luajit eval/tests/run.lua --only golden_label   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("golden_label")
local check, section = T.check, T.section
local G = require("eval.golden")
local L = require("eval.golden_label")
local q = require("luamemo.util").shell_quote

local LUA_BIN = H.lua_bin()
local STAMP = os.time() % 100000                                      -- fixed once: a name must not change between two calls
local function path(name) return H.tmp_path(("golden_label_%d_%s"):format(STAMP, name)) end
local function exit_of(cmd) local out, code = H.sh(cmd); return code, out end

section("parsing an answer", function()
    local a = L.parse_answer("3", 5)
    check("one number is the best answer", a.best == 3 and #a.also == 0)
    a = L.parse_answer("  2   5 1 ", 5)
    check("more numbers are the other acceptable answers", a.best == 2 and a.also[1] == 5 and a.also[2] == 1)
    check("n, none and 0 mean no good answer", L.parse_answer("n", 5).none and L.parse_answer("None", 5).none and L.parse_answer("0", 5).none)
    local bad, why = L.parse_answer("6", 5)
    check("a number past the last candidate is refused", bad == nil and why:find("1 to 5", 1, true), why)
    for _, s in ipairs({ "2 0", "2.5", "2 2", "maybe", "" }) do check("refused: '" .. s .. "'", L.parse_answer(s, 5) == nil) end
    check("s, u and q are the session's: control words", G.parse_control(" S ") == "skip" and G.parse_control("undo") == "undo"
        and G.parse_control("q") == "quit" and G.parse_control("3") == nil)
end)

-- A tiny corpus in a database, and rankings files for two systems.
local dir = path("data")
os.execute("mkdir -p " .. q(dir))
local real_db = path("real.db")
local real_name = real_db:match("([^/]+)$")
local build = path("build.lua")
H.write_file(build, [[
package.path = "./?.lua;./?/init.lua;" .. package.path
local memory = require("luamemo")
memory.setup({ embedder_local = "hash", embed_dim = 384, skip_embed_probe = true })
local batch = {}
for i = 1, 8 do batch[i] = { scope = "repo:fx", kind = "fact", title = "title " .. i, body = ("body number %d about subject %d"):format(i, i), importance = 2 } end
assert(memory.store.write_many(batch, { dedup_strategy = "append" }))
local db = require("luamemo.db")
local qs = { "what is subject one", "tell me about subject two now", "subject three", "how does the fourth subject work in practice here",
             "subject five", "fifth or sixth subject", "seven", "the eighth one please" }
for i, text in ipairs(qs) do
  assert(db.run("INSERT INTO lm_retrieval_feedback (scope, query, candidate_ids, created_at) VALUES (?, ?, '[]', ?)", "repo:fx", text, 1700000000000000 + i * 1000000000))
end
]])
local code, out = exit_of(("MEMO_NO_MAINTENANCE=1 MEMO_DB=%s %s %s"):format(q(real_db), LUA_BIN, q(build)))
check("the fixture database was built", code == 0, out)
local corpus = G.load_corpus(real_db, "repo:fx")
local shas = {}
for i, m in ipairs(corpus) do shas[i] = m.sha end

local opts = { db = real_db, scope = "repo:fx", n = 6, seed = 5, k = 3, dir = dir, files = {} }

section("sample", function()
    local r = L.sample(opts)
    check("8 logged searches, 6 picked", r and r.logged == 8 and r.picked == 6, r and r.picked)
    local queries = G.read_jsonl(dir .. "/queries.jsonl")
    check("each picked query is stored with its hash, the scope and the database it came from",
        #queries == 6 and queries[1].qhash == G.query_hash(queries[1].query) and queries[1].scope == "repo:fx" and queries[1].db == real_name)
    local first = {}
    for _, row in ipairs(queries) do first[#first + 1] = row.query end
    L.sample(opts)
    local second = {}
    for _, row in ipairs(G.read_jsonl(dir .. "/queries.jsonl")) do second[#second + 1] = row.query end
    check("the same seed gives the same queries", table.concat(first, "|") == table.concat(second, "|"))
    check("queries.jsonl is 0600", H.mode(dir .. "/queries.jsonl") == "600", H.mode(dir .. "/queries.jsonl"))
    local none, why = L.sample({ db = real_db, scope = "repo:nothing", n = 5, seed = 1, dir = dir })
    check("a scope with no searches is an error", none == nil and why:find("no logged searches", 1, true), why)
end)

-- Two systems' rankings for those queries: they agree on the first candidate and differ after it.
local queries = G.read_jsonl(dir .. "/queries.jsonl")
local sys_a, sys_b = { system = "alpha", rankings = {} }, { system = "beta", rankings = {} }
for i, qr in ipairs(queries) do
    sys_a.rankings[qr.qhash] = { shas[(i % 8) + 1], shas[((i + 1) % 8) + 1], shas[((i + 2) % 8) + 1] }
    sys_b.rankings[qr.qhash] = { shas[(i % 8) + 1], shas[((i + 4) % 8) + 1], shas[((i + 5) % 8) + 1] }
end
local file_a, file_b = path("ranks_alpha.json"), path("ranks_beta.json")
G.write_json(file_a, sys_a); G.write_json(file_b, sys_b)

section("pool", function()
    local popts = { db = real_db, k = 3, seed = 1, dir = dir, files = { file_a, file_b } }
    local r, why = L.pool(popts)
    check("pooled 6 queries from 2 systems (scope taken from the queries)", r and r.queries == 6 and r.systems == 2, why)
    local pool = G.read_jsonl(dir .. "/pool.jsonl")
    check("each query has the union of both top 3 (5 candidates: 1 shared + 2 + 2)", #pool[1].entries == 5, #pool[1].entries)
    check("the pool keeps who found each candidate (for the pooling report); the label screen never prints it (checked below)",
        pool[1].entries[1].found ~= nil)
    check("every entry carries the memory's title and the head of its body", pool[1].entries[1].title ~= "" and #pool[1].entries[1].head > 0)
    check("each system found candidates no other did (the report line)", r.unique.alpha == 12 and r.unique.beta == 12, tostring(r.unique.alpha))
    local wrong, wwhy = L.pool({ db = real_db, scope = "repo:other", k = 3, seed = 1, dir = dir, files = { file_a } })
    check("a --scope other than the queries' is refused", wrong == nil and wwhy:find("sampled from repo:fx", 1, true), wwhy)
    local other_db = path("other.db")
    local wdb, dwhy = L.pool({ db = other_db, k = 3, seed = 1, dir = dir, files = { file_a } })
    check("a database other than the queries' is refused", wdb == nil and dwhy:find("sampled from " .. real_name, 1, true), dwhy)
    local dup, derr = L.pool({ db = real_db, k = 3, dir = dir, seed = 1, files = { file_a, file_a } })
    check("two files with one system name are refused", dup == nil and derr:find("named alpha", 1, true), derr)
    local junk = path("junk.json"); H.write_file(junk, "{}")
    local bad, berr = L.pool({ db = real_db, k = 3, dir = dir, seed = 1, files = { junk } })
    check("a file that is not a rankings file is refused", bad == nil and berr:find("not a rankings file", 1, true), berr)
    os.remove(junk)
    local other = G.read_json(file_a)
    other.system = "gamma"
    local first = next(other.rankings)
    other.rankings[first] = { "0000000000000000000000000000000000000000000000000000000000000000" }
    local gfile = path("ranks_gamma.json"); G.write_json(gfile, other)
    local r2 = L.pool({ db = real_db, k = 3, dir = dir, seed = 1, files = { file_a, gfile } })
    check("a ranked memory that no longer exists is dropped and counted", r2 and r2.dropped == 1, r2 and r2.dropped)
    os.remove(gfile)
    L.pool(popts)                                                      -- restore the pool of both systems
end)

-- A scripted terminal.
local function session(lines, extra)
    local pos, written = 0, {}
    local o = { dir = dir, out = { write = function(_, ...) for _, s in ipairs({ ... }) do written[#written + 1] = s end end, flush = function() end },
        input = { read = function() pos = pos + 1; return lines[pos] end } }
    for k, v in pairs(extra or {}) do o[k] = v end
    local res, err = L.label(o)
    return res, err, table.concat(written)
end

section("label: answers are saved at once and a session can resume", function()
    os.remove(dir .. "/retrieval.jsonl")
    local pool = G.read_jsonl(dir .. "/pool.jsonl")
    local _, _, nothing = session({ "u", "q" })
    check("undo with nothing to undo says so and loses nothing", nothing:find("nothing to undo", 1, true) and #G.read_jsonl(dir .. "/retrieval.jsonl") == 0)
    local res, err, screen = session({ "2 1", "n", "q" })
    check("two labelled before quitting", res and res.labelled_now == 2 and res.total == 2 and res.remaining == 4, err)
    local labels = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("the first answer: best = candidate 2, also = candidate 1, by sha", labels[1].best == pool[1].entries[2].sha and labels[1].also[1] == pool[1].entries[1].sha
        and labels[1].none == false and labels[1].qhash == pool[1].qhash)
    check("the second answer: none", labels[2].none == true and labels[2].best == nil and labels[2].qhash == pool[2].qhash)
    check("each label keeps the query, the pool size, and the scope and database the query came from",
        labels[1].query == pool[1].query and labels[1].pool == 5 and labels[1].scope == "repo:fx" and labels[1].db == real_name)
    check("labels made with 'label' say source = owner", labels[1].source == "owner" and labels[1].proposed == nil)
    check("the screen shows the query and numbered candidates, not system names",
        screen:find(pool[1].query, 1, true) and screen:find(" 1. ", 1, true) and not screen:find("alpha", 1, true) and not screen:find("beta", 1, true))
    check("retrieval.jsonl is 0600", H.mode(dir .. "/retrieval.jsonl") == "600", H.mode(dir .. "/retrieval.jsonl"))

    local res2, _, screen2 = session({ "1", "q" })
    check("resuming asks the third query first", screen2:find(pool[3].query, 1, true) and not screen2:find(pool[1].query, 1, true))
    check("…and now 3 are labelled", res2 and res2.total == 3)
    local res3, _, screen3 = session({ "99", "s", "q" })
    check("a refused answer is explained and the question stays", screen3:find("1 to 5", 1, true) and res3.total == 3)
    local res4 = session({ "u", "3", "q" })
    check("undo removes the last label and asks that query again", res4 and res4.undone and res4.total == 3, res4 and res4.total)
    local relabelled = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("the re-asked query got the new answer", relabelled[3].qhash == pool[3].qhash and relabelled[3].best == pool[3].entries[3].sha)
    local res5 = session({ "1", "1", "1", "1", "1" }, { limit = 2 })
    check("--limit stops after that many answers", res5 and res5.labelled_now == 2 and res5.total == 5, res5 and res5.total)
    check("end of input stops cleanly with nothing lost", session({}).total == 5)
    local res7 = session({ "1" })
    check("all six labelled, none left", res7 and res7.total == 6 and res7.remaining == 0)
    local res8, _, screen8 = session({ "1" })
    check("a finished set asks nothing", res8 and res8.labelled_now == 0 and not screen8:find("Query:", 1, true))
end)

section("label: a row with nothing to choose from, and text that would drive a terminal", function()
    local edge = path("edge")
    os.execute("mkdir -p " .. q(edge))
    G.write_jsonl(edge .. "/queries.jsonl", { { qhash = "e1", query = "q one", scope = "repo:fx", db = real_name }, { qhash = "e2", query = "q two", scope = "repo:fx", db = real_name } })
    G.write_jsonl(edge .. "/pool.jsonl", {
        { qhash = "e1", query = "q one", entries = {} },
        { qhash = "e2", query = "q two\27]0;pwned\7", entries = { { sha = "s1", title = "t\27[2J", head = "h" } } } })
    local res, _, screen = session({ "1" }, { dir = edge })
    check("a row whose candidates all changed is shown, not asked, and not labelled", screen:find("nothing to choose from", 1, true) ~= nil
        and res.labelled_now == 1 and G.read_jsonl(edge .. "/retrieval.jsonl")[1].qhash == "e2")
    check("escape sequences in a query or a memory reach the screen as '?'", not screen:find("\27", 1, true) and screen:find("q two?]0;pwned?", 1, true) ~= nil, screen)
    os.execute("rm -rf " .. q(edge))
end)

section("proposals: imported strictly, reviewed by a person, every label says how it was made", function()
    os.remove(dir .. "/retrieval.jsonl")
    local pool = G.read_jsonl(dir .. "/pool.jsonl")
    local _, nerr = L.label({ dir = dir, review = true, out = { write = function() end, flush = function() end }, input = { read = function() end } })
    os.remove(dir .. "/proposed.jsonl")
    local _, nerr2 = L.label({ dir = dir, review = true, out = { write = function() end, flush = function() end }, input = { read = function() end } })
    check("review with a pool but no proposals says so", nerr2 and nerr2:find("no proposals", 1, true), nerr2 or nerr)
    local answers = path("answers.jsonl")
    G.write_jsonl(answers, {
        { qhash = pool[1].qhash, best = 2, also = { 4 }, confidence = "high", why = "two" },
        { qhash = pool[2].qhash, best = 0, also = {}, confidence = "low", why = "none fit" },
        { qhash = pool[3].qhash, best = 1, also = {}, confidence = "high", why = "one" },
        { qhash = pool[4].qhash, best = 3, also = {}, confidence = "high" },
        { qhash = pool[4].qhash, best = 1, also = {} },                          -- answered twice
        { qhash = "nope", best = 1, also = {} },                                 -- unknown query
        { qhash = "\27[2J\27]0;pwn\7", best = 1, also = {} },                    -- terminal escape in unknown key
        { qhash = pool[5].qhash, best = 99, also = {} },                         -- no such candidate
        { qhash = pool[6].qhash, best = 0, also = { 1 } },                       -- none, yet others
        { qhash = pool[5].qhash, best = 1, also = { 1.5 } },                     -- not a whole number
        { qhash = pool[5].qhash, best = 1, also = { 99 } },                      -- no such candidate
        { qhash = pool[5].qhash, best = 2, also = { 2 } },                       -- the best repeated
        { qhash = pool[5].qhash, best = 1, also = "x" },                         -- not a list
        { qhash = pool[6].qhash, best = 2.5, also = {} },                        -- best not a whole number
    })
    local r, err = L.propose({ dir = dir, files = { answers } })
    check("4 imported, 10 refused, 2 queries without a proposal; nothing crashes", r and r.imported == 4 and #r.invalid == 10 and r.missing == 2,
        err or (r and ("%d %d %d"):format(r.imported, #r.invalid, r.missing)))
    local reasons = table.concat(r and r.invalid or {}, "\n")
    check("each refusal says why, and unknown keys have terminal escapes screened", reasons:find("answered twice", 1, true) and reasons:find("unknown qhash", 1, true)
        and reasons:find("?[2J?]0;pwn?", 1, true) and not reasons:find("[\27\7]")
        and reasons:find("bad or repeated number", 1, true) and reasons:find("not a list", 1, true) and reasons:find("no best answer but other", 1, true)
        and reasons:find("best is not 0", 1, true), reasons)
    local props = G.read_jsonl(dir .. "/proposed.jsonl")
    check("a proposal is stored by sha, not by screen number", props[1].best == pool[1].entries[2].sha and props[1].also[1] == pool[1].entries[4].sha
        and props[2].none == true and props[2].best == nil)
    check("importing writes no label", #G.read_jsonl(dir .. "/retrieval.jsonl") == 0)
    local corrupt = path("corrupt.jsonl"); H.write_file(corrupt, "not json\n")
    local cr, cerr = L.propose({ dir = dir, files = { corrupt } })
    check("a corrupt answers file is an error, not an empty import", cr == nil and cerr:find("not a JSON object", 1, true), cerr)
    os.remove(corrupt)

    -- review: Enter accepts; a different answer overrides; the same answer typed counts as accepted; no proposal = owner
    local res, _, screen = session({ "", "1", "1", "", "q" }, { review = true })
    local got = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("the proposal is shown with its candidate numbers, confidence and reason", screen:find("Proposed: 2 (also 4)  [high]  two", 1, true) ~= nil, screen)
    check("Enter accepts it: best and also copied, source accepted", got[1].source == "accepted" and got[1].best == pool[1].entries[2].sha
        and got[1].also[1] == pool[1].entries[4].sha and got[1].proposed.best == pool[1].entries[2].sha)
    check("an answer that differs overrides it: source overridden, the proposal kept beside it",
        got[2].source == "overridden" and got[2].best == pool[2].entries[1].sha and got[2].proposed.none == true)
    check("typing the proposed answer is an acceptance", got[3].source == "accepted" and got[3].best == pool[3].entries[1].sha)
    check("the fourth (its first answer imported, the repeat refused) is accepted with Enter", #got == 4 and got[4].qhash == pool[4].qhash
        and got[4].best == pool[4].entries[3].sha and res.labelled_now == 4)
    local res2, _, screen2 = session({ "", "3", "q" }, { review = true })
    local got2 = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("Enter where there is no proposal asks again; the answer after it is the owner's", screen2:find("answer with a number", 1, true) ~= nil
        and got2[5].source == "owner" and got2[5].proposed == nil and res2.labelled_now == 1)
    local s = L.status({ dir = dir })
    check("status counts accepted, overridden and owner labels", s.sources.accepted == 3 and s.sources.overridden == 1 and s.sources.owner == 1 and s.proposed == 4,
        ("%d %d %d"):format(s.sources.accepted, s.sources.overridden, s.sources.owner))
    os.remove(answers)
end)

section("status, stale labels and the command line", function()
    local s = L.status({ dir = dir })
    check("status counts sampled, pooled, labelled, none and remaining", s.sampled == 6 and s.pooled == 6 and s.labelled == 5 and s.none == 0 and s.remaining == 1)
    G.append_jsonl(dir .. "/retrieval.jsonl", { qhash = "gone-from-the-pool", none = true, source = "owner" })
    local s2 = L.status({ dir = dir })
    check("a label of a query no longer in the pool is not counted as done (and is reported as stale)", s2.labelled == 5 and s2.remaining == 1 and s2.stale == 1)
    local res = session({ "q" })
    check("the session agrees: 1 to go", res.remaining == 1 and res.total == 5)
    local code1, o1 = exit_of(("%s eval/golden_label.lua status --dir %s"):format(LUA_BIN, q(dir)))
    check("status prints the counts and how the labels were made", code1 == 0 and o1:find("labelled 5", 1, true)
        and o1:find("a proposal you accepted 3, a proposal you overrode 1", 1, true) and o1:find("1 labels belong to queries no longer in the pool", 1, true), o1)
    check("an unknown command is a usage error", exit_of(("%s eval/golden_label.lua frobnicate"):format(LUA_BIN)) == 2)
    check("sample without --db is a usage error", exit_of(("%s eval/golden_label.lua sample --dir %s"):format(LUA_BIN, q(dir))) == 2)
    check("pool without files is a usage error", exit_of(("%s eval/golden_label.lua pool --db %s --dir %s"):format(LUA_BIN, q(real_db), q(dir))) == 2)
    check("propose without a file is a usage error", exit_of(("%s eval/golden_label.lua propose --dir %s"):format(LUA_BIN, q(dir))) == 2)
    local code2, o2 = exit_of(("%s eval/golden_label.lua sample --db %s --scope repo:fx --n 4 --seed 9 --dir %s"):format(LUA_BIN, q(real_db), q(dir)))
    check("sample from the command line", code2 == 0 and o2:find("8 logged searches -> 4 queries", 1, true), o2)
end)

section("a second set of proposals: where both agree it is the label (source agreed), the rest go to review", function()
    for _, f in ipairs({ "retrieval.jsonl", "proposed.jsonl", "proposed_second.jsonl" }) do os.remove(dir .. "/" .. f) end
    local pool = G.read_jsonl(dir .. "/pool.jsonl")
    local a1, a2 = path("first.jsonl"), path("second.jsonl")
    G.write_jsonl(a1, {
        { qhash = pool[1].qhash, best = 2, also = { 4 }, confidence = "high" },
        { qhash = pool[2].qhash, best = 0, also = {} },
        { qhash = pool[3].qhash, best = 1, also = {} },
        { qhash = pool[4].qhash, best = 3, also = {} },
        { qhash = pool[5].qhash, best = 1, also = {} },
    })
    G.write_jsonl(a2, {
        { qhash = pool[1].qhash, best = 2, also = { 4 } },                       -- the same
        { qhash = pool[2].qhash, best = 0, also = {} },                          -- both none
        { qhash = pool[3].qhash, best = 1, also = { 2 } },                       -- the same best, another "also"
        { qhash = pool[4].qhash, best = 1, also = {}, confidence = "low", why = "other" },
        { qhash = pool[6].qhash, best = 1, also = {} },                          -- no first proposal
    })
    local c1 = exit_of(("%s eval/golden_label.lua propose %s --dir %s"):format(LUA_BIN, q(a1), q(dir)))
    local c0, o0 = exit_of(("%s eval/golden_label.lua agree --dir %s 2>&1"):format(LUA_BIN, q(dir)))
    check("agree before a second set: exit 1, the reason on screen, no label written", c1 == 0 and c0 == 1
        and o0:find("no second proposals: run propose --second first", 1, true) and #G.read_jsonl(dir .. "/retrieval.jsonl") == 0, o0)
    local cs, os_ = exit_of(("%s eval/golden_label.lua propose --second %s --dir %s 2>&1"):format(LUA_BIN, q(a1), q(dir)))
    check("the first set imported again as the second is refused, and nothing written", cs == 1
        and os_:find("equal the first set's word for word", 1, true) and not H.slurp(dir .. "/proposed_second.jsonl"), os_)
    check("each proposal records the pool row it was made on", G.read_jsonl(dir .. "/proposed.jsonl")[1].sig ~= nil)
    local c2, o2 = exit_of(("%s eval/golden_label.lua propose --second %s --dir %s"):format(LUA_BIN, q(a2), q(dir)))
    check("propose --second imports into its own file and leaves the first alone", c1 == 0 and c2 == 0
        and o2:find("proposed_second.jsonl", 1, true) and #G.read_jsonl(dir .. "/proposed_second.jsonl") == 5
        and #G.read_jsonl(dir .. "/proposed.jsonl") == 5 and G.read_jsonl(dir .. "/proposed.jsonl")[4].best == pool[4].entries[3].sha, o2)
    check("--second belongs to propose only", exit_of(("%s eval/golden_label.lua review --second --dir %s"):format(LUA_BIN, q(dir))) == 2)
    local c3, o3 = exit_of(("%s eval/golden_label.lua agree --dir %s"):format(LUA_BIN, q(dir)))
    local got = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("agree labels the two that agree exactly (also the 'also' list); 2 differ, 2 lack a pair",
        c3 == 0 and o3:find("2 labelled where the two proposals agree", 1, true) and o3:find("2 differ", 1, true)
        and o3:find("2 without both proposals", 1, true) and #got == 2, o3)
    check("an agreed label is the shared answer with both proposals beside it", got[1].qhash == pool[1].qhash and got[1].source == "agreed"
        and got[1].best == pool[1].entries[2].sha and got[1].also[1] == pool[1].entries[4].sha and got[1].second.best == pool[1].entries[2].sha
        and got[2].none == true and got[2].source == "agreed" and got[2].query == pool[2].query)
    -- review: only what is not labelled; the second proposal is shown and kept where a first exists; accepting refers
    -- to the first. pool[5] has a first proposal only (skipped here), pool[6] a second only (asked as one with none).
    local res, _, screen = session({ "", "1", "s", "2", "q" }, { review = true })
    got = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("review shows the second proposal beside the first", screen:find("Proposed: 1  [?]", 1, true) ~= nil
        and screen:find("Second:   1 (also 2)", 1, true) ~= nil and screen:find("Second:   1  [low]  other", 1, true) ~= nil, screen)
    check("Enter accepts the first proposal and keeps the second beside it", res.labelled_now == 3 and got[3].qhash == pool[3].qhash
        and got[3].source == "accepted" and #got[3].also == 0 and got[3].second.also[1] == pool[3].entries[2].sha)
    check("the second's answer typed is an override of the first", got[4].qhash == pool[4].qhash and got[4].source == "overridden"
        and got[4].best == pool[4].entries[1].sha and got[4].proposed.best == pool[4].entries[3].sha and got[4].second.best == pool[4].entries[1].sha)
    local _, n_second = screen:gsub("Second:", "")
    check("an item with only a second proposal is asked as one with none: not shown, the label the owner's alone",
        n_second == 2 and got[5].qhash == pool[6].qhash and got[5].source == "owner" and got[5].second == nil and got[5].proposed == nil, screen)
    local code4, o4 = exit_of(("%s eval/golden_label.lua status --dir %s"):format(LUA_BIN, q(dir)))
    check("status counts the agreed labels apart and the second proposals on file", code4 == 0
        and o4:find("two proposals that agreed (not reviewed) 2", 1, true) and o4:find("5 second proposals", 1, true), o4)

    -- a pool built again: a pair made on another candidate set is not labelled unseen; a renumbered row still is
    os.remove(dir .. "/retrieval.jsonl")
    local rows = G.read_jsonl(dir .. "/pool.jsonl")
    rows[1].entries[1], rows[1].entries[5] = rows[1].entries[5], rows[1].entries[1]       -- the same set, other numbers
    table.remove(rows[2].entries)                                                       -- a candidate gone
    G.write_jsonl(dir .. "/pool.jsonl", rows)
    local c5, o5 = exit_of(("%s eval/golden_label.lua agree --dir %s"):format(LUA_BIN, q(dir)))
    local again = G.read_jsonl(dir .. "/retrieval.jsonl")
    check("agree after pooling again: the renumbered row is labelled, the changed one is left for review", c5 == 0
        and #again == 1 and again[1].qhash == pool[1].qhash and o5:find("1 made on an older version of the item", 1, true), o5)
    G.write_jsonl(dir .. "/pool.jsonl", pool)
    os.remove(a1); os.remove(a2)
end)

for _, p in ipairs({ file_a, file_b, real_db, real_db .. "-wal", real_db .. "-shm", build }) do os.remove(p) end
os.execute("rm -rf " .. q(dir))
T.finish()
