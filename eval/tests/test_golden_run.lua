-- eval/tests/test_golden_run.lua — eval/golden_run.lua (plan Phase 2.5): `rank` copies a real corpus into a scratch
-- database of its own and ranks queries through luamemo's real search, never writing to the real database and
-- leaving no copy behind; `report` scores systems against labels with paired intervals. A against A is a difference
-- of 0; a broken (random) system loses with an interval below 0; the same seed gives the same report; a memory edited
-- since labelling is counted, not scored; every label is accounted for; a benchmark file that cannot be compared fails
-- its gate line.
--
--   MEMO_DB=/tmp/test_golden_run.db luajit eval/tests/test_golden_run.lua    (the test runner sets a new MEMO_DB per file)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("golden_run")
local check, section = T.check, T.section
local G = require("eval.golden")
local R = require("eval.golden_run")
local util = require("luamemo.util")
local q = util.shell_quote

local LUA_BIN = H.lua_bin()
local STAMP = os.time() % 100000                                      -- fixed once: a name must not change between two calls
local function path(name) return H.tmp_path(("golden_run_%d_%s"):format(STAMP, name)) end
local function exit_of(cmd) local out, code = H.sh(cmd); return code, out end

-- A "real" database: twelve memories with their own vocabulary, written through luamemo in a child process.
local TOPICS = {
    { "zebra crossing rule", "Pedestrians on the zebra crossing have priority over every vehicle in the city centre." },
    { "quartz clock drift", "The quartz oscillator drifts by two seconds a month unless the thermostat is calibrated." },
    { "lighthouse beam schedule", "The lighthouse beam rotates every ten seconds and is dimmed at dawn by the keeper." },
    { "saffron harvest season", "Saffron is harvested by hand in October, before sunrise, from the purple crocus." },
    { "glacier retreat survey", "The glacier retreat survey measures the terminus position each August with a drone." },
    { "violin varnish recipe", "Traditional violin varnish combines amber resin, linseed oil and a pinch of madder." },
    { "tram timetable change", "From March the tram timetable adds an express service between harbour and stadium." },
    { "beehive winter feeding", "In winter a beehive is fed fondant, never syrup, to avoid dampness in the cluster." },
    { "tide table rounding", "The tide table rounds heights to the nearest decimetre and times to the nearest minute." },
    { "origami crane folding", "An origami crane starts from a bird base, then the wings and neck are reverse folded." },
    { "volcano alert levels", "Volcano alert levels run from green to red and change only on the observatory's word." },
    { "pottery kiln firing", "Stoneware pottery is fired in the kiln to 1280 degrees with a slow cooling over two days." },
}
local QUERIES = {
    "zebra crossing priority pedestrians", "quartz oscillator drift thermostat", "lighthouse beam rotates keeper",
    "saffron hand harvest crocus", "glacier terminus drone survey", "violin varnish amber resin",
    "tram express harbour stadium", "beehive winter fondant", "tide table decimetre rounding",
    "origami crane bird base", "volcano alert observatory levels", "stoneware kiln firing cooling",
}

local real_db, queries_file, build = path("real.db"), path("queries.jsonl"), path("build.lua")
local real_name = real_db:match("([^/]+)$")
local function build_script(edit)
    local lines = { 'package.path = "./?.lua;./?/init.lua;" .. package.path', 'local memory = require("luamemo")',
        'memory.setup({ embedder_local = "hash", embed_dim = 384, skip_embed_probe = true })', "local T = {" }
    for _, t in ipairs(TOPICS) do lines[#lines + 1] = ("  { %q, %q },"):format(t[1], edit and edit(t[2]) or t[2]) end
    lines[#lines + 1] = "}"
    lines[#lines + 1] = [[
local batch = {}
for _, t in ipairs(T) do batch[#batch + 1] = { scope = "repo:fx", kind = "fact", title = t[1], body = t[2], importance = 2 } end
assert(memory.store.write_many(batch, { dedup_strategy = "append" }))
local db = require("luamemo.db")
for i, qtext in ipairs({ "zebra crossing", "quartz drift", "lighthouse beam" }) do
  assert(db.run("INSERT INTO lm_retrieval_feedback (scope, query, candidate_ids, created_at) VALUES (?, ?, '[]', ?)", "repo:fx", qtext, 1700000000000000 + i * 1000000000))
end]]
    return table.concat(lines, "\n") .. "\n"
end
local function make_db(db_path, edit)
    local script = path("build_" .. db_path:match("([^/]+)$") .. ".lua")
    H.write_file(script, build_script(edit))
    local code, out = exit_of(("MEMO_NO_MAINTENANCE=1 MEMO_DB=%s %s %s"):format(q(db_path), LUA_BIN, q(script)))
    os.remove(script)
    return code, out
end
local function rank_cmd(extra) return ("MEMO_NO_MAINTENANCE=1 %s eval/golden_run.lua rank --db %s %s"):format(LUA_BIN, q(real_db), extra) end

local code0, out0 = make_db(real_db)
check("the fixture 'real' database was built", code0 == 0, out0)

local qrows = {}
for i, text in ipairs(QUERIES) do qrows[i] = { query = text, qhash = G.query_hash(text), scope = "repo:fx", db = real_name } end
G.write_jsonl(queries_file, qrows)
local corpus = G.load_corpus(real_db, "repo:fx")
local sha_of_topic = {}
for _, m in ipairs(corpus) do sha_of_topic[m.title] = m.sha end
local scratch_root = util.data_dir() .. "/eval-data/scratch"
local function scratch_left()
    if not util.is_dir(scratch_root) then return "" end
    local out = H.sh("ls -A " .. q(scratch_root))
    return out
end
local function golden_rows(db_path)
    local h = require("luamemo.db").open(db_path, { readonly = true })
    local r = h.first("SELECT count(*) AS n FROM lm_memories WHERE scope = 'golden'")
    h.close()
    return tonumber(r.n)
end

section("reading the real corpus and searches", function()
    check("12 memories, each with a sha", #corpus == 12 and #corpus[1].sha == 64)
    local searches = G.load_searches(real_db, "repo:fx")
    check("3 logged searches, oldest first", #searches == 3 and searches[1].query == "zebra crossing" and searches[1].created_at < searches[3].created_at)
end)

section("spec parsing", function()
    check("hash", R.parse_spec("hash").kind == "hash")
    local g = R.parse_spec("gguf:/models/x.gguf:768:auto")
    check("gguf with a path, a dimension and prompts", g.kind == "gguf" and g.path == "/models/x.gguf" and g.dim == 768 and g.prompts == "auto")
    check("gguf prompts default to none", R.parse_spec("gguf:/m/y.gguf:384").prompts == "none")
    local s = R.parse_spec("spike:bert:/dl/minilm6:chunk")
    check("a spike model with the chunk flag", s.kind == "spike" and s.model == "bert" and s.dir == "/dl/minilm6" and s.chunk == true)
    local s2 = R.parse_spec("spike:static:/dl/potion8")
    check("a spike model without a flag (the directory's last name is not a flag)", s2.dir == "/dl/potion8" and s2.chunk == false)
    local st = R.parse_spec("static:/models/potion-base-8M")
    check("luamemo's static embedder: Model2Vec's cut by default", st.kind == "static" and st.dir == "/models/potion-base-8M"
        and st.nocap == false)
    local stn = R.parse_spec("static:/models/potion-base-8M:nocap")
    check("… nocap: every token", stn.kind == "static" and stn.dir == "/models/potion-base-8M" and stn.nocap == true)
    check("… a path with a colon in it is a path, not a flag", R.parse_spec("static:/m/a:b").dir == "/m/a:b")
    for _, bad in ipairs({ "magic", "gguf:/m/y.gguf:384:loud", "gguf:/m/x.gguf", "spike:bert:/dl/m:fast", "spike:foo:/x",
        "spike:bert::chunk", "static::nocap" }) do
        check("refused: " .. bad, R.parse_spec(bad) == nil)
    end
end)

section("rank: its own scratch database, the real one untouched, nothing left behind", function()
    local out_file = path("ranks_hash.json")
    -- MEMO_DB names the REAL database: rank must not use it (it once wrote into the database it was given by name)
    local code, out = exit_of(("MEMO_DB=%s %s"):format(q(real_db), rank_cmd(("--queries %s --spec hash --name hash --out %s")
        :format(q(queries_file), q(out_file)))))
    check("rank exits 0", code == 0, out)
    check("the real database holds no 'golden' scope, even with MEMO_DB set to it", golden_rows(real_db) == 0)
    check("…and still its 12 memories", #G.load_corpus(real_db, "repo:fx") == 12)
    check("no scratch database or directory is left behind", scratch_left() == "", scratch_left())
    local d = G.read_json(out_file)
    check("the file names the system, the scope (from the queries), the corpus and the depth",
        d and d.system == "hash" and d.scope == "repo:fx" and d.corpus == 12 and d.queries == 12 and d.k == 20, out)
    local right = 0
    for i, topic in ipairs(TOPICS) do
        local ranked = d and d.rankings[G.query_hash(QUERIES[i])]
        if ranked and ranked[1] == sha_of_topic[topic[1]] then right = right + 1 end
    end
    check("each query finds its memory first (12 of 12)", right == 12, right)
    check("the rankings file is 0600", H.mode(out_file) == "600", H.mode(out_file))
    os.remove(out_file)

    local k3 = path("k3.json")
    check("--k 3 keeps the top 3", exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s --k 3"):format(q(queries_file), q(k3)))) == 0
        and #G.read_json(k3).rankings[G.query_hash(QUERIES[1])] == 3)
    os.remove(k3)
    check("--k 0 is a usage error", exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s --k 0"):format(q(queries_file), q(k3)))) == 2)

    -- --set: the run configures luamemo itself, so a setting reaches it only this way
    local o = R.parse_args({ "rank", "--db", "x.db", "--queries", "q", "--spec", "hash", "--name", "n", "--out", "o",
        "--set", "MEMO_IMPORTANCE_CURVE=sqrt", "--set", "importance_bonus=0.2" })
    check("--set MEMO_NAME=VALUE (or the bare name) becomes the run's setting, parsed by its type",
        o and o.setup.importance_curve == "sqrt" and o.setup.importance_bonus == 0.2 and #o.set == 2)
    check("--set with an unknown name, a value the setting refuses, or no '=' is a usage error",
        R.parse_args({ "rank", "--set", "MEMO_NO_SUCH=1" }) == nil and R.parse_args({ "rank", "--set", "MEMO_IMPORTANCE_CURVE=wrong" }) == nil
        and R.parse_args({ "rank", "--set", "MEMO_IMPORTANCE_CURVE" }) == nil)
    check("--set belongs to rank only", R.parse_args({ "report", "--set", "MEMO_IMPORTANCE_CURVE=sqrt" }) == nil)
    -- only search settings: never where data lives or what is loaded (MEMO_DB once sent the corpus into a real database)
    local _, dberr = R.parse_args({ "rank", "--set", "MEMO_DB=/tmp/elsewhere.db" })
    check("--set MEMO_DB is refused: not a search setting", dberr and dberr:find("search setting", 1, true), dberr)
    local ok_mcp, mcp_o, mcp_err = pcall(R.parse_args, { "rank", "--set", "MEMO_MCP_TOOLS=core" })
    check("a setting with no config key is a usage error, not a crash", ok_mcp and mcp_o == nil and mcp_err ~= nil, tostring(mcp_err))
    local _, crerr = R.parse_args({ "rank", "--set", 'MEMO_RERANK_HEADERS={"Authorization":"Bearer sk-plain"}' })
    check("a header holding a plain credential is refused, as memo config set refuses it",
        crerr and crerr:find("plain text", 1, true), crerr)
    local _, mkerr = R.parse_args({ "rank", "--set", "MEMO_MASTER_KEY=abc" })
    check("the master key is refused", mkerr ~= nil, mkerr)
    local set_file = path("set.json")
    check("the rankings file records the settings it ran with",
        exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s --set MEMO_IMPORTANCE_CURVE=sqrt"):format(q(queries_file), q(set_file)))) == 0
        and (G.read_json(set_file).settings or {})[1] == "MEMO_IMPORTANCE_CURVE=sqrt")
    os.remove(set_file)
    -- the setting is in force during the run, and the run's own database and embedder still win: --set takes search
    -- settings only, so an in-process caller's setup names the colliding keys itself
    local ro = assert(R.parse_args({ "rank", "--db", real_db, "--queries", queries_file, "--spec", "hash", "--name", "s",
        "--out", set_file, "--set", "MEMO_IMPORTANCE_CURVE=linear" }))
    ro.setup.db, ro.setup.embedder_local, ro.setup.embed_dim = real_db, "nonsense", 7
    local res = R.rank(ro)
    local cfg = require("luamemo").config
    check("in force during the run: the search config holds the curve --set gave",
        res and require("luamemo.settings").value(cfg, "importance_curve") == "linear")
    check("…and the run's own scratch database and hash embedder win over the caller's setup; no copy in --db",
        res and cfg.db ~= real_db and cfg.embedder_local == "hash" and cfg.embed_dim == 384 and golden_rows(real_db) == 0,
        tostring(cfg.embedder_local) .. " " .. tostring(cfg.embed_dim))
    require("luamemo").setup({ importance_curve = require("luamemo.settings").defaults().importance_curve })
    os.remove(set_file)
end)

section("rank: the scope and database come from the queries", function()
    local never = path("never.json")
    check("--scope that differs from the queries' is refused (exit 2)",
        exit_of(rank_cmd(("--queries %s --scope repo:other --spec hash --name h --out %s"):format(q(queries_file), q(never)))) == 2)
    local other_db = path("other_queries.jsonl")
    local rows = {}
    for i, r in ipairs(qrows) do rows[i] = { query = r.query, qhash = r.qhash, scope = "repo:fx", db = "some-other.db" } end
    G.write_jsonl(other_db, rows)
    check("queries sampled from another database are refused (exit 2)",
        exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s"):format(q(other_db), q(never)))) == 2)
    local bare = path("bare_queries.jsonl")
    rows = {}
    for i, r in ipairs(qrows) do rows[i] = { query = r.query, qhash = r.qhash } end
    G.write_jsonl(bare, rows)
    check("queries without a scope and no --scope: exit 2",
        exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s"):format(q(bare), q(never)))) == 2)
    check("…with --scope they rank", exit_of(rank_cmd(("--queries %s --scope repo:fx --spec hash --name h --out %s"):format(q(bare), q(never)))) == 0)
    local mixed_scope = path("mixed_scope.jsonl")
    G.write_jsonl(mixed_scope, {
        { query = QUERIES[1], qhash = G.query_hash(QUERIES[1]), scope = "repo:fx", db = real_name },
        { query = QUERIES[2], qhash = G.query_hash(QUERIES[2]), scope = "repo:other", db = real_name },
    })
    local mcode, mout = exit_of(rank_cmd(("--queries %s --scope repo:fx --spec hash --name h --out %s"):format(q(mixed_scope), q(never))))
    check("mixed scopes are refused even with --scope (exit 2)", mcode == 2 and mout:find("more than one scope", 1, true), mout)
    local mixed_db = path("mixed_db.jsonl")
    G.write_jsonl(mixed_db, {
        { query = QUERIES[1], qhash = G.query_hash(QUERIES[1]), scope = "repo:fx", db = real_name },
        { query = QUERIES[2], qhash = G.query_hash(QUERIES[2]), scope = "repo:fx", db = "other.db" },
    })
    local dcode, dout = exit_of(rank_cmd(("--queries %s --scope repo:fx --spec hash --name h --out %s"):format(q(mixed_db), q(never))))
    check("mixed databases are refused even with --scope (exit 2)", dcode == 2 and dout:find("more than one database", 1, true), dout)
    local empty_scope = path("empty_scope.jsonl")
    G.write_jsonl(empty_scope, { { query = "x y z", qhash = "q", scope = "repo:empty", db = real_name } })
    check("a scope with no memories: exit 1", exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s"):format(q(empty_scope), q(never)))) == 1)
    local empty = path("empty.jsonl")
    H.write_file(empty, "")
    check("an empty queries file: exit 2", exit_of(rank_cmd(("--queries %s --spec hash --name h --out %s"):format(q(empty), q(never)))) == 2)
    check("a bad spec: exit 2", exit_of(rank_cmd(("--queries %s --spec bogus --name h --out %s"):format(q(queries_file), q(never)))) == 2)
    check("nothing is left behind by refused runs either", scratch_left() == "", scratch_left())
    for _, p in ipairs({ never, other_db, bare, mixed_scope, mixed_db, empty_scope, empty }) do os.remove(p) end
end)

section("rank: a spike model goes through luamemo's embedder slot", function()
    local spike = path("spike")
    os.execute("mkdir -p " .. q(spike))
    -- a stand-in for the spike's spk.lua: a static model whose vector is a bag of hashed words
    H.write_file(spike .. "/spk.lua", [[
local M = {}
function M.static(dir)
  local ncalls = 0
  return { dim = 16, encode = function(text)
    ncalls = ncalls + 1
    if dir:sub(-5) == "/boom" and ncalls >= 4 then error("encode exploded") end
    local v = {}
    for i = 1, 16 do v[i] = 0 end
    for w in text:lower():gmatch("%a+") do local h = 0; for c in w:gmatch(".") do h = (h * 31 + c:byte()) % 16 end; v[h + 1] = v[h + 1] + 1 end
    local n = 0; for i = 1, 16 do n = n + v[i] * v[i] end; n = math.sqrt(n); if n == 0 then n = 1 end
    for i = 1, 16 do v[i] = v[i] / n end
    return v end }
end
function M.bert() error("no bert model here") end
return M
]])
    local out_file = path("ranks_spike.json")
    local code, out = exit_of(rank_cmd(("--queries %s --spec spike:static:%s --spike-dir %s --name stub --out %s")
        :format(q(queries_file), q(spike), q(spike), q(out_file))))
    local d = G.read_json(out_file)
    check("rank with a spike model exits 0 and ranks every query", code == 0 and d and d.system == "stub" and d.queries == 12, out)
    check("a spike model that does not load: exit 1", exit_of(rank_cmd(("--queries %s --spec spike:bert:%s --spike-dir %s --name b --out %s")
        :format(q(queries_file), q(spike), q(spike), q(out_file)))) == 1)
    check("no spike code in --spike-dir: exit 1", exit_of(rank_cmd(("--queries %s --spec spike:static:%s --spike-dir %s --name s --out %s")
        :format(q(queries_file), q(spike), q(path("nowhere")), q(out_file)))) == 1)
    local bcode, bout = exit_of(rank_cmd(("--queries %s --spec spike:static:%s --spike-dir %s --name boom --out %s")
        :format(q(queries_file), q(spike .. "/boom"), q(spike), q(out_file))))
    check("an error mid-run after scratch.db exists: exit 1 with the encode error and scratch is still deleted",
        bcode == 1 and bout:find("encode exploded", 1, true) ~= nil and scratch_left() == "", bout .. " | " .. scratch_left())
    check("nothing is left behind", scratch_left() == "", scratch_left())
    os.execute("rm -rf " .. q(spike)); os.remove(out_file)
end)

section("rank: the static embedder, as a project runs it and without its token cut", function()
    local model = H.static_model(path("static_model"))
    local res, code, why = R.rank({ db = real_db, queries = queries_file, spec = "static:" .. model, name = "st",
        out = path("st.json") })
    local cfg = require("luamemo").config
    check("static:<folder>: ranked with luamemo's static embedder at the model's size", res ~= nil
        and cfg.embedder_local == "static" and cfg.static_model == model and cfg.embed_dim == H.STATIC.DIM,
        tostring(why) .. " " .. tostring(cfg.embedder_local))
    res, code, why = R.rank({ db = real_db, queries = queries_file, spec = "static:" .. model .. ":nocap", name = "stn",
        out = path("stn.json") })
    cfg = require("luamemo").config
    check("static:<folder>:nocap: ranked with the model put in the gguf_ffi slot (no setting names it), at its size",
        res ~= nil and cfg.embedder_local == "gguf_ffi" and cfg.embed_dim == H.STATIC.DIM, tostring(why))
    package.preload["luamemo.embedders.gguf_ffi"], package.loaded["luamemo.embedders.gguf_ffi"] = nil, nil
    res, code, why = R.rank({ db = real_db, queries = queries_file, spec = "static:" .. model .. "/nowhere", name = "x",
        out = path("x.json") })
    check("static:<a folder that isn't there>: nil, exit 1, the reason; no rankings written", res == nil and code == 1
        and tostring(why):find("doesn't load", 1, true) ~= nil and tostring(why):find("is not a folder", 1, true) ~= nil
        and not io.open(path("x.json")), why)
    require("luamemo.embedders.static").reset()
    for _, f in ipairs({ "st.json", "stn.json" }) do os.remove(path(f)) end
    os.execute("rm -rf " .. q(model))
end)

section("rank: a ranking run leaves no trace in the usage log", function()
    -- With the usage log ON (the owner's setup), the run's searches are system searches: nothing is logged. One memory
    -- is made core for the run (tier 3, importance 1.0, like a directive): each memory keeps its tier in the copy, so
    -- the core rule is measured on the tiers real searches see.
    local src = require("luamemo.db").open(real_db)
    assert(src.run("UPDATE lm_memories SET tier = 3, importance = 1.0 WHERE scope = 'repo:fx' AND title = ?", TOPICS[1][1]))
    src.close()
    local rr = R.rank({ db = real_db, queries = queries_file, spec = "hash", name = "t", out = path("t.json"),
        setup = { feedback_enabled = true }, keep_scratch = true })
    src = require("luamemo.db").open(real_db)
    src.run("UPDATE lm_memories SET tier = 1, importance = 2 WHERE scope = 'repo:fx' AND title = ?", TOPICS[1][1])
    src.close()
    check("in-process rank with the usage log on succeeds and keeps its scratch database when asked", rr ~= nil and rr.scratch ~= nil)
    if rr and rr.scratch then
        local h = require("luamemo.db").open(rr.scratch, { readonly = true })
        local logged = h.first("SELECT count(*) AS n FROM lm_retrieval_feedback")
        local copied = h.first("SELECT count(*) AS n FROM lm_memories WHERE scope = 'golden'")
        local tier = h.first("SELECT tier FROM lm_memories WHERE scope = 'golden' AND title = ?", TOPICS[1][1])
        h.close()
        check("the scratch database held the 12 copied memories", tonumber(copied.n) == 12, copied.n)
        check("a system search logs no feedback (skip_feedback)", tonumber(logged.n) == 0, logged.n)
        check("a tier-3 memory with importance 1.0 is still tier 3 in the scratch copy", tier and tonumber(tier.tier) == 3, tier and tier.tier)
        os.execute("rm -rf " .. q(rr.scratch:match("^(.*)/[^/]+$")))
    end
    os.remove(path("t.json"))
end)

-- Rankings of other systems, built here: a copy of hash, a broken one that ranks at random.
local function derived(name, fn)
    local d = G.read_json(path("hash_for_report.json"))
    local out = {}
    for qhash, ranked in pairs(d.rankings) do out[qhash] = fn(qhash, ranked) end
    return { system = name, rankings = out }
end

section("report: A against A, a broken system, the same seed, a changed memory, every label accounted for", function()
    local hash_file = path("hash_for_report.json")
    local code, out = exit_of(rank_cmd(("--queries %s --spec hash --name hash --out %s"):format(q(queries_file), q(hash_file))))
    check("ranked for the report", code == 0, out)

    local labels = {}
    for i, topic in ipairs(TOPICS) do labels[#labels + 1] = { qhash = G.query_hash(QUERIES[i]), best = sha_of_topic[topic[1]], also = {}, scope = "repo:fx" } end
    labels[#labels + 1] = { qhash = "none-1", none = true, scope = "repo:fx" }
    labels[1].source, labels[2].source, labels[3].source = "agreed", "accepted", "overridden"   -- the rest: no source = owner
    local labels_file = path("labels.jsonl")
    G.write_jsonl(labels_file, labels)

    local hash = G.read_json(hash_file)
    local twin = derived("twin", function(_, ranked) return { unpack(ranked) } end)
    local rng = G.rng(99)
    local random = derived("random", function(_, ranked) return G.shuffle(ranked, rng) end)
    local function opts(systems, extra)
        local o = { labels = labels_file, db = real_db, baseline = "hash", systems = systems, resamples = 2000, seed = 7 }
        for k, v in pairs(extra or {}) do o[k] = v end
        return o
    end
    local base = { name = "hash", rankings = hash.rankings }

    local rep = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }))
    check("12 usable queries and 1 'none'", rep and rep.usable == 12 and rep.counts.none == 1, rep and rep.usable)
    check("the report says how the labels were made (agreed unseen apart from the owner's)", rep.sources.agreed == 1
        and rep.sources.accepted == 1 and rep.sources.overridden == 1 and rep.sources.owner == 10
        and rep.text:find("made by: the owner alone 10, a proposal the owner accepted 1, a proposal the owner overrode 1, two proposals that agreed (not reviewed) 1", 1, true) ~= nil, rep.text)
    local c = rep.gates.twin.golden_mrr
    check("A against A: a difference of 0 and an interval that contains 0", c.mean == 0 and c.lo <= 0 and c.hi >= 0)
    check("A against A is not marked clear of zero", not rep.text:find("\ntwin[^\n]*%]%*"))
    check("hash finds its memory at rank 1 for every query: MRR 1, R@1 100 %", rep.data.hash.metrics.MRR == 1 and rep.data.hash.metrics["R@1"] == 1)
    check("the report counts the best answers each system found in its top 10", rep.data.hash.found == 12 and rep.data.hash.bests == 12)

    local rep2 = R.report(opts({ base, { name = "random", rankings = random.rankings } }))
    local rc = rep2.gates.random.golden_mrr
    check("a random system loses: the interval of (random − hash) is below 0", rc.mean < 0 and rc.hi < 0, ("%.3f [%.3f, %.3f]"):format(rc.mean, rc.lo, rc.hi))
    check("…and its comparison line is marked clear of zero", rep2.text:find("\nrandom[^\n]*MRR [^\n]*%]%*") ~= nil, rep2.text)
    local rep3 = R.report(opts({ base, { name = "random", rankings = random.rankings } }))
    check("the same seed gives the same report text", rep3.text == rep2.text)
    local rep4 = R.report(opts({ base, { name = "random", rankings = random.rankings } }, { seed = 8 }))
    check("another seed gives the same means", rep4.gates.random.golden_mrr.mean == rc.mean)

    -- a candidate that did not rank one query: every label is still accounted for
    local partial = derived("partial", function(_, ranked) return { unpack(ranked) } end)
    partial.rankings[G.query_hash(QUERIES[1])] = nil
    local rep5 = R.report(opts({ base, { name = "partial", rankings = partial.rankings } }))
    check("a query one candidate did not rank is counted as 'not ranked by every system'", rep5.usable == 11 and rep5.counts.unranked == 1
        and rep5.text:find("13 labelled queries: 11 usable, 1 with no good answer in the corpus, 0 whose memory changed since labelling, 1 not ranked", 1, true) ~= nil, rep5.text)

    local dup, why = R.report(opts({ base, { name = "hash", rankings = twin.rankings } }))
    check("two systems with one name are refused", dup == nil and why:find("two systems are named hash", 1, true), why)

    local gated = R.report(opts({ base, { name = "random", rankings = random.rankings } }, { gate = "G-EMB" }))
    check("the gate section lists FAIL and n/a lines", gated.text:find("G-EMB for random against hash: not passed", 1, true)
        and gated.text:find("[FAIL] golden MRR higher", 1, true) and gated.text:find("[n/a ] same-memory probe", 1, true))

    -- labels without a scope need --scope
    local bare_labels = path("bare_labels.jsonl")
    local bl = {}
    for i, l in ipairs(labels) do bl[i] = { qhash = l.qhash, best = l.best, also = l.also, none = l.none } end
    G.write_jsonl(bare_labels, bl)
    local noscope, nwhy = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { labels = bare_labels }))
    check("labels that do not record a scope: the report asks for --scope", noscope == nil and nwhy:find("give --scope", 1, true), nwhy)
    check("…and runs with it", R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { labels = bare_labels, scope = "repo:fx" })) ~= nil)

    local wrong_scope, wwhy = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { scope = "repo:other" }))
    check("report refuses a --scope that differs from the labels'", wrong_scope == nil and wwhy:find("from repo:fx, not repo:other", 1, true), wwhy)
    local mix_s_labels = path("mix_s_labels.jsonl")
    G.write_jsonl(mix_s_labels, {
        { qhash = G.query_hash(QUERIES[1]), best = sha_of_topic[TOPICS[1][1]], also = {}, scope = "repo:fx", db = real_name },
        { qhash = G.query_hash(QUERIES[2]), best = sha_of_topic[TOPICS[2][1]], also = {}, scope = "repo:other", db = real_name },
    })
    local ms1, msw1 = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { labels = mix_s_labels }))
    local ms2, msw2 = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { labels = mix_s_labels, scope = "repo:fx" }))
    check("report refuses mixed-scope labels without and with --scope",
        ms1 == nil and msw1:find("more than one scope", 1, true) and ms2 == nil and msw2:find("more than one scope", 1, true),
        tostring(msw1) .. " | " .. tostring(msw2))
    local mix_d_labels = path("mix_d_labels.jsonl")
    G.write_jsonl(mix_d_labels, {
        { qhash = G.query_hash(QUERIES[1]), best = sha_of_topic[TOPICS[1][1]], also = {}, scope = "repo:fx", db = real_name },
        { qhash = G.query_hash(QUERIES[2]), best = sha_of_topic[TOPICS[2][1]], also = {}, scope = "repo:fx", db = "other.db" },
    })
    local md1, mdw1 = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { labels = mix_d_labels }))
    local md2, mdw2 = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { labels = mix_d_labels, scope = "repo:fx" }))
    check("report refuses mixed-db labels without and with --scope",
        md1 == nil and mdw1:find("more than one database", 1, true) and md2 == nil and mdw2:find("more than one database", 1, true),
        tostring(mdw1) .. " | " .. tostring(mdw2))
    os.remove(mix_s_labels); os.remove(mix_d_labels)

    -- edit one memory in a copy of the corpus: the label for it is 'changed', and that query leaves every comparison
    local edited_db = path("edited.db")
    local code6, out6 = make_db(edited_db, function(body) return (body:gsub("Pedestrians on the zebra crossing", "Walkers on the zebra crossing")) end)
    check("a copy with one memory edited", code6 == 0, out6)
    local rep6 = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { db = edited_db }))
    check("the edited memory is counted as changed and dropped from the comparison", rep6.counts.changed == 1 and rep6.usable == 11, rep6.counts.changed)

    -- benchmark result files: a missing one is "not run", one that cannot be compared is an error and fails its line
    local res_dir = path("results")
    os.execute("mkdir -p " .. q(res_dir))
    local function result(name, body) H.write_file(res_dir .. "/" .. name, body) end
    local json = require("luamemo.json")
    local function rows_json(rows) return json.encode({ per_query = rows, overall = {} }) end
    result("locomo_hash.json", rows_json({ { query = "a", rank = 1 }, { query = "b", rank = 3 } }))
    result("locomo_twin.json", rows_json({ { query = "a", rank = 2 }, { query = "b", rank = 1 } }))
    result("convomem_hash.json", rows_json({ { query = "a", rank = 1 } }))
    result("convomem_twin.json", rows_json({ { query = "other", rank = 1 } }))
    result("perso_hash.json", rows_json({ { query = "a", rank = 1 }, { query = "b", rank = 1 } }))
    result("perso_twin.json", rows_json({ { query = "a", rank = 1 } }))
    check("both files present: a comparison", R.bench_cmp(res_dir, "locomo", "hash", "twin", "R@10", { resamples = 100 }).n == 2)
    check("a missing file: nil (not run)", R.bench_cmp(res_dir, "membench", "hash", "twin", "R@1") == nil)
    local mism = R.bench_cmp(res_dir, "convomem", "hash", "twin", "R@1")
    check("different questions: an error, not nil", mism and mism.error and mism.error:find("same questions", 1, true) ~= nil)
    local short = R.bench_cmp(res_dir, "perso", "hash", "twin", "R@1")
    check("a different number of questions: an error naming both counts", short and short.error and short.error:find("(2, 1)", 1, true) ~= nil, short and short.error)
    result("perso_twin.json", '{"overall":{}}')
    local norows = R.bench_cmp(res_dir, "perso", "hash", "twin", "R@1")
    check("a file with no per-question rows: an error", norows and norows.error and norows.error:find("no per_query", 1, true) ~= nil)
    result("perso_twin.json", "not json")
    local notjson = R.bench_cmp(res_dir, "perso", "hash", "twin", "R@1")
    check("a file that is not JSON: an error", notjson and notjson.error and notjson.error:find("not JSON", 1, true) ~= nil)
    local gated2 = R.report(opts({ base, { name = "twin", rankings = twin.rankings } }, { gate = "G-EMB", results = res_dir }))
    check("the report's gate shows a comparison that could not be made as FAIL with the error",
        gated2.text:find("[FAIL] ConvoMem R@1 not clearly worse — ERROR", 1, true) ~= nil
        and gated2.text:find("[FAIL] personalization R@1 not clearly worse — ERROR", 1, true) ~= nil, gated2.text)
    os.execute("rm -rf " .. q(res_dir))

    -- the command line
    local twin_file = path("twin.json")
    G.write_json(twin_file, twin)
    local code7, out7 = exit_of(("%s eval/golden_run.lua report --labels %s --db %s --baseline hash --resamples 500 %s %s")
        :format(LUA_BIN, q(labels_file), q(real_db), q(hash_file), q(twin_file)))
    check("the command line prints the report and exits 0", code7 == 0 and out7:find("12 usable", 1, true) and out7:find("twin", 1, true), out7)
    check("an unknown baseline fails the report (exit 1)", exit_of(("%s eval/golden_run.lua report --labels %s --db %s --baseline nope %s %s")
        :format(LUA_BIN, q(labels_file), q(real_db), q(hash_file), q(twin_file))) == 1)
    check("one rankings file is a usage error (exit 2)", exit_of(("%s eval/golden_run.lua report --labels %s --db %s --baseline hash %s")
        :format(LUA_BIN, q(labels_file), q(real_db), q(hash_file))) == 2)
    check("two files for one system name are a usage error (exit 2)", exit_of(("%s eval/golden_run.lua report --labels %s --db %s --baseline hash %s %s")
        :format(LUA_BIN, q(labels_file), q(real_db), q(hash_file), q(hash_file))) == 2)
    for _, p in ipairs({ labels_file, bare_labels, twin_file, hash_file, edited_db, edited_db .. "-wal", edited_db .. "-shm" }) do os.remove(p) end
end)

for _, p in ipairs({ real_db, real_db .. "-wal", real_db .. "-shm", queries_file, build }) do os.remove(p) end
T.finish()
