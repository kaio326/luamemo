-- eval/golden_run.lua — rank the real corpus with one embedder, and report systems against a baseline with the
-- statistics a small set can bear (plan Phase 2.5). Library: eval/golden.lua. Labelling: eval/golden_label.lua.
--
--   luajit eval/golden_run.lua rank --db REAL.db --queries FILE --spec SPEC --name NAME --out FILE [--k 20]
--                                   [--scope S] [--spike-dir DIR] [--set MEMO_NAME=VALUE …]
--       --set gives the run one SEARCH setting (repeatable; checked as `memo config set` checks it, and recorded in
--       the rankings file, credentials masked; the run's own database and embedder always win): the run configures
--       luamemo itself, so settings in the environment or a .luamemorc do NOT reach it. Copies the memories (with their importance and tier) of the scope the queries were sampled from (read-only; --scope checks it, or supplies it
--       when queries record none) into a fresh scratch database of its own (in a 0700 directory under the data
--       directory, deleted when the run ends, so the real database is never written to and no copy of the memories is
--       left behind), with the embedder named by SPEC. Every query then goes through luamemo's real search
--       (skip_temporal, skip_observations, skip_feedback: a system search that isolates the embedder), and for each
--       query the top k memories (default 20; pool defaults to top 10, report cuts R@k, miss and best-found off at 10
--       while MRR uses all k ranks) are written in rank order by their sha. SPEC:
--         hash                                 the zero-config embedder
--         gguf:PATH:DIM[:auto|none]            a GGUF model through luamemo's own embedder (prompts: default none)
--         static:DIR[:nocap]                   a Model2Vec folder (or a model luamemo lists, installed) through
--                                              luamemo's static embedder, as a project runs it (MEMO_EMBEDDER=static,
--                                              Model2Vec's 512-token cut); nocap: every token (an experiment)
--         spike:static:DIR | spike:bert:DIR[:chunk]    the spike's Lua models; --spike-dir (default $GOLDEN_SPIKE_DIR,
--                                              else .) holds its code, SPIKE_DIR names the directory of its kernels
--   luajit eval/golden_run.lua report --labels FILE --db REAL.db --baseline NAME BASELINE_RANKS.json RANKS.json […]
--       [--scope S] [--results DIR] [--gate G-EMB|G-RR] [--resamples N] [--seed N]
--       Scores every system's rankings against the owner's labels: R@1/3/5/10, MRR and miss rate, the paired
--       difference with its 95 % interval against the baseline (computed only over the queries every system
--       answered), how many of the owner's best answers each system found in its top 10, and the gate lines. The
--       scope is the one the labels record (--scope checks it, or supplies it when labels record none). --results DIR
--       holds LoCoMo / ConvoMem / personalization result files named locomo_NAME.json, convomem_NAME.json and
--       perso_NAME.json (the runners' --out) for the benchmark lines of a gate; a missing file is "not run", a
--       mismatched one fails its line.
--
-- Exit: 0 done · 1 a step failed · 2 usage.

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local G = require("eval.golden")
local lib = require("eval.lib")
local util = require("luamemo.util")

local M = {}
local USAGE, FAIL = 2, 1

-- ---------------------------------------------------------------------------
-- rank
-- ---------------------------------------------------------------------------
--- The SPEC grammar (eval/lib.lua, shared with eval/nn/sentiment_head.lua) → { kind, … } or nil, why.
M.parse_spec = lib.parse_spec

--- Put a model that luamemo's settings can't name yet behind luamemo's gguf_ffi slot (no change to the repo): `embed`
--- turns text into a vector, `dim` is its size. → dim
local function inject(embed, dim)
    package.preload["luamemo.embedders.gguf_ffi"] = function()
        return {
            embed = function(text) return embed(text or "") end,
            dim = function() return dim end,
            reset = function() end,
            selftest = function() return true end,
        }
    end
    return dim
end

--- An injected model's place in setup (the gguf_ffi slot, at its own size) → setup | nil, why.
local function injected(setup, dim, err)
    if not dim then return nil, err end
    setup.embedder_local, setup.embed_dim, setup.embedder_model = "gguf_ffi", dim, "unused"
    return setup
end

--- A spike model, as the spike's injector does. The model is built once, here; a failure stops the run before
--- anything is written.
local function inject_spike(parsed, spike_dir)
    package.path = spike_dir .. "/?.lua;" .. package.path
    local ok, spk = pcall(require, "spk")
    if not ok then return nil, "cannot load the spike's code from " .. spike_dir .. ": " .. tostring(spk) end
    local built, model = pcall(function()
        return parsed.model == "static" and spk.static(parsed.dir) or spk.bert(parsed.dir, { kernel = "so" })
    end)
    if not built then return nil, "the spike model did not load: " .. tostring(model) end
    return inject(function(text)
        if parsed.chunk and model.encode_chunked then return model.encode_chunked(text) end
        return model.encode(text)
    end, model.dim)
end

--- luamemo.embedders.static without its token cut (plan Phase 5.3's experiment: no setting names that).
local function inject_static_nocap(parsed)
    local model, err = require("luamemo.embedders.static").load(parsed.dir, { max_tokens = 0 })
    if not model then return nil, err end
    return inject(function(text)
        local v, cut = model:embed(text)
        if not v then return nil, cut end
        return v, nil, cut
    end, model.dim)
end

--- A fresh, private place for the scratch database: <data dir>/eval-data/scratch/rank-<unique> (0700).
local function scratch_dir()
    local base = G.data_dir("scratch")
    local dir = ("%s/rank-%s"):format(base, G.sha(("%d|%.6f|%s"):format(os.time(), os.clock(), tostring({}))):sub(1, 12))
    util.private_dir(dir)
    return dir
end

local function remove_scratch(dir, db_path)
    pcall(function() require("luamemo.db").reset() end)                 -- close the connection before the file goes
    for _, f in ipairs({ db_path, db_path .. "-wal", db_path .. "-shm", db_path .. ".maintenance.lock", db_path .. ".maintenance.log",
        db_path .. ".index.lock" }) do
        os.remove(f)
    end
    os.remove(dir)
end

--- opts: db, queries, spec, name, out, k, scope (checks recorded scope, or supplies it when none is recorded),
--- spike_dir; setup (search settings for the run, from --set: applied before the run's own database and embedder);
--- keep_scratch (tests: keep the scratch database and return its path as .scratch).
--- → the rankings table | nil, exit code, why
function M.rank(opts)
    local parsed, perr = M.parse_spec(opts.spec)
    if not parsed then return nil, USAGE, perr end
    local okq, queries = pcall(G.read_jsonl, opts.queries)
    if not okq then return nil, USAGE, tostring(queries) end
    if #queries == 0 then return nil, USAGE, "no queries in " .. tostring(opts.queries) end
    local scope, cerr = G.check_provenance(queries, { scope = opts.scope, db = opts.db, allow_missing = true })
    if not scope then return nil, USAGE, cerr end
    local corpus = G.load_corpus(opts.db, scope)
    if #corpus == 0 then return nil, FAIL, "no memories in scope " .. scope .. " of " .. opts.db end

    local dir = scratch_dir()
    local scratch = dir .. "/scratch.db"
    -- the run's settings (--set) first, then the run's own: its scratch database and the SPEC's embedder always win
    local setup = {}
    for k, v in pairs(opts.setup or {}) do setup[k] = v end
    setup.db, setup.skip_embed_probe, setup.embed_prompts = scratch, true, "none"
    local placed, err
    if parsed.kind == "spike" then
        placed, err = injected(setup, inject_spike(parsed, opts.spike_dir or os.getenv("GOLDEN_SPIKE_DIR") or "."))
    elseif parsed.kind == "static" and parsed.nocap then
        placed, err = injected(setup, inject_static_nocap(parsed))
    else   -- hash, gguf, static: luamemo's own embedders, as a project runs them
        placed, err = lib.spec_setup(parsed, setup)
    end
    if not placed then remove_scratch(dir, scratch); return nil, FAIL, err end

    local k = opts.k or 20
    local ok, out, why = pcall(function()
        local memory = require("luamemo")
        memory.setup(setup)
        local batch = {}
        for _, m in ipairs(corpus) do
            batch[#batch + 1] = { scope = "golden", kind = m.kind, title = m.title, body = m.body, importance = m.importance, tier = m.tier,
                metadata = { item_sha = m.sha } }
        end
        local t0 = os.clock()
        local res, werr = memory.store.write_many(batch, { dedup_strategy = "append" })
        if not res then return nil, "writing the scratch corpus failed: " .. tostring(werr) end
        for _, x in ipairs(res) do if x.error then return nil, "a memory was not written: " .. tostring(x.error) end end
        local embed_s = os.clock() - t0

        local json = require("luamemo.json")
        local function sha_of(row)
            local md = row.metadata
            if type(md) == "string" then md = json.decode(md) end
            return type(md) == "table" and md.item_sha or nil
        end
        local rankings = {}
        for _, q in ipairs(queries) do
            local hits = memory.store.search({ query = q.query, scope = "golden", limit = k,
                skip_temporal = true, skip_observations = true, skip_feedback = true })
            if not hits then return nil, "a search failed for one query" end
            local ranked = {}
            for _, h in ipairs(hits) do ranked[#ranked + 1] = sha_of(h) end
            rankings[q.qhash or G.query_hash(q.query)] = ranked
        end
        return { system = opts.name, spec = opts.spec, scope = scope, k = k, corpus = #corpus, queries = #queries,
            prompts = setup.embed_prompts, settings = opts.set, corpus_cpu_seconds = embed_s, rankings = rankings }
    end)
    if opts.keep_scratch then
        pcall(function() require("luamemo.db").reset() end)
    else
        remove_scratch(dir, scratch)
    end
    if not ok then return nil, FAIL, tostring(out) end
    if not out then return nil, FAIL, why end
    G.write_json(opts.out, out)
    if opts.keep_scratch then out.scratch = scratch end
    return out
end

-- ---------------------------------------------------------------------------
-- report
-- ---------------------------------------------------------------------------
local function pct(x) return ("%5.1f"):format(x * 100) end

--- The comparison of a candidate with the baseline over a benchmark's result files: nil only when a file is missing
--- (not run); a comparison that fails (different questions, no per-question rows) is { error = why }, which a gate
--- line reports as a failure, never as "not run".
function M.bench_cmp(results_dir, bench, base, cand, metric, o)
    if not results_dir then return nil end
    local a, b = ("%s/%s_%s.json"):format(results_dir, bench, base), ("%s/%s_%s.json"):format(results_dir, bench, cand)
    if not (util.exists(a) and util.exists(b)) then return nil end
    local c, err = G.compare_files(a, b, metric, o)
    if not c then return { error = err or "the two files could not be compared" } end
    return c
end

--- opts: labels, db, scope, baseline, systems = { { name, rankings } … }, results, gate, resamples, seed.
--- → { text, data, usable, counts, gates, sources = G.sources(labels) (how the labels were made) } | nil, why
function M.report(opts)
    local okl, labels = pcall(G.read_jsonl, opts.labels)
    if not okl then return nil, tostring(labels) end
    if #labels == 0 then return nil, "no labels in " .. tostring(opts.labels) end
    local scope, perr = G.check_provenance(labels, { scope = opts.scope, allow_missing = true, what = "labels" })
    if not scope then return nil, perr end
    local corpus_shas = {}
    for _, m in ipairs(G.load_corpus(opts.db, scope)) do corpus_shas[m.sha] = true end

    local scored, base, names = {}, nil, {}
    for _, s in ipairs(opts.systems) do
        if names[s.name] then return nil, "two systems are named " .. s.name end
        names[s.name] = true
        scored[#scored + 1] = { name = s.name, results = G.score(s.rankings, labels, corpus_shas) }
        if s.name == opts.baseline then base = scored[#scored] end
    end
    if not base then return nil, "the baseline " .. tostring(opts.baseline) .. " is not among the rankings files" end

    -- Each label once: "none" and "changed" depend on the label and the corpus alone; "unranked" when ANY system did
    -- not rank the query; usable otherwise. So usable + none + changed + unranked = labelled.
    local usable, counts = {}, { none = 0, changed = 0, unranked = 0 }
    for i = 1, #labels do
        local status = base.results[i].status
        if status ~= "none" and status ~= "changed" then
            status = "ok"
            for _, s in ipairs(scored) do if s.results[i].status == "unranked" then status = "unranked" end end
        end
        if status == "ok" then usable[#usable + 1] = i else counts[status] = counts[status] + 1 end
    end

    local boot = { resamples = opts.resamples, seed = opts.seed }
    local out = {}
    local function say(fmt, ...) out[#out + 1] = fmt:format(...) end
    say("%d labelled queries: %d usable, %d with no good answer in the corpus, %d whose memory changed since labelling, %d not ranked by every system",
        #labels, #usable, counts.none, counts.changed, counts.unranked)
    -- how the labels were made: a proposal the owner accepted, or two that agreed unseen, is weaker evidence
    local src = G.sources(labels)
    say("  %s", G.describe_sources(src, "the owner"))
    say("")
    say("%-18s %5s %6s %6s %6s %6s %7s %7s   %s", "system", "n", "R@1", "R@3", "R@5", "R@10", "MRR", "miss", "best answer in top 10 (strict, of all labelled bests)")
    local data = {}
    for _, s in ipairs(scored) do
        local ranks = {}
        for _, i in ipairs(usable) do ranks[#ranks + 1] = s.results[i].rank end
        local m = G.metrics(ranks)
        local bests, found = 0, 0
        for _, r in ipairs(s.results) do
            if r.status == "ok" then bests = bests + 1; if r.rank_best > 0 and r.rank_best <= 10 then found = found + 1 end end
        end
        data[s.name] = { metrics = m, ranks = ranks, found = found, bests = bests }
        say("%-18s %5d %s %s %s %s %7.3f %s   %d of %d", s.name, m.n, pct(m["R@1"]), pct(m["R@3"]), pct(m["R@5"]), pct(m["R@10"]),
            m.MRR, pct(m.miss), found, bests)
    end

    say("")
    say("Paired difference against %s over the %d usable queries (95 %% interval; * = clear of zero)", opts.baseline, #usable)
    local gates = {}
    for _, s in ipairs(scored) do
        if s.name ~= opts.baseline then
            local line = ("%-18s"):format(s.name)
            local cmp = {}
            for _, metric in ipairs({ "R@1", "R@10", "MRR" }) do
                local c = G.compare(data[opts.baseline].ranks, data[s.name].ranks, metric, boot)
                cmp[metric] = c
                local scale = metric == "MRR" and 1 or 100
                local clear = (c.lo > 0 or c.hi < 0) and "*" or " "
                line = line .. ("  %s %+.3f [%+.3f, %+.3f]%s"):format(metric, c.mean * scale, c.lo * scale, c.hi * scale, clear)
            end
            say("%s", line)
            gates[s.name] = { golden_mrr = cmp.MRR,
                locomo_r10 = M.bench_cmp(opts.results, "locomo", opts.baseline, s.name, "R@10", boot),
                convomem_r1 = M.bench_cmp(opts.results, "convomem", opts.baseline, s.name, "R@1", boot),
                perso_r1 = M.bench_cmp(opts.results, "perso", opts.baseline, s.name, "R@1", boot) }
        end
    end
    if opts.gate then
        for _, s in ipairs(scored) do
            if s.name ~= opts.baseline then
                local lines, all = G.gate(opts.gate, gates[s.name])
                say("")
                say("%s for %s against %s: %s", opts.gate, s.name, opts.baseline, all and "PASS" or "not passed")
                for _, l in ipairs(lines) do
                    say("  [%s] %s — %s", l.pass == true and "PASS" or (l.pass == false and "FAIL" or "n/a "), l.line, l.detail)
                end
            end
        end
    end
    return { text = table.concat(out, "\n"), data = data, usable = #usable, counts = counts, gates = gates, sources = src }
end

-- ---------------------------------------------------------------------------
-- Command line
-- ---------------------------------------------------------------------------
-- One --set MEMO_NAME=VALUE: a SEARCH setting (the ranking run configures luamemo itself, so a setting in the
-- environment or a .luamemorc never reaches it; only how search ranks may change — never where data lives or what is
-- loaded), checked as `memo config set` checks it → config key, value, the text recorded (credentials masked) |
-- nil, why
local function parse_set(pair)
    local settings = require("luamemo.settings")
    local name, text = pair:match("^([%w_]+)=(.*)$")
    if not name then return nil, "--set wants MEMO_NAME=VALUE, not " .. pair end
    local e, v = settings.check_assignment(name, text)
    if not e then return nil, "--set: " .. tostring(v) end
    if e.group ~= "search" or not e.key then
        return nil, ("--set takes a search setting (memo config list shows the group); %s is not one"):format(e.env)
    end
    return e.key, v, e.env .. "=" .. tostring(settings.show(e, v))
end

function M.parse_args(argv)
    local cmd = argv[1]
    if cmd ~= "rank" and cmd ~= "report" then return nil, "the first argument is rank or report" end
    local o = { cmd = cmd, files = {} }
    local i = 2
    local function value() i = i + 1; return argv[i] end
    while argv[i] do
        local a = argv[i]
        if a == "--db" then o.db = value()
        elseif a == "--scope" then o.scope = value()
        elseif a == "--queries" then o.queries = value()
        elseif a == "--spec" then o.spec = value()
        elseif a == "--name" then o.name = value()
        elseif a == "--out" then o.out = value()
        elseif a == "--k" then o.k = tonumber(value() or "")
            if not o.k or o.k < 1 or o.k ~= math.floor(o.k) then return nil, "--k wants a whole number of results, 1 or more" end
        elseif a == "--spike-dir" then o.spike_dir = value()
        elseif a == "--labels" then o.labels = value()
        elseif a == "--baseline" then o.baseline = value()
        elseif a == "--results" then o.results = value()
        elseif a == "--gate" then o.gate = value()
        elseif a == "--resamples" then o.resamples = tonumber(value() or "")
        elseif a == "--seed" then o.seed = tonumber(value() or "")
        elseif a == "--set" and cmd == "rank" then
            local key, v, shown = parse_set(value() or "")
            if not key then return nil, v end
            o.setup = o.setup or {}
            o.setup[key] = v
            o.set = o.set or {}
            o.set[#o.set + 1] = shown
        elseif a:sub(1, 2) == "--" then return nil, "unknown argument: " .. a
        else o.files[#o.files + 1] = a end
        i = i + 1
    end
    if cmd == "rank" then
        for _, k in ipairs({ "db", "queries", "spec", "name", "out" }) do
            if not o[k] then return nil, "rank needs --" .. k end
        end
    else
        for _, k in ipairs({ "labels", "db", "baseline" }) do
            if not o[k] then return nil, "report needs --" .. k end
        end
        if #o.files < 2 then return nil, "report needs the baseline's rankings file and at least one other" end
        if o.gate and o.gate ~= "G-EMB" and o.gate ~= "G-RR" then return nil, "--gate is G-EMB or G-RR" end
    end
    return o
end

function M.main(argv)
    io.stdout:setvbuf("line"); io.stderr:setvbuf("line")
    local o, err = M.parse_args(argv)
    if not o then io.stderr:write("golden_run: " .. err .. "\n"); return USAGE end
    if o.cmd == "rank" then
        local out, code, msg = M.rank(o)
        if not out then io.stderr:write("golden_run: " .. tostring(msg) .. "\n"); return code end
        print(("%s: %d memories, %d queries ranked (top %d) -> %s"):format(o.name, out.corpus, out.queries, out.k, o.out))
        return 0
    end
    local systems, rerr = G.read_rankings_files(o.files)
    if not systems then io.stderr:write("golden_run: " .. rerr .. "\n"); return USAGE end
    o.systems = systems
    local rep, why = M.report(o)
    if not rep then io.stderr:write("golden_run: " .. why .. "\n"); return FAIL end
    print(rep.text)
    return 0
end

-- Run as a script (not when a test requires it).
if arg and arg[0] and (arg[0] == "golden_run.lua" or arg[0]:match("[/\\]golden_run%.lua$")) then os.exit(M.main(arg)) end
return M
