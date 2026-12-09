-- eval/golden.lua — the library behind the golden sets (plan Phase 2.3–2.5): sampling real searches, pooling
-- candidates from several systems so no embedder is favoured, scoring rankings against the owner's labels, the
-- statistics a small set can bear, and the one labelling session both labelling tools run. The command lines are
-- eval/golden_label.lua (searches), eval/golden_turns.lua (owner turns) and eval/golden_run.lua (rank, report).
--
-- Real conversation and memory text lives only in the owner's data directory (see M.data_dir), never in the repo.
-- A memory is identified by the sha256 of its title and body, not by its id: ids are not stable across a rebuilt
-- corpus, and a memory that was edited or deleted since it was labelled must be noticed, not silently matched.

package.path = "./?.lua;./?/init.lua;" .. package.path
local json = require("luamemo.json")
local util = require("luamemo.util")
local sodium = require("luamemo.native.sodium")
local lib = require("eval.lib")

local M = {}

-- ---------------------------------------------------------------------------
-- Small utilities
-- ---------------------------------------------------------------------------
function M.sha(text) return util.to_hex(sodium.sha256(text)) end
--- The identity of a memory across rebuilds: the hash of what a person reads.
function M.memory_sha(title, body) return M.sha((title or "") .. "\n" .. (body or "")) end
function M.query_hash(query) return M.sha(query) end

--- Where a golden set's real text lives: $XDG_DATA_HOME/luamemo/eval-data/<name> (default "golden"; the turn set is
--- "golden-turns"), created 0700, outside the repository.
function M.data_dir(name)
    local dir = util.data_dir() .. "/eval-data/" .. (name or "golden")
    util.private_dir(dir)
    return dir
end

-- The seeded generator and shuffle every eval runner shares (eval/lib.lua).
M.rng, M.shuffle = lib.rng, lib.shuffle

--- A seed that depends on text (so a query's pool order is the same on every run).
function M.seed_from(...)
    local h = M.sha(table.concat({ ... }, "|"))
    return tonumber(h:sub(1, 8), 16)
end

--- JSON Lines; a file that does not exist yet (no labels so far) reads as empty, a corrupt line is an error.
function M.read_jsonl(path) return lib.read_jsonl(path, { missing_ok = true }) end

-- Files are created 0600 (they hold real text).
local function open_private(path, mode)
    return util.with_umask("077", io.open, path, mode)
end

function M.write_jsonl(path, rows)
    local f = assert(open_private(path, "w"))
    for _, row in ipairs(rows) do f:write(json.encode(row), "\n") end
    f:close()
end

function M.append_jsonl(path, row)
    local f = assert(open_private(path, "a"))
    f:write(json.encode(row), "\n")
    f:close()
end

function M.write_json(path, value)
    local f = assert(open_private(path, "w"))
    f:write(json.encode(value), "\n")
    f:close()
end

function M.read_json(path)
    local s = util.read_file(path)
    if not s then return nil, "cannot open " .. tostring(path) end
    local ok, v = pcall(json.decode, s)                             -- (decode raises on some bad input, returns nil on other)
    if not ok or v == nil then return nil, "not JSON: " .. tostring(path) end
    return v
end

--- Rankings files (golden_run rank's output) → { { name, rankings, k } … } in the order given, or nil, why: a file
--- that is not one, or two files for one system name (the second would silently replace the first's numbers).
function M.read_rankings_files(paths)
    local out, seen = {}, {}
    for _, path in ipairs(paths) do
        local d, err = M.read_json(path)
        if not d or type(d.system) ~= "string" or type(d.rankings) ~= "table" then
            return nil, "not a rankings file: " .. tostring(path) .. (err and (" (" .. err .. ")") or "")
        end
        if seen[d.system] then return nil, "two rankings files are named " .. d.system end
        seen[d.system] = true
        out[#out + 1] = { name = d.system, rankings = d.rankings, k = d.k }
    end
    return out
end

--- The scope and database the rows were sampled from (sample records both on every row) → scope, db basename;
--- or nil, why, kind ("conflict" | "missing") when the rows disagree or carry none.
function M.provenance(rows, what)
    what = what or "queries"
    local scope, db
    for _, r in ipairs(rows) do
        if r.scope and scope and r.scope ~= scope then
            return nil, ("the %s come from more than one scope"):format(what), "conflict"
        end
        if r.db and db and r.db ~= db then
            return nil, ("the %s come from more than one database"):format(what), "conflict"
        end
        scope, db = scope or r.scope, db or r.db
    end
    if not scope then
        return nil, ("the %s do not say which scope they were sampled from"):format(what), "missing"
    end
    return scope, db
end

--- Verify provenance against optional CLI flags. opts: { scope, db, allow_missing, what }.
--- Always refuses multi-scope / multi-db conflicts (never overridden by opts.scope).
--- Falls back to opts.scope only when no row recorded a scope and opts.allow_missing is true.
--- Checks opts.scope against recorded scope when both exist, and checks opts.db basename against recorded db
--- when opts.db is given and rows recorded a db. → scope, db | nil, why
function M.check_provenance(rows, opts)
    opts = opts or {}
    local what = opts.what or "queries"
    local scope, db, kind = M.provenance(rows, what)
    if not scope then
        if kind == "conflict" then return nil, db end
        if opts.allow_missing and opts.scope then return opts.scope, nil end
        return nil, db .. (opts.allow_missing and "; give --scope" or "")
    end
    if opts.scope and opts.scope ~= scope then
        return nil, ("the %s were sampled from %s, not %s"):format(what, scope, opts.scope)
    end
    if opts.db and db then
        local got = opts.db:match("([^/]+)$") or opts.db
        if db ~= got then
            return nil, ("the %s were sampled from %s, not %s"):format(what, db, got)
        end
    end
    return scope, db
end

-- ---------------------------------------------------------------------------
-- The real corpus and the real searches (read-only)
-- ---------------------------------------------------------------------------
--- The memories a search would see (tier >= 1) → list of { id, kind, title, body, importance, tier, sha }.
function M.load_corpus(db_path, scope)
    local dbm = require("luamemo.db")
    local src = assert(dbm.open(db_path, { readonly = true }))
    local rows = assert(src.query(
        "SELECT id, kind, title, body, importance, tier FROM lm_memories WHERE scope = ? AND tier >= 1 ORDER BY id", scope))
    src.close()
    local corpus = {}
    for _, r in ipairs(rows) do
        corpus[#corpus + 1] = { id = tonumber(r.id), kind = r.kind, title = r.title or "", body = r.body or "",
            importance = tonumber(r.importance) or 1, tier = tonumber(r.tier), sha = M.memory_sha(r.title, r.body) }
    end
    return corpus
end

--- The searches logged in a scope → list of { query, created_at (µs) }, oldest first.
function M.load_searches(db_path, scope)
    local dbm = require("luamemo.db")
    local src = assert(dbm.open(db_path, { readonly = true }))
    local rows = assert(src.query(
        "SELECT query, created_at FROM lm_retrieval_feedback WHERE scope = ? ORDER BY created_at, id", scope))
    src.close()
    local out = {}
    for _, r in ipairs(rows) do out[#out + 1] = { query = r.query, created_at = tonumber(r.created_at) } end
    return out
end

local function words(s)
    local set, n = {}, 0
    for w in s:lower():gmatch("[%w_]+") do if not set[w] then set[w] = true; n = n + 1 end end
    return set, n
end

local function jaccard(a, an, b, bn)
    if an == 0 or bn == 0 then return 0 end
    local inter = 0
    for w in pairs(a) do if b[w] then inter = inter + 1 end end
    return inter / (an + bn - inter)
end

M.NEAR_REPEAT = 0.7                                                -- word-set overlap (Jaccard) at which a query repeats another

--- Choose about `n` queries from the logged searches, deterministically for one seed:
---   * near-repeats are dropped (a word-set overlap of M.NEAR_REPEAT or more with a query already kept);
---   * a burst of searches (each within `burst_gap_s` of the one before) gives at most `max_per_burst`
---     queries, so one task does not dominate;
---   * the rest is spread evenly over short (1–3 words), medium (4–7) and long (8 or more) queries.
--- → list of { query, qhash, created_at, words }.
function M.sample_queries(searches, n, seed, opts)
    opts = opts or {}
    local burst_gap = (opts.burst_gap_s or 120) * 1e6
    local max_burst = opts.max_per_burst or 3
    local ordered = { unpack(searches) }
    table.sort(ordered, function(a, b) return a.created_at < b.created_at end)

    local kept, sets = {}, {}
    local burst_count, last_time = 0, nil
    for _, s in ipairs(ordered) do
        local q = util.trim(s.query)
        local set, count = words(q)
        if #q >= 3 and count >= 1 then
            if not last_time or s.created_at - last_time > burst_gap then burst_count = 0 end
            last_time = s.created_at
            local repeat_of
            for i = 1, #kept do
                if jaccard(set, count, sets[i][1], sets[i][2]) >= M.NEAR_REPEAT then repeat_of = i; break end
            end
            if not repeat_of and burst_count < max_burst then
                burst_count = burst_count + 1
                kept[#kept + 1] = { query = q, qhash = M.query_hash(q), created_at = s.created_at, words = count }
                sets[#kept] = { set, count }
            end
        end
    end

    local rng = M.rng(seed)
    local bins = { {}, {}, {} }
    for _, k in ipairs(kept) do
        local b = k.words <= 3 and 1 or (k.words <= 7 and 2 or 3)
        bins[b][#bins[b] + 1] = k
    end
    for b = 1, 3 do bins[b] = M.shuffle(bins[b], rng) end
    local picked, idx = {}, { 1, 1, 1 }
    while #picked < n do
        local progressed = false
        for b = 1, 3 do
            if #picked < n and bins[b][idx[b]] then
                picked[#picked + 1] = bins[b][idx[b]]; idx[b] = idx[b] + 1; progressed = true
            end
        end
        if not progressed then break end
    end
    table.sort(picked, function(a, b) return a.created_at < b.created_at end)
    return picked
end

-- ---------------------------------------------------------------------------
-- Pooling: candidates from every system, shown to the labeller without names or ranks
-- ---------------------------------------------------------------------------
--- systems: { name = rankings } where rankings = { [qhash] = { memory_sha, … } } in rank order.
--- → list of { qhash, entries = { { sha, found = { system names } } … } } with the entries shuffled by a seed made
--- from `seed` and the query, so the order never reveals which system found what and is the same on every run with
--- the same seed (a different seed renumbers every pool, and with it any proposals made against the old numbers).
function M.pool(systems, k, seed)
    local names = {}
    for name in pairs(systems) do names[#names + 1] = name end
    table.sort(names)
    local by_query, order = {}, {}
    for _, name in ipairs(names) do
        for qhash, ranked in pairs(systems[name]) do
            if not by_query[qhash] then by_query[qhash] = {}; order[#order + 1] = qhash end
            for i = 1, math.min(k, #ranked) do
                local sha = ranked[i]
                local e = by_query[qhash][sha]
                if not e then e = { sha = sha, found = {} }; by_query[qhash][sha] = e; by_query[qhash][#by_query[qhash] + 1] = e end
                e.found[#e.found + 1] = name
            end
        end
    end
    table.sort(order)
    local pools = {}
    for _, qhash in ipairs(order) do
        local entries = {}
        for _, e in ipairs(by_query[qhash]) do entries[#entries + 1] = e end
        table.sort(entries, function(a, b) return a.sha < b.sha end)       -- a stable base before the shuffle
        pools[#pools + 1] = { qhash = qhash, entries = M.shuffle(entries, M.rng(M.seed_from(seed or 0, qhash))) }
    end
    return pools
end

-- ---------------------------------------------------------------------------
-- Scoring rankings against labels
-- ---------------------------------------------------------------------------
--- label: { qhash, best = sha | nil, also = { sha… }, none = bool }. rankings: { [qhash] = { sha… } }.
--- corpus_shas: set of the shas now in the corpus. → one result per label:
---   { qhash, status = "ok" | "none" | "changed" | "unranked", rank = first acceptable answer's rank (0 = not in the list),
---     rank_best = the best answer's rank }
--- "changed": the memory the owner chose is no longer in the corpus as it was (edited or deleted): counted, not scored.
function M.score(rankings, labels, corpus_shas)
    local out = {}
    for _, label in ipairs(labels) do
        local res = { qhash = label.qhash }
        if label.none or not label.best then res.status = "none"
        else
            local accept = { [label.best] = true }
            local gone = not corpus_shas[label.best]
            for _, s in ipairs(label.also or {}) do accept[s] = true end
            local ranked = rankings[label.qhash]
            if gone then res.status = "changed"
            elseif not ranked then res.status = "unranked"
            else
                res.status = "ok"; res.rank, res.rank_best = 0, 0
                for i, sha in ipairs(ranked) do
                    if accept[sha] and res.rank == 0 then res.rank = i end
                    if sha == label.best and res.rank_best == 0 then res.rank_best = i end
                end
            end
        end
        out[#out + 1] = res
    end
    return out
end

-- ---------------------------------------------------------------------------
-- Statistics
-- ---------------------------------------------------------------------------
--- The value of one query under a metric: "MRR" → 1/rank, "R@k" → 1 when 0 < rank <= k (rank 0 = a miss). The
--- per-question form of eval/metrics.lua's definitions, which the paired bootstrap needs.
function M.value(rank, metric)
    rank = rank or 0
    if metric == "MRR" then return rank > 0 and 1 / rank or 0 end
    local k = tonumber(metric:match("^R@(%d+)$"))
    assert(k, "unknown metric " .. tostring(metric))
    return (rank > 0 and rank <= k) and 1 or 0
end

--- The usual set over ranks (0 = a miss), through eval/metrics.lua, the one definition every runner reports:
--- → { n, ["R@1"], ["R@3"], ["R@5"], ["R@10"], MRR, miss } (miss = the share not in the top 10).
function M.metrics(ranks)
    local metrics = require("eval.metrics")
    local m = metrics.new({ ks = { 1, 3, 5, 10 }, limit = 10 })
    for _, r in ipairs(ranks) do metrics.record(m, (r and r > 0) and r or nil, {}) end
    local s = metrics.summary(m)
    return { n = s.n_questions, ["R@1"] = s["recall@1"], ["R@3"] = s["recall@3"], ["R@5"] = s["recall@5"],
        ["R@10"] = s["recall@10"], MRR = s.mrr, miss = s.miss_rate }
end

--- Paired bootstrap of the mean difference (b − a), per-question values, `resamples` resamples, seeded:
--- → { mean, lo, hi, n } with the 95 % percentile interval.
function M.bootstrap(a, b, opts)
    opts = opts or {}
    assert(#a == #b, "paired samples must have the same length")
    local n = #a
    if n == 0 then return { mean = 0, lo = 0, hi = 0, n = 0 } end
    local diff, mean = {}, 0
    for i = 1, n do diff[i] = b[i] - a[i]; mean = mean + diff[i] end
    mean = mean / n
    local rng = M.rng(opts.seed or 42)
    local B = opts.resamples or 10000
    local means = {}
    for r = 1, B do
        local s = 0
        for _ = 1, n do s = s + diff[rng(n)] end
        means[r] = s / n
    end
    local lo, hi = M.interval95(means)
    return { mean = mean, lo = lo, hi = hi, n = n }
end

--- The 95 % percentile interval of resampled values (sorted here, in place) → lo, hi: every bootstrap's one rule.
function M.interval95(values)
    table.sort(values)
    local B = #values
    local function pct(p) return values[math.max(1, math.min(B, math.floor(p * B + 0.5)))] end
    return pct(0.025), pct(0.975)
end

--- Wilson score interval for k successes of n → { p, lo, hi } (95 %).
function M.wilson(k, n, z)
    z = z or 1.96
    if n == 0 then return { p = 0, lo = 0, hi = 1 } end
    local p = k / n
    local d = 1 + z * z / n
    local c = (p + z * z / (2 * n)) / d
    local h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return { p = p, lo = c - h, hi = c + h }
end

--- Ranks of two result sets for the same questions → paired comparison on a metric.
function M.compare(ranks_a, ranks_b, metric, opts)
    local a, b = {}, {}
    for i = 1, #ranks_a do a[i] = M.value(ranks_a[i], metric); b[i] = M.value(ranks_b[i], metric) end
    return M.bootstrap(a, b, opts)
end

-- ---------------------------------------------------------------------------
-- The benchmark result files (LoCoMo, ConvoMem, personalization) the runners write
-- ---------------------------------------------------------------------------
--- → ranks (0 for a miss), and keys (to check two files hold the same questions in the same order).
function M.load_result(path)
    local d, err = M.read_json(path)
    if not d then return nil, err end
    local rows = d.per_query or d.per_question
    if type(rows) ~= "table" then return nil, path .. " has no per_query / per_question rows" end
    local ranks, keys = {}, {}
    for i, x in ipairs(rows) do
        ranks[i] = tonumber(x.rank) or 0
        keys[i] = table.concat({ tostring(x.gold_id or x.query or ""), tostring(x.sample_id or x.dialogue_id or ""),
            tostring(x.qa_index or "") }, "|")
    end
    return ranks, keys, d.overall
end

--- Compare two result files on a metric → { mean, lo, hi, n } or nil, why (different questions).
function M.compare_files(base_path, cand_path, metric, opts)
    local ra, ka = M.load_result(base_path)
    if not ra then return nil, ka end
    local rb, kb = M.load_result(cand_path)
    if not rb then return nil, kb end
    if #ra ~= #rb then return nil, ("%s and %s hold different numbers of questions (%d, %d)"):format(base_path, cand_path, #ra, #rb) end
    for i = 1, #ka do if ka[i] ~= kb[i] then return nil, "the two files do not hold the same questions in the same order" end end
    return M.compare(ra, rb, metric, opts)
end

-- ---------------------------------------------------------------------------
-- The gates (plan: "Gates (D8)"), line by line
-- ---------------------------------------------------------------------------
-- (a comparison that could not be made — { error = why } — is neither better nor "not clearly worse")
local function clearly_better(c) return c ~= nil and not c.error and c.lo > 0 end
local function not_clearly_worse(c) return c ~= nil and not c.error and c.hi >= 0 end

--- inputs: { golden_mrr, locomo_r10, convomem_r1, perso_r1 } — each a comparison { mean, lo, hi } against the
--- baseline, { error = why } when it could not be made, or nil when it was not run. → list of { line, pass = true |
--- false | nil, detail }; nil = not run or not measured by this tool. The gate passes only when every line is true.
function M.gate(name, inputs)
    local function fmt(c)
        if not c then return "not run" end
        if c.error then return "ERROR: " .. tostring(c.error) end
        return ("%+.3f [%+.3f, %+.3f]"):format(c.mean, c.lo, c.hi)
    end
    -- pass is nil when the comparison was not run, false when it failed or could not be made, else the test's answer
    local function line(text, c, test)
        local pass
        if c ~= nil then pass = (not c.error and test(c)) and true or false end
        return { line = text, pass = pass, detail = fmt(c) }
    end
    local lines = {}
    if name == "G-EMB" then
        lines[#lines + 1] = line("golden MRR higher than the baseline and not clearly worse", inputs.golden_mrr,
            function(c) return c.mean > 0 and not_clearly_worse(c) end)
        local lo, cm = inputs.locomo_r10, inputs.convomem_r1
        local either
        if lo ~= nil or cm ~= nil then either = clearly_better(lo) or clearly_better(cm) end
        lines[#lines + 1] = { line = "LoCoMo R@10 or ConvoMem R@1 clearly better", pass = either,
            detail = "LoCoMo R@10 " .. fmt(lo) .. "; ConvoMem R@1 " .. fmt(cm) }
        lines[#lines + 1] = line("LoCoMo R@10 not clearly worse", lo, not_clearly_worse)
        lines[#lines + 1] = line("ConvoMem R@1 not clearly worse", cm, not_clearly_worse)
        lines[#lines + 1] = line("personalization R@1 not clearly worse", inputs.perso_r1, not_clearly_worse)
        lines[#lines + 1] = { line = "same-memory probe: true >= 95 % and false <= 1 % at one threshold", pass = nil, detail = "not measured here (plan 3.5)" }
        lines[#lines + 1] = { line = "cost on one core: ready <= 100 ms, RSS <= 64 MB, file <= 64 MB, short <= 20 ms, ~270 words <= 100 ms", pass = nil, detail = "not measured here (eval/nn_bench.lua)" }
    elseif name == "G-RR" then
        lines[#lines + 1] = line("golden MRR clearly above the base", inputs.golden_mrr, clearly_better)
        lines[#lines + 1] = line("LoCoMo R@10 not clearly worse than the base", inputs.locomo_r10, not_clearly_worse)
        lines[#lines + 1] = { line = "top-20 rerank <= 500 ms on one core", pass = nil, detail = "not measured here (eval/nn_bench.lua)" }
    else
        error("unknown gate " .. tostring(name))
    end
    local all = true
    for _, l in ipairs(lines) do if l.pass ~= true then all = false end end
    return lines, all
end

-- ---------------------------------------------------------------------------
-- Proposals and the labelling session (both golden sets)
-- ---------------------------------------------------------------------------
-- The rows of a JSON Lines file by their `key` field (a missing file is empty) → { [key] = row }
local function by_key(path, key)
    local t = {}
    for _, r in ipairs(M.read_jsonl(path)) do t[r[key]] = r end
    return t
end

-- Two values are the same (tables compared field by field, both ways); `skip` names a top-level field to leave out
local function same_value(a, b, skip)
    if type(a) ~= "table" or type(b) ~= "table" then return a == b end
    for k, v in pairs(a) do if k ~= skip and not same_value(v, b[k]) then return false end end
    for k in pairs(b) do if k ~= skip and a[k] == nil then return false end end
    return true
end

--- Answers prepared by someone else on the same blind screen → proposed file. `check(answer, item)` returns the
--- stored proposal or nil, why. opts (optional):
---   signature(item) → text     stamped on each proposal as `sig`: what the item looked like when it was answered
---                              (M.agree labels a proposal only while its item still has that signature)
---   first_path                 importing a SECOND set: refused, and nothing written, when more than half of its
---                              proposals for items the first set also answered equal the first set's word for word,
---                              reason included (a copy of the first set, whole or in large part, is no second opinion)
--- → { imported, invalid = { "id: why" … }, missing, path = proposed_path } | nil, why
function M.import_proposals(answers_path, items, key, proposed_path, check, opts)
    opts = opts or {}
    local items_by_key = {}
    for _, it in ipairs(items) do items_by_key[it[key]] = it end
    local out, invalid, seen = {}, {}, {}
    local ok, answers = pcall(M.read_jsonl, answers_path)
    if not ok then return nil, tostring(answers) end
    for _, a in ipairs(answers) do
        local id, item, rec, why = a[key], items_by_key[a[key]], nil, nil
        if not item then why = "unknown " .. key
        elseif seen[id] then why = "answered twice"
        else rec, why = check(a, item) end
        if rec then
            seen[id] = true; rec[key] = id
            if opts.signature then rec.sig = opts.signature(item) end
            out[#out + 1] = rec
        else invalid[#invalid + 1] = ("%s: %s"):format(lib.screen(tostring(id)):sub(1, 16), why) end
    end
    if opts.first_path and #out > 0 then
        -- word for word, reason included, but not the signature: a pool built again between the two imports must not
        -- hide a copy. Independent sets do share a few answers word for word (short stock reasons), so only a set that
        -- copies most of them is refused. The share is taken over the items both sets answered: only those can be
        -- copies and only those can become agreed labels, so answers to items the first set skipped cannot dilute it.
        local firsts, copied, paired = by_key(opts.first_path, key), 0, 0
        for _, rec in ipairs(out) do
            local first = firsts[rec[key]]
            if first then
                paired = paired + 1
                if same_value(rec, first, "sig") then copied = copied + 1 end
            end
        end
        if copied * 2 > paired then
            return nil, ("%d of the %d proposals for items both sets answered equal the first set's word for word: a second set must be made on its own, nothing imported"):format(copied, paired)
        end
    end
    M.write_jsonl(proposed_path, out)
    local missing = 0
    for _, it in ipairs(items) do if not seen[it[key]] then missing = missing + 1 end end
    return { imported = #out, invalid = invalid, missing = missing, path = proposed_path }
end

--- The proposals of a review: the first set (required) and the second (spec.second_path, optional)
--- → firsts, seconds ({ [key] = proposal }) | nil, why
function M.load_proposals(spec)
    local firsts = by_key(spec.proposed_path, spec.key)
    if next(firsts) == nil then return nil, "no proposals: run propose first" end
    return firsts, spec.second_path and by_key(spec.second_path, spec.key) or {}
end

-- Append one label: the screen's record of the answer, then the bookkeeping every label carries (its key, how it was
-- made, when, and the proposals it was made from)
local function save_label(spec, item, answer, source, prop, second)
    local rec = spec.record(item, answer)
    rec[spec.key], rec.source, rec.labelled_at = item[spec.key], source, os.date("!%Y-%m-%dT%H:%M:%SZ")
    if prop then rec.proposed = spec.summary(prop) end
    if second then rec.second = spec.summary(second) end
    M.append_jsonl(spec.labels_path, rec)
end

--- The answers every screen understands: s skip, u undo, q quit (and their words). → "skip" | "undo" | "quit" | nil,
--- and the answer trimmed and in lower case.
function M.parse_control(text)
    text = util.trim(text):lower()
    local control = ({ s = "skip", skip = "skip", u = "undo", undo = "undo", q = "quit", quit = "quit" })[text]
    return control, text
end

--- The labelling session both tools run: ask what is not labelled yet, one item at a time, save each answer at once.
--- o: { out, input, limit, review } ; spec:
---   items, key ("qhash" | "id"), labels_path, proposed_path
---   show(item, say)                 print the item (say screens control characters)
---   describe(prop, item) → text     a proposal in the screen's words (review only)
---   prompt                          the answers this screen takes ("best [, also…] | n none")
---   parse(text, item) → answer | nil, why          the screen's own answers (s / u / q are handled here)
---   from_proposal(prop, item) → answer             what accepting a proposal means
---   same(answer, prop) → bool                      a typed answer equal to the proposal counts as accepting it
---   record(item, answer) → table                   the label without its bookkeeping
---   summary(prop) → table                          the proposal as kept beside a label
---   empty(item) → bool                             (optional) nothing to choose from: shown, not asked
---   second_path                     (optional) a second set of proposals: review shows it too where the item also
---                                   has a first proposal, and keeps it beside the label (`second`); accepting and
---                                   overriding still refer to the first. An item with only a second proposal is
---                                   asked as one with none (its label is the owner's, nothing anchored it).
---   signature(item) → text          (optional) what the item looks like now (M.agree; see M.import_proposals)
--- Each label gets source = "owner" (no proposal), "accepted" (Enter, or the same answer typed) or "overridden"
--- (`M.agree` adds "agreed").
--- → { labelled_now, total, remaining, undone } | nil, why
function M.label_session(o, spec)
    local key = spec.key
    local function say(s) o.out:write(lib.screen(s), "\n") end
    local function show_proposal(label, p, item)
        say(("  %-9s %s  [%s]  %s"):format(label, spec.describe(p, item), tostring(p.confidence or "?"), tostring(p.why or "")))
    end
    local proposals, seconds = nil, {}
    if o.review then
        local firsts, seconds_or_why = M.load_proposals(spec)
        if not firsts then return nil, seconds_or_why end
        proposals, seconds = firsts, seconds_or_why
    end
    local items_by_key = {}
    for _, it in ipairs(spec.items) do items_by_key[it[key]] = it end
    local function remaining()
        local done, n = {}, 0
        for _, l in ipairs(M.read_jsonl(spec.labels_path)) do done[l[key]] = true end
        for _, it in ipairs(spec.items) do if not done[it[key]] then n = n + 1 end end
        return n
    end
    local done = {}
    for _, l in ipairs(M.read_jsonl(spec.labels_path)) do done[l[key]] = true end
    local todo = {}
    for _, it in ipairs(spec.items) do if not done[it[key]] then todo[#todo + 1] = it end end

    local labelled_now, undone, i = 0, false, 1
    while i <= #todo and (not o.limit or labelled_now < o.limit) do
        local item = todo[i]
        say(("\n[%d labelled, %d to go]"):format(#spec.items - remaining(), #todo - i + 1))
        spec.show(item, say)
        if spec.empty and spec.empty(item) then
            say("  (nothing to choose from: the pooled memories changed since ranking)"); i = i + 1
        else
            local prop = proposals and proposals[item[key]]
            local second = prop and seconds[item[key]]
            if prop then show_proposal("Proposed:", prop, item) end
            if second then show_proposal("Second:", second, item) end
            o.out:write(lib.screen((prop and "Enter accepts | " or "") .. spec.prompt .. " | s skip | u undo | q quit > ")); o.out:flush()
            local line = o.input:read("*l")
            if not line then break end
            local control, text = M.parse_control(line)
            local answer, why, source
            if control == "quit" then break
            elseif control == "skip" then i = i + 1                         -- asked again on the next run
            elseif control == "undo" then
                local all = M.read_jsonl(spec.labels_path)
                if #all == 0 then say("  nothing to undo")
                else
                    local removed = table.remove(all)
                    M.write_jsonl(spec.labels_path, all)
                    undone, labelled_now = true, math.max(0, labelled_now - 1)
                    if items_by_key[removed[key]] then table.insert(todo, i, items_by_key[removed[key]]) end
                    say("  undone; asking it again")
                end
            else
                if prop and text == "" then answer, source = spec.from_proposal(prop, item), "accepted"
                else
                    answer, why = spec.parse(text, item)
                    source = prop and (answer and spec.same(answer, prop) and "accepted" or "overridden") or "owner"
                end
                if not answer then say("  " .. tostring(why))
                else
                    save_label(spec, item, answer, source, prop, second)
                    labelled_now, i = labelled_now + 1, i + 1
                end
            end
        end
    end
    local left = remaining()
    return { labelled_now = labelled_now, total = #spec.items - left, remaining = left, undone = undone }
end

--- Two independent sets of proposals that give the same answer become a label nobody reviewed: source "agreed",
--- both proposals kept beside it (`proposed`, `second`). An item is looked at only when it has no label yet, a
--- proposal in both sets, something to choose from (spec.empty) and, with spec.signature, both proposals made on the
--- item as it is now (a pool built again since leaves them stale). The ones that differ, lack a proposal or are
--- stale are left for review; an item with nothing to choose from cannot be labelled at all until the pool is built
--- again (review shows it without asking). spec: the label_session spec, with second_path.
--- → { agreed, differ = { key… } (in the items' order), unpaired (a proposal missing), empty (nothing to choose
---   from), stale, labelled (already) } | nil, why
function M.agree(spec)
    local key = spec.key
    local firsts, seconds = M.load_proposals(spec)
    if not firsts then return nil, seconds end
    if next(seconds) == nil then return nil, "no second proposals: run propose --second first" end
    local done = by_key(spec.labels_path, key)
    local res = { agreed = 0, differ = {}, unpaired = 0, empty = 0, stale = 0, labelled = 0 }
    for _, item in ipairs(spec.items) do
        local id = item[key]
        local a, b = firsts[id], seconds[id]
        local sig = spec.signature and spec.signature(item)
        if done[id] then res.labelled = res.labelled + 1
        elseif spec.empty and spec.empty(item) then res.empty = res.empty + 1
        elseif not (a and b) then res.unpaired = res.unpaired + 1
        elseif sig and (a.sig ~= sig or b.sig ~= sig) then res.stale = res.stale + 1
        elseif spec.same(spec.from_proposal(b, item), a) then
            save_label(spec, item, spec.from_proposal(a, item), "agreed", a, b)
            res.agreed = res.agreed + 1
        else res.differ[#res.differ + 1] = id end
    end
    return res
end

--- What M.agree did, in one sentence for the command line.
function M.agree_summary(res)
    local empty = res.empty > 0 and ("; %d with nothing to choose from need the pool built again"):format(res.empty) or ""
    return ("%d labelled where the two proposals agree (source agreed); %d differ, %d without both proposals and %d made on an older version of the item wait for review%s; %d already labelled"):format(
        res.agreed, #res.differ, res.unpaired, res.stale, empty, res.labelled)
end

--- How a set's labels were made → { owner, accepted, overridden, agreed }.
function M.sources(labels)
    local s = { owner = 0, accepted = 0, overridden = 0, agreed = 0 }
    for _, l in ipairs(labels) do local k = l.source or "owner"; s[k] = (s[k] or 0) + 1 end
    return s
end

--- M.sources in words, for the person `who` names ("you", "the owner") → "made by: …"
function M.describe_sources(src, who)
    return ("made by: %s alone %d, a proposal %s accepted %d, a proposal %s overrode %d, two proposals that agreed (not reviewed) %d"):format(
        who, src.owner, who, src.accepted, who, src.overridden, src.agreed)
end

return M
