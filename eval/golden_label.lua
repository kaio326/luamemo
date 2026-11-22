-- eval/golden_label.lua — build the retrieval golden set from real searches (plan Phase 2.3), with pooling so no
-- embedder is favoured. Real text stays in the data directory (default ~/.local/share/luamemo/eval-data/golden,
-- files 0600): never in the repository. Library: eval/golden.lua. Scoring: eval/golden_run.lua.
--
--   1. luajit eval/golden_label.lua sample --db REAL.db [--scope repo:luamemo] [--n 50] [--seed 1]
--        picks queries from the logged searches (near-repeats dropped, bursts capped, short/medium/long mixed)
--        → queries.jsonl, each row with the scope and database it came from. The same seed gives the same queries.
--   2. for each system:  luajit eval/golden_run.lua rank --db REAL.db --queries DIR/queries.jsonl --spec SPEC \
--                          --name NAME --out DIR/ranks_NAME.json
--   3. luajit eval/golden_label.lua pool --db REAL.db [--scope S] [--k 10] [--seed 1] DIR/ranks_*.json
--        merges every system's top k per query → pool.jsonl (shuffled; no system names, no ranks). The corpus is read
--        from the scope the queries were sampled from (--scope checks it). The candidate numbers on the screen (and in
--        proposals) depend on --seed: pooling again with another seed renumbers every query.
--   4. luajit eval/golden_label.lua label [--limit N]
--        shows a query and its candidates; you answer with the number of the best memory, then any others that also
--        answer it ("3 1 5"), or "n" when none does. Every answer is saved at once: stop with "q", resume later.
--        Other answers: "s" skip for now, "u" undo the last answer.
--   5. luajit eval/golden_label.lua status
--        how many queries are labelled and how many remain, and how the labels were made.
--
--   With proposals (answers prepared by someone else, e.g. a model given the same blind screen):
--   luajit eval/golden_label.lua propose ANSWERS.jsonl
--        imports {"qhash", "best" (a candidate number, 0 = none), "also": [numbers], "confidence", "why"} per query,
--        numbered as in pool.jsonl → proposed.jsonl; a malformed or repeated answer is refused and listed. A proposal
--        is never a label. Each proposal (of either set) records the pool row it was made on; agree uses it.
--   luajit eval/golden_label.lua review [--limit N]
--        the label screen with the proposal shown: Enter (or typing the same answer) accepts it, a different answer
--        overrides it. Every label records how it was made: "owner" (label), "accepted" or "overridden" (review),
--        with the proposal kept beside it.
--   luajit eval/golden_label.lua propose --second ANSWERS.jsonl
--        a second, independent set of proposals (made on its own blind screen) → proposed_second.jsonl; refused when
--        more than half of its answers to queries the first set also answered equal the first set's word for word (a
--        copy, whole or in large part, is no second opinion; independent sets share only a few).
--   luajit eval/golden_label.lua agree
--        where both proposals give the same answer (the same best and the same others, or both none) and were made on
--        the pool row as it is now, it becomes the label with source "agreed": nobody reviewed it, and both proposals
--        are kept beside it. The rest wait for review, which shows the second proposal too ("Second:") where both
--        exist; accepting and overriding refer to the first. A row with nothing to choose from needs the pool built
--        again.
--
--   --dir DIR  the data directory (tests use it).      Output: DIR/retrieval.jsonl, one line per labelled query.
--   Exit: 0 done · 1 a step failed · 2 usage.

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local G = require("eval.golden")
local util = require("luamemo.util")

local M = {}
local USAGE, FAIL = 2, 1

local function paths(dir)
    return { queries = dir .. "/queries.jsonl", pool = dir .. "/pool.jsonl", labels = dir .. "/retrieval.jsonl",
        proposed = dir .. "/proposed.jsonl", second = dir .. "/proposed_second.jsonl" }
end

local function basename(path) return path and path:match("([^/]+)$") or nil end

-- ---------------------------------------------------------------------------
-- sample
-- ---------------------------------------------------------------------------
function M.sample(o)
    local searches = G.load_searches(o.db, o.scope)
    if #searches == 0 then return nil, "no logged searches in scope " .. o.scope end
    local picked = G.sample_queries(searches, o.n, o.seed)
    local rows = {}
    for _, p in ipairs(picked) do
        rows[#rows + 1] = { qhash = p.qhash, query = p.query, scope = o.scope, db = basename(o.db), created_at = p.created_at, words = p.words }
    end
    G.write_jsonl(paths(o.dir).queries, rows)
    return { logged = #searches, picked = #rows }
end

-- ---------------------------------------------------------------------------
-- pool
-- ---------------------------------------------------------------------------
function M.pool(o)
    local queries = G.read_jsonl(paths(o.dir).queries)
    if #queries == 0 then return nil, "no queries: run sample first" end
    local scope, perr = G.check_provenance(queries, { scope = o.scope, db = o.db })
    if not scope then return nil, perr end
    local by_hash = {}
    for _, q in ipairs(queries) do by_hash[q.qhash] = q end
    local by_sha = {}
    for _, m in ipairs(G.load_corpus(o.db, scope)) do by_sha[m.sha] = m end

    local list, err = G.read_rankings_files(o.files)
    if not list then return nil, err end
    if #list == 0 then return nil, "give at least one rankings file" end
    local systems = {}
    for _, s in ipairs(list) do systems[s.name] = s.rankings end

    local rows, dropped, unique = {}, 0, {}
    for _, p in ipairs(G.pool(systems, o.k, o.seed)) do
        local q = by_hash[p.qhash]
        if q then
            local entries = {}
            for _, e in ipairs(p.entries) do
                local m = by_sha[e.sha]
                if m then
                    entries[#entries + 1] = { sha = e.sha, title = m.title, head = m.body:sub(1, 200), found = e.found }
                    -- (a candidate only one system found: a pool every system agrees on proves little)
                    if #e.found == 1 then unique[e.found[1]] = (unique[e.found[1]] or 0) + 1 end
                else dropped = dropped + 1 end                          -- a memory edited since it was ranked
            end
            rows[#rows + 1] = { qhash = p.qhash, query = q.query, entries = entries }
        end
    end
    G.write_jsonl(paths(o.dir).pool, rows)
    return { queries = #rows, systems = #list, dropped = dropped, unique = unique }
end

-- ---------------------------------------------------------------------------
-- Answers: parsing, proposals, the label screen
-- ---------------------------------------------------------------------------
local function is_index(v, n) return type(v) == "number" and v == math.floor(v) and v >= 1 and v <= n end

--- An answer to a question with `n` candidates (s / u / q are the session's) → { best, also } | { none = true }
--- | nil, why.
function M.parse_answer(text, n)
    text = util.trim(text):lower()
    if text == "n" or text == "none" or text == "0" then return { none = true } end
    local nums, seen = {}, {}
    for tok in text:gmatch("%S+") do
        local v = tonumber(tok)
        if not is_index(v, n) then return nil, ("'%s' is not a candidate number from 1 to %d"):format(tok, n) end
        if seen[v] then return nil, ("%d is listed twice"):format(v) end
        seen[v] = true; nums[#nums + 1] = v
    end
    if #nums == 0 then return nil, "answer with a number, \"n\" for none, s, u or q" end
    return { best = nums[1], also = { unpack(nums, 2) } }
end

--- A proposal from an answers file, checked against its pool row → { best = sha | nil, none, also = { sha… },
--- confidence, why } | nil, why
local function check_proposal(a, row)
    local n, best, also = #row.entries, tonumber(a.best), a.also or {}
    if not (best == 0 or is_index(best, n)) then return nil, "best is not 0 or a candidate number" end
    if type(also) ~= "table" then return nil, "also is not a list" end
    local seen, out = { [best] = true }, {}
    for _, k in ipairs(also) do
        if not is_index(k, n) or seen[k] then return nil, "also holds a bad or repeated number" end
        seen[k] = true; out[#out + 1] = row.entries[k].sha
    end
    if best == 0 and #out > 0 then return nil, "no best answer but other answers" end
    return { none = best == 0, best = best > 0 and row.entries[best].sha or nil, also = out,
        confidence = a.confidence, why = a.why }
end

-- What a pool row offered when it was answered: the sha256 of its candidates' shas, sorted (pooling again with another
-- seed renumbers the screen but keeps this; pooling other systems or another --k changes it)
local function row_signature(row)
    local shas = {}
    for k, e in ipairs(row.entries) do shas[k] = e.sha end
    table.sort(shas)
    return G.sha(table.concat(shas, "\n"))
end

function M.propose(o)
    local p = paths(o.dir)
    local pool = G.read_jsonl(p.pool)
    if #pool == 0 then return nil, "no pool: run sample, then rank, then pool" end
    return G.import_proposals(o.files[1], pool, "qhash", o.second and p.second or p.proposed, check_proposal,
        { signature = row_signature, first_path = o.second and p.proposed or nil })
end

-- A label's answer as shas: { none } or { best = sha, also = { sha… } }
local function as_shas(answer, row)
    if answer.none then return { none = true, also = {} } end
    local also = {}
    for _, k in ipairs(answer.also) do also[#also + 1] = row.entries[k].sha end
    return { none = false, best = row.entries[answer.best].sha, also = also }
end

local function same_answer(a, prop)
    if a.none or prop.none then return (a.none and prop.none) and true or false end
    if a.best ~= prop.best or #a.also ~= #prop.also then return false end
    local set = {}
    for _, s in ipairs(prop.also) do set[s] = true end
    for _, s in ipairs(a.also) do if not set[s] then return false end end
    return true
end

-- The label screen of this set (G.label_session's spec), shared by label / review and agree → spec | nil, why
local function screen_spec(dir)
    local p = paths(dir)
    local pool = G.read_jsonl(p.pool)
    if #pool == 0 then return nil, "no pool: run sample, then rank, then pool" end
    local from = {}                                                  -- each query's scope and database, from sampling
    for _, q in ipairs(G.read_jsonl(p.queries)) do from[q.qhash] = q end
    local function number_of(row, sha)
        for k, e in ipairs(row.entries) do if e.sha == sha then return tostring(k) end end
        return "?"
    end
    return {
        items = pool, key = "qhash", labels_path = p.labels, proposed_path = p.proposed, second_path = p.second,
        signature = row_signature,
        prompt = "best [, also…] | n none",
        show = function(row, say)
            say("Query: " .. row.query)
            for k, e in ipairs(row.entries) do
                say(("  %2d. %s\n      %s"):format(k, e.title ~= "" and e.title or "(no title)", (e.head or ""):gsub("%s+", " ")))
            end
        end,
        empty = function(row) return #row.entries == 0 end,
        describe = function(prop, row)
            if prop.none then return "none of them" end
            local others = {}
            for _, sha in ipairs(prop.also) do others[#others + 1] = number_of(row, sha) end
            return number_of(row, prop.best) .. (#others > 0 and (" (also " .. table.concat(others, ", ") .. ")") or "")
        end,
        parse = function(text, row)
            local a, why = M.parse_answer(text, #row.entries)
            if not a then return nil, why end
            return as_shas(a, row)
        end,
        from_proposal = function(prop) return { none = prop.none and true or false, best = prop.best, also = { unpack(prop.also) } } end,
        same = same_answer,
        record = function(row, a)
            local q = from[row.qhash] or {}
            return { query = row.query, db = q.db, scope = q.scope, pool = #row.entries, none = a.none,
                best = (not a.none) and a.best or nil, also = a.also }
        end,
        summary = function(prop) return { best = prop.best, also = prop.also, none = prop.none, confidence = prop.confidence } end,
    }
end

function M.label(o)
    local spec, err = screen_spec(o.dir)
    if not spec then return nil, err end
    return G.label_session(o, spec)
end

--- Where the first and the second proposals give the same answer (the same best, the same others, or both none) on
--- the pool row as it is now, that answer becomes the label (source "agreed"). The ones that differ, lack a proposal or
--- were made on an older pool row are left for review; a row with nothing to choose from needs the pool built again.
--- → G.agree's result | nil, why
function M.agree(o)
    local spec, err = screen_spec(o.dir)
    if not spec then return nil, err end
    return G.agree(spec)
end

function M.status(o)
    local p = paths(o.dir)
    local queries, pool, labels = G.read_jsonl(p.queries), G.read_jsonl(p.pool), G.read_jsonl(p.labels)
    local in_pool, labelled, none = {}, 0, 0
    for _, r in ipairs(pool) do in_pool[r.qhash] = true end
    for _, l in ipairs(labels) do
        if in_pool[l.qhash] then labelled = labelled + 1; if l.none then none = none + 1 end end
    end
    return { sampled = #queries, pooled = #pool, labelled = labelled, none = none, remaining = #pool - labelled,
        stale = #labels - labelled, proposed = #G.read_jsonl(p.proposed), second = #G.read_jsonl(p.second),
        sources = G.sources(labels) }
end

-- ---------------------------------------------------------------------------
-- Command line
-- ---------------------------------------------------------------------------
local COMMANDS = { sample = true, pool = true, label = true, review = true, propose = true, agree = true, status = true }

function M.parse_args(argv)
    local cmd = argv[1]
    if not COMMANDS[cmd] then return nil, "the first argument is sample, pool, label, review, propose, agree or status" end
    local o = { cmd = cmd, n = 50, seed = 1, k = 10, files = {} }
    local i = 2
    local function value() i = i + 1; return argv[i] end
    while argv[i] do
        local a = argv[i]
        if a == "--db" then o.db = value()
        elseif a == "--scope" then o.scope = value()
        elseif a == "--n" then o.n = tonumber(value() or "")
        elseif a == "--seed" then o.seed = tonumber(value() or "")
        elseif a == "--k" then o.k = tonumber(value() or "")
        elseif a == "--limit" then o.limit = tonumber(value() or "")
        elseif a == "--dir" then o.dir = value()
        elseif a == "--second" and cmd == "propose" then o.second = true
        elseif a:sub(1, 2) == "--" then return nil, "unknown argument: " .. a
        else o.files[#o.files + 1] = a end
        i = i + 1
    end
    if not (o.n and o.seed and o.k) then return nil, "--n, --seed and --k take numbers" end
    if cmd == "sample" then o.scope = o.scope or "repo:luamemo" end
    if (cmd == "sample" or cmd == "pool") and not o.db then return nil, cmd .. " needs --db" end
    if cmd == "pool" and #o.files == 0 then return nil, "pool needs the rankings files (ranks_*.json)" end
    if cmd == "propose" and #o.files ~= 1 then return nil, "propose needs one answers file" end
    return o
end

function M.main(argv)
    io.stdout:setvbuf("line"); io.stderr:setvbuf("line")
    local o, err = M.parse_args(argv)
    if not o then io.stderr:write("golden_label: " .. err .. "\n"); return USAGE end
    o.dir = o.dir or G.data_dir("golden")
    util.private_dir(o.dir)
    o.out, o.input = io.stdout, io.stdin
    local res, e
    if o.cmd == "sample" then
        res, e = M.sample(o)
        if res then print(("%d logged searches -> %d queries in %s"):format(res.logged, res.picked, paths(o.dir).queries)) end
    elseif o.cmd == "pool" then
        res, e = M.pool(o)
        if res then
            print(("%d queries pooled from %d systems into %s (%d candidates dropped: memory changed)"):format(res.queries, res.systems, paths(o.dir).pool, res.dropped))
            local names = {}
            for name in pairs(res.unique) do names[#names + 1] = name end
            table.sort(names)
            for _, name in ipairs(names) do print(("  %-18s found %d candidates no other system did"):format(name, res.unique[name])) end
        end
    elseif o.cmd == "propose" then
        res, e = M.propose(o)
        if res then
            print(("%d proposals imported into %s; %d queries without one; %d answers refused"):format(res.imported,
                res.path, res.missing, #res.invalid))
            for _, why in ipairs(res.invalid) do print("  refused " .. why) end
        end
    elseif o.cmd == "agree" then
        res, e = M.agree(o)
        if res then print(G.agree_summary(res)) end
    elseif o.cmd == "label" or o.cmd == "review" then
        o.review = o.cmd == "review"
        res, e = M.label(o)
        if res then print(("\nlabelled %d now; %d in total, %d to go. Rerun to resume."):format(res.labelled_now, res.total, res.remaining)) end
    else
        local s = M.status(o)
        print(("sampled %d, pooled %d, labelled %d (%d with no good answer), %d to go"):format(s.sampled, s.pooled, s.labelled, s.none, s.remaining))
        print(("labels %s; %d proposals on file, %d second proposals"):format(G.describe_sources(s.sources, "you"), s.proposed, s.second))
        if s.stale > 0 then print(("  (%d labels belong to queries no longer in the pool)"):format(s.stale)) end
        return 0
    end
    if not res then io.stderr:write("golden_label: " .. tostring(e) .. "\n"); return FAIL end
    return 0
end

-- Run as a script (not when a test requires it).
if arg and arg[0] and (arg[0] == "golden_label.lua" or arg[0]:match("[/\\]golden_label%.lua$")) then os.exit(M.main(arg)) end
return M
