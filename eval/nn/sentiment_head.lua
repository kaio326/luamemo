-- eval/nn/sentiment_head.lua — the sentiment head of plan Phase 5.5 (for Phase 1's signal strength), trained and
-- measured on public rated data. Development only. It writes only under DATA ($XDG_DATA_HOME/luamemo/eval-data/
-- sentiment; a relative --out / --save / compare path is taken under DATA, any other path is refused), reads DATA
-- and, for `owner`, eval-data/golden-turns, and prints counts and scores, never a text.
--
-- The data (owner's choice 2026-12-05, luamemo 17801; PROVENANCE.md beside it): GoEmotions (Apache-2.0; raw ratings,
-- 3–5 raters a comment) and DynaSent v1.1 (CC BY 4.0; 5 raters a sentence). A text's target is how its raters split
-- over negative / neutral / positive: DynaSent "mixed" counts half negative, half positive; a GoEmotions rater's
-- emotions count by the dataset's own sentiment mapping (its "ambiguous" ones — surprise, curiosity, confusion,
-- realization — as neutral), a rater who marked the comment "very unclear" not at all.
--
--   luajit eval/nn/sentiment_head.lua prepare
--       → DATA/prepared.jsonl: id, source, split (DynaSent's own; GoEmotions by a hash of its id, 80/10/10), the
--         rater split, the gold class (DynaSent's; GoEmotions' when a class has more than half the raters)
--   luajit eval/nn/sentiment_head.lua embed NAME SPEC [--sample N]
--       → DATA/vec/NAME.f32 (+ NAME.json): every prepared text's vector through luamemo's own embedder. SPEC (eval/
--         golden_run.lua's grammar, eval/lib.lua): hash, static:DIR (a listed name or a Model2Vec folder) or
--         gguf:PATH:DIM[:auto|none]. --sample N: N training texts (seeded), every dev and test text.
--   luajit eval/nn/sentiment_head.lua run NAME [--n N] [--seed S] [--on dev|test] [--out FILE] [--save FILE]
--       → train on N training texts (default all), the temperature fitted on dev, scored on test (--on dev: for
--         choosing the training settings): accuracy against gold, macro-F1, cross-entropy against the rater split,
--         the strength (1 − P(neutral)) against the share of raters who felt something (Spearman), per source;
--         --out writes the scores (and each row's, for compare), --save writes the head
--   luajit eval/nn/sentiment_head.lua curve NAME [--sizes 10,25,…] [--seeds 5] [--out FILE]
--       → accuracy and cross-entropy at each training size, mean and range over the seeds
--   luajit eval/nn/sentiment_head.lua compare A.json B.json      (two `run --out` files of the same test rows)
--       → B's accuracy minus A's, with its 95 % paired bootstrap interval (eval/golden.lua's)
--   luajit eval/nn/sentiment_head.lua owner NAME SPEC
--       → the owner's labelled turns (eval-data/golden-turns: a test set, never trained on): how well the head's
--         strength separates "keep" from "don't keep" (AUC), with a head trained on all public training data
--   Training (run, curve, owner): --epochs N (default: more passes for fewer texts, 10–200), --lr, --decay, --l2
--   (luamemo/nn/head.lua's defaults when unset). Exit: 0 done · 1 a step failed · 2 usage.

package.path = "./?.lua;./?/init.lua;" .. package.path
local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local util = require("luamemo.util")
local head = require("luamemo.nn.head")
local lib = require("eval.lib")
local G = require("eval.golden")

local DATA = util.data_dir() .. "/eval-data/sentiment"
local CLASSES = { "negative", "neutral", "positive" }
local NEG, NEU, POS = 1, 2, 3

local USAGE = "usage: luajit eval/nn/sentiment_head.lua prepare | embed NAME SPEC [--sample N] [--seed S] | run NAME "
    .. "[--n N] [--seed S] [--on dev|test] [--out F] [--save F] | curve NAME [--sizes L] [--seeds N] [--out F] | "
    .. "owner NAME SPEC | compare A.json B.json   (training: --epochs --lr --decay --l2)"
local function die(msg) io.stderr:write("sentiment_head: ", msg, "\n"); os.exit(1) end
local function usage(msg) io.stderr:write("sentiment_head: ", msg, "\n", USAGE, "\n"); os.exit(2) end
local function inside(path)                    -- (nothing outside DATA is written; a relative path is under DATA)
    if path:sub(1, 1) ~= "/" then path = DATA .. "/" .. path end
    if path:find("..", 1, true) or path:sub(1, #DATA + 1) ~= DATA .. "/" then die("not under " .. DATA .. ": " .. path) end
    return path
end

-- The command line, read once: the positional arguments, then --flag value pairs.
local ARGV, FLAGS = {}, {}
do
    local known = { sample = 1, seed = 1, n = 1, on = 1, out = 1, save = 1, sizes = 1, seeds = 1, epochs = 1, lr = 1,
        decay = 1, l2 = 1 }
    local i = 1
    while i <= #arg do
        local a = arg[i]
        if a:sub(1, 2) == "--" then
            local k = a:sub(3)
            if not known[k] then usage("unknown flag " .. a) end
            if arg[i + 1] == nil then usage(a .. " takes a value") end
            FLAGS[k] = arg[i + 1]
            i = i + 2
        else
            ARGV[#ARGV + 1] = a
            i = i + 1
        end
    end
end
local function num(k, default)                 -- a numeric flag, checked
    if FLAGS[k] == nil then return default end
    return tonumber(FLAGS[k]) or usage("--" .. k .. " takes a number")
end
local TRAIN = { epochs = num("epochs"), lr = num("lr"), decay = num("decay"), l2 = num("l2") }
local function hash01(s)                       -- a stable number in [0, 1) from text (the split of GoEmotions)
    return tonumber(util.to_hex(require("luamemo.native.sodium").sha256(s)):sub(1, 8), 16) / 4294967296
end

-- ── prepare ──────────────────────────────────────────────────────────────────────────────────────────────────────
local function csv_fields(line)                -- RFC 4180: quoted fields, "" inside quotes
    local out, i, n = {}, 1, #line
    while i <= n + 1 do
        if line:sub(i, i) == '"' then
            local buf, j = {}, i + 1
            while true do
                local q = line:find('"', j, true)
                if not q then return nil end
                buf[#buf + 1] = line:sub(j, q - 1)
                if line:sub(q + 1, q + 1) == '"' then buf[#buf + 1] = '"'; j = q + 2 else i = q + 1; break end
            end
            out[#out + 1] = table.concat(buf)
            i = i + 1                           -- the comma
        else
            local c = line:find(",", i, true) or (n + 1)
            out[#out + 1] = line:sub(i, c - 1)
            i = c + 1
        end
    end
    return out
end

local function prepare()
    local out = assert(io.open(inside(DATA .. "/prepared.jsonl"), "w"))
    local counts = {}
    local function emit(row)
        out:write(json.encode(row), "\n")
        local k = row.source .. ":" .. row.split
        counts[k] = (counts[k] or 0) + 1
    end
    -- DynaSent
    for _, f in ipairs({ "round01-yelp", "round02-dynabench" }) do
        for _, split in ipairs({ "train", "dev", "test" }) do
            for line in io.lines(inside(("%s/dynasent/dynasent-v1.1-%s-%s.jsonl"):format(DATA, f, split))) do
                local d = json.decode(line)
                local ld, votes = d.label_distribution, 0
                local t = { 0, 0, 0 }
                for k, v in pairs(ld) do
                    votes = votes + #v
                    if k == "negative" then t[NEG] = t[NEG] + #v
                    elseif k == "neutral" then t[NEU] = t[NEU] + #v
                    elseif k == "positive" then t[POS] = t[POS] + #v
                    elseif k == "mixed" then t[NEG] = t[NEG] + #v / 2; t[POS] = t[POS] + #v / 2 end
                end
                if votes > 0 then
                    for c = 1, 3 do t[c] = t[c] / votes end
                    local gold = ({ negative = NEG, neutral = NEU, positive = POS })[d.gold_label or ""]
                    emit({ id = "ds:" .. d.text_id, source = "dynasent", split = split, text = d.sentence, target = t,
                        gold = gold })
                end
            end
        end
    end
    -- GoEmotions: one row per rater; a comment's raters gathered by id
    local mapping = json.decode(assert(util.read_file(inside(DATA .. "/goemotions/sentiment_mapping.json"))))
    local side = {}
    for _, e in ipairs(mapping.positive) do side[e] = POS end
    for _, e in ipairs(mapping.negative) do side[e] = NEG end
    for _, e in ipairs(mapping.ambiguous) do side[e] = NEU end
    side.neutral = NEU
    local by_id, order = {}, {}
    for i = 1, 3 do
        local header
        for line in io.lines(inside(("%s/goemotions/goemotions_%d.csv"):format(DATA, i))) do
            local f = csv_fields(line)
            if not header then header = f
            elseif f and #f == #header then
                local id, unclear = f[2], f[9] == "True"
                local ex = by_id[id]
                if not ex then ex = { text = f[1], t = { 0, 0, 0 }, raters = 0 }; by_id[id] = ex; order[#order + 1] = id end
                if not unclear then
                    local sides = {}
                    for c = 10, #header do
                        if f[c] == "1" then local s = side[header[c]]; if s then sides[#sides + 1] = s end end
                    end
                    if #sides > 0 then
                        for _, s in ipairs(sides) do ex.t[s] = ex.t[s] + 1 / #sides end
                        ex.raters = ex.raters + 1
                    end
                end
            end
        end
    end
    for _, id in ipairs(order) do
        local ex = by_id[id]
        if ex.raters > 0 then
            local t, gold = ex.t, nil
            for c = 1, 3 do t[c] = t[c] / ex.raters; if t[c] > 0.5 then gold = c end end
            local h = hash01("goemotions:" .. id)
            emit({ id = "ge:" .. id, source = "goemotions", split = h < 0.8 and "train" or (h < 0.9 and "dev" or "test"),
                text = ex.text, target = t, gold = gold, raters = ex.raters })
        end
    end
    out:close()
    local keys = {}
    for k in pairs(counts) do keys[#keys + 1] = k end
    table.sort(keys)
    for _, k in ipairs(keys) do io.write(("%-24s %7d\n"):format(k, counts[k])) end
end

local function load_prepared()
    return lib.read_jsonl(inside(DATA .. "/prepared.jsonl"))
end

-- ── embed ────────────────────────────────────────────────────────────────────────────────────────────────────────
local function embedder_config(spec)   -- (golden_run's SPEC grammar, eval/lib.lua; raw text unless the SPEC says auto)
    local parsed, why = lib.parse_spec(spec)
    if not parsed then usage("SPEC: " .. why) end
    local cfg, err = lib.spec_setup(parsed, { embed_prompts = "none" })
    if not cfg then usage("SPEC: " .. err) end
    return cfg
end

local function embed(name, spec, sample, seed)
    local rows = load_prepared()
    local pick = {}
    if sample then
        local train = {}
        for i, r in ipairs(rows) do if r.split == "train" then train[#train + 1] = i end end
        local chosen = lib.shuffle(train, lib.rng(seed or 1))
        for k = 1, math.min(sample, #chosen) do pick[chosen[k]] = true end
    end
    local cfg = embedder_config(spec)
    local embedder = require("luamemo.embed")
    embedder.configure(cfg)
    os.execute("mkdir -p " .. util.shell_quote(inside(DATA .. "/vec")))
    local f = assert(io.open(inside(DATA .. "/vec/" .. name .. ".f32"), "wb"))
    local ids, buf = {}, ffi.new("float[?]", cfg.embed_dim)
    local t0 = os.clock()
    for i, r in ipairs(rows) do
        if r.split ~= "train" or not sample or pick[i] then
            local v, err = embedder.embed(r.text ~= "" and r.text or " ")
            if not v then die("embedding failed: " .. tostring(err)) end
            for j = 1, cfg.embed_dim do buf[j - 1] = v[j] end
            f:write(ffi.string(buf, 4 * cfg.embed_dim))
            ids[#ids + 1] = i
            if #ids % 5000 == 0 then io.stderr:write(("  %d embedded (%.0f s)\r"):format(#ids, os.clock() - t0)) end
        end
    end
    f:close()
    local sig = require("luamemo.federation.common").embedder_sig(cfg)
    local meta = assert(io.open(inside(DATA .. "/vec/" .. name .. ".json"), "w"))
    meta:write(json.encode({ name = name, spec = spec, dim = cfg.embed_dim, rows = ids, embedder_sig = sig,
        cpu_seconds = os.clock() - t0 }), "\n")
    meta:close()
    io.write(("%s: %d vectors of %d dimensions, %.1f CPU seconds (%s)\n"):format(name, #ids, cfg.embed_dim,
        os.clock() - t0, sig))
end

-- The vectors of NAME, with their prepared rows → X, Y (matrices), info { rows (prepared row of each), split lists }
local function load_vectors(name)
    local meta = json.decode((assert(util.read_file(inside(DATA .. "/vec/" .. name .. ".json")), "no vectors: " .. name)))
    local rows = load_prepared()
    local n, dim = #meta.rows, meta.dim
    local X, Y = head.matrix(n, dim), head.matrix(n, 3)
    local f = assert(io.open(inside(DATA .. "/vec/" .. name .. ".f32"), "rb"))
    local bytes = f:read("*a"); f:close()
    assert(#bytes == n * dim * 4, "vector file size")
    ffi.copy(X.data, bytes, #bytes)
    local split = { train = {}, dev = {}, test = {} }
    local info = { prepared = {}, split = split, sig = meta.embedder_sig, dim = dim }
    for k, i in ipairs(meta.rows) do
        local r = rows[i]
        head.set_row(Y, k, r.target)
        info.prepared[k] = r
        local s = split[r.split]
        s[#s + 1] = k
    end
    return X, Y, info
end

-- ── scores ───────────────────────────────────────────────────────────────────────────────────────────────────────
local function spearman(a, b)
    local function ranks(v)
        local idx = {}
        for i = 1, #v do idx[i] = i end
        table.sort(idx, function(x, y) return v[x] < v[y] end)
        local r, i = {}, 1
        while i <= #idx do
            local j = i
            while j < #idx and v[idx[j + 1]] == v[idx[i]] do j = j + 1 end
            for k = i, j do r[idx[k]] = (i + j) / 2 end
            i = j + 1
        end
        return r
    end
    local ra, rb = ranks(a), ranks(b)
    local n, ma, mb = #a, (#a + 1) / 2, (#a + 1) / 2
    local sab, saa, sbb = 0, 0, 0
    for i = 1, n do
        local x, y = ra[i] - ma, rb[i] - mb
        sab, saa, sbb = sab + x * y, saa + x * x, sbb + y * y
    end
    return sab / math.sqrt(saa * sbb)
end

-- The head's scores on `rows` (the vectors in X; targets and gold from the prepared rows), overall and per source.
local function evaluate(h, X, info, rows)
    local by, per = {}, {}   -- per: each scored row's id, whether the head was right (nil: no gold), its strength
    local function bucket(name)
        by[name] = by[name] or { n = 0, gold = 0, right = 0, ce = 0, pred = {}, felt = {},
            tp = { 0, 0, 0 }, fp = { 0, 0, 0 }, fn = { 0, 0, 0 } }
        return by[name]
    end
    local vec = {}
    for _, k in ipairs(rows) do
        local r = info.prepared[k]
        for j = 1, info.dim do vec[j] = X.data[(k - 1) * info.dim + j - 1] end
        local p = h:probs(vec)
        local best = 1
        for c = 2, 3 do if p[c] > p[best] then best = c end end
        local right
        if r.gold then right = best == r.gold end
        per[#per + 1] = { id = r.id, right = right, strength = 1 - p[NEU] }
        for _, b in ipairs({ bucket("all"), bucket(r.source) }) do
            b.n = b.n + 1
            for c = 1, 3 do if r.target[c] > 0 then b.ce = b.ce - r.target[c] * math.log(p[c] + 1e-12) end end
            b.pred[#b.pred + 1] = 1 - p[NEU]
            b.felt[#b.felt + 1] = 1 - r.target[NEU]
            if r.gold then
                b.gold = b.gold + 1
                if right then b.right = b.right + 1; b.tp[best] = b.tp[best] + 1
                else b.fp[best] = b.fp[best] + 1; b.fn[r.gold] = b.fn[r.gold] + 1 end
            end
        end
    end
    local out = {}
    for name, b in pairs(by) do
        local f1 = 0
        for c = 1, 3 do
            local d = 2 * b.tp[c] + b.fp[c] + b.fn[c]
            f1 = f1 + (d > 0 and 2 * b.tp[c] / d or 0)
        end
        out[name] = { n = b.n, gold = b.gold, accuracy = b.right / math.max(b.gold, 1), macro_f1 = f1 / 3,
            cross_entropy = b.ce / b.n, strength_spearman = spearman(b.pred, b.felt) }
    end
    out.per_row = per
    return out
end

-- Paired bootstrap of B's accuracy minus A's over the rows both scored with a gold class (eval/golden.lua's)
local function compare(a_file, b_file)
    local a = json.decode((assert(util.read_file(inside(a_file)))))
    local b = json.decode((assert(util.read_file(inside(b_file)))))
    local right_a = {}
    for _, r in ipairs(a.per_row) do if r.right ~= nil then right_a[r.id] = r.right and 1 or 0 end end
    local va, vb = {}, {}
    for _, r in ipairs(b.per_row) do
        if r.right ~= nil and right_a[r.id] then va[#va + 1], vb[#vb + 1] = right_a[r.id], r.right and 1 or 0 end
    end
    local d = G.bootstrap(va, vb, { resamples = 2000, seed = 42 })
    io.write(("%s − %s accuracy: %+.3f [%+.3f, %+.3f] over %d rows (2,000 paired resamples)\n"):format(b_file:match("[^/]+$"),
        a_file:match("[^/]+$"), d.mean, d.lo, d.hi, d.n))
end

-- A head trained on N of the training rows (all when N is unset; a seeded sample), its temperature fitted on dev.
-- opts: the training flags (TRAIN) → head, the training's stats, the rows used
local function train_head(X, Y, info, n, seed, opts)
    local rows = info.split.train
    if n and n < #rows then
        local all, some = lib.shuffle(rows, lib.rng(seed)), {}
        for k = 1, n do some[k] = all[k] end
        rows = some
    end
    local h = head.new({ classes = CLASSES, dim = info.dim, embedder_sig = info.sig })
    -- (small samples: more passes, so every size sees about as many steps as it can use)
    local epochs = opts.epochs or math.max(10, math.min(200, math.floor(20000 / #rows)))
    local st = head.train(h, X, Y, { rows = rows, seed = seed, epochs = epochs, lr = opts.lr, decay = opts.decay,
        l2 = opts.l2 })
    local t = head.fit_temperature(h, X, Y, info.split.dev)
    h.meta = { data = "GoEmotions (Apache-2.0) + DynaSent v1.1 (CC BY 4.0)", n = #rows, seed = seed, epochs = epochs,
        temperature = t }
    return h, st, #rows
end

local function run(name)
    local on = FLAGS.on or "test"                   -- (dev: for choosing the training settings; test: to report)
    if on ~= "dev" and on ~= "test" then usage("--on dev|test") end
    local n, seed = num("n"), num("seed", 1)
    local out, save = FLAGS.out and inside(FLAGS.out), FLAGS.save and inside(FLAGS.save)   -- (checked before the work)
    local X, Y, info = load_vectors(name)
    local h, st, used = train_head(X, Y, info, n, seed, TRAIN)
    local res = evaluate(h, X, info, info.split[on])
    res.on = on
    res.trained = { n = used, epochs = st.epochs, seconds = st.seconds, loss = st.loss, temperature = h.temperature }
    io.write(("%s: trained on %d (%d epochs, %.2f s), temperature %.2f\n"):format(name, used, st.epochs, st.seconds, h.temperature))
    for _, s in ipairs({ "all", "dynasent", "goemotions" }) do
        local r = res[s]
        if r then
            io.write(("  %-10s %s %6d (gold %6d)  accuracy %.3f  macro-F1 %.3f  cross-entropy %.3f  strength ρ %.3f\n")
                :format(s, on, r.n, r.gold, r.accuracy, r.macro_f1, r.cross_entropy, r.strength_spearman))
        end
    end
    if out then local f = assert(io.open(out, "w")); f:write(json.encode(res), "\n"); f:close() end
    if save then assert(head.save(h, save)) end
end

local function curve(name)
    local sizes = {}
    for s in (FLAGS.sizes or "10,25,50,100,150,500,1000,5000,20000"):gmatch("%d+") do sizes[#sizes + 1] = tonumber(s) end
    local seeds = num("seeds", 5)
    local out = FLAGS.out and inside(FLAGS.out)
    local X, Y, info = load_vectors(name)
    io.write(("%s learning curve: %d seeds each, test %d texts\n"):format(name, seeds, #info.split.test))
    local result = {}
    for _, n in ipairs(sizes) do
        local acc, ce, secs = {}, {}, {}
        for s = 1, seeds do
            local h, st = train_head(X, Y, info, n, s, TRAIN)
            local r = evaluate(h, X, info, info.split.test).all
            acc[s], ce[s], secs[s] = r.accuracy, r.cross_entropy, st.seconds
        end
        local function stats(v)
            local lo, hi, sum = math.huge, -math.huge, 0
            for _, x in ipairs(v) do sum = sum + x; lo = math.min(lo, x); hi = math.max(hi, x) end
            return sum / #v, lo, hi
        end
        local am, al, ah = stats(acc)
        local cm = stats(ce)
        local sm = stats(secs)
        result[#result + 1] = { n = n, accuracy = am, accuracy_min = al, accuracy_max = ah, cross_entropy = cm, seconds = sm }
        io.write(("  n %6d  accuracy %.3f (%.3f – %.3f)  cross-entropy %.3f  training %.2f s\n"):format(n, am, al, ah, cm, sm))
    end
    if out then local f = assert(io.open(out, "w")); f:write(json.encode(result), "\n"); f:close() end
end

-- AUC: the chance a random "keep" turn scores above a random "don't keep" one (ties count half)
local function auc(pos, neg)
    local wins = 0
    for _, a in ipairs(pos) do for _, b in ipairs(neg) do
        if a > b then wins = wins + 1 elseif a == b then wins = wins + 0.5 end
    end end
    return wins / (#pos * #neg)
end

local function owner(name, spec)
    local X, Y, info = load_vectors(name)
    local h = train_head(X, Y, info, nil, 1, TRAIN)
    local turns_dir = util.data_dir() .. "/eval-data/golden-turns"
    local text = {}
    for _, t in ipairs(lib.read_jsonl(turns_dir .. "/turns.jsonl")) do text[t.id] = t.text end
    local cfg = embedder_config(spec)
    assert(require("luamemo.federation.common").embedder_sig(cfg) == info.sig, "the SPEC is not the vectors' embedder")
    local embedder = require("luamemo.embed")
    embedder.configure(cfg)
    -- per turn: the head's strength and P(negative), and — a baseline with no model at all — the turn's length
    -- (Phase 1's "detail" input, roughly), split by the owner's keep
    local keep, drop, neg_keep, neg_drop, len_keep, len_drop, all = {}, {}, {}, {}, {}, {}, {}
    for _, l in ipairs(lib.read_jsonl(turns_dir .. "/labels.jsonl")) do
        local t = text[l.id]
        if t then
            local v = assert(embedder.embed(t ~= "" and t or " "))
            local p = h:probs(v)
            local strength, negative = 1 - p[NEU], p[NEG]
            all[#all + 1] = { keep = l.keep, strength = strength, len = #t }
            if l.keep then keep[#keep + 1] = strength; neg_keep[#neg_keep + 1] = negative; len_keep[#len_keep + 1] = #t
            else drop[#drop + 1] = strength; neg_drop[#neg_drop + 1] = negative; len_drop[#len_drop + 1] = #t end
        end
    end
    -- AUC with its 95 % interval: each group resampled (2,000 times, seeded), eval/golden.lua's percentile rule
    local function interval(a, b)
        local rng, vals = lib.rng(7), {}
        for s = 1, 2000 do
            local ra, rb = {}, {}
            for i = 1, #a do ra[i] = a[rng(#a)] end
            for i = 1, #b do rb[i] = b[rng(#b)] end
            vals[s] = auc(ra, rb)
        end
        return auc(a, b), G.interval95(vals)
    end
    io.write(("%s on the owner's labelled turns (test only): %d keep, %d don't keep — AUC (0.5 = chance) [95 %%]\n")
        :format(name, #keep, #drop))
    io.write(("  strength (1 − P(neutral)) %.3f [%.3f, %.3f]\n"):format(interval(keep, drop)))
    io.write(("  P(negative) alone         %.3f [%.3f, %.3f]\n"):format(interval(neg_keep, neg_drop)))
    io.write(("  the turn's length alone   %.3f [%.3f, %.3f]\n"):format(interval(len_keep, len_drop)))
    -- does strength say anything length doesn't? its AUC inside each half by length, and how it follows length
    table.sort(all, function(a, b) return a.len < b.len end)
    local half = math.floor(#all / 2)
    for _, part in ipairs({ { "shorter half", 1, half }, { "longer half", half + 1, #all } }) do
        local k, d = {}, {}
        for i = part[2], part[3] do
            local r = all[i]
            if r.keep then k[#k + 1] = r.strength else d[#d + 1] = r.strength end
        end
        if #k > 0 and #d > 0 then
            io.write(("  strength in the %s (%d keep, %d not): %.3f [%.3f, %.3f]\n"):format(part[1], #k, #d, interval(k, d)))
        end
    end
    local s, l = {}, {}
    for i, r in ipairs(all) do s[i], l[i] = r.strength, r.len end
    io.write(("  strength follows length: Spearman ρ %.3f\n"):format(spearman(s, l)))
end

local cmd, a1, a2 = ARGV[1], ARGV[2], ARGV[3]
if cmd == "prepare" then prepare()
elseif cmd == "embed" then embed(a1 or usage("embed NAME SPEC"), a2 or usage("embed NAME SPEC"), num("sample"), num("seed", 1))
elseif cmd == "run" then run(a1 or usage("run NAME"))
elseif cmd == "curve" then curve(a1 or usage("curve NAME"))
elseif cmd == "owner" then owner(a1 or usage("owner NAME SPEC"), a2 or usage("owner NAME SPEC"))
elseif cmd == "compare" then compare(a1 or usage("compare A.json B.json"), a2 or usage("compare A.json B.json"))
else usage(cmd and ("unknown command " .. cmd) or "a command") end
