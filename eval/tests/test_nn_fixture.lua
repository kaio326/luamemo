-- eval/tests/test_nn_fixture.lua — the own engine on its hermetic fixture, against llama.cpp's own answers (plan 6.8,
-- 7.4).
--
-- eval/nn/nn_fixture.lua writes a tiny Llama and a tiny BERT (every weight exact, the same bytes on every machine;
-- every weight type the engine computes appears), and eval/fixtures/nn/expected.txt holds what llama.cpp b11829 itself
-- computes on them (eval/nn/gen_nn_fixture.lua, a dev step: CI has no llama.cpp): the Llama's logits after each of 50
-- steps with the KV cache in F16 at a context of 64 and in F32 at 50 (its generation
-- path, flash attention off), every row's logits of the same 50 tokens as one prompt (its batch path), the same two
-- paths over 520 tokens in a context of 600 (nn_fixture.LLAMA_LONG: V's blocks of 256 positions crossed twice, the
-- prompt in two chunks of 512 rows), the BERT's embedding of eight texts of 1 to 300 tokens, the quantised Llamas
-- of n_embd 256 (plan 7.10: every type llama.cpp computes in blocks of 256, in every place; one per head type
-- llama.cpp repacks elsewhere) over 24 steps and prompts of 24 and 6 tokens, and Llamas with heads of 32, 64, 128 and
-- 192 values on a cache with K in Q8_0 (plan 7.11: q and k rotated first where llama.cpp does), and one whose heads'
-- size is the file's own, no share of the embedding (plan 20.1). Here the engine runs the files with the pure-Lua kernels and, when a C compiler is there, with the C library
-- (nnkern/build.sh), and is checked against those pins:
--   * where this machine's libm answers the graph's calls as the pinning machine's did (the libm fingerprint,
--     nn_fixture.libm_fingerprint, is the same: x86-64 Linux, glibc): every value bit for bit, as llama.cpp gave it;
--   * elsewhere (macOS: another libm, so cosf, sinf, expf or tanhf may round an argument otherwise): every step's
--     logits within a cosine of 0.99999 with the same top token, every embedding within 0.99999 — and said so;
--   * the pure path and the C library computing exactly equal each other bit for bit on every platform;
--   * the C library as it ships runs everything too: held to the same pins in the same way, except where it has a fast
--     path (arm64) — there a cosine of NT.FAST_COSINE, no top token;
--   * the runs together call every linear kernel kernels.lua lists (a new type needs a fixture tensor, so its pins
--     against llama.cpp).
-- The files' SHA-256 are pinned too: a fixture generator that writes other bytes fails here, not as a wrong engine.
--
--   luajit eval/tests/run.lua --only nn_fixture

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn fixture")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local gguf = require("luamemo.nn.gguf")
local llama = require("luamemo.nn.llama")
local bert = require("luamemo.nn.bert")
local F = require("eval.nn.nn_fixture")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.project("nn_fixture")

-- the C library, built as a user builds it (into <data dir>/native)
local NT = require("eval.nn.nn_test")
local NAT = NT.native(base)
-- Each kernel set behind a recorder: the weight types every linear and every dequantisation of the runs below was
-- called with, so the last section can check that the fixture reaches every kernel kernels.lua lists
local used = { linear = {}, dequant = {}, kv = {}, fwht = {} }   -- (kv: the cache kinds; fwht: the rotations' sizes)
local function recorded(k)
    return setmetatable({
        linear = function(wt, ...) used.linear[wt] = true; return k.linear(wt, ...) end,
        dequant = function(wt, ...) used.dequant[wt] = true; return k.dequant(wt, ...) end,
        fwht = function(x, rows, width, n) used.fwht[n] = true; return k.fwht(x, rows, width, n) end,
    }, { __index = k })
end
local KS = { { "pure", recorded(NAT.K) } }
if NAT.N then
    KS[2] = { "native", recorded(NAT.N) }
    KS[3] = { "native as it ships", recorded(NAT.S), fast = NAT.fast }   -- (fast: only near llama.cpp's x86 answers)
end

-- the pins
local pins = { gguf = {}, llama = { f16 = {}, f32 = {} }, batch = { f16 = {}, f32 = {} }, bert = {},
               long = { step = { f16 = {}, f32 = {} }, batch = { f16 = {}, f32 = {} } }, long_sha = { step = {}, batch = {} },
               quants = {},     -- quants[model name][run name][row]
               kq = {}, kq_sha = {} }   -- kq["<pin>-<run>"][row], kq_sha["<pin>-<run>"]
for _, qm in ipairs(F.QUANTS) do
    pins.quants[qm.name] = {}
    for _, r in ipairs(F.QUANT_RUNS) do pins.quants[qm.name][r.name] = {} end
end
for line in io.lines("eval/fixtures/nn/expected.txt") do
    local w = {}
    for x in line:gmatch("%S+") do w[#w + 1] = x end
    if w[1] == "gguf" then pins.gguf[w[2]] = w[3]
    elseif w[1] == "libm" then pins.libm = w[2]
    elseif w[1] == "llama" then pins.llama[w[2]][tonumber(w[3])] = { unpack(w, 4) }
    elseif w[1] == "llama-batch" then pins.batch[w[2]][tonumber(w[3])] = { unpack(w, 4) }
    elseif w[1] == "llama-long-sha" then pins.long_sha.step[w[2]] = w[3]
    elseif w[1] == "llama-long-batch-sha" then pins.long_sha.batch[w[2]] = w[3]
    elseif w[1] == "llama-long" then pins.long.step[w[2]][tonumber(w[3])] = { unpack(w, 4) }
    elseif w[1] == "llama-long-batch" then pins.long.batch[w[2]][tonumber(w[3])] = { unpack(w, 4) }
    elseif w[1] == "bert" then pins.bert[tonumber(w[2])] = { unpack(w, 3) }
    elseif w[1]:match("^kq%w+%-%w+%-sha$") then pins.kq_sha[w[1]:sub(1, -5)] = w[2]
    elseif w[1]:match("^kq%w+%-%w+$") then
        pins.kq[w[1]] = pins.kq[w[1]] or {}
        pins.kq[w[1]][tonumber(w[2])] = { unpack(w, 3) }
    elseif w[1]:match("^quants%w*%-%w+$") then
        local name, run = w[1]:match("^(quants%w*)%-(%w+)$")
        run = pins.quants[name] and pins.quants[name][run]
        if run then run[tonumber(w[2])] = { unpack(w, 3) } end
    end
end

local paths = F.write(base)
local exact = F.libm_fingerprint() == pins.libm

local u = ffi.new("union { float f; uint32_t u; }")
local function hex(p, n)
    local out = {}
    for i = 0, n - 1 do u.f = p[i]; out[i + 1] = ("%08x"):format(u.u) end
    return out
end
local function value(h) u.u = tonumber(h, 16); return u.f end
-- a row of hex bits against the pinned row: equal bits (exact) or cosine and top index; the fast path's: a cosine of
-- NT.FAST_COSINE → ok, what differs
local function compare(got, want, top, fast)
    if exact and not fast then
        for i = 1, #want do
            if got[i] ~= want[i] then return false, ("value %d: %s, llama.cpp %s"):format(i - 1, got[i], want[i]) end
        end
        return true
    end
    local dot, na, nb, ga, wa = 0, 0, 0, 1, 1
    for i = 1, #want do
        local a, b = value(got[i]), value(want[i])
        dot, na, nb = dot + a * b, na + a * a, nb + b * b
        if value(got[ga]) < a then ga = i end
        if value(want[wa]) < b then wa = i end
    end
    local cos = dot / math.sqrt(na * nb)
    if not (cos >= (fast and NT.FAST_COSINE or 0.99999)) then return false, ("cosine %.7f"):format(cos) end
    if top and not fast and ga ~= wa then return false, ("top token %d, llama.cpp's %d"):format(ga - 1, wa - 1) end
    return true
end

section("the fixture: the same bytes as when the pins were made", function()
    check("the Llama file's SHA-256 is the pinned one", H.sha256_file(paths.llama) == pins.gguf.llama, H.sha256_file(paths.llama))
    check("the BERT file's SHA-256 is the pinned one", H.sha256_file(paths.bert) == pins.gguf.bert, H.sha256_file(paths.bert))
    for _, qm in ipairs(F.QUANTS) do
        local path = paths[qm.name]
        check(("the quantised Llama %q's SHA-256 is the pinned one"):format(qm.name),
            H.sha256_file(path) == pins.gguf[qm.name], H.sha256_file(path))
        local q_ok = true
        for _, r in ipairs(F.QUANT_RUNS) do
            if #pins.quants[qm.name][r.name] ~= r.n then q_ok = false end
        end
        check(("pins for every row of %q's runs"):format(qm.name), q_ok)
    end
    for _, qm in ipairs(F.KQ) do
        check(("the Llama %q's SHA-256 is the pinned one"):format(qm.name),
            H.sha256_file(paths[qm.name]) == pins.gguf[qm.name], H.sha256_file(paths[qm.name]))
    end
    check("pins for every step, prompt row and text", #pins.llama.f16 == #F.LLAMA_TOKENS
        and #pins.llama.f32 == #F.LLAMA_TOKENS and #pins.batch.f16 == #F.LLAMA_TOKENS
        and #pins.batch.f32 == #F.LLAMA_TOKENS and #pins.bert == #F.BERT_TEXTS)
    local long_ok = true
    for _, mode in ipairs({ "step", "batch" }) do
        for _, kv in ipairs(F.LLAMA_LONG.runs) do
            if not pins.long_sha[mode][kv] then long_ok = false end
            for _, r in ipairs(F.LLAMA_LONG.rows) do
                if not (pins.long[mode][kv][r] and #pins.long[mode][kv][r] == 64) then long_ok = false end
            end
        end
    end
    check("pins for the long run: every row's hash and the boundary rows, steps and prompt, F16 and F32", long_ok)
    if exact then io.write("[INFO] libm fingerprint as the pins': checked bit for bit against llama.cpp\n")
    else io.write("[INFO] another libm than the pins' (" .. jit.os .. "/" .. jit.arch .. "): checked within a cosine of "
        .. "0.99999 and the top token, not bit for bit\n") end
    if NAT.fast then io.write(("[INFO] the library as it ships takes its fast path here: those runs are checked within a "
        .. "cosine of %s of llama.cpp's x86 answers, without the top token\n"):format(NT.FAST_COSINE)) end
end)

local runs = {}   -- [kernels name][run's key] = the SHA-256 of its rows' bits (F.rows_sha)
for _, k in ipairs(KS) do runs[k[1]] = {} end
local function record(k, key, rows)
    local text = {}
    for s, row in ipairs(rows) do text[s] = table.concat(row, " ") end
    assert(runs[k[1]][key] == nil, "two runs named " .. key)
    runs[k[1]][key] = F.rows_sha(text)
    return runs[k[1]][key]
end

-- a Llama's logits after every token, computed as steps or as one prompt → rows of hex bits, their SHA-256 (recorded
-- under key)
local function run_rows(k, key, path, kv, ctx, tokens, mode)
    local g = assert(gguf.open(path))
    local m = assert(llama.load(g, { kernels = k[2], kv = kv, ctx = ctx }))
    used.kv[kv] = true
    local rows = {}
    if mode == "step" then
        for s, t in ipairs(tokens) do rows[s] = hex(m:step(t), m.vocab_size) end
    else
        local lg = m:prompt(tokens, { logits = "all" })
        for s = 1, #tokens do rows[s] = hex(lg + (s - 1) * m.vocab_size, m.vocab_size) end
    end
    g:close()
    return rows, record(k, key, rows)
end

-- rows of kernels k against pinned ([row number] = its bits), n of them → ok, the first that differs
local function against(k, rows, pinned, n, top)
    local count, ok, why = 0, true, nil
    for s = 1, #rows do
        if pinned[s] then
            count = count + 1
            local same, w = compare(rows[s], pinned[s], top, k.fast)
            if ok and not same then ok, why = false, ("row %d: %s"):format(s, w) end
        end
    end
    if count ~= n then return false, ("%d rows pinned, not %d"):format(count, n) end
    return ok, why
end

section("the Llama: llama.cpp's logits of every row, as steps and as one prompt, KV F16 (ctx 64) and F32 (ctx 50)", function()
    for _, k in ipairs(KS) do
        for _, r in ipairs(F.LLAMA_RUNS) do
            for mode, pinned in pairs({ step = pins.llama[r.kv], batch = pins.batch[r.kv] }) do
                local rows = run_rows(k, ("llama %s %s"):format(mode, r.kv), paths.llama, r.kv, r.ctx, F.LLAMA_TOKENS, mode)
                check(("%s kernels, KV %s, ctx %d, %s of %d: every row as llama.cpp computed it"):format(k[1], r.kv, r.ctx,
                    mode, #F.LLAMA_TOKENS), against(k, rows, pinned, #F.LLAMA_TOKENS, true))
            end
        end
    end
end)

-- the long run: 520 tokens in a context of 600 (computed over 768 positions, as llama.cpp's) — across V's blocks of
-- 256 positions and, as a prompt, across two of llama.cpp's chunks of 512 rows; where the libm is the pins' every
-- row's bits (one hash) and the boundary rows in full, elsewhere the boundary rows within the cosine
section("the Llama: llama.cpp's logits over 520 tokens in a context of 600 (V's blocks, the prompt's chunks)", function()
    local L = F.LLAMA_LONG
    for _, k in ipairs(KS) do
        for _, kv in ipairs(L.runs) do
            for _, mode in ipairs({ "step", "batch" }) do
                local rows, sha = run_rows(k, ("long %s %s"):format(mode, kv), paths.llama, kv, L.ctx, L.tokens, mode)
                check(("%s kernels, KV %s, %s: rows %d … %d as llama.cpp computed them"):format(k[1], kv,
                    mode == "step" and "520 steps" or "one prompt of 520", L.rows[1], L.rows[#L.rows]),
                    against(k, rows, pins.long[mode][kv], #L.rows, true))
                if exact and not k.fast then
                    check(("%s kernels, KV %s, %s: every row's bits (SHA-256) as llama.cpp's"):format(k[1], kv, mode),
                        sha == pins.long_sha[mode][kv], sha)
                end
            end
        end
    end
end)

section("the BERT: llama.cpp's embedding of texts of 1 to 300 tokens (V's blocks of 256 positions)", function()
    for _, k in ipairs(KS) do
        local g = assert(gguf.open(paths.bert))
        local m = assert(bert.load(g, { kernels = k[2] }))
        local rows = {}
        for t, ids in ipairs(F.BERT_TEXTS) do rows[t] = hex(m:embed(ids), m.dim) end
        g:close()
        record(k, "bert", rows)
        check(("%s kernels: %d embeddings as llama.cpp computed them (a row a text)"):format(k[1], #F.BERT_TEXTS),
            against(k, rows, pins.bert, #F.BERT_TEXTS))
    end
end)

section("the quantised Llamas (n_embd 256, every K-quant type): llama.cpp's logits, steps and prompts", function()
    for _, k in ipairs(KS) do
        for _, qm in ipairs(F.QUANTS) do
            for _, r in ipairs(F.QUANT_RUNS) do
                local rows = run_rows(k, qm.name .. "-" .. r.name, paths[qm.name], "f16", 64,
                    { unpack(F.QUANT_TOKENS, 1, r.n) }, r.mode)
                check(("%s kernels, %s %s: %d %s as llama.cpp computed them"):format(k[1], qm.name, r.name, r.n,
                    r.mode == "step" and "steps" or "rows of one prompt"),
                    against(k, rows, pins.quants[qm.name][r.name], r.n, true))
            end
        end
    end
end)

section("K in Q8_0 (plan 7.11), heads of 64, 32, 128 and 192 values, and F16 where the logits show attention's last "
    .. "bits: llama.cpp's logits, steps and prompts", function()
    for _, k in ipairs(KS) do
        for _, kr in ipairs(F.KQ_RUNS) do
            for _, r in ipairs(kr.runs) do
                local name = kr.pin .. "-" .. r.name
                local rows, sha = run_rows(k, name, paths[kr.model], kr.kv or "q8_0", kr.ctx,
                    { unpack(kr.tokens, 1, r.n) }, r.mode)
                local n_want = kr.rows and #kr.rows or r.n
                check(("%s kernels, %s: %d pinned rows of %d as llama.cpp computed them"):format(k[1], name, n_want, r.n),
                    against(k, rows, pins.kq[name] or {}, n_want, true))
                if exact and not k.fast then
                    check(("%s kernels, %s: every row's bits (SHA-256) as llama.cpp's"):format(k[1], name),
                        sha == pins.kq_sha[name], sha)
                end
            end
        end
    end
end)

section("the pure path and the C library: the same bits, on every platform", function()
    if not NAT.built then io.write("[SKIP] no native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n") return end
    local n, differ = 0, {}
    for key, sha in pairs(runs.pure) do
        n = n + 1
        if runs.native[key] ~= sha then differ[#differ + 1] = key end
    end
    -- (both Llama runs and the long ones each as steps and as a prompt, the BERT, the quantised Llamas', K in Q8_0's)
    local want = 2 * #F.LLAMA_RUNS + 2 * #F.LLAMA_LONG.runs + 1 + #F.QUANTS * #F.QUANT_RUNS
    for _, kr in ipairs(F.KQ_RUNS) do want = want + #kr.runs end
    check(("every logit and every embedding value of the %d runs: equal bits"):format(want), n == want and #differ == 0,
        n .. " runs; differ: " .. table.concat(differ, ", "))
end)

-- Every matmul kernel the engine can be asked for is pinned against llama.cpp here: a weight type added to kernels.lua
-- with no fixture tensor that reaches it fails this (plan 7.10: the integration test of each new type). (The
-- dequantisations are not asked for: only get_rows reads them, through tensor.row, which has no code of its own per
-- type; eval/nn/kern_check.sh checks each against ggml and test_nn_kernels the twin against the library.)
section("the fixture runs reach every linear kernel kernels.lua lists", function()
    local missing = {}
    for _, fn in ipairs(require("luamemo.nn.kernels").symbols()) do
        local t = fn:match("^nn_linear_(.+)$")
        if t and not used.linear[t] then missing[#missing + 1] = fn end
    end
    check("no linear kernel the fixture leaves unused", #missing == 0, table.concat(missing, " "))
    -- and every kind of cache kernels.lua lists; the rotation at its smallest size and at a larger one
    local unpinned = {}
    for name in pairs(require("luamemo.nn.kernels").KV) do
        if not (used.kv[name] or pins.llama[name]) then unpinned[#unpinned + 1] = name end
    end
    check("no kind of KV cache without llama.cpp's answers pinned", #unpinned == 0, table.concat(unpinned, " "))
    check("q and k rotated by 64 and by 128", used.fwht[64] and used.fwht[128])
end)

os.execute("rm -rf " .. q(base))
T.finish()
