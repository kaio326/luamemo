-- eval/tests/test_nn_bert.lua — luamemo.nn.bert, the own engine's BERT encoder (plan Phase 6.7), on GGUF files
-- written here (H.gguf): small models of random weights whose every number is known.
--
-- What is checked, and against what:
--   * the pure-Lua kernels and the C library give the same embedding, bit for bit (F32, F16, BF16, Q8_0, Q5_0, a
--     repacked Q4_K and Q6_K; texts of 1 token — row by row — and of many — llama.cpp's batch arithmetic: tinyBLAS,
--     the repacked gemm, the tiled matmul from 8 tokens)
--   * the embedding agrees with a reference written here in float64 (no kernel; GELU's tanh form without ggml's
--     half-precision table): input = token + type 0 + position, layer norms with bias, bidirectional attention,
--     GELU FFN, residuals, mean pooling, L2. The reference can tell: one without the token type, without the
--     position, with the epsilon at 1e-12 instead of the file's, or pooling the [CLS] row is far from the engine
--   * the C library as it ships: on arm64 its fast path, every embedding within NT.FAST_COSINE of the exact one;
--     elsewhere the same bits; on any thread count its own bits, at every stage of the graph. (Everything else runs
--     the library computing exactly)
--   * every constant comes from the file's metadata
--   * what the engine does not compute is refused by name: another architecture, pooling other than mean, causal
--     attention, a fused attn_qkv, q/k norms, experts, a missing weight; bad ids are errors.
-- Equality with llama.cpp itself is a dev check on MiniLM (plan.md 6.7: CI has no llama.cpp).
--
--   luajit eval/tests/run.lua --only nn_bert

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn bert")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local gguf = require("luamemo.nn.gguf")
local bert = require("luamemo.nn.bert")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.project("nn_bert")

-- the C library, built as a user builds it (into <data dir>/native)
local NT = require("eval.nn.nn_test")
local NAT = NT.native(base)
local K, N = NAT.K, NAT.N

-- seeded: the same model every run
local _, normal = NT.random(20261213)

local f32 = require("luamemo.native.floats").f32
local cosine, bits_of, same_bits = NT.cosine, NT.bits_of, NT.same_bits

-- a weight of d_out rows of d_in values in type wt → its bytes, and its values as the engine reads them (1-based)
local function make_weight(wt, d_in, d_out, sigma)
    local n = d_in * d_out
    local x = ffi.new("float[?]", n)
    for i = 0, n - 1 do x[i] = normal() * sigma end
    local bytes
    if wt == "f32" then
        bytes = ffi.string(x, 4 * n)
    elseif wt == "q5_0" then
        -- Q5_0 from a value: its own scale per block of 32 (amax/16, as ggml's reference quantiser), values rounded
        local nb = n / 32
        local p = ffi.new("uint8_t[?]", nb * 22)
        local pure = require("luamemo.nn.kernels_pure")
        for b = 0, nb - 1 do
            local amax, mx = 0, 0
            for i = 0, 31 do local v = x[32 * b + i]; if math.abs(v) > amax then amax, mx = math.abs(v), v end end
            local d = mx / -16
            local id = d ~= 0 and 1 / d or 0
            local h = pure.f32_to_f16(d)
            local o = 22 * b
            p[o], p[o + 1] = h % 256, math.floor(h / 256)
            local qh = 0
            for j = 0, 15 do
                local q0 = math.min(31, math.floor(x[32 * b + j] * id + 16.5))
                local q1 = math.min(31, math.floor(x[32 * b + j + 16] * id + 16.5))
                p[o + 6 + j] = (q0 % 16) + 16 * (q1 % 16)
                if q0 >= 16 then qh = qh + 2 ^ j end
                if q1 >= 16 then qh = qh + 2 ^ (j + 16) end
            end
            for j = 0, 3 do p[o + 2 + j] = math.floor(qh / 2 ^ (8 * j)) % 256 end
        end
        bytes = ffi.string(p, nb * 22)
    elseif wt == "q4_k" then
        -- Q4_K from a value: per group of 32 a scale (max − min)/15 and a min −min (min ≤ 0), both to 6 bits of the
        -- block's fp16 d and dmin (largest / 63); values rounded into 0..15; scales packed as ggml's get_scale_min_k4
        -- reads them. Valid, not optimal: the reference reads the dequantised values.
        local nb = n / 256
        local p = ffi.new("uint8_t[?]", nb * 144)
        local pure = require("luamemo.nn.kernels_pure")
        local function h16(v) local h = pure.f32_to_f16(v); return h, pure.f16_to_f32(h) end
        for b = 0, nb - 1 do
            local o, scale, minv = 144 * b, {}, {}
            for g = 0, 7 do
                local lo, hi = 0, -math.huge
                for i = 0, 31 do local v = x[256 * b + 32 * g + i]; lo, hi = math.min(lo, v), math.max(hi, v) end
                scale[g], minv[g] = (hi - lo) / 15, -lo
            end
            local smax, mmax = 0, 0
            for g = 0, 7 do smax, mmax = math.max(smax, scale[g]), math.max(mmax, minv[g]) end
            local dh, d = h16(smax / 63)
            local mh, dmin = h16(mmax / 63)
            p[o], p[o + 1], p[o + 2], p[o + 3] = dh % 256, math.floor(dh / 256), mh % 256, math.floor(mh / 256)
            local sc, mn = {}, {}
            for g = 0, 7 do
                sc[g] = d > 0 and math.min(63, math.floor(scale[g] / d + 0.5)) or 0
                mn[g] = dmin > 0 and math.min(63, math.floor(minv[g] / dmin + 0.5)) or 0
            end
            for j = 0, 3 do
                p[o + 4 + j] = sc[j] + 64 * math.floor(sc[j + 4] / 16)
                p[o + 8 + j] = mn[j] + 64 * math.floor(mn[j + 4] / 16)
                p[o + 12 + j] = sc[j + 4] % 16 + 16 * (mn[j + 4] % 16)
            end
            for e = 0, 255 do
                local g = math.floor(e / 32)
                local step = d * sc[g]
                local qv = step > 0 and math.max(0, math.min(15, math.floor((x[256 * b + e] + dmin * mn[g]) / step + 0.5)))
                    or 0
                local at = o + 16 + 32 * math.floor(e / 64) + e % 32
                p[at] = e % 64 < 32 and p[at] + qv or p[at] + 16 * qv
            end
        end
        bytes = ffi.string(p, nb * 144)
    elseif wt == "q6_k" then
        -- Q6_K from a value: per 16 a scale amax/31 to an int8 of the block's fp16 d (largest / 127), values rounded
        -- into 0..63 around 32; ql / qh / scales laid out as ggml's dequantize_row_q6_K reads them
        local nb = n / 256
        local p = ffi.new("uint8_t[?]", nb * 210)
        local pure = require("luamemo.nn.kernels_pure")
        for b = 0, nb - 1 do
            local o, sf, smax = 210 * b, {}, 0
            for s = 0, 15 do
                local amax = 0
                for i = 0, 15 do amax = math.max(amax, math.abs(x[256 * b + 16 * s + i])) end
                sf[s] = amax / 31
                smax = math.max(smax, sf[s])
            end
            local dh = pure.f32_to_f16(smax / 127)
            local d = pure.f16_to_f32(dh)
            p[o + 208], p[o + 209] = dh % 256, math.floor(dh / 256)
            for s = 0, 15 do
                local sc = d > 0 and math.min(127, math.floor(sf[s] / d + 0.5)) or 0
                p[o + 192 + s] = sc
                for i = 0, 15 do
                    local e = 16 * s + i
                    local step = d * sc
                    local qv = step > 0 and math.max(0, math.min(63, math.floor(x[256 * b + e] / step + 0.5) + 32)) or 32
                    local h, k, l = math.floor(e / 128), math.floor(e % 128 / 32), e % 32
                    local at = o + 64 * h + l + 32 * (k % 2)
                    p[at] = k < 2 and p[at] + qv % 16 or p[at] + 16 * (qv % 16)
                    p[o + 128 + 32 * h + l] = p[o + 128 + 32 * h + l] + math.floor(qv / 16) * 4 ^ k
                end
            end
        end
        bytes = ffi.string(p, nb * 210)
    else
        local out = ffi.new("uint8_t[?]", kernels.row_bytes(wt, d_in) * d_out)
        K.quant(wt, x, d_out, d_in, out)
        bytes = ffi.string(out, ffi.sizeof(out))
    end
    return bytes, NT.values(K, wt, bytes, n)
end

-- A BERT model: o.d, o.n_layer, o.n_ff, o.n_head, o.vocab, o.ctx, o.eps, o.types[name] (weights; "f32" when not
-- named; name .. layer for one layer's own), o.pos ("f16" or "f32"), o.kv_extra / o.tensors_extra, o.drop, o.kv_set. → path, ref
local function write_model(name, o)
    local kv = {
        { "general.architecture", "string", o.arch or "bert" },
        { "bert.embedding_length", "u32", o.d }, { "bert.block_count", "u32", o.n_layer },
        { "bert.feed_forward_length", "u32", o.n_ff }, { "bert.attention.head_count", "u32", o.n_head },
        { "bert.context_length", "u32", o.ctx }, { "bert.attention.layer_norm_epsilon", "f32", o.eps },
        { "bert.pooling_type", "u32", 1 }, { "bert.attention.causal", "bool", false },
    }
    local B = NT.model(kv, o, make_weight, normal)
    local weight, vector, ref = B.weight, B.vector, B.ref
    local ty = o.types or {}
    local function wty(key, l) return ty[key .. l] or ty[key] or "f32" end   -- (a layer's own type: "dn1" over "dn")
    local d, ff, s_in, s_ff = o.d, o.n_ff, 1 / math.sqrt(o.d), 1 / math.sqrt(o.n_ff)
    weight("token_embd.weight", ty.tok or "f32", d, o.vocab, 1)
    weight("position_embd.weight", o.pos or "f16", d, o.ctx, 0.5)
    weight("token_types.weight", "f32", d, 2, 0.5)
    vector("token_embd_norm.weight", d, 1); vector("token_embd_norm.bias", d, 0)
    for l = 0, o.n_layer - 1 do
        local p = "blk." .. l .. "."
        weight(p .. "attn_q.weight", wty("q", l), d, d, 2 * s_in); vector(p .. "attn_q.bias", d, 0)
        weight(p .. "attn_k.weight", wty("k", l), d, d, 2 * s_in); vector(p .. "attn_k.bias", d, 0)
        weight(p .. "attn_v.weight", wty("v", l), d, d, s_in); vector(p .. "attn_v.bias", d, 0)
        weight(p .. "attn_output.weight", wty("o", l), d, d, s_in); vector(p .. "attn_output.bias", d, 0)
        vector(p .. "attn_output_norm.weight", d, 1); vector(p .. "attn_output_norm.bias", d, 0)
        weight(p .. "ffn_up.weight", wty("u", l), d, ff, 2 * s_in); vector(p .. "ffn_up.bias", ff, 0)
        weight(p .. "ffn_down.weight", wty("dn", l), ff, d, s_ff); vector(p .. "ffn_down.bias", d, 0)
        vector(p .. "layer_output_norm.weight", d, 1); vector(p .. "layer_output_norm.bias", d, 0)
    end
    local path = base .. "/" .. name .. ".gguf"
    B.write(path)
    ref.o = o
    return path, ref
end

-- ── the float64 reference ─────────────────────────────────────────────────────────────────────────────────────────
-- how.no_type / how.no_pos: leave that input out; how.eps: another epsilon; how.cls: pool the first row only
local function reference(ref, ids, how)
    how = how or {}
    local o, W, V = ref.o, ref.W, ref.V
    local d, ff, nh = o.d, o.n_ff, o.n_head
    local hd = d / nh
    local eps = how.eps or f32(o.eps)
    local n = #ids
    local function row(name, i)
        local w, r = W[name], {}
        for j = 1, w.d_in do r[j] = w.v[i * w.d_in + j] end
        return r
    end
    local function mat(name, x, bias)
        local w, out = W[name], {}
        for r = 0, w.d_out - 1 do
            local s, off = 0, r * w.d_in
            for i = 1, w.d_in do s = s + w.v[off + i] * x[i] end
            out[r + 1] = s + V[bias][r + 1]
        end
        return out
    end
    local function norm(x, wn, bn)
        local mean, var = 0, 0
        for i = 1, #x do mean = mean + x[i] end
        mean = mean / #x
        for i = 1, #x do var = var + (x[i] - mean) ^ 2 end
        var = var / #x
        local out = {}
        for i = 1, #x do out[i] = (x[i] - mean) / math.sqrt(var + eps) * V[wn][i] + V[bn][i] end
        return out
    end
    local X = {}
    for t = 1, n do
        local x, ty, ps = row("token_embd.weight", ids[t]), row("token_types.weight", 0), row("position_embd.weight", t - 1)
        for j = 1, d do x[j] = x[j] + (how.no_type and 0 or ty[j]) + (how.no_pos and 0 or ps[j]) end
        X[t] = norm(x, "token_embd_norm.weight", "token_embd_norm.bias")
    end
    for l = 0, o.n_layer - 1 do
        local p = "blk." .. l .. "."
        local Q, Kc, Vc = {}, {}, {}
        for t = 1, n do
            Q[t] = mat(p .. "attn_q.weight", X[t], p .. "attn_q.bias")
            Kc[t] = mat(p .. "attn_k.weight", X[t], p .. "attn_k.bias")
            Vc[t] = mat(p .. "attn_v.weight", X[t], p .. "attn_v.bias")
        end
        local Y = {}
        for t = 1, n do
            local A = {}
            for h = 0, nh - 1 do
                local s, mx = {}, -math.huge
                for u = 1, n do
                    local dd = 0
                    for j = 1, hd do dd = dd + Q[t][h * hd + j] * Kc[u][h * hd + j] end
                    s[u] = dd / math.sqrt(hd)
                    if s[u] > mx then mx = s[u] end
                end
                local sum = 0
                for u = 1, n do s[u] = math.exp(s[u] - mx); sum = sum + s[u] end
                for j = 1, hd do
                    local a = 0
                    for u = 1, n do a = a + s[u] / sum * Vc[u][h * hd + j] end
                    A[h * hd + j] = a
                end
            end
            local O = mat(p .. "attn_output.weight", A, p .. "attn_output.bias")
            for j = 1, d do O[j] = O[j] + X[t][j] end
            local h1 = norm(O, p .. "attn_output_norm.weight", p .. "attn_output_norm.bias")
            local U = mat(p .. "ffn_up.weight", h1, p .. "ffn_up.bias")
            for j = 1, ff do
                local v = U[j]
                U[j] = 0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * v * (1 + 0.044715 * v * v)))
            end
            local Dn = mat(p .. "ffn_down.weight", U, p .. "ffn_down.bias")
            for j = 1, d do Dn[j] = Dn[j] + h1[j] end
            Y[t] = norm(Dn, p .. "layer_output_norm.weight", p .. "layer_output_norm.bias")
        end
        X = Y
    end
    local pooled = {}
    for j = 1, d do
        local s = 0
        if how.cls then s = X[1][j] else for t = 1, n do s = s + X[t][j] end; s = s / n end
        pooled[j] = s
    end
    local ss = 0
    for j = 1, d do ss = ss + pooled[j] ^ 2 end
    for j = 1, d do pooled[j] = pooled[j] / math.sqrt(ss) end
    return pooled
end

local function open_model(path, opts)
    local g = assert(gguf.open(path))
    return bert.load(g, opts)
end

-- A: every weight F32 (the batch path: tinyBLAS's lanes), an F16 position table. B: Q8_0, Q5_0, F16, BF16 weights;
-- ffn_down Q4_K of 64 rows in layer 0, which llama.cpp repacks (a batch's groups of four rows through its gemm), and
-- Q6_K in layer 1 (a batch of eight rows or more through ggml's tiled matmul)
local A_OPTS = { d = 32, n_layer = 2, n_ff = 48, n_head = 4, vocab = 20, ctx = 40, eps = 0.5 }   -- (an eps that shows)
local A_path, A_ref = write_model("a_f32", A_OPTS)
local B_OPTS = { d = 64, n_layer = 2, n_ff = 256, n_head = 4, vocab = 24, ctx = 24, eps = 1e-5, pos = "f32",
                 types = { tok = "q8_0", q = "q8_0", k = "q5_0", v = "f16", o = "bf16", u = "q8_0", dn = "q4_k",
                           dn1 = "q6_k" } }
local B_path, B_ref = write_model("b_types", B_OPTS)
local TEXTS = { { 1 }, { 2, 7, 3 }, { 2, 5, 5, 9, 11, 0, 3 } }
local B_TEXTS = { TEXTS[1], TEXTS[2], TEXTS[3], { 2, 5, 5, 9, 11, 0, 3, 8, 13, 1 } }   -- (10: the gemm's 8 + 2, tiled)
local LONG = {}
for i = 1, 40 do LONG[i] = (i * 7) % 20 end
TEXTS[#TEXTS + 1] = LONG

section("constants: each from the file's metadata", function()
    local m, why = open_model(A_path, { kernels = K })
    check("A loads", m ~= nil, why)
    if not m then return end
    local c = m.constants
    check("sizes (embedding 32, 2 layers, ffn 48, 4 heads of 8), context and vocabulary from the file",
        c.n_embd == 32 and c.n_layer == 2 and c.n_ff == 48 and c.n_head == 4 and c.hd == 8 and m.n_ctx == 40
        and m.vocab_size == 20 and m.dim == 32)
    check("eps: the file's f32; the scale 1/sqrtf(head size)", c.eps == f32(0.5) and c.kq_scale == f32(1 / f32(math.sqrt(8))),
        ("%.9g %.9g"):format(c.eps, c.kq_scale))
    check("mean pooling (the file's 1)", c.pooling == 1)
    local mb = assert(open_model(B_path, { kernels = K }))
    check("B: layer 0's Q4_K ffn_down (64 rows) is computed repacked (q4_kx8); layer 1's Q6_K and the rest as in the file",
        mb.L[0].dn.type == "q4_kx8" and mb.L[1].dn.type == "q6_k" and mb.L[0].q.type == "q8_0"
            and mb.L[0].v.type == "f16", mb.L[0].dn.type .. " " .. mb.L[1].dn.type)
end)

section("the embedding agrees with the float64 reference, and the reference can tell", function()
    local m = assert(open_model(A_path, { kernels = K }))
    local worst = 1
    for _, ids in ipairs(TEXTS) do worst = math.min(worst, cosine(m:embed(ids), reference(A_ref, ids), 32)) end
    check(("A (F32): every text's cosine ≥ 0.99999 (worst %.9f)"):format(worst), worst >= 0.99999)
    local e = ffi.new("float[32]")
    ffi.copy(e, m:embed(TEXTS[3]), 4 * 32)
    local norm = 0
    for j = 0, 31 do norm = norm + e[j] * e[j] end
    check("the embedding is L2-normalised", math.abs(norm - 1) < 1e-6, norm)
    for _, wrong in ipairs({
        { "no token type", { no_type = true } }, { "no position", { no_pos = true } },
        { "eps 1e-12 instead of the file's", { eps = 1e-12 } }, { "the [CLS] row pooled", { cls = true } },
    }) do
        local c = cosine(e, reference(A_ref, TEXTS[3], wrong[2]), 32)
        check(("the engine is far from a reference with %s (%.6f)"):format(wrong[1], c), c > -1 and c < 0.9999)
    end
    local mb = assert(open_model(B_path, { kernels = K }))
    local wb = 1
    for _, ids in ipairs(B_TEXTS) do wb = math.min(wb, cosine(mb:embed(ids), reference(B_ref, ids), 64)) end
    check(("B (Q8_0, Q5_0, Q4_K, Q6_K, F16, BF16; activations quantised as llama.cpp does): cosine ≥ 0.9999 (worst %.9f)"):format(wb),
        wb >= 0.9999)
end)

section("the twin and the C library: the same embedding, bit for bit", function()
    if not N then io.write("[SKIP] no native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n") return end
    for _, case in ipairs({ { "A", A_path, TEXTS }, { "B", B_path, B_TEXTS } }) do
        local mp = assert(open_model(case[2], { kernels = K }))
        local mn = assert(open_model(case[2], { kernels = N }))
        local ok, why = true, nil
        for i, ids in ipairs(case[3]) do
            local dim = mp.dim
            local same, w = same_bits(bits_of(mp:embed(ids), dim), bits_of(mn:embed(ids), dim))
            if not same then ok, why = false, ("text %d: %s"):format(i, w); break end
        end
        check(("%s: texts of %s tokens, every value's bits equal"):format(case[1], case[1] == "A" and "1, 3, 7 and 40"
            or "1, 3, 7 and 10"), ok, why)
    end
end)

-- The library as it ships (NT.native's S): on arm64 its fast path (plan 7.14), whose vectors are only near the exact
-- ones — elsewhere the same bits. Its own bits never depend on the thread count. Bits are compared at every stage of the
-- graph (m.trace), not only in the embedding: in B each result of the fast path is rounded to Q8_0, BF16 or a half
-- before its next use, which takes a last digit's difference away, so its embeddings are the exact ones' bits.
local function staged(m, ids)   -- → the embedding, every stage's bits and its own in one list
    local all = {}
    local function add(p, n) for _, b in ipairs(bits_of(p, n)) do all[#all + 1] = b end end
    m.trace = function(_, _, p, rows, width) add(p, rows * width) end
    local e = m:embed(ids)
    m.trace = nil
    add(e, m.dim)
    return e, all
end
section("the library as it ships: near the exact embedding, the same bits on any threads", function()
    if not N then io.write("[SKIP] no native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n") return end
    for _, case in ipairs({ { "A", A_path, TEXTS }, { "B", B_path, B_TEXTS } }) do
        local mn = assert(open_model(case[2], { kernels = N }))
        local ms = assert(open_model(case[2], { kernels = NAT.S }))
        local dim, worst, same, threads, why = mn.dim, 1, true, true, nil
        for i, ids in ipairs(case[3]) do
            local e, want = staged(mn, ids)
            local s, got = staged(ms, ids)
            worst = math.min(worst, cosine(s, NT.floats_of(e, dim), dim))
            same = same and same_bits(want, got)
            for _, t in ipairs({ 3, 8 }) do
                N.threads(t)
                local ok, w = same_bits(got, select(2, staged(ms, ids)))
                N.threads(1)
                if not ok then threads, why = false, ("text %d, %d threads: %s"):format(i, t, w) end
            end
        end
        check(("%s: every text's cosine to the exact embedding ≥ %s (worst %.9f)%s"):format(case[1], NT.FAST_COSINE, worst,
            NAT.fast and ", by other bits on the way: the fast path was taken" or ", and the same bits at every stage"),
            worst >= NT.FAST_COSINE and same == not NAT.fast)
        check(case[1] .. ": 3 and 8 threads, the bits of 1 thread at every stage", threads, why)
    end
end)

section("a model without token types: no type row is added", function()
    local o = {}
    for k, v in pairs(A_OPTS) do o[k] = v end
    o.drop = { "token_types.weight" }
    local path, ref = write_model("a_no_types", o)
    local m = assert(open_model(path, { kernels = K }))
    check("it loads, with no type row", m.types == nil and m.trow == nil)
    local worst, far = 1, 1
    for _, ids in ipairs(TEXTS) do
        worst = math.min(worst, cosine(m:embed(ids), reference(ref, ids, { no_type = true }), 32))
        far = math.min(far, cosine(m:embed(ids), reference(ref, ids), 32))
    end
    check(("the reference without a type row: every text's cosine ≥ 0.99999 (worst %.9f); with one: far (%.6f)")
        :format(worst, far), worst >= 0.99999 and far > -1 and far < 0.9999)
    if N then
        local mn = assert(open_model(path, { kernels = N }))
        check("the twin and the C library: the same bits", same_bits(bits_of(m:embed(TEXTS[3]), 32),
            bits_of(mn:embed(TEXTS[3]), 32)))
    end
end)

section("ids: errors, not guesses", function()
    local m = assert(open_model(A_path, { kernels = K }))
    for _, ids in ipairs({ {}, { -1 }, { 20 }, { 1.5 }, { "3" }, "3" }) do
        local ok, err = pcall(m.embed, m, ids)
        check(("ids %s are refused"):format(type(ids) == "table" and ("{" .. table.concat(ids, ",") .. "}") or ids),
            not ok and tostring(err):find("bert: ", 1, true), tostring(err))
    end
    local long = {}
    for i = 1, 41 do long[i] = 1 end
    local ok, err = pcall(m.embed, m, long)
    check("41 ids for a context of 40 are refused", not ok and tostring(err):find("1 to 40", 1, true), tostring(err))
    long[41] = nil
    check("exactly 40 are embedded", pcall(m.embed, m, long))
end)

section("what the engine does not compute is refused by name", function()
    local small = { d = 32, n_layer = 1, n_ff = 32, n_head = 2, vocab = 4, ctx = 8, eps = 1e-12 }
    local function with(t)
        local o = {}
        for k, v in pairs(small) do o[k] = v end
        for k, v in pairs(t) do o[k] = v end
        return o
    end
    for _, case in ipairs({
        { "another architecture", with({ arch = "nomic-bert" }), "architecture is nomic-bert" },
        { "CLS pooling", with({ kv_set = { ["bert.pooling_type"] = { "bert.pooling_type", "u32", 2 } } }), "pooling cls" },
        { "no pooling", with({ kv_set = { ["bert.pooling_type"] = { "bert.pooling_type", "u32", 0 } } }), "pooling none" },
        { "causal attention", with({ kv_set = { ["bert.attention.causal"] = { "bert.attention.causal", "bool", true } } }),
            "causal" },
        { "experts", with({ kv_extra = { { "bert.expert_count", "u32", 4 } } }), "experts" },
        { "a fused attn_qkv", with({ tensors_extra = { { name = "blk.0.attn_qkv.weight", dims = { 32, 96 }, type = 0,
            data = ("\0"):rep(4 * 32 * 96) } } }), "blk.0.attn_qkv.weight is a tensor this graph does not compute" },
        { "q norms, in any layer", with({ n_layer = 2, tensors_extra = { { name = "blk.1.attn_q_norm.weight", dims = { 32 },
            type = 0, data = ("\0"):rep(128) } } }), "blk.1.attn_q_norm.weight is a tensor this graph does not compute" },
        { "a missing pooling type", with({ drop = { "bert.pooling_type" } }), "pooling_type is missing" },
        { "more layers than the file has tensors",
            with({ kv_set = { ["bert.block_count"] = { "bert.block_count", "u32", 4294967295 } } }),
            "bert.block_count is 4294967295, for a file of " },
        { "a feed-forward beyond any model's", with({ kv_set = {
            ["bert.feed_forward_length"] = { "bert.feed_forward_length", "u32", 2 ^ 24 } } }),
            "MB of working memory, beyond any model in a file of 0.0 MB" },
        { "a missing weight", with({ drop = { "blk.0.ffn_up.weight" } }), "blk.0.ffn_up.weight" },
        { "a missing position table", with({ drop = { "position_embd.weight" } }), "position_embd.weight" },
        { "kv heads other than the heads", with({ kv_extra = { { "bert.attention.head_count_kv", "u32", 1 } } }),
            "head_count_kv other than head_count is not computed" },
        { "an embedding length the heads don't divide", with({ n_head = 3 }),
            "embedding_length is not a multiple of head_count" },
        { "k norms", with({ tensors_extra = { { name = "blk.0.attn_k_norm.weight", dims = { 32 }, type = 0,
            data = ("\0"):rep(128) } } }), "blk.0.attn_k_norm.weight is a tensor this graph does not compute" },
        { "a token type table with no row (it would be read past its end)", with({ drop = { "token_types.weight" },
            tensors_extra = { { name = "token_types.weight", dims = { 32, 0 }, type = 0, data = "" } } }),
            "token_types.weight has no row" },
        { "a token type table that is no matrix (1-D)", with({ drop = { "token_types.weight" },
            tensors_extra = { { name = "token_types.weight", dims = { 64 }, type = 0, data = ("\0"):rep(256) } } }),
            "token_types.weight is 64, not a matrix" },
        { "a token embedding that is no matrix (1-D)", with({ drop = { "token_embd.weight" },
            tensors_extra = { { name = "token_embd.weight", dims = { 128 }, type = 0, data = ("\0"):rep(512) } } }),
            "token_embd.weight is 128, not a matrix" },
    }) do
        local p = write_model("refuse_" .. case[1]:gsub("%W", "_"), case[2])
        local m, why = open_model(p, { kernels = K })
        check(case[1] .. " is refused, by name", m == nil and tostring(why):find(case[3], 1, true), tostring(why))
    end
end)

-- (a buffer left out of the sum is a size that a file may claim freely)
section("the working memory that is checked at load is the memory it takes", function()
    local tensor = require("luamemo.nn.tensor")
    local loader, kernels_of = tensor.loader, tensor.kernels
    local asked, took, counting = nil, 0, false
    local function counted(name, size, fn)
        local real = tensor[name]
        return H.with(tensor, name, function(n) if counting then took = took + size * n end; return real(n) end, fn)
    end
    local m = counted("floats", 4, function() return counted("bytes", 1, function() return counted("mapped", 1, function()
        return H.with(tensor, "kernels", function(...) counting = true; return kernels_of(...) end, function()
            return H.with(tensor, "loader", function(...)
                local L = loader(...)
                local room = L.room
                function L.room(bytes) asked = bytes; return room(bytes) end
                return L
            end, open_model, A_path, { kernels = K })
        end)
    end) end) end)
    -- (beside it: the token type's row, one row, the pooled vector and the 1/n of the mean)
    local rest = 4 * (3 * m.dim + m.n_ctx)
    check("byte for byte", asked ~= nil and asked + rest == took, ("%s + %d asked, %d taken"):format(asked, rest, took))
end)

section("the trace hook: llama.cpp's stages", function()
    local m = assert(open_model(A_path, { kernels = K }))
    local seen = {}
    m.trace = function(stage, layer, _, rows, width)
        if layer == nil or layer == 0 then seen[#seen + 1] = stage .. ":" .. rows .. "x" .. width end
    end
    m:embed({ 2, 7, 3 })
    local want = { "inp_embd:3x32", "inp_norm:3x32", "Qcur:3x32", "Kcur:3x32", "Vcur:3x32", "kqv_out:3x32",
                   "attn_out:3x32", "ffn_inp:3x32", "ffn_up:3x48", "ffn_gelu:3x48", "ffn_out:3x32", "l_out:3x32",
                   "result_embd:3x32", "pooled:1x32" }
    check("each stage once (layer 0), with its shape", table.concat(seen, " ") == table.concat(want, " "),
        table.concat(seen, " "))
end)

os.execute("rm -rf " .. q(base))
T.finish()
