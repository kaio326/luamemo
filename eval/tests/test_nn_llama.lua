-- eval/tests/test_nn_llama.lua — luamemo.nn.llama, the own engine's decoder (plan Phases 6.7, 7.4, 20), on GGUF files
-- written here (H.gguf): small models of random weights whose every number is known.
--
-- What is checked, and against what:
--   * the pure-Lua kernels and the C library give the same logits, bit for bit, step after step and for a prompt's
--     rows at once (KV f32, f16 and q8_0; every weight type the engine computes, the repacked ones included; 1–8
--     threads)
--   * the C library as it ships: on arm64 its fast path, every row within NT.FAST_COSINE of the exact logits; elsewhere
--     the same bits; on any thread count its own bits. (Everything else here runs the library computing exactly)
--   * a prompt (llama.cpp's batch path): every row and the last row alone against the reference and against the same
--     tokens as steps; a one-token prompt is a step bit for bit; chunks of llama.UBATCH are the same bits as the chunks
--     as separate calls; generation goes on from the prompt's cache; refusals change nothing
--   * the logits agree with a reference written here in float64 (no kernel; rounded only where llama.cpp rounds: the
--     weights, each matmul's input to its type's kernels.VEC, and for the cache K, V, q and the probabilities to F16, or
--     q and K to Q8_0 when K is held so), the graph worked out from its definition: RMS norm, adjacent-pair RoPE,
--     grouped-query attention, SwiGLU, residuals, biases, a tied head.
--     The reference can tell: a reference with another RoPE pairing, the default frequency base, the default
--     attention scale or the default epsilon is far from the engine (so the engine takes them from the file)
--   * every constant comes from the file's metadata, or llama.cpp's default when the file has none
--   * llama.cpp's rule for the repacked Q4_K kernel: a matmul weight with a multiple of 8 rows; never token_embd
--   * a prompt cut short (opts.cut) at any layer of any chunk: nil, the position as before, the next results unchanged
--   * the context: exactly ctx steps run, one more is a clean error; reset starts again at position 0; its size never
--     changes a bit of the results
--   * what the engine does not compute is refused by name: another architecture, rope scaling, experts, a tensor the
--     graph does not read, a rope dimension that is not the head size, a weight type it has no kernel for, a wrong
--     shape, a norm that holds a NaN; bad options and tokens outside the vocabulary are errors.
--   * a Qwen3.5 (plan 20.2), in all of the above: gated delta nets beside attention, q and k normed, a gate on the
--     heads' outputs, RoPE on part of a head — a reference without any one of them is far from the engine; which layers
--     are which; a reset and a cut prompt start its states from nothing
--   * the heads' size is the file's own where it gives one; another family (plan 20.1) is read under its own keys and
--     its description's names
--   * no kernel writes past a buffer of the model's, whatever sizes the file gives (NT.fenced)
--   * LuaJIT records no trace through llama.lua or lm.lua (they turn the compiler off for their functions, plan 7.9 (f))
-- Bit-exactness with llama.cpp itself is a dev check on real models (plan.md 6.7: CI has no llama.cpp).
--
--   luajit eval/tests/run.lua --only nn_llama

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn llama")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local pure = require("luamemo.nn.kernels_pure")
local gguf = require("luamemo.nn.gguf")
local llama = require("luamemo.nn.llama")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.project("nn_llama")

-- the C library, built as a user builds it (into <data dir>/native)
local NT = require("eval.nn.nn_test")
local NAT = NT.native(base)
local K, N = NAT.K, NAT.N

-- seeded: the same model every run
local _, normal, irand = NT.random(20261212)

local f32 = require("luamemo.native.floats").f32
local cosine, bits_of, same_bits = NT.cosine, NT.bits_of, NT.same_bits

-- A weight of d_out rows of d_in values in type `wt` → its bytes, and its values as the engine reads them (a Lua list
-- of doubles, row after row). F32 / F16 / BF16 / Q8_0 are written from random values; Q5_0 / the K-quants are random
-- bytes with small scales (any bytes are a valid block), their values read back through the twin's dequantisation.
local function make_weight(wt, d_in, d_out, sigma)
    local n = d_in * d_out
    local x = ffi.new("float[?]", n)
    for i = 0, n - 1 do x[i] = normal() * sigma end
    local bytes
    if wt == "f32" then
        bytes = ffi.string(x, 4 * n)
    elseif wt == "f16" or wt == "bf16" or wt == "q8_0" then
        local out = ffi.new("uint8_t[?]", kernels.row_bytes(wt, d_in) * d_out)
        K.quant(wt, x, d_out, d_in, out)
        bytes = ffi.string(out, ffi.sizeof(out))
    else
        local nb = kernels.row_bytes(wt, d_in) * d_out
        local p = ffi.new("uint8_t[?]", nb)
        for i = 0, nb - 1 do p[i] = irand(256) end
        -- (a block scale per type, so every type's weights have about sigma's size: its largest code times its scales)
        local s = assert(({ q5_0 = 0.004, q2_k = 0.01, q3_k = 0.004, q4_k = 0.0006, q5_k = 0.0003,
                            q6_k = 0.0001, iq4_xs = 0.0001, iq4_nl = 0.0005, q4_0 = 0.008 })[wt],
            "make_weight: no block scale for " .. wt) * sigma
        NT.each_scale(wt, n, function(o)
            local h = pure.f32_to_f16(math.abs(normal()) * s + 1e-6)
            p[o] = h % 256; p[o + 1] = math.floor(h / 256)
        end)
        bytes = ffi.string(p, nb)
    end
    return bytes, NT.values(K, wt, bytes, n)
end

-- A model of the graph's families: o is NT.decoder_layout's and NT.model's (kv_extra, tensors_extra, drop, kv_set), with
-- the weights' types: o.types[layer][q, k, v, o, gate, up, down; a delta layer's qkv, z, alpha, beta, o], o.tok, o.out
-- ("f32" when not named; no o.out: a tied head). → path, ref (the values the reference computes with)
local function write_model(name, o)
    local kv, layout, hd = NT.decoder_layout(o)
    local B = NT.model(kv, o, make_weight, normal)
    local s_in = 1 / math.sqrt(o.d)
    local sigma = { tok = 1, q = 2 * s_in, k = 2 * s_in, v = s_in, o = s_in, gate = 2 * s_in, up = s_in,
                    down = 1 / math.sqrt(o.n_ff), out = 2 * s_in,
                    qkv = 2 * s_in, z = 2 * s_in, taps = 0.6, alpha = 2 * s_in, beta = 2 * s_in }
    for _, t in ipairs(layout) do
        if t.d_out then
            local types = t.layer and (o.types or {})[t.layer] or o   -- (tok and out are of no layer)
            B.weight(t.name, types[t.what] or "f32", t.d_in, t.d_out, sigma[t.what])
        else
            B.vector(t.name, t.d_in, t.around)
        end
    end
    local path = base .. "/" .. name .. ".gguf"
    B.write(path)
    B.ref.o, B.ref.hd = o, hd
    return path, B.ref
end

-- what write_model takes, with t's entries in place of o's → a table of its own
local function variant(o, t)
    local out = {}
    for k, v in pairs(o) do out[k] = v end
    for k, v in pairs(t) do out[k] = v end
    return out
end

-- ── the float64 reference ─────────────────────────────────────────────────────────────────────────────────────────
-- A matmul's input as llama.cpp hands it to the weight type's dot (kernels.VEC: F16 / BF16 rounded, Q8_0 / Q8_K
-- quantised by the twin, which gives ggml's bytes): the reference's x as floats, rounded so, read back. F32 weights
-- take x as it is.
local function rounded(x, wt)
    local vt = kernels.VEC[wt]
    if not vt then return x end
    local n = #x
    local f = ffi.new("float[?]", n)
    for i = 1, n do f[i - 1] = x[i] end
    local qb = ffi.new("uint8_t[?]", kernels.row_bytes(vt, n))
    K.quant(vt, f, 1, n, qb)
    local out = {}
    if vt == "q8_k" then   -- (no dequantisation of Q8_K in the kernels: input only) a float d, then 256 int8
        local qi = ffi.cast("int8_t *", qb)
        for b = 0, n / 256 - 1 do
            local d = ffi.cast("float *", qb + 292 * b)[0]
            for i = 0, 255 do out[256 * b + i + 1] = d * qi[292 * b + 4 + i] end
        end
    else
        local y = ffi.new("float[?]", n)
        K.dequant(vt, qb, n, y)
        for i = 0, n - 1 do out[i + 1] = y[i] end
    end
    return out
end

-- The graph from its definition, in doubles, each matmul's input rounded as llama.cpp rounds it (rounded, above), and
-- with how.kv "f16" the cache as llama.cpp keeps it with flash attention off: K and V stored as F16, and the two
-- attention matmuls' inputs (q against K, the probabilities against V) converted to F16 as for any F16 weight. What
-- is left between it and the engine is float32 and the order of additions. how.kv "q8_0": as f16, but each head's q and
-- k are first multiplied by the Hadamard matrix (from its definition) when the head size is a multiple of 64, then K is
-- stored, and q converted, as Q8_0. how.pairing: "adjacent" (GGUF's permuted
-- q / k: RoPE NORM) or "halves" (NEOX) (default: halves for a file with rope.dimension_sections); how.base / how.scale /
-- how.eps / how.n_rot: the constants to use (default: the file's, or llama.cpp's defaults). how.without: a set of what
-- to leave out of a Qwen3.5: qk_norm, out_gate, and of its delta layers conv (the tokens before this one), state (the
-- same), correction (S k).
local function f16r(v) return pure.f16_to_f32(pure.f32_to_f16(f32(v))) end
local function as_is(v) return v end
-- v's heads of hd values, each times H / √hd, H[i][j] = (−1)^(bits set in i AND j) (hd a power of 2)
local function hadamard(v, hd)
    local out = {}
    for h = 0, #v / hd - 1 do
        for i = 0, hd - 1 do
            local s = 0
            for j = 0, hd - 1 do
                local b, odd = bit.band(i, j), false
                while b ~= 0 do odd = not odd; b = bit.band(b, b - 1) end
                s = s + (odd and -1 or 1) * v[h * hd + j + 1]
            end
            out[h * hd + i + 1] = s / math.sqrt(hd)
        end
    end
    return out
end
local function sigmoid(v) return 1 / (1 + math.exp(-v)) end
-- The two kinds of layer, each from its normed input h to what it adds to x. R: what reference(), below, gives them: o,
-- hd, how, without, eps, its mat, norm and rope, the weights W and V, and st, what the tokens before left.
-- a gated delta net from its definition (Qwen3.5's layers without attention); p: the tensors' prefix
local function ref_delta(R, l, p, h)
    local D, mat, without = R.o.delta, R.mat, R.without
    local n, heads = D.size, D.heads
    local rows, taps = R.st.rows[l], R.W[p .. "ssm_conv1d.weight"].v
    rows[#rows + 1] = mat(p .. "attn_qkv.weight", h)
    local y = {}   -- (each channel's last D.taps values times its taps, the oldest first, then silu)
    for c = 1, (2 * D.kheads + heads) * n do
        local s = 0
        for j = without.conv and D.taps - 1 or 0, D.taps - 1 do
            local row = rows[#rows - (D.taps - 1) + j]
            if row then s = s + row[c] * taps[(c - 1) * D.taps + j + 1] end
        end
        y[c] = s * sigmoid(s)
    end
    local z, g, b = mat(p .. "attn_gate.weight", h), mat(p .. "ssm_alpha.weight", h), mat(p .. "ssm_beta.weight", h)
    local dt, a = R.V[p .. "ssm_dt.bias"], R.V[p .. "ssm_a"]
    for i = 1, heads do
        g[i], b[i] = math.exp(math.log(1 + math.exp(g[i] + dt[i])) * a[i]), sigmoid(b[i])
    end
    local A = NT.delta_step(D, y, without.state and {} or R.st.S[l], g, b, R.eps, without.correction)
    A = R.norm(A, p .. "ssm_norm.weight")
    for i = 1, heads * n do A[i] = A[i] * z[i] * sigmoid(z[i]) end
    return mat(p .. "ssm_out.weight", A)
end
-- attention over the tokens so far, this one (at position pos) the last
local function ref_attention(R, l, p, h, pos)
    local o, hd, how, mat, norm, st = R.o, R.hd, R.how, R.mat, R.norm, R.st
    local q8 = how.kv == "q8_0"
    local r16 = (how.kv == "f16" or q8) and f16r or as_is   -- (V's values and the probabilities)
    local rk = how.kv == "f16" and f16r or as_is             -- (K's and q's; q8: whole rows, below)
    local scale = how.scale or (o.scale and f32(o.scale) or 1 / math.sqrt(hd))
    local Q = mat(p .. "attn_q.weight", h, p .. "attn_q.bias")
    local Kc = mat(p .. "attn_k.weight", h, p .. "attn_k.bias")
    local Vc = mat(p .. "attn_v.weight", h, p .. "attn_v.bias")
    local gate
    if o.out_gate then   -- (each head's q, then its gate)
        local both = Q
        Q, gate = {}, {}
        for hh = 0, o.n_head - 1 do
            for j = 1, hd do
                Q[hh * hd + j], gate[hh * hd + j] = both[2 * hh * hd + j], both[(2 * hh + 1) * hd + j]
            end
        end
    end
    if o.qk_norm and not R.without.qk_norm then
        Q, Kc = norm(Q, p .. "attn_q_norm.weight"), norm(Kc, p .. "attn_k_norm.weight")
    end
    R.rope(Q, o.n_head, pos); R.rope(Kc, o.n_head_kv, pos)
    if q8 then
        if hd % 64 == 0 and not how.unrotated then Q, Kc = hadamard(Q, hd), hadamard(Kc, hd) end
        Q, Kc = rounded(Q, "q8_0"), rounded(Kc, "q8_0")
    end
    for i = 1, o.n_head_kv * hd do Kc[i], Vc[i] = rk(Kc[i]), r16(Vc[i]) end
    st.K[l][pos], st.V[l][pos] = Kc, Vc
    local A = {}
    for hh = 0, o.n_head - 1 do
        local kvh = math.floor(hh / (o.n_head / o.n_head_kv))
        local s, mx = {}, -math.huge
        for t = 0, pos do
            local d = 0
            for j = 1, hd do d = d + rk(Q[hh * hd + j]) * st.K[l][t][kvh * hd + j] end
            if how.scores and l == 0 then how.scores[#how.scores + 1] = d end
            s[t] = d * scale
            if s[t] > mx then mx = s[t] end
        end
        local sum = 0
        for t = 0, pos do s[t] = math.exp(s[t] - mx); sum = sum + s[t] end
        for j = 1, hd do
            local a = 0
            for t = 0, pos do a = a + r16(s[t] / sum) * st.V[l][t][kvh * hd + j] end
            A[hh * hd + j] = gate and not R.without.out_gate and a * sigmoid(gate[hh * hd + j]) or a
        end
    end
    return mat(p .. "attn_output.weight", A, p .. "attn_output.bias")
end
local function reference(ref, how)
    how = how or {}
    local o, hd = ref.o, ref.hd
    local eps = how.eps or f32(o.eps)
    local fbase = how.base or (o.base and f32(o.base) or 10000)
    local W, V = ref.W, ref.V
    local function mat(name, x, bias)
        local w = W[name]
        x = rounded(x, w.type)
        local out = {}
        for r = 0, w.d_out - 1 do
            local s, off = 0, r * w.d_in
            for i = 1, w.d_in do s = s + w.v[off + i] * x[i] end
            out[r + 1] = s + (bias and V[bias] and V[bias][r + 1] or 0)
        end
        return out
    end
    local function norm(x, wname)   -- (each run of as many values as the weight has, by itself: the whole x, or a head)
        local out, w = {}, V[wname]
        for from = 0, #x - 1, #w do
            local ss = 0
            for i = 1, #w do ss = ss + x[from + i] * x[from + i] end
            local r = 1 / math.sqrt(ss / #w + eps)
            for i = 1, #w do out[from + i] = x[from + i] * r * w[i] end
        end
        return out
    end
    local n_rot = how.n_rot or o.n_rot or hd
    local pairing = how.pairing or (o.sections and "halves" or "adjacent")
    local function rope(v, heads, pos)
        for h = 0, heads - 1 do
            for i = 0, n_rot / 2 - 1 do
                local theta = pos * fbase ^ (-2 * i / n_rot)
                local c, s = math.cos(theta), math.sin(theta)
                local a, b
                if pairing == "halves" then a, b = h * hd + i + 1, h * hd + i + n_rot / 2 + 1
                else a, b = h * hd + 2 * i + 1, h * hd + 2 * i + 2 end
                local x0, x1 = v[a], v[b]
                v[a], v[b] = x0 * c - x1 * s, x0 * s + x1 * c
            end
        end
    end
    local st = { pos = 0, K = {}, V = {}, rows = {}, S = {} }   -- (rows, S: a delta layer's last rows and states)
    for l = 0, o.n_layer - 1 do st.K[l], st.V[l], st.rows[l], st.S[l] = {}, {}, {}, {} end
    local R = { o = o, hd = hd, how = how, without = how.without or {}, eps = eps, mat = mat, norm = norm, rope = rope,
                W = W, V = V, st = st }
    function st.step(token)
        local pos = st.pos
        local tw = W["token_embd.weight"]
        local x = {}
        for i = 1, o.d do x[i] = tw.v[token * o.d + i] end
        for l = 0, o.n_layer - 1 do
            local p = "blk." .. l .. "."
            local h = norm(x, p .. "attn_norm.weight")
            local Ov = W[p .. "attn_qkv.weight"] and ref_delta(R, l, p, h) or ref_attention(R, l, p, h, pos)
            for i = 1, o.d do x[i] = x[i] + Ov[i] end
            h = norm(x, p .. (o.ffn_norm or "ffn_norm") .. ".weight")
            local G = mat(p .. "ffn_gate.weight", h, p .. "ffn_gate.bias")
            local U = mat(p .. "ffn_up.weight", h, p .. "ffn_up.bias")
            for i = 1, o.n_ff do U[i] = G[i] / (1 + math.exp(-G[i])) * U[i] end
            local Dn = mat(p .. "ffn_down.weight", U, p .. "ffn_down.bias")
            for i = 1, o.d do x[i] = x[i] + Dn[i] end
        end
        local h = norm(x, "output_norm.weight")
        st.pos = pos + 1
        return mat(W["output.weight"] and "output.weight" or "token_embd.weight", h)
    end
    return st
end

local function open_model(path, opts)
    local g = assert(gguf.open(path))
    local m, why = llama.load(g, opts)
    return m, why, g
end

-- runs tokens through a model → { the logits' bits per step }, { the logits as floats per step }
local function run(m, tokens)
    local bits, vals = {}, {}
    for s, t in ipairs(tokens) do
        local lg = m:step(t)
        bits[s] = bits_of(lg, m.vocab_size)
        local v = ffi.new("float[?]", m.vocab_size)
        ffi.copy(v, lg, 4 * m.vocab_size)
        vals[s] = v
    end
    return bits, vals
end

-- ── the models ────────────────────────────────────────────────────────────────────────────────────────────────────
-- A: every weight F32, every bias, grouped-query attention (4 heads on 2), an output.weight of its own, constants far
-- from the defaults (so a default used instead shows)
local A_OPTS = { d = 32, n_layer = 2, n_ff = 48, n_head = 4, n_head_kv = 2, vocab = 19, ctx_train = 64,
                 eps = 0.05, base = 7, scale = 0.6, bias = true, out = "f32" }
local A_path, A_ref = write_model("a_f32", A_OPTS)
-- B: every weight type, each where a real model has it, a tied Q4_K head, no freq_base or scale in the file (llama.cpp's
-- defaults), multi-query attention (4 heads on 1), the default context (8192 in the file: at most 4096)
local B_OPTS = { d = 256, n_layer = 2, n_ff = 256, n_head = 4, n_head_kv = 1, vocab = 24, ctx_train = 8192,
                 eps = 1e-5, tok = "q4_k",
                 types = { [0] = { q = "q4_k", k = "q4_0", v = "q5_0", o = "f16", gate = "bf16", up = "iq4_xs", down = "q4_k" },
                           [1] = { q = "q6_k", k = "q4_k", v = "iq4_nl", o = "q8_0", gate = "q2_k", up = "q5_k", down = "q3_k" } } }
local B_path, B_ref = write_model("b_types", B_OPTS)
-- C: heads whose size the file gives (plan 20.1), no share of the embedding: 3 on 1, each of 32 values over an embedding
-- of 32, so a row of q is three times as wide, and wider than the feed-forward
local C_OPTS = { d = 32, n_layer = 2, n_ff = 32, n_head = 3, n_head_kv = 1, hd = 32, vocab = 19, ctx_train = 64,
                 eps = 1e-3, base = 50, bias = true,
                 types = { [0] = { q = "q8_0", o = "f16" }, [1] = { q = "f16", k = "q8_0", o = "q8_0" } } }
local C_path, C_ref = write_model("c_heads", C_OPTS)
-- D: a Qwen3.5 (plan 20.2): a gated delta net, attention, a delta net again, whose 4 heads of 68 values (a whole run of
-- 64 in the kernel, and a rest) on 2 pairs of q and k are wider than the attention's 2 of 64 on 1, the feed-forward and
-- the embedding; RoPE on the first 16 values of a head; a tied head
local D_OPTS = NT.qwen35({ d = 32, n_layer = 3, n_ff = 48, n_head = 2, n_head_kv = 1, hd = 64, n_rot = 16,
                           sections = { 3, 3, 2, 0 }, vocab = 19, ctx_train = 64, eps = 1e-3, base = 50,
                           delta = { taps = 4, size = 68, heads = 4, kheads = 2, interval = 2 },
                           types = { [0] = { qkv = "q8_0", z = "f16", alpha = "q8_0", o = "f16" },
                                     [1] = { q = "q8_0", k = "f16", o = "q8_0" },
                                     [2] = { qkv = "f16", z = "q8_0", beta = "q8_0", o = "bf16", down = "f16" } } })
local D_path, D_ref = write_model("d_qwen35", D_OPTS)
-- the kinds of cache each model runs with: A's heads of 8 values fit no Q8_0 block, B's of 64 do (rotated), C's too
-- (not rotated), D's as B's
local KINDS = { A = { "f32", "f16" }, B = { "f32", "f16", "q8_0" }, C = { "f32", "f16", "q8_0" },
                D = { "f32", "f16", "q8_0" } }
local A_TOKENS = { 3, 0, 18, 3, 7, 11 }   -- (C's and D's too: the same vocabulary)
local B_TOKENS = { 5, 23, 0, 5, 12 }

-- Every buffer of the engine ends where memory with no access begins: a write past one ends the process there. First, so
-- that no later section computes with a buffer too short, which would show as a crash somewhere else or not at all. 20
-- rows over the whole padded length, more than a slot of the attention's scratch holds (kernels.ATTN_BLOCK), and one
-- slot of it instead of one a thread: a slot too short would else run into the next one's.
io.write("(a crash here: a kernel was handed a buffer too short)\n"); io.flush()
section("whatever sizes a file gives: no write past a buffer", function()
    local FENCE, ids = NT.fenced(), {}
    for i = 1, 20 do ids[i] = i % 19 end
    for _, model in ipairs({ { "A", A_path }, { "B", B_path }, { "C", C_path }, { "D", D_path } }) do
        for _, kv in ipairs(KINDS[model[1]]) do
            for _, k in ipairs({ K, N }) do
                local m = H.with(kernels, "ATTN_SLOTS", 1, FENCE.tensors, function()
                    local m = assert(open_model(model[2], { kernels = k, kv = kv, ctx = 60 }))
                    m:prompt(ids, { logits = "all" }); m:prompt(ids); m:step(1)
                    return m
                end)
                check(("%s, KV %s, %s kernels"):format(model[1], kv, k == K and "the twin's" or "the C"), m.pos == 41)
                FENCE.release(0)
            end
        end
    end
end)

section("constants: each from the file's metadata, or llama.cpp's default when the file has none", function()
    local m, why = open_model(A_path, { kernels = K })
    check("A loads", m ~= nil, why)
    if not m then return end
    local c = m.constants
    check("sizes from the file (embedding 32, 2 layers, ffn 48, 4 heads on 2, head size 8)",
        c.n_embd == 32 and c.n_layer == 2 and c.n_ff == 48 and c.n_head == 4 and c.n_head_kv == 2 and c.hd == 8
        and c.n_rot == 8 and c.group == 2)
    check("eps, freq_base, the attention scale: the file's f32 values", c.eps == f32(0.05) and c.freq_base == f32(7)
        and c.kq_scale == f32(0.6), ("%.9g %.9g %.9g"):format(c.eps, c.freq_base, c.kq_scale))
    check("ctx: the given one", select(1, open_model(A_path, { kernels = K, ctx = 5 })).ctx == 5)
    check("vocabulary from token_embd's rows", m.vocab_size == 19)
    local mb = assert(open_model(B_path, { kernels = K }))
    check("B: no freq_base in the file → 10000; no scale → 1/sqrtf(head size) as a float",
        mb.constants.freq_base == 10000 and mb.constants.kq_scale == f32(1 / f32(math.sqrt(64))))
    check("B: the default context is the file's, at most 4096", mb.ctx == 4096)
    check("B: a cache of f16 unless asked", mb.kv == "f16")
    local p0 = write_model("scale0", { d = 32, n_layer = 1, n_ff = 32, n_head = 2, n_head_kv = 2, vocab = 4,
        ctx_train = 16, eps = 1e-6, scale = 0 })
    local m0 = assert(open_model(p0, { kernels = K }))
    check("attention.scale 0 means unset (1/sqrtf(16))", m0.constants.kq_scale == f32(1 / f32(math.sqrt(16))))
    local pkv = write_model("no_kv_count", { d = 32, n_layer = 1, n_ff = 32, n_head = 2, n_head_kv = 2, vocab = 4,
        ctx_train = 16, eps = 1e-6, drop = { "llama.attention.head_count_kv" } })
    local mkv = assert(open_model(pkv, { kernels = K }))
    check("no head_count_kv: as many as the heads", mkv.constants.n_head_kv == 2)
    local cc = assert(open_model(C_path, { kernels = K })).constants
    check("C: the heads' size the file gives (32), a row of q 96, of k 32, the scale from that size", cc.hd == 32
        and cc.q_width == 96 and cc.kv_width == 32 and cc.kq_scale == f32(1 / f32(math.sqrt(32))))
    local undimmed = variant(C_OPTS, { drop = { "llama.rope.dimension_count" } })
    local mr, rwhy = open_model((write_model("no_rope_count", undimmed)), { kernels = K })
    check("no rope.dimension_count: the heads' size, not their share of the embedding", mr ~= nil
        and mr.constants.n_rot == 32, rwhy)
end)

section("the repacked Q2_K / Q4_K / IQ4_NL / Q4_0: a matmul weight with a multiple of 8 rows, never token_embd's"
        .. " rows", function()
    local m = assert(open_model(B_path, { kernels = K }))
    local L0, L1 = m.L[0], m.L[1]
    check("attn_q Q4_K of 256 rows → q4_kx8", L0.q.type == "q4_kx8")
    check("ffn_down Q4_K of 256 rows → q4_kx8", L0.dn.type == "q4_kx8")
    check("attn_k Q4_K of 64 rows → q4_kx8", L1.k.type == "q4_kx8")
    check("ffn_gate Q2_K of 256 rows → q2_kx8", L1.g.type == "q2_kx8")
    check("attn_v IQ4_NL of 64 rows → iq4_nlx8", L1.v.type == "iq4_nlx8")
    check("attn_k Q4_0 of 64 rows → q4_0x8", L0.k.type == "q4_0x8")
    check("the other types as they are", L0.v.type == "q5_0" and L0.o.type == "f16"
        and L0.g.type == "bf16" and L0.u.type == "iq4_xs" and L1.q.type == "q6_k" and L1.u.type == "q5_k"
        and L1.o.type == "q8_0" and L1.dn.type == "q3_k")
    -- (llama.cpp duplicates token_embd as the tied head, a matmul weight: repacked; the rows get_rows reads are not)
    check("token_embd Q4_K (24 rows): its rows not repacked; the tied head the same bytes, repacked (q4_kx8)",
        m.tok.type == "q4_k" and m.out.type == "q4_kx8" and m.out.ptr == m.tok.ptr)
    local mt20 = assert(open_model((write_model("b_tied20", variant(B_OPTS, { vocab = 20 }))), { kernels = K }))
    check("a tied head Q4_K of 20 rows → q4_k", mt20.out.type == "q4_k" and mt20.tok.type == "q4_k")
    local mo = assert(open_model((write_model("b_out24", variant(B_OPTS, { out = "q4_k" }))), { kernels = K }))
    check("output.weight Q4_K of 24 rows → q4_kx8 (a matmul weight)", mo.out.type == "q4_kx8")
    local m20 = assert(open_model((write_model("b_out20", variant(B_OPTS, { out = "q4_k", vocab = 20 }))), { kernels = K }))
    check("output.weight Q4_K of 20 rows → q4_k", m20.out.type == "q4_k")
end)

-- the reference's agreement, measured here once per case (a cosine near 1 for every step)
local function worst_cosine(vals, ref_steps, n)
    local worst = 1
    for s = 1, #vals do worst = math.min(worst, cosine(vals[s], ref_steps[s], n)) end
    return worst
end
local function ref_run(ref, tokens, how)
    local st, out = reference(ref, how), {}
    for s, t in ipairs(tokens) do out[s] = st.step(t) end
    return out
end

section("the logits agree with the float64 reference, and the reference can tell", function()
    for _, kv in ipairs({ "f32", "f16" }) do
        local m = assert(open_model(A_path, { kernels = K, kv = kv }))
        local _, vals = run(m, A_TOKENS)
        local w = worst_cosine(vals, ref_run(A_ref, A_TOKENS, { kv = kv }), 19)
        local need = kv == "f32" and 0.9999999 or 0.999999
        check(("A, KV %s: every step's cosine ≥ %s (worst %.9f)"):format(kv, need, w), w >= need)
    end
    local m = assert(open_model(A_path, { kernels = K, kv = "f32" }))
    local _, vals = run(m, A_TOKENS)
    for _, wrong in ipairs({
        { "RoPE on halves (NEOX) instead of adjacent pairs", { pairing = "halves" } },
        { "freq_base 10000 (the default) instead of the file's", { base = 10000 } },
        { "the default attention scale instead of the file's", { scale = 1 / math.sqrt(8) } },
        { "eps 1e-5 instead of the file's", { eps = 1e-5 } },
    }) do
        local w = worst_cosine(vals, ref_run(A_ref, A_TOKENS, wrong[2]), 19)
        check(("the engine is far from a reference with %s (worst %.6f)"):format(wrong[1], w), w > -1 and w < 0.9999)
    end
    for _, case in ipairs({ { "B (every type, the reference's activations rounded as llama.cpp's)", B_path, B_ref, B_TOKENS, 24 },
                            { "C (heads of the file's own size)", C_path, C_ref, A_TOKENS, 19 },
                            { "D (Qwen3.5: delta nets and attention)", D_path, D_ref, A_TOKENS, 19 } }) do
        for _, kv in ipairs(KINDS[case[1]:sub(1, 1)]) do
            local _, got = run(assert(open_model(case[2], { kernels = K, kv = kv })), case[4])
            local w = worst_cosine(got, ref_run(case[3], case[4], { kv = kv }), case[5])
            check(("%s, KV %s: every step's cosine ≥ 0.99999 (worst %.9f)"):format(case[1], kv, w), w >= 0.99999)
        end
    end
    local _, dvals = run(assert(open_model(D_path, { kernels = K, kv = "f32" })), A_TOKENS)
    for _, wrong in ipairs({
        { "q and k not normed", { without = { qk_norm = true } } },
        { "no gate on the heads' outputs", { without = { out_gate = true } } },
        { "RoPE on the whole head", { n_rot = 64 } },
        { "RoPE on adjacent pairs", { pairing = "adjacent" } },
        { "a convolution that sees this token only", { without = { conv = true } } },
        { "no state kept from token to token", { without = { state = true } } },
        { "no correction by what the state holds", { without = { correction = true } } },
    }) do
        local w = worst_cosine(dvals, ref_run(D_ref, A_TOKENS, wrong[2]), 19)
        check(("D is far from a reference with %s (worst %.6f)"):format(wrong[1], w), w > -1 and w < 0.9999)
    end
    -- the rotation (llama.cpp's default for a quantised K): the scores of a step rounded after it, not before. Rotated
    -- or not, q·k is nearly the same, so the logits tell little: the scores themselves are compared, each distance
    -- to its reference
    do
        local mb = assert(open_model(B_path, { kernels = K, kv = "q8_0" }))
        local got = {}
        mb.trace = function(stage, layer, ptr, _, n, head)
            if stage == "kq" and layer == 0 then for i = 0, n - 1 do got[#got + 1] = { head, i, ptr[i] } end end
        end
        run(mb, B_TOKENS)
        local function distance(how)
            local want, d = {}, 0
            how.kv, how.scores = "q8_0", want
            ref_run(B_ref, B_TOKENS, how)
            for i, g in ipairs(got) do d = math.max(d, math.abs(g[3] - want[i])) end
            return #want == #got and d or math.huge
        end
        local with, without = distance({}), distance({ unrotated = true })
        check(("B, KV q8_0: layer 0's scores are the rotated reference's (at most %.2g apart), not the unrotated "
            .. "one's (%.2g)"):format(with, without), with * 20 < without, #got)
    end
end)

section("the twin and the C library: the same logits, bit for bit", function()
    if not N then io.write("[SKIP] no native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n") return end
    for _, case in ipairs({ { "A", A_path, A_TOKENS }, { "B", B_path, B_TOKENS }, { "C", C_path, A_TOKENS },
                            { "D", D_path, A_TOKENS } }) do
        for _, kv in ipairs(KINDS[case[1]]) do
            local mp = assert(open_model(case[2], { kernels = K, kv = kv }))
            local mn = assert(open_model(case[2], { kernels = N, kv = kv }))
            local bp, bn = run(mp, case[3]), run(mn, case[3])
            local ok, why = true, nil
            for s = 1, #bp do
                local same, w = same_bits(bp[s], bn[s])
                if not same then ok, why = false, ("step %d: %s"):format(s, w); break end
            end
            check(("%s, KV %s: %d steps, every logit's bits equal"):format(case[1], kv, #case[3]), ok, why)
            -- (the thread pool, plan 7.3: the heads, the matmuls and swiglu shared among 3 and 8 threads)
            for _, t in ipairs({ 3, 8 }) do
                N.threads(t)
                local bt = run(assert(open_model(case[2], { kernels = N, kv = kv })), case[3])
                N.threads(1)
                local tok, twhy = true, nil
                for s = 1, #bp do
                    local same, w = same_bits(bp[s], bt[s])
                    if not same then tok, twhy = false, ("step %d: %s"):format(s, w); break end
                end
                check(("%s, KV %s, %d threads: the same bits"):format(case[1], kv, t), tok, twhy)
            end
        end
    end
    -- a context of 300 positions: past 256 the padded length grows to 512, over cells past the context's last position
    local mp = assert(open_model(A_path, { kernels = K, kv = "f16", ctx = 300 }))
    local mn = assert(open_model(A_path, { kernels = N, kv = "f16", ctx = 300 }))
    local ok, why = true, nil
    for s = 1, 300 do
        local t = (s * 7) % 19
        local same, w = same_bits(bits_of(mp:step(t), 19), bits_of(mn:step(t), 19))
        if not same then ok, why = false, ("step %d: %s"):format(s, w); break end
    end
    check("A, 300 steps with ctx 300 (the padded length 256, then 512): equal at every step", ok, why)
    -- and with 4 threads (a head's K·q grows past the matmul's split threshold: inside a head it stays on that thread)
    mp:reset()
    N.threads(4)
    local m4 = assert(open_model(A_path, { kernels = N, kv = "f16", ctx = 300 }))
    ok, why = true, nil
    for s = 1, 300 do
        local t = (s * 7) % 19
        local same, w = same_bits(bits_of(mp:step(t), 19), bits_of(m4:step(t), 19))
        if not same then ok, why = false, ("step %d: %s"):format(s, w); break end
    end
    N.threads(1)
    check("A, the same 300 steps with 4 threads: equal at every step", ok, why)
end)

-- a prompt's logits → { bits per row }, { floats per row } (rows: #ids for "all", 1 for "last")
local function run_prompt(m, ids, want)
    local lg = m:prompt(ids, { logits = want })
    local rows, V = want == "all" and #ids or 1, m.vocab_size
    local bits, vals = {}, {}
    for r = 1, rows do
        bits[r] = bits_of(lg + (r - 1) * V, V)
        local v = ffi.new("float[?]", V)
        ffi.copy(v, lg + (r - 1) * V, 4 * V)
        vals[r] = v
    end
    return bits, vals
end
local function all_same(a, b)
    if #a ~= #b then return false, ("%d rows against %d"):format(#a, #b) end
    for r = 1, #a do
        local same, w = same_bits(a[r], b[r])
        if not same then return false, ("row %d: %s"):format(r, w) end
    end
    return true
end
local A_PROMPT = { 3, 0, 18, 3, 7, 11, 2, 9, 9, 14, 1, 5 }
local B_PROMPT = { 5, 23, 0, 5, 12, 7, 19, 3, 3, 11, 22 }

section("a prompt: llama.cpp's batch path (rows at once), against the reference, steps and the C library", function()
    -- every row's logits ("all") against the float64 reference: the batch's own kernels, the causal mask in the batch.
    -- (B over 11 tokens and the steps after them, with each type tried in other slots: at worst 0.99998, the steps
    -- after the prompt with an F16 cache — hence 0.9999, five times that distance from 1)
    for _, case in ipairs({ { "A", A_path, A_ref, A_PROMPT, 19, { f32 = 0.9999999, f16 = 0.999999 } },
                            { "B", B_path, B_ref, B_PROMPT, 24, { f32 = 0.9999, f16 = 0.9999, q8_0 = 0.9999 } },
                            { "C", C_path, C_ref, A_PROMPT, 19, { f32 = 0.9999, f16 = 0.9999, q8_0 = 0.9999 } },
                            { "D", D_path, D_ref, A_PROMPT, 19, { f32 = 0.9999, f16 = 0.9999, q8_0 = 0.9999 }, 0.9999 } }) do
        for _, kv in ipairs(KINDS[case[1]]) do
            local ref = ref_run(case[3], case[4], { kv = kv })
            local m = assert(open_model(case[2], { kernels = K, kv = kv }))
            local _, vals = run_prompt(m, case[4], "all")
            local w = worst_cosine(vals, ref, case[5])
            check(("%s, KV %s: a prompt of %d, every row's cosine ≥ %s (worst %.9f)"):format(case[1], kv, #case[4],
                case[6][kv], w), w >= case[6][kv])
            -- the same tokens one at a time: another order of the same sums, so close but not the same bits (D is asked
            -- for less, its row's seventh: a last bit that turns a half of its F16 cache the other way is 1e-5 already)
            local least = case[7] or 0.99999
            local _, sv = run(assert(open_model(case[2], { kernels = K, kv = kv })), case[4])
            for r = 1, #sv do sv[r] = NT.floats_of(sv[r], case[5]) end
            local ws = worst_cosine(vals, sv, case[5])
            check(("%s, KV %s: every row against the same tokens as steps, cosine ≥ %s (worst %.9f)"):format(
                case[1], kv, least, ws), ws >= least)
            check(("%s, KV %s: the position after the prompt is its length"):format(case[1], kv), m.pos == #case[4])
            -- "last": llama.cpp's out_ids (the last layer's FFN, the norm and the head on the last row alone)
            local ml = assert(open_model(case[2], { kernels = K, kv = kv }))
            local _, lv = run_prompt(ml, case[4], "last")
            local wl = cosine(lv[1], ref[#ref], case[5])
            check(("%s, KV %s: the last row alone, cosine ≥ %s (%.9f)"):format(case[1], kv, case[6][kv], wl),
                wl >= case[6][kv])
            -- generation goes on from the prompt's cache
            local st = reference(case[3], { kv = kv })
            for _, t in ipairs(case[4]) do st.step(t) end
            local wg = 1
            for _, t in ipairs({ 4, 1, 4 }) do
                local lg = ml:step(t)
                local v = ffi.new("float[?]", case[5])
                ffi.copy(v, lg, 4 * case[5])
                wg = math.min(wg, cosine(v, st.step(t), case[5]))
            end
            check(("%s, KV %s: 3 steps after the prompt, cosine ≥ %s (worst %.9f)"):format(case[1], kv, case[6][kv], wg),
                wg >= case[6][kv])
        end
    end
    -- a one-token prompt is a step, bit for bit; so is a prompt after a prompt, row for row (each call one graph)
    for _, kv in ipairs({ "f32", "f16" }) do
        local ms, mp = assert(open_model(A_path, { kernels = K, kv = kv })), assert(open_model(A_path, { kernels = K, kv = kv }))
        local ok = true
        for _, t in ipairs(A_TOKENS) do
            if not same_bits(bits_of(ms:step(t), 19), bits_of(mp:prompt({ t }), 19)) then ok = false end
        end
        check(("KV %s: a prompt of one token is a step, %d times, bit for bit"):format(kv, #A_TOKENS), ok)
    end
    -- chunks of llama.UBATCH: a long prompt is computed as its chunks would be one call each, and no graph has more
    -- rows than UBATCH (the trace sees every stage's rows). B's chunks of 5, 5, 1 change the arithmetic (11 rows
    -- would reach the tiled Q4_K batch, 5 the row dots, 1 the step), so one graph of 11 is caught by the bits too.
    local saved = llama.UBATCH
    llama.UBATCH = 5
    for _, case in ipairs({ { "A", A_path, A_PROMPT, "5, 5, 2" }, { "B", B_path, B_PROMPT, "5, 5, 1" },
                            { "D", D_path, A_PROMPT, "5, 5, 2" } }) do
        local ids = case[3]
        for _, kv in ipairs(KINDS[case[1]]) do
            for _, want in ipairs({ "all", "last" }) do
                local m1 = assert(open_model(case[2], { kernels = K, kv = kv }))
                local m2 = assert(open_model(case[2], { kernels = K, kv = kv }))
                local most = 0
                m1.trace = function(_, _, _, rows) most = math.max(most, rows) end
                local whole = run_prompt(m1, ids, want)
                local parts = {}
                for i = 1, #ids, 5 do
                    local chunk = {}
                    for j = i, math.min(i + 4, #ids) do chunk[#chunk + 1] = ids[j] end
                    local b = run_prompt(m2, chunk, (want == "all" or i + 5 > #ids) and want or "last")
                    if want == "all" then for _, r in ipairs(b) do parts[#parts + 1] = r end else parts = b end
                end
                local ok, why = all_same(whole, parts)
                check(("%s, KV %s, UBATCH 5, a prompt of %d (\"%s\"): the same bits as its chunks of %s as calls"):format(
                    case[1], kv, #ids, want, case[4]), ok and m1.pos == #ids, why)
                check(("%s, KV %s, UBATCH 5 (\"%s\"): no graph has more than 5 rows (most %d)"):format(case[1], kv, want,
                    most), most == 5)
            end
        end
    end
    llama.UBATCH = saved
    check("llama.cpp's n_ubatch: 512", llama.UBATCH == 512)
    -- the twin and the C library, bit for bit: every row, the last row, 1, 3 and 8 threads (B: 11 rows reach the
    -- tiled Q4_K / Q6_K batch, 2–7 rows the row dots, F16 / BF16 the tinyBLAS batch)
    if not N then io.write("[SKIP] no native library for the prompt's twin check\n") return end
    for _, case in ipairs({ { "A", A_path, A_PROMPT }, { "B", B_path, B_PROMPT }, { "B, 6 rows", B_path, { 1, 2, 3, 4, 5, 6 } },
                            { "C", C_path, A_PROMPT }, { "D", D_path, A_PROMPT } }) do
        for _, kv in ipairs(KINDS[case[1]:sub(1, 1)]) do
            for _, want in ipairs({ "all", "last" }) do
                local bp = run_prompt(assert(open_model(case[2], { kernels = K, kv = kv })), case[3], want)
                for _, t in ipairs({ 1, 3, 8 }) do
                    N.threads(t)
                    local bn = run_prompt(assert(open_model(case[2], { kernels = N, kv = kv })), case[3], want)
                    N.threads(1)
                    local ok, why = all_same(bp, bn)
                    check(("%s, KV %s, \"%s\", %d thread%s: twin = C"):format(case[1], kv, want, t, t > 1 and "s" or ""),
                        ok, why)
                end
            end
        end
    end
    -- a prompt across the padded length: 300 tokens in a context of 300 (n_kv 256, then 512), chunks of 128
    llama.UBATCH = 128
    local long = {}
    for s = 1, 300 do long[s] = (s * 7) % 19 end
    local bp = run_prompt(assert(open_model(A_path, { kernels = K, kv = "f16", ctx = 300 })), long, "all")
    N.threads(4)
    local bn = run_prompt(assert(open_model(A_path, { kernels = N, kv = "f16", ctx = 300 })), long, "all")
    N.threads(1)
    llama.UBATCH = saved
    local ok, why = all_same(bp, bn)
    check("A, a prompt of 300 in a context of 300, chunks of 128, 4 threads: twin = C on every row", ok, why)
end)

-- The library as it ships (NT.native's S): on arm64 its fast path (plan 7.14), whose logits are only near the exact
-- ones — elsewhere the same bits. Its own bits never depend on the thread count.
section("the library as it ships: a prompt and the steps after it, near the exact logits, the same bits on any threads", function()
    if not N then io.write("[SKIP] no native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n") return end
    local long = {}
    for s = 1, 300 do long[s] = (s * 7) % 19 end
    local differ = 0
    for _, case in ipairs({ { "A", A_path, A_PROMPT, 19 }, { "B", B_path, B_PROMPT, 24 }, { "A, 300 tokens", A_path, long, 19 },
                            { "D", D_path, A_PROMPT, 19 } }) do
        for _, kv in ipairs(KINDS[case[1]:sub(1, 1)]) do
            local function go(k)   -- the rows of the prompt, then of 3 steps: bits, floats
                local m = assert(open_model(case[2], { kernels = k, kv = kv, ctx = #case[3] + 3 }))
                local bits, vals = run_prompt(m, case[3], "all")
                for _, t in ipairs({ 4, 1, 4 }) do
                    local lg, v = m:step(t), ffi.new("float[?]", case[4])
                    ffi.copy(v, lg, 4 * case[4])
                    bits[#bits + 1], vals[#vals + 1] = bits_of(lg, case[4]), v
                end
                return bits, vals
            end
            local want_bits, want = go(N)
            local got_bits, got = go(NAT.S)
            for r = 1, #want do want[r] = NT.floats_of(want[r], case[4]) end
            local worst = worst_cosine(got, want, case[4])
            local same = all_same(want_bits, got_bits)
            if not same then differ = differ + 1 end
            check(("%s, KV %s: every row's cosine to the exact logits ≥ %s (worst %.9f)%s"):format(case[1], kv,
                NT.FAST_COSINE, worst, NAT.fast and "" or ", and the same bits"), #got == #want
                    and worst >= NT.FAST_COSINE and (NAT.fast or same))
            for _, t in ipairs({ 3, 8 }) do
                N.threads(t)
                local bt = go(NAT.S)
                N.threads(1)
                check(("%s, KV %s, %d threads: the bits of 1 thread"):format(case[1], kv, t), all_same(got_bits, bt))
            end
        end
    end
    if NAT.fast then check("the fast path was taken: other bits than the exact ones in every run", differ == 2 * #KINDS.A + #KINDS.B + #KINDS.D, differ) end
end)

-- plan 7.12: ctx is a limit, never part of the arithmetic (llama.cpp rounds its own up to 256 positions). A context of
-- 300 or 303 computed over its own length would end the softmax in libm's expf, and an odd one take a prompt's K·q off
-- the F16 tiles: other bits.
section("the context is only a limit: the same bits whatever it is", function()
    local ids = {}
    for s = 1, 300 do ids[s] = (s * 7) % 19 end
    for _, kk in ipairs({ { "pure", K }, { "native", N } }) do
        if kk[2] then
            for _, kv in ipairs({ "f16", "f32" }) do
                local function run(ctx)
                    local m = assert(open_model(A_path, { kernels = kk[2], kv = kv, ctx = ctx }))
                    m:prompt({ unpack(ids, 1, 280) })
                    local rows = {}
                    for s = 281, 300 do rows[#rows + 1] = bits_of(m:step(ids[s]), 19) end
                    m:reset()
                    rows[#rows + 1] = bits_of(m:prompt(ids), 19)
                    return rows
                end
                local want = run(4096)
                for _, ctx in ipairs({ 300, 301, 303, 512 }) do
                    local ok, why = all_same(want, run(ctx))
                    check(("%s kernels, KV %s: a context of %d gives a context of 4096's bits (prompt and steps)")
                        :format(kk[1], kv, ctx), ok, why)
                end
            end
        end
    end
end)

section("a prompt's refusals: errors that change nothing", function()
    local m = assert(open_model(A_path, { kernels = K, ctx = 6 }))
    local function err(...) local ok, e = pcall(m.prompt, m, ...); return not ok and tostring(e) or "" end
    check("no list, an empty list", err(nil) ~= "" and err({}) ~= "" and err("3") ~= "")
    check("logits other than \"last\" or \"all\"", err({ 1 }, { logits = "first" }):find("last", 1, true) ~= nil)
    check("a token outside the vocabulary anywhere in the list, named", err({ 1, 2, 19 }):find("0..18", 1, true) ~= nil)
    check("more tokens than the context holds", err({ 1, 2, 3, 4, 5, 6, 7 }):find("context is full", 1, true) ~= nil)
    check("… and none of these moved the position", m.pos == 0)
    m:prompt({ 1, 2, 3, 4 })
    local e = err({ 5, 6, 7 })
    check("the refusal says what is used, what was asked and the limit", e:find("(6 positions): 4 used, 3 more asked", 1,
        true) ~= nil, e)
    -- the refused prompt left nothing behind: going on gives what a model never refused gives
    local after, fresh = bits_of(m:prompt({ 5, 6 }), 19), assert(open_model(A_path, { kernels = K, ctx = 6 }))
    check("a prompt that fills the context exactly", m.pos == 6)
    fresh:prompt({ 1, 2, 3, 4 })
    check("after a refusal the run goes on as if it had not been asked", same_bits(after, bits_of(fresh:prompt({ 5, 6 }), 19)))
end)

section("a prompt cut short (opts.cut, a time box): nil, and the run is where it was", function()
    local m = assert(open_model(A_path, { kernels = K }))
    H.with(llama, "UBATCH", 3, function()   -- (eight tokens: three chunks)
        local whole, asked = assert(open_model(A_path, { kernels = K })), 0
        whole:prompt({ 1, 2 })
        local want = bits_of(whole:prompt({ 3, 4, 5, 6, 7, 8, 9, 10 }, { cut = function() asked = asked + 1; return false end }), 19)
        local total = 3 * m.c.n_layer
        check("cut is asked before every layer of every chunk", asked == total, asked)
        m:prompt({ 1, 2 })
        local bad = {}
        for at = 1, total do
            local n = 0
            local r = m:prompt({ 11, 12, 13, 14, 15, 16, 17, 18 }, { cut = function() n = n + 1; return n == at end })
            if r ~= nil or m.pos ~= 2 or n ~= at then bad[#bad + 1] = at end
        end
        check("cut at any of them: no logits, nothing more asked, the position as before the call", #bad == 0,
            table.concat(bad, ", "))
        check("… and the next prompt gives the bits it gives without the cut ones",
            same_bits(want, bits_of(m:prompt({ 3, 4, 5, 6, 7, 8, 9, 10 }), 19)))
    end)
end)

section("the context: exactly ctx steps, then a clean error; reset starts again", function()
    local m = assert(open_model(A_path, { kernels = K, kv = "f32", ctx = 3 }))
    local first = bits_of(m:step(4), 19)
    m:step(5); m:step(6)
    check("three steps in a context of three", m.pos == 3)
    local ok, err = pcall(m.step, m, 7)
    check("the fourth is an error naming the full context", not ok and tostring(err):find("context is full", 1, true)
        and tostring(err):find("3 positions", 1, true), tostring(err))
    check("… and changes nothing", m.pos == 3)
    m:reset()
    check("reset: position 0", m.pos == 0)
    check("the same token at position 0 again: the same logits", same_bits(bits_of(m:step(4), 19), first))
    local m2 = assert(open_model(A_path, { kernels = K, kv = "f32", ctx = 3 }))
    m2:step(4); m2:step(9)
    m:step(9)
    check("after reset the cache is overwritten (a fresh model gives the same second step)",
        same_bits(bits_of(m.logits, 19), bits_of(m2.logits, 19)))
end)

-- The KV cache's memory (plan 7.4 (4)): each layer's K and V are anonymous mappings (tensor.mapped), so a page costs
-- memory once a position written lands on it, and V's layout is blocks of kernels.KV_BLOCK positions, so a short run
-- touches one block's pages — not a page per channel, as V transposed over the whole context would. Asked of the
-- kernel itself (mincore: the pages resident), each layer's K and V counted exactly against the layout's pages for the
-- positions written: a layout change, a cache allocated otherwise (zeroed, from the heap) or a read past the positions
-- written (a read maps a page too) shows here.
pcall(ffi.cdef, "int mincore(void *addr, size_t length, unsigned char *vec); int getpagesize(void);")
section("the KV cache: memory for the positions written only (K by position, V in blocks of 256 positions)", function()
    local PG = ffi.C.getpagesize()
    local function resident(p, n)
        local np = math.ceil(n / PG)
        local vec = ffi.new("unsigned char[?]", np)
        if ffi.C.mincore(p, n, vec) ~= 0 then return nil end
        local c = 0
        for i = 0, np - 1 do if bit.band(vec[i], 1) == 1 then c = c + 1 end end
        return c
    end
    -- the pages the layout's bytes of positions 0 … npos − 1 lie on: K [ctx][W], V [block][W][KV_BLOCK]
    local function pages_k(npos, W, kv) return math.ceil(npos * kernels.row_bytes(kernels.KV[kv].k, W) / PG) end
    local function pages_v(npos, W, es)
        local B, seen, n = kernels.KV_BLOCK, {}, 0
        for b = 0, math.floor((npos - 1) / B) do
            local inb = math.min(npos - b * B, B)
            for c = 0, W - 1 do
                local first = ((b * W + c) * B) * es
                for pg = math.floor(first / PG), math.floor((first + inb * es - 1) / PG) do
                    if not seen[pg] then seen[pg], n = true, n + 1 end
                end
            end
        end
        return n
    end
    local CTX = math.max(2048, PG)   -- (a row of CTX values is a page or more: 16 KB pages on macOS arm64)
    for _, kk in ipairs({ { "pure", K }, { "native", N } }) do
        if kk[2] then
            for _, kv in ipairs({ "f32", "f16", "q8_0" }) do
                -- (q8_0 on B, whose heads it fits; its K 34 bytes a 32 values, its V halves)
                local path, opts = A_path, A_OPTS
                if kv == "q8_0" then path, opts = B_path, B_OPTS end
                local W = opts.n_head_kv * (opts.d / opts.n_head)
                local es = kernels.row_bytes(kernels.KV[kv].v, 1)
                local m = assert(open_model(path, { kernels = kk[2], kv = kv, ctx = CTX }))
                local ktotal, vtotal = kernels.kv_bytes(kv, CTX, opts.n_head_kv, opts.d / opts.n_head)
                -- a prompt of 10, then one of 290: V's second block begun, K's rows of 300 positions
                local v10
                for _, n in ipairs({ 10, 290 }) do
                    local ids = {}
                    for i = 1, n do ids[i] = (i * 7 + n) % opts.vocab end
                    m:prompt(ids, { logits = "last" })
                    local ok, why = true, nil
                    for li = 0, opts.n_layer - 1 do
                        local rk, rv = resident(m.kc[li], ktotal), resident(m.vc[li], vtotal)
                        if n == 10 and li == 0 then v10 = rv end
                        local wk, wv = pages_k(m.pos, W, kv), pages_v(m.pos, W, es)
                        if ok and (rk ~= wk or rv ~= wv) then
                            ok, why = false, ("layer %d: K %s pages resident, %d by the layout; V %s, %d"):format(li,
                                tostring(rk), wk, tostring(rv), wv)
                        end
                    end
                    check(("%s kernels, KV %s, %d positions of %d: K's and V's resident pages are the layout's for "
                        .. "the positions written"):format(kk[1], kv, m.pos, CTX), ok, why)
                end
                -- the saving the layout is for: after 10 positions V holds one block's pages (W · 256 values), where V
                -- transposed over the whole context (a row of CTX values per channel, a page or more) holds one a channel
                local block = math.ceil(W * kernels.KV_BLOCK * es / PG)
                check(("%s kernels, KV %s: after 10 positions V holds one block's %d pages, fewer than one a channel "
                    .. "(%d)"):format(kk[1], kv, block, W), v10 == block and block < W and CTX * es >= PG, tostring(v10))
            end
        end
    end
end)

-- A buffer that is replaced waits for the GC, which does not see native memory: grown to each prompt's own size, prompts
-- each a token longer than the last left a whole set behind every time (review P7-L3: 259 MB where one prompt took 26).
-- So what is asked for over all of them is bounded by what the longest asks for alone (doubling: under four times).
section("a prompt's buffers: growing prompts do not leave a set behind each", function()
    local tensor = require("luamemo.nn.tensor")
    local LONGEST = 40
    -- the bytes tensor.floats and tensor.bytes are asked for while a model runs prompts of from … LONGEST tokens
    local function asked(from, want)
        local m = assert(open_model(A_path, { kernels = K, ctx = LONGEST }))
        local floats, bytes, sum = tensor.floats, tensor.bytes, 0
        tensor.floats = function(n, ...) sum = sum + 4 * n; return floats(n, ...) end
        tensor.bytes = function(n, ...) sum = sum + n; return bytes(n, ...) end
        local ok, err = pcall(function()
            for n = from, LONGEST do
                local ids = {}
                for i = 1, n do ids[i] = (i * 7) % A_OPTS.vocab end
                m:reset()
                m:prompt(ids, { logits = want })
            end
        end)
        tensor.floats, tensor.bytes = floats, bytes
        assert(ok, err)
        return sum, m
    end
    local function bounded(what, all, alone)
        check(("%s: prompts of 1 … %d tokens ask for less than four times what the last one does alone"):format(what,
            LONGEST), alone > 0 and all < 4 * alone, ("%d bytes against %d"):format(all, alone))
    end
    local rows, rows_alone = asked(1, "last"), asked(LONGEST, "last")
    local all, m = asked(1, "all")
    bounded("the row buffers", rows, rows_alone)
    -- (what "all" asks for beyond "last" is its one buffer: alone, or the row buffers' size would hide it)
    bounded("the buffer of every row's logits", all - rows, asked(LONGEST, "all") - rows_alone)
    check("the buffer of every row's logits never grows past the context", m.all_cap == LONGEST, tostring(m.all_cap))
    m:_rows(llama.UBATCH - 1)
    m:_rows(llama.UBATCH)
    check("the row buffers never grow past one UBATCH", m.cap == llama.UBATCH, tostring(m.cap))
end)

-- What L.room is asked is what the model then takes: a buffer, a layer or a state left out of the sum is a size that a
-- file may claim freely. Chunks of 128 tokens in a cache of 256: the rows are a chunk's, the cache is the whole context's.
section("the working memory that is checked at load is the memory a full context takes", function()
    local tensor = require("luamemo.nn.tensor")
    -- a model, and what its load asked L.room for
    local function loaded(path, opts)
        local loader, asked = tensor.loader, nil
        local m = assert(H.with(tensor, "loader", function(...)
            local L = loader(...)
            local room = L.room
            function L.room(bytes) asked = bytes; return room(bytes) end
            return L
        end, open_model, path, opts))
        return m, asked
    end
    H.with(llama, "UBATCH", 128, function()
        for _, case in ipairs({ { "A", A_path }, { "C", C_path }, { "D", D_path }, { "D, K in 8 bits", D_path, "q8_0" } }) do
            local m, asked = loaded(case[2], { kernels = K, kv = case[3] })
            local took = 0
            local function counted(name, size, fn)
                local real = tensor[name]
                return H.with(tensor, name, function(n) took = took + size * n; return real(n) end, fn)
            end
            m.cap = 0
            counted("floats", 4, function() counted("bytes", 1, function() counted("mapped", 1, function()
                m:_rows(128)
                m:_cache()
            end) end) end)
            check(case[1] .. ": byte for byte", asked ~= nil and asked == took, ("%s asked, %d taken"):format(asked, took))
        end
    end)
    -- a context longer than the default is the caller's wish: it refuses no file
    local long = write_model("a_long", variant(A_OPTS, { ctx_train = 65536 }))
    local function asks(ctx) return select(2, loaded(long, { kernels = K, ctx = ctx })) end
    local default = asks(4096)
    check("the cache counts up to the default context of 4,096 positions, and no further", asks(2048) < default
        and asks(65536) == default, default)
    -- the limit itself: 64 MB, or four times a larger file
    for _, case in ipairs({ { 1, 2 ^ 26 }, { 2 ^ 24, 2 ^ 26 }, { 2 ^ 24 + 1, 2 ^ 26 + 4 }, { 2 ^ 30, 2 ^ 32 } }) do
        local L = tensor.loader({ size = case[1] }, "x")
        L.room(case[2])
        local fits = L.err == nil
        L.room(case[2] + 1)
        check(("a file of %.0f bytes may take %.0f and no more"):format(case[1], case[2]), fits and L.err ~= nil
            and L.err:find("x: the sizes it gives need", 1, true), L.err)
    end
end)

section("tokens and options: errors, not guesses", function()
    local m = assert(open_model(A_path, { kernels = K }))
    for _, t in ipairs({ -1, 19, 1.5, "3", 0 / 0 }) do
        local ok, err = pcall(m.step, m, t)
        check(("token %s is refused, naming the range"):format(tostring(t)), not ok and tostring(err):find("0..18", 1, true),
            tostring(err))
    end
    check("a refused token leaves the position", m.pos == 0)
    for _, o in ipairs({ { ctx = 0 }, { ctx = 2.5 }, { ctx = "8" }, { ctx = 0 / 0 }, { ctx = 1 / 0 }, { ctx = 2 ^ 24 + 1 } }) do
        local mm, why = open_model(A_path, { kernels = K, ctx = o.ctx })
        check(("ctx %s is refused"):format(tostring(o.ctx)), mm == nil and why:find("ctx", 1, true), why)
    end
    local mm, why = open_model(A_path, { kernels = K, kv = "q4_0" })
    check("kv q4_0 is refused, naming the kinds there are", mm == nil and why:find("no KV cache of kind q4_0", 1, true)
        and why:find("f16, f32, q8_0", 1, true), why)
    mm, why = open_model(A_path, { kernels = K, kv = "q8_0" })
    check("kv q8_0 for A's heads of 8 values is refused, naming the block", mm == nil
        and why:find("q8_0 KV cache does not fit", 1, true) and why:find("multiple of 32", 1, true), why)
end)

section("what the engine does not compute is refused by name", function()
    local small = { d = 32, n_layer = 1, n_ff = 32, n_head = 2, n_head_kv = 2, vocab = 4, ctx_train = 16, eps = 1e-6 }
    local function with(t) return variant(small, t) end
    local nan = ffi.new("uint32_t[32]")
    for i = 0, 31 do nan[i] = 0x3f800000 end
    nan[5] = 0x7fc00001
    for _, case in ipairs({
        { "another architecture", with({ arch = "qwen2" }), "architecture is qwen2: this graph computes llama" },
        { "a tensor the graph does not read", with({ tensors_extra = { { name = "blk.0.attn_q_norm.weight", dims = { 16 },
            type = 0, data = ("\0"):rep(64) } } }), "blk.0.attn_q_norm.weight is a tensor this graph does not compute" },
        { "heads of another size in V than in K", with({ hd = 16,
            kv_set = { ["llama.attention.value_length"] = { "llama.attention.value_length", "u32", 8 } } }),
            "another size in V (8) than in K (16)" },
        -- (llama.cpp's default for V's heads is their share of the embedding, whatever K's are)
        { "a file that gives K's head size alone", variant(C_OPTS, { drop = { "llama.attention.value_length" } }),
            "than in K (32) are not computed" },
        { "a head size that is no number", with({ hd = 16,
            kv_set = { ["llama.attention.key_length"] = { "llama.attention.key_length", "string", "16" } } }),
            "llama.attention.key_length is not a number" },
        { "rope scaling", with({ kv_extra = { { "llama.rope.scaling.type", "string", "linear" } } }), "rope scaling linear" },
        { "rope_freqs factors", with({ tensors_extra = { { name = "rope_freqs.weight", dims = { 8 }, type = 0,
            data = ("\0"):rep(32) } } }), "rope_freqs" },
        { "experts", with({ kv_extra = { { "llama.expert_count", "u32", 8 } } }), "experts" },
        { "a rope dimension that is not the head size",
            with({ kv_set = { ["llama.rope.dimension_count"] = { "llama.rope.dimension_count", "u32", 8 } } }),
            "rope.dimension_count 8 is not the head size 16" },
        { "an odd head size", with({ d = 30, n_head = 2, n_ff = 30 }), "head size is odd" },
        { "heads not a multiple of the kv heads", with({ n_head = 4, n_head_kv = 3 }), "multiple of head_count_kv" },
        { "a missing size", with({ drop = { "llama.block_count" } }), "block_count is missing" },
        { "a size that is no whole number",
            with({ kv_set = { ["llama.feed_forward_length"] = { "llama.feed_forward_length", "f32", 31.5 } } }),
            "feed_forward_length is not a whole number" },
        { "a negative attention scale", with({ scale = -1 }), "attention.scale" },
        { "a weight type with no kernel (Q4_1)", with({ tensors_extra = {}, drop = { "blk.0.ffn_up.weight" },
            extra_q41 = true }), "is Q4_1" },
        { "a missing weight", with({ drop = { "blk.0.attn_k.weight" } }), "blk.0.attn_k.weight" },
        { "a weight of another shape", with({ swap_shape = true }), "metadata says" },
        { "a norm holding a NaN", with({ nan_norm = true }), "not a finite number" },
        { "an embedding length the heads don't divide", with({ n_head = 3, n_head_kv = 3 }),
            "embedding_length is not a multiple of head_count" },
        { "a rope base of 0", with({ base = 0 }), "rope.freq_base is not positive" },
        { "no layers", with({ kv_set = { ["llama.block_count"] = { "llama.block_count", "u32", 0 } } }),
            "llama.block_count is 0, less than 1" },
        -- (refused before anything walks the layers claimed: a Qwen3.5's list of which are delta nets is as long as they are)
        { "more layers than the file has tensors",
            with({ kv_set = { ["llama.block_count"] = { "llama.block_count", "u32", 4294967295 } } }),
            "llama.block_count is 4294967295, for a file of 11 tensors" },
        -- (whatever the weights' own shapes: q of 1 value in and a million out is a file of a few MB)
        { "heads beyond any model's", with({ hd = 16, kv_set = {
            ["llama.attention.key_length"] = { "llama.attention.key_length", "u32", 2 ^ 20 },
            ["llama.attention.value_length"] = { "llama.attention.value_length", "u32", 2 ^ 20 },
            ["llama.rope.dimension_count"] = { "llama.rope.dimension_count", "u32", 2 ^ 20 } } }),
            "MB of working memory, beyond any model in a file of 0.0 MB" },
        { "a size that is no number",
            with({ kv_set = { ["llama.embedding_length"] = { "llama.embedding_length", "string", "32" } } }),
            "llama.embedding_length is not a number" },
        { "a token embedding that is no matrix (1-D)", with({ drop = { "token_embd.weight" },
            tensors_extra = { { name = "token_embd.weight", dims = { 128 }, type = 0, data = ("\0"):rep(512) } } }),
            "token_embd.weight is 128, not a matrix" },
    }) do
        local o = case[2]
        if o.extra_q41 then
            o.tensors_extra = { { name = "blk.0.ffn_up.weight", dims = { 32, 32 }, type = 3, data = ("\0"):rep(20 * 32) } }
        elseif o.swap_shape then
            o.drop = { "blk.0.ffn_gate.weight" }
            o.tensors_extra = { { name = "blk.0.ffn_gate.weight", dims = { 32, 31 }, type = 0, data = ("\0"):rep(4 * 32 * 31) } }
        elseif o.nan_norm then
            o.drop = { "blk.0.ffn_norm.weight" }
            o.tensors_extra = { { name = "blk.0.ffn_norm.weight", dims = { 32 }, type = 0, data = ffi.string(nan, 128) } }
        end
        local p = write_model("refuse_" .. case[1]:gsub("%W", "_"), o)
        local m, why = open_model(p, { kernels = K })
        check(case[1] .. " is refused, by name", m == nil and tostring(why):find(case[3], 1, true), tostring(why))
    end
    local ok = open_model((write_model("scaling_none", with({ kv_extra = { { "llama.rope.scaling.type", "string", "none" } } }))),
        { kernels = K })
    check("rope scaling \"none\" is no scaling", ok ~= nil)
end)

section("the trace hook: llama.cpp's stages in order", function()
    local m = assert(open_model(A_path, { kernels = K, kv = "f32" }))
    local seen = {}
    local rows_seen = {}
    m.trace = function(stage, layer, _, rows, width, head)
        rows_seen[rows] = true
        if layer == nil or (layer == 0 and (head == nil or head == 0)) then seen[#seen + 1] = stage .. ":" .. width end
    end
    m:step(1)
    check("a step's stages are one row each", rows_seen[1] and next(rows_seen, 1) == nil and next(rows_seen) == 1)
    local want = { "embd:32", "attn_norm:32", "Qcur:32", "Kcur:16", "Vcur:16", "Qcur_rope:32", "Kcur_rope:16", "kq:1",
                   "kq_soft_max:1", "kqv_out:32", "attn_out:32", "ffn_inp:32", "ffn_norm:32", "ffn_gate:48", "ffn_up:48",
                   "ffn_swiglu:48", "ffn_out:32", "l_out:32", "result_norm:32", "result_output:19" }
    check("each stage once (layer 0, head 0), with its length", table.concat(seen, " ") == table.concat(want, " "),
        table.concat(seen, " "))
    -- kq is the scores before the softmax: the softmax of a copy of them is kq_soft_max, bit for bit (every head, every
    -- layer, 5 positions; with 3 threads when the library is there)
    for _, k in ipairs({ K, N }) do
        k.threads(3)
        local mk = assert(open_model(A_path, { kernels = k, kv = "f16" }))
        local pending, differ, compared = {}, 0, 0
        mk.trace = function(stage, layer, ptr, _, n, head)
            local key = tostring(layer) .. ":" .. tostring(head)
            if stage == "kq" then
                local copy = ffi.new("float[?]", n)
                ffi.copy(copy, ptr, 4 * n)
                local npad = math.ceil(n / llama.KV_PAD) * llama.KV_PAD
                k.softmax(copy, n, npad, mk.constants.kq_scale)
                pending[key] = { copy, n }
            elseif stage == "kq_soft_max" then
                local expect = pending[key]
                compared = compared + 1
                if not same_bits(bits_of(expect[1], expect[2]), bits_of(ptr, n)) then differ = differ + 1 end
            end
        end
        for t = 1, 5 do mk:step(t) end
        k.threads(1)
        check(("%s: softmax(kq) is kq_soft_max for %d heads × layers × positions"):format(k.name, compared),
            compared == 5 * 2 * 4 and differ == 0, differ)
    end
    -- a prompt of 3 after 2 steps: kq once per row and head, row t seeing positions 0 … 2 + t (the softmax padded as
    -- the chunk's 5 positions are); the last layer goes on with the last row only, as llama.cpp's out_ids
    local mp = assert(open_model(A_path, { kernels = K, kv = "f16" }))
    mp:step(1); mp:step(2)
    local rows, widths, differ, pending = {}, {}, 0, {}
    mp.trace = function(stage, layer, ptr, r, n, head, row)
        rows[stage .. ":" .. tostring(layer)] = r
        if stage == "kq" then
            if layer == 0 and head == 0 then widths[#widths + 1] = n .. "@" .. row end
            local copy = ffi.new("float[?]", n)
            ffi.copy(copy, ptr, 4 * n)
            K.softmax(copy, n, 256, mp.constants.kq_scale)
            pending[layer .. ":" .. head .. ":" .. row] = copy
        elseif stage == "kq_soft_max" then
            local expect = pending[layer .. ":" .. head .. ":" .. row]
            if not same_bits(bits_of(expect, n), bits_of(ptr, n)) then differ = differ + 1 end
        end
    end
    mp:prompt({ 3, 4, 5 })
    check("a prompt's kq: one per row, row t seeing 3 + t positions", table.concat(widths, " ") == "3@0 4@1 5@2",
        table.concat(widths, " "))
    check("… softmax(kq) is kq_soft_max on every row", differ == 0, differ)
    check("rows: 3 through layer 0, layer 1's attention; the last row alone from layer 1's ffn_inp on (out_ids)",
        rows["embd:nil"] == 3 and rows["l_out:0"] == 3 and rows["attn_out:1"] == 3 and rows["ffn_inp:1"] == 1
        and rows["l_out:1"] == 1 and rows["result_output:nil"] == 1)
end)

section("luamemo.nn.tensor directly: vectors of each type, the refusals, buffers", function()
    local tensor = require("luamemo.nn.tensor")
    local function halves(list) return ffi.string(ffi.new("uint16_t[?]", #list, list), 2 * #list) end
    local tensors = {
        { name = "v.f32", dims = { 4 }, type = 0, data = ffi.string(ffi.new("float[4]", { 1.5, -2, 0.25, 3 }), 16) },
        -- 1.5, −2, 0.25, 3 as halves and as bfloat16s
        { name = "v.f16", dims = { 4 }, type = 1, data = halves({ 0x3e00, 0xc000, 0x3400, 0x4200 }) },
        { name = "v.bf16", dims = { 4 }, type = 30, data = halves({ 0x3fc0, 0xc000, 0x3e80, 0x4040 }) },
        { name = "v.f16nan", dims = { 4 }, type = 1, data = halves({ 0x3e00, 0x7e00, 0x3400, 0x4200 }) },
        { name = "v.bf16nan", dims = { 4 }, type = 30, data = halves({ 0x3fc0, 0xc000, 0x3e80, 0x7fc1 }) },
        { name = "v.q8_0", dims = { 32 }, type = 8, data = ("\0"):rep(34) },
        { name = "m.q8_0", dims = { 32, 1 }, type = 8, data = ("\0"):rep(34) },
        { name = "m.f32", dims = { 4, 2 }, type = 0, data = ("\0"):rep(32) },
        { name = "m.3d", dims = { 4, 2, 1 }, type = 0, data = ("\0"):rep(32) },
        -- row 1: 1, a NaN whose payload LuaJIT reads as a table, 2, 3
        { name = "m.f32nan", dims = { 4, 2 }, type = 0, data = ffi.string(ffi.new("uint32_t[8]",
            { 0, 0, 0, 0, 0x3f800000, 0xffd00001, 0x40000000, 0x40400000 }), 32) },
    }
    local path = base .. "/tensor_direct.gguf"
    H.write_file(path, H.gguf({ kv = { { "general.architecture", "string", "llama" } }, tensors = tensors }))
    local g = assert(gguf.open(path))
    local function values(p) return p and ("%g %g %g %g"):format(p[0], p[1], p[2], p[3]) or "nil" end
    for _, name in ipairs({ "v.f32", "v.f16", "v.bf16" }) do
        local v, why = tensor.vector(g, name, 4)
        check(name .. ": read back exactly", values(v) == "1.5 -2 0.25 3", values(v) .. " " .. tostring(why))
    end
    for _, name in ipairs({ "v.f16nan", "v.bf16nan" }) do
        local v, why = tensor.vector(g, name, 4)
        check(name .. ": a NaN is refused", v == nil and tostring(why):find("not a finite number", 1, true), why)
    end
    local v, why = tensor.vector(g, "v.q8_0", 32)
    check("a Q8_0 vector is refused (F32, F16 or BF16)", v == nil and tostring(why):find("must be F32, F16 or BF16", 1, true), why)
    v, why = tensor.vector(g, "v.f32", 5)
    check("a vector of another length is refused", v == nil and tostring(why):find("v.f32 is 4, the model's metadata says 5", 1, true), why)
    v, why = tensor.vector(g, "m.f32", 8)
    check("a matrix is no vector", v == nil and tostring(why):find("m.f32 is 4x2", 1, true), why)
    local w, wwhy = tensor.weight(g, "v.f32", 4, nil)
    check("a 1-D tensor as a weight: refused with a reason, never an error", w == nil
        and tostring(wwhy):find("v.f32 is 4, the model's metadata says 4xnil", 1, true), wwhy)
    w, wwhy = tensor.weight(g, "m.3d", 4, 2)
    check("a 3-D tensor as a weight: refused", w == nil and tostring(wwhy):find("m.3d is 4x2x1", 1, true), wwhy)
    w, wwhy = tensor.weight(g, "m.q8_0", 32, 1)
    check("a weight of a type the engine computes reads as one", w ~= nil and w.type == "q8_0" and w.row_bytes == 34, wwhy)
    w = assert(tensor.weight(g, "m.f32", 4, 2))
    check("a weight's shape and row size", w.d_in == 4 and w.d_out == 2 and w.row_bytes == 16)
    -- tensor.row of an F32 matrix reads each value through its bits: a NaN from the file becomes luamemo's one NaN
    -- (copied out as bits: the floats were stored through a float view, so never read back through a cast one)
    local nanw = assert(tensor.weight(g, "m.f32nan", 4, 2))
    local row1, bits1 = ffi.new("float[4]"), ffi.new("uint32_t[4]")
    local rok, rerr = pcall(tensor.row, require("luamemo.nn.kernels").load({ kernels = "pure" }), nanw, 1, row1)
    ffi.copy(bits1, row1, 16)
    check("tensor.row: an F32 row's NaN read as bits — luamemo's NaN, the other values exact", rok
        and bits1[0] == 0x3f800000 and bits1[1] == 0x7fc00000 and bits1[2] == 0x40000000 and bits1[3] == 0x40400000,
        rok and ("%08x %08x %08x %08x"):format(bits1[0], bits1[1], bits1[2], bits1[3]) or tostring(rerr))
    local L = tensor.loader(g, "llama")
    check("loader.rows: a matrix's rows; absent and optional: nil, no refusal", L.rows("m.f32") == 2
        and L.rows("none", true) == nil and L.err == nil)
    check("loader.rows: a 1-D tensor refused, and nothing after the first refusal", L.rows("v.f32") == nil
        and L.err == "llama: v.f32 is 4, not a matrix" and L.rows("m.f32") == nil, L.err)
    local none, first = L.refuse("something later")
    check("loader.refuse: the first refusal is the one given", none == nil and first == "llama: v.f32 is 4, not a matrix"
        and L.err == first, first)
    -- a convolution's weights: a channel's taps side by side in the file (2 channels of 4), a tap's channels in the copy
    local turned, twhy = tensor.taps(assert(H.gguf_open({ tensors = { { name = "w", dims = { 4, 2 },
        type = 0, data = ffi.string(ffi.new("float[8]", { 1, 2, 3, 4, 5, 6, 7, 8 }), 32) } } })), "w", 4, 2)
    check("tensor.taps: [width][taps] in the file, [taps][width] for the kernel", turned
        and table.concat(NT.floats_of(turned, 8), " ") == "1 5 2 6 3 7 4 8", twhy)
    local both, left, right = ffi.new("float[8]", { 1, 2, 3, 4, 5, 6, 7, 8 }), ffi.new("float[4]"), ffi.new("float[4]")
    tensor.split(both, 2, 2, left, right)
    check("tensor.split: each row's first half, and its second", table.concat(NT.floats_of(left, 4), " ") == "1 2 5 6"
        and table.concat(NT.floats_of(right, 4), " ") == "3 4 7 8")
    for _, n in ipairs({ 0, 1.5, -1 }) do
        check(("tensor.floats(%s) is an error"):format(n), not pcall(tensor.floats, n))
        local ok, err = pcall(tensor.mapped, n)
        check(("tensor.mapped(%s) is an error, named"):format(n), not ok
            and tostring(err):find("a mapping of " .. n .. " bytes", 1, true), err)
    end
    -- 2^62 bytes: more than any address space, so mmap itself refuses (whatever the machine overcommits)
    local ok, err = pcall(tensor.mapped, 2 ^ 62)
    check("tensor.mapped beyond the address space: out of memory, never a pointer", not ok
        and tostring(err):find("out of memory for", 1, true), err)
    g:close()
end)

section("C's trace: each stage its own width", function()
    local m, widths = assert(open_model(C_path, { kernels = K })), {}
    m.trace = function(stage, layer, _, _, width) if layer == 0 then widths[stage] = width end end
    m:step(1)
    local got = {}
    for _, stage in ipairs({ "attn_norm", "Qcur", "Kcur", "Vcur", "Qcur_rope", "Kcur_rope", "kqv_out", "attn_out" }) do
        got[#got + 1] = stage .. ":" .. widths[stage]
    end
    got = table.concat(got, " ")
    check("as wide as the file's heads, in the attention alone", got == "attn_norm:32 Qcur:96 Kcur:32 Vcur:32 Qcur_rope:96 "
        .. "Kcur_rope:32 kqv_out:96 attn_out:32", got)
end)

section("D, a Qwen3.5: its constants, which layers are delta nets, its memory, its trace", function()
    local function opened(name, t, opts)
        return open_model((write_model("qwen_" .. name, variant(D_OPTS, t))), opts or { kernels = K })
    end
    local m = assert(open_model(D_path, { kernels = K, ctx = 2048 }))
    local c = m.constants
    check("the delta nets' sizes: 4 taps, 4 heads on 2 of 68 values, a row of q, k and v 544", c.d_taps == 4
        and c.d_heads == 4 and c.d_kheads == 2 and c.d_size == 68 and c.d_inner == 272 and c.d_width == 544)
    check("RoPE on the file's 16 values of a head of 64", c.n_rot == 16 and c.hd == 64)
    local function kinds(model)
        local t = {}
        for i = 0, model.c.n_layer - 1 do t[#t + 1] = model.L[i].delta and "delta" or "attention" end
        return table.concat(t, " ")
    end
    check("full_attention_interval 2: every second layer is attention", kinds(m) == "delta attention delta", kinds(m))
    -- (other layers than D's: every weight F32, as D's types go with its own layers)
    local function delta(t) return { delta = variant(D_OPTS.delta, t), types = {} } end
    local five = delta({ interval = false }); five.n_layer = 5
    local m4 = assert(opened("interval", five))
    check("no interval in the file: 4, llama.cpp's default", kinds(m4) == "delta delta delta attention delta", kinds(m4))
    -- (the list in the file outranks the interval, as in llama.cpp, which reads true and false and writes 1 and 0)
    local listed = delta({ layers = { false, true, true } })
    local ml = assert(opened("layers", listed))
    check("attention.recurrent_layers says which, over the interval", kinds(ml) == "attention delta delta", kinds(ml))
    listed.kv_set = { ["qwen35.attention.recurrent_layers"] = { "qwen35.attention.recurrent_layers", "array", "u32", { 0, 1, 1 } } }
    ml = assert(opened("layers_u32", listed))
    check("… as 1 and 0 too", kinds(ml) == "attention delta delta", kinds(ml))

    local seen = {}
    m.trace = function(stage, layer, _, rows, width, head)
        if layer and layer < 2 and (head or 0) == 0 then
            seen[layer] = (seen[layer] or "") .. stage .. ":" .. (head and "" or rows .. "x") .. width .. " "
        end
    end
    m:prompt({ 1, 2 })
    check("a delta net's layer has states and no cache, an attention's a cache and no state", m.states[0] ~= nil
        and m.held[2] ~= nil and m.kc[0] == nil and m.vc[2] == nil and m.kc[1] ~= nil and m.states[1] == nil)
    local ffn = "ffn_inp:2x32 ffn_norm:2x32 ffn_gate:2x48 ffn_up:2x48 ffn_swiglu:2x48 ffn_out:2x32 l_out:2x32 "
    check("the trace: a delta net's stages in order, each its width", seen[0] == "attn_norm:2x32 linear_attn_qkv_mixed:2x544 "
        .. "z:2x272 alpha:2x4 beta:2x4 conv_output_silu:2x544 attn_output:2x272 final_output:2x272 linear_attn_out:2x32 "
        .. ffn, seen[0])
    check("the trace: the attention's, with its norms and its gate", seen[1] == "attn_norm:2x32 Qcur:2x128 Kcur:2x64 "
        .. "Vcur:2x64 Qcur_normed:2x128 Kcur_normed:2x64 Qcur_rope:2x128 Kcur_rope:2x64 kq:1 kq_soft_max:1 kq:2 "
        .. "kq_soft_max:2 kqv_out:2x128 attn_gated:2x128 attn_out:2x32 " .. ffn, seen[1])
end)

-- A delta net's state has moved on by the time a prompt is cut, and can't go back (Model:prompt): the model is then
-- where it was before its first token, and says so by its position
section("D: a reset, and a prompt cut short, start from nothing", function()
    for _, k in ipairs({ K, N }) do
        local fresh = assert(open_model(D_path, { kernels = k }))
        local want = {}
        for i, t in ipairs(A_TOKENS) do want[i] = bits_of(fresh:step(t), 19) end
        local m = assert(open_model(D_path, { kernels = k }))
        local function as_fresh()
            for i, t in ipairs(A_TOKENS) do if not same_bits(want[i], bits_of(m:step(t), 19)) then return false, i end end
            return true
        end
        m:reset()
        check(k.name .. ": a reset before the first token is no error", m.pos == 0)
        m:prompt({ 9, 8, 7, 6, 5 })
        m:reset()
        check(k.name .. ": after a reset, a new model's bits at every step", as_fresh())
        H.with(llama, "UBATCH", 3, function()   -- (five tokens: two chunks of three layers)
            local bad = {}
            for at = 1, 6 do
                m:reset(); m:prompt({ 1, 2 })
                local n = 0
                local r = m:prompt({ 11, 12, 13, 14, 15 }, { cut = function() n = n + 1; return n == at end })
                if r ~= nil or m.pos ~= 0 or n ~= at or not as_fresh() then bad[#bad + 1] = at end
            end
            check(k.name .. ": cut at any layer of any chunk: no logits, position 0, and a new model's bits", #bad == 0,
                table.concat(bad, ", "))
        end)
        m:reset(); m:step(3)
        local ok = pcall(m.prompt, m, { 1, 99 })
        check(k.name .. ": a prompt that is refused moves nothing", not ok and m.pos == 1
            and same_bits(want[2], bits_of(m:step(A_TOKENS[2]), 19)))
    end
end)

section("D: what a Qwen3.5's file must say, or it is refused by name", function()
    local function set(key, kind, ...) return { kv_set = { ["qwen35." .. key] = { "qwen35." .. key, kind, ... } } } end
    local function without(key) return { drop = { "qwen35." .. key } } end
    local function tensor_of(name, dims, type_id, data)
        return { drop = { name }, tensors_extra = { { name = name, dims = dims, type = type_id, data = data } } }
    end
    local taps, nan = ffi.new("float[?]", 4 * 544, 1), ffi.new("uint32_t[1]", 0xffd00001)
    ffi.copy(taps + 2175, nan, 4)   -- (the last value: a NaN LuaJIT would read as a table)
    local layers = "qwen35.attention.recurrent_layers"
    -- several keys at once: { key, kind, value … } each
    local function sizes(list)
        local t = {}
        for _, e in ipairs(list) do t["qwen35." .. e[1]] = { "qwen35." .. e[1], unpack(e, 2) } end
        return { kv_set = t }
    end
    local function rope_of(hd, each)
        return sizes({ { "attention.key_length", "u32", hd }, { "attention.value_length", "u32", hd },
            { "rope.dimension_count", "u32", hd }, { "rope.dimension_sections", "array", "u32", { each, each, each, 0 } } })
    end
    local function state_of(size)   -- (4 heads)
        return sizes({ { "ssm.state_size", "u32", size }, { "ssm.inner_size", "u32", 4 * size } })
    end
    local no_list = "rope.dimension_sections is not a list of 4 whole numbers from 0 up"
    local began = os.clock()
    for i, case in ipairs({
        { "no sections", without("rope.dimension_sections"), no_list },
        { "three sections", set("rope.dimension_sections", "array", "i32", { 3, 3, 2 }), no_list },
        { "five sections", set("rope.dimension_sections", "array", "i32", { 3, 3, 2, 0, 0 }), no_list },
        { "sections that are texts", set("rope.dimension_sections", "array", "string", { "3", "3", "2", "0" }), no_list },
        { "sections that are no whole numbers", set("rope.dimension_sections", "array", "f32", { 3, 3.5, 2, 0 }), no_list },
        { "a section below 0", set("rope.dimension_sections", "array", "i32", { 3, 3, 2, -1 }), no_list },
        { "a section that is a NaN", set("rope.dimension_sections", "array", "f32", { 3, 3, 0 / 0, 0 }), no_list },
        { "a pair no section has room for", set("rope.dimension_sections", "array", "i32", { 3, 2, 2, 0 }),
            "(3, 2, 2, 0) have no room for pair 7 of 8" },
        { "… in the first section", set("rope.dimension_sections", "array", "i32", { 2, 3, 2, 0 }), "room for pair 6 of 8" },
        { "… in the third", set("rope.dimension_sections", "array", "i32", { 3, 3, 1, 0 }), "room for pair 5 of 8" },
        -- (heads of four thousand million values: a walk over their pairs takes minutes)
        { "heads beyond any file", rope_of(4294967294, 4294967295), "MB of working memory" },
        { "… with a pair out of a billion left without room", rope_of(4294967294, 715827882),
            "room for pair 2147483646 of 2147483647" },
        -- (a file without attention has no weight that shows the size of its heads)
        { "… when no layer is attention", (function()
            local t = rope_of(2 ^ 20, 2 ^ 20)
            t.kv_set["qwen35.full_attention_interval"] = { "qwen35.full_attention_interval", "u32", 4 }
            return t
        end)(), "MB of working memory" },
        -- (the weights grow with the state's size, the state with its square)
        { "a state beyond any model's", state_of(4096), "MB of working memory" },
        { "RoPE on an odd count", set("rope.dimension_count", "u32", 15), "15 is odd or more than the head size 64" },
        { "RoPE past the head", set("rope.dimension_count", "u32", 66), "66 is odd or more than the head size 64" },
        { "layers that predict further tokens", { kv_extra = { { "qwen35.nextn_predict_layers", "u32", 1 } } },
            "nextn_predict_layers > 0" },
        { "no taps", without("ssm.conv_kernel"), "ssm.conv_kernel is missing" },
        { "one tap", set("ssm.conv_kernel", "u32", 1), "ssm.conv_kernel is 1, less than 2" },
        { "no state size", without("ssm.state_size"), "ssm.state_size is missing" },
        { "heads that don't share q and k evenly", set("ssm.group_count", "u32", 3), "not a multiple of ssm.group_count" },
        { "another inner size", set("ssm.inner_size", "u32", 256), "ssm.inner_size 256 is not time_step_rank × state_size (272)" },
        { "an interval of 0", set("full_attention_interval", "u32", 0), "full_attention_interval is 0, less than 1" },
        { "a list of too few layers", { kv_extra = { { layers, "array", "bool", { true, false } } } },
            "not a yes or no for each of 3 layers" },
        { "a list of too many", { kv_extra = { { layers, "array", "bool", { true, false, true, true } } } },
            "not a yes or no for each of 3 layers" },
        { "a list of something else", { kv_extra = { { layers, "array", "u32", { 1, 0, 2 } } } },
            "not a yes or no for each of 3 layers" },
        { "one value for every layer", { kv_extra = { { layers, "bool", true } } }, "not a yes or no for each of 3 layers" },
        { "no norm of q", { drop = { "blk.1.attn_q_norm.weight" } }, "blk.1.attn_q_norm.weight" },
        { "a convolution in halves", tensor_of("blk.0.ssm_conv1d.weight", { 4, 544 }, 1, ("\0"):rep(2 * 4 * 544)),
            "a convolution's weights must be F32" },
        { "a convolution the other way round", tensor_of("blk.0.ssm_conv1d.weight", { 544, 4 }, 0, ("\0"):rep(4 * 4 * 544)),
            "blk.0.ssm_conv1d.weight is 544x4, the model's metadata says 4x544" },
        { "a convolution holding a NaN", tensor_of("blk.2.ssm_conv1d.weight", { 4, 544 }, 0, ffi.string(taps, 4 * 4 * 544)),
            "blk.2.ssm_conv1d.weight" },
        { "a tensor of the other kind of layer", { tensors_extra = { { name = "blk.0.attn_k.weight", dims = { 32, 64 },
            type = 0, data = ("\0"):rep(4 * 32 * 64) } } }, "blk.0.attn_k.weight is a tensor this graph does not compute" },
    }) do
        local m, why = open_model((write_model("qwen_refused_" .. i, variant(D_OPTS, case[2]))), { kernels = K })
        check(case[1] .. " is refused, by name", m == nil and tostring(why):find(case[3], 1, true)
            and tostring(why):find("qwen35: ", 1, true), tostring(why))
    end
    check("each of them at once, whatever size it claims", os.clock() - began < 20, os.clock() - began)
end)

section("another family: its own keys, and its description's names", function()
    llama.FAMILIES.toy = { ffn_norm = "post_attention_norm", rope = "norm" }
    local o = variant(A_OPTS, { arch = "toy", ffn_norm = "post_attention_norm" })
    local path, ref = write_model("toy", o)
    local m, why = open_model(path, { kernels = K, kv = "f32" })
    check("it loads, every number from its own keys", m ~= nil and m.arch == "toy" and m.constants.freq_base == f32(7)
        and m.constants.kq_scale == f32(0.6), why)
    if m then
        local _, vals = run(m, A_TOKENS)
        local w = worst_cosine(vals, ref_run(ref, A_TOKENS, { kv = "f32" }), 19)
        check(("every step's cosine with the reference ≥ 0.9999999 (worst %.9f)"):format(w), w >= 0.9999999)
        local ok, err = pcall(m.step, m, 99)
        check("its errors carry its name", not ok and tostring(err):find("toy: token 99", 1, true), err)
        ok, err = pcall(m.prompt, m, { 1 }, { logits = "none" })
        check("… a wrong option's too", not ok and tostring(err):find("toy: prompt's logits", 1, true), err)
    end
    o.kv_extra = { { "toy.rope.scaling.type", "string", "linear" } }
    m, why = open_model((write_model("toy_scaled", o)), { kernels = K })
    check("what it does not compute is refused under its name", m == nil
        and tostring(why):find("toy: rope scaling linear", 1, true), why)
    o.kv_extra, o.ffn_norm = nil, nil
    m, why = open_model((write_model("toy_names", o)), { kernels = K })
    check("a file without the tensor its description names is refused", m == nil
        and tostring(why):find("blk.0.post_attention_norm.weight", 1, true), why)
    -- a description that is wrong is luamemo's own fault, no file's: an error, never a model that turns its heads wrongly
    for _, kind in ipairs({ "neox", false }) do
        llama.FAMILIES.toy.rope = kind or nil
        local ok, err = pcall(open_model, path, { kernels = K })
        check(("RoPE %s: no such kind, an error"):format(tostring(kind or nil)), not ok
            and tostring(err):find("names no kind of RoPE for toy", 1, true), err)
    end
    llama.FAMILIES.toy = nil
end)

-- plan 7.9 (f): llama.lua, and lm.lua which holds its step, turn LuaJIT's compiler off (a trace through the graph was
-- recorded until it was too long, retried, given up: 30–45 ms in a process's first prompt). A trace may still start
-- elsewhere and reach one of their functions: the recorder then sees its header (pc 0), finds the compiler off for it
-- and stops there. Any instruction of a body recorded means a trace went into the graph.
section("LuaJIT compiles none of llama.lua (its graph runs interpreted; the kernels' wrappers compiled)", function()
    if not jit.status() then
        io.write("[INFO] the JIT compiler is off in this LuaJIT: nothing to check\n")
        return
    end
    local funcinfo = require("jit.util").funcinfo
    local in_llama, recorded = 0, 0
    local where = {}
    local function on_record(_, func, pc)
        recorded = recorded + 1
        local fi = funcinfo(func, pc)
        local source = fi.source or ""
        if pc ~= 0 and (source:find("luamemo/nn/llama.lua", 1, true) or source:find("luamemo/nn/lm.lua", 1, true)) then
            in_llama = in_llama + 1
            where[#where + 1] = fi.loc
        end
    end
    local m = assert(open_model(A_path, { kernels = K }))
    -- from a clean compiler: what earlier sections compiled (or left the compiler in) would otherwise decide whether
    -- anything is recorded here at all
    jit.flush()
    jit.attach(on_record, "record")
    local ok, err = pcall(function()
        for _ = 1, 12 do
            m:reset()
            m:prompt(A_TOKENS, { logits = "last" })
            for s = 1, 40 do m:step(s % 19) end
        end
    end)
    jit.attach(on_record)
    check("12 prompts and 480 steps ran", ok, err)
    check("traces were recorded meanwhile (the check is not vacuous)", recorded > 0, recorded)
    check("not one instruction of a llama.lua or lm.lua function's body recorded", in_llama == 0,
        ("%d, first at %s"):format(in_llama, tostring(where[1])))
end)

os.execute("rm -rf " .. q(base))
T.finish()
