-- eval/nn/nn_fixture.lua — the hermetic fixture of the own engine (plan Phase 6.8): a tiny Llama and a tiny BERT as
-- GGUF files, written at test time, the same bytes on every machine. No download, no binary in the repository.
--
-- Every weight is exact: a whole number from an integer generator (Park–Miller) times a power of two, so no libm call
-- and no rounding stands between the seed and the file (a fixture drawn through math.log / math.cos could differ by
-- an ulp between C libraries). The quantised tensors are made from those values by the pure-Lua twin's quantisers
-- (integer and IEEE arithmetic only), or are random bytes with small, exact scales (any bytes are a valid block).
-- llama.cpp loads both files too — `tokenizer.ggml.model = "none"` and `<arch>.vocab_size`: a model with no
-- vocabulary, fed token ids — which is how eval/nn/gen_nn_fixture.lua pins llama.cpp's own answers for them.
--
--   local F = require("eval.nn.nn_fixture")
--   F.llama_spec(), F.bert_spec()  → a gguf_write spec (eval/nn/gguf_write.lua)
--   F.write(dir)                   → { llama = path, bert = path } (dir must exist)
--   F.LLAMA_TOKENS                 the token ids the Llama runs, one step each
--   F.LLAMA_RUNS                   { kv, ctx } of each run: the KV cache's type and the context
--   F.BERT_TEXTS                   lists of ids the BERT embeds, one text each
--   F.libm_fingerprint()           → hex: SHA-256 of what this machine's libm answers, called directly (never through
--                                  the kernels under test), for the calls the fixture's graphs make: powf, cosf and
--                                  sinf at RoPE's exact angles and on a dense grid, expf (the softmax's libm tail)
--                                  and tanhf (GELU's table) on dense grids. Equal fingerprints: the same libm
--                                  answers, so bit-for-bit
--                                  agreement with the pins can be asked for; another C library (macOS) or another
--                                  version that rounds one of them otherwise gives another fingerprint.
--
-- The models (each type the engine computes appears, in the matmul arithmetic of a single row — the step path):
--   Llama  2 layers, n_embd 32, 4 heads, 2 KV heads (head size 8), n_ff 256, vocab 64, context 64; F32 norms;
--          layer 0: q F32, k F16, v BF16, output Q8_0, gate Q5_0, up Q8_0, down Q6_K;
--          layer 1: q Q8_0, k Q8_0, v F16, output F32, gate F16, up BF16, down Q4_K (32 rows: llama.cpp's repacked
--          kernel); token_embd Q8_0, output F16 (not tied); rope.freq_base 10000 written, epsilon 1e-5
--   BERT   2 layers, n_embd 32, 4 heads, n_ff 256, vocab 64, context 64, mean pooling; position_embd F16; layer 0:
--          q F32, k F16, v BF16, output Q8_0, up Q8_0, down Q6_K; layer 1: q Q8_0, k F32, v F16, output F16,
--          up BF16, down Q4_K (texts of 8+ tokens: the tiled and repacked batch arithmetic); every bias

local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local pure = require("luamemo.nn.kernels_pure")
local gw = require("eval.nn.gguf_write")
local NT = require("eval.nn.nn_test")

local M = {}

local TYPE_ID = NT.TYPE_ID

-- MINSTD (luamemo.util.lehmer), integers only (exact in doubles); one stream per model, so each file is its own
local function stream(seed)
    local step = require("luamemo.util").lehmer(seed)
    local g = {}
    function g.int(n) return step() % n end   -- 0 .. n − 1
    function g.signed(k) return g.int(2 * k + 1) - k end   -- −k .. k
    return g
end

local K   -- the twin: its quantisers are integer and IEEE arithmetic only
local function twin()
    K = K or assert(kernels.load({ kernels = "pure" }))
    return K
end

-- d_out rows of d_in values of type wt → bytes. Float types and Q8_0: values signed(127) · 2^-shift quantised by the
-- twin; Q5_0 / Q4_K / Q6_K: random bytes with exact f16 scales (2^-e times a small whole number).
local function weight(g, wt, d_in, d_out, shift)
    local n = d_in * d_out
    if wt == "f32" or wt == "f16" or wt == "bf16" or wt == "q8_0" then
        local x = ffi.new("float[?]", n)
        for i = 0, n - 1 do x[i] = g.signed(127) * 2 ^ -shift end
        if wt == "f32" then return ffi.string(x, 4 * n) end
        local out = ffi.new("uint8_t[?]", kernels.row_bytes(wt, d_in) * d_out)
        twin().quant(wt, x, d_out, d_in, out)
        return ffi.string(out, ffi.sizeof(out))
    end
    local nb = kernels.row_bytes(wt, d_in) * d_out
    local p = ffi.new("uint8_t[?]", nb)
    for i = 0, nb - 1 do p[i] = g.int(256) end
    local e = shift + (wt == "q5_0" and 4 or wt == "q4_k" and 7 or 9)   -- (q6_k: 9)
    NT.each_scale(wt, n, function(o)
        local h = pure.f32_to_f16((1 + g.int(8)) * 2 ^ -e)
        p[o] = h % 256; p[o + 1] = math.floor(h / 256)
    end)
    return ffi.string(p, nb)
end

-- n F32 values around `around` (1 for a norm's weight, 0 for a bias): around + signed(31) · 2^-7
local function vector(g, n, around)
    local x = ffi.new("float[?]", n)
    for i = 0, n - 1 do x[i] = around + g.signed(31) * 2 ^ -7 end
    return ffi.string(x, 4 * n)
end

local D, HEADS, KV_HEADS, FF, VOCAB, CTX = 32, 4, 2, 256, 64, 64

function M.llama_spec()
    local g = stream(20261212)
    local hd = D / HEADS
    local nkv = KV_HEADS * hd
    local kv = {
        { "general.architecture", "string", "llama" },
        { "llama.embedding_length", "u32", D }, { "llama.block_count", "u32", 2 },
        { "llama.feed_forward_length", "u32", FF }, { "llama.attention.head_count", "u32", HEADS },
        { "llama.attention.head_count_kv", "u32", KV_HEADS }, { "llama.context_length", "u32", CTX },
        { "llama.attention.layer_norm_rms_epsilon", "f32", 1e-5 }, { "llama.rope.dimension_count", "u32", hd },
        { "llama.rope.freq_base", "f32", 10000 }, { "llama.vocab_size", "u32", VOCAB },
        { "tokenizer.ggml.model", "string", "none" },
    }
    local tensors = {}
    local function w(name, wt, d_in, d_out, shift)
        tensors[#tensors + 1] = { name = name, dims = { d_in, d_out }, type = TYPE_ID[wt], data = weight(g, wt, d_in, d_out, shift) }
    end
    local function v(name, n, around) tensors[#tensors + 1] = { name = name, dims = { n }, type = 0, data = vector(g, n, around) } end
    local types = {
        [0] = { q = "f32", k = "f16", v = "bf16", o = "q8_0", gate = "q5_0", up = "q8_0", down = "q6_k" },
        [1] = { q = "q8_0", k = "q8_0", v = "f16", o = "f32", gate = "f16", up = "bf16", down = "q4_k" },
    }
    w("token_embd.weight", "q8_0", D, VOCAB, 7)
    for l = 0, 1 do
        local p, t = "blk." .. l .. ".", types[l]
        v(p .. "attn_norm.weight", D, 1)
        w(p .. "attn_q.weight", t.q, D, D, 9); w(p .. "attn_k.weight", t.k, D, nkv, 9)
        w(p .. "attn_v.weight", t.v, D, nkv, 10); w(p .. "attn_output.weight", t.o, D, D, 10)
        v(p .. "ffn_norm.weight", D, 1)
        w(p .. "ffn_gate.weight", t.gate, D, FF, 9); w(p .. "ffn_up.weight", t.up, D, FF, 10)
        w(p .. "ffn_down.weight", t.down, FF, D, 11)
    end
    v("output_norm.weight", D, 1)
    w("output.weight", "f16", D, VOCAB, 8)
    return { kv = kv, tensors = tensors }
end

function M.bert_spec()
    local g = stream(20261213)
    local kv = {
        { "general.architecture", "string", "bert" },
        { "bert.embedding_length", "u32", D }, { "bert.block_count", "u32", 2 },
        { "bert.feed_forward_length", "u32", FF }, { "bert.attention.head_count", "u32", HEADS },
        { "bert.context_length", "u32", CTX }, { "bert.attention.layer_norm_epsilon", "f32", 1e-12 },
        { "bert.pooling_type", "u32", 1 }, { "bert.attention.causal", "bool", false },
        { "bert.vocab_size", "u32", VOCAB }, { "tokenizer.ggml.model", "string", "none" },
        { "tokenizer.ggml.token_type_count", "u32", 2 },   -- (llama.cpp: "bert model needs to define token type count")
    }
    local tensors = {}
    local function w(name, wt, d_in, d_out, shift)
        tensors[#tensors + 1] = { name = name, dims = { d_in, d_out }, type = TYPE_ID[wt], data = weight(g, wt, d_in, d_out, shift) }
    end
    local function v(name, n, around) tensors[#tensors + 1] = { name = name, dims = { n }, type = 0, data = vector(g, n, around) } end
    local types = {
        [0] = { q = "f32", k = "f16", v = "bf16", o = "q8_0", up = "q8_0", down = "q6_k" },
        [1] = { q = "q8_0", k = "f32", v = "f16", o = "f16", up = "bf16", down = "q4_k" },
    }
    w("token_embd.weight", "f32", D, VOCAB, 7)
    w("position_embd.weight", "f16", D, CTX, 8)
    w("token_types.weight", "f32", D, 2, 8)
    v("token_embd_norm.weight", D, 1); v("token_embd_norm.bias", D, 0)
    for l = 0, 1 do
        local p, t = "blk." .. l .. ".", types[l]
        w(p .. "attn_q.weight", t.q, D, D, 9); v(p .. "attn_q.bias", D, 0)
        w(p .. "attn_k.weight", t.k, D, D, 9); v(p .. "attn_k.bias", D, 0)
        w(p .. "attn_v.weight", t.v, D, D, 10); v(p .. "attn_v.bias", D, 0)
        w(p .. "attn_output.weight", t.o, D, D, 10); v(p .. "attn_output.bias", D, 0)
        v(p .. "attn_output_norm.weight", D, 1); v(p .. "attn_output_norm.bias", D, 0)
        w(p .. "ffn_up.weight", t.up, D, FF, 9); v(p .. "ffn_up.bias", FF, 0)
        w(p .. "ffn_down.weight", t.down, FF, D, 11); v(p .. "ffn_down.bias", D, 0)
        v(p .. "layer_output_norm.weight", D, 1); v(p .. "layer_output_norm.bias", D, 0)
    end
    return { kv = kv, tensors = tensors }
end

-- The Llama's two runs: the KV cache's type and the context. llama.cpp's softmax runs over the context's positions
-- (up to 256) in groups of 16 lanes and the rest through libm's expf: ctx 64 has no rest, ctx 50 a rest of 2 — the
-- positions 48 and 49, masked (exp gives 0) until the steps reach them, so the run fills its whole context.
M.LLAMA_RUNS = { { kv = "f16", ctx = 64 }, { kv = "f32", ctx = 50 } }

-- 50 steps (ctx 50 exactly), every token id reached at least once
M.LLAMA_TOKENS = {}
for i = 1, 50 do M.LLAMA_TOKENS[i] = (i * 37 + 11) % VOCAB end
M.LLAMA_TOKENS[1], M.LLAMA_TOKENS[2] = 0, VOCAB - 1

-- one token (row by row), 7 (below the tiled matmul's 8 rows), 8, 21 (two softmax groups and a tail) and 64 (the
-- whole context)
M.BERT_TEXTS = {}
for t, n in ipairs({ 1, 7, 8, 21, CTX }) do
    local ids = {}
    for i = 1, n do ids[i] = (i * 13 + t * 5) % VOCAB end
    M.BERT_TEXTS[t] = ids
end

function M.write(dir)
    local out = {}
    for _, name in ipairs({ "llama", "bert" }) do
        local path = dir .. "/fixture_" .. name .. ".gguf"
        local f = assert(io.open(path, "wb"))
        f:write(gw.bytes(name == "llama" and M.llama_spec() or M.bert_spec()))
        f:close()
        out[name] = path
    end
    return out
end

-- (libm itself, called here directly — never through the kernels, whose code is what the test checks: a kernel
-- changed by mistake must fail the bit-for-bit check, not change the fingerprint and move the test to the tolerance)
for _, decl in ipairs({ "float expf(float);", "float cosf(float);", "float sinf(float);", "float powf(float, float);",
                        "float tanhf(float);" }) do
    pcall(ffi.cdef, decl)
end

function M.libm_fingerprint()
    local C = ffi.C
    local n = 2 ^ 20
    local buf = ffi.new("float[?]", n)
    local parts = {}
    local function grid(fn, from, step)   -- fn at from + i·step, i < 2^20 (exact floats: step a power of two)
        for i = 0, n - 1 do buf[i] = fn(from + i * step) end
        parts[#parts + 1] = ffi.string(buf, 4 * n)
    end
    -- RoPE (powf, cosf, sinf): the angles of every position of the context as llama.cpp makes them — theta = pos,
    -- times theta_scale = powf(base, −2/n_dims) for each next pair, in float — and a dense grid of angles 0 … 64
    local f = ffi.new("float[2]")
    local hd = D / HEADS
    f[0] = C.powf(10000, -2 / hd)
    local exact_angles = { f[0] }
    for pos = 0, CTX - 1 do
        f[1] = pos
        for _ = 1, hd / 2 do
            exact_angles[#exact_angles + 1] = C.cosf(f[1])
            exact_angles[#exact_angles + 1] = C.sinf(f[1])
            f[1] = f[1] * f[0]
        end
    end
    local ea = ffi.new("float[?]", #exact_angles)
    for i, v in ipairs(exact_angles) do ea[i - 1] = v end
    parts[#parts + 1] = ffi.string(ea, 4 * #exact_angles)
    grid(C.cosf, 0, 2 ^ -14); grid(C.sinf, 0, 2 ^ -14)
    -- the softmax's libm tail (expf of score − max ≤ 0): −128 … 0
    grid(C.expf, -128, 2 ^ -13)
    -- GELU's table (tanhf of √(2/π)·f·(1 + 0.044715·f²) for every half f; past ±10 tanhf is ±1): −16 … 16
    grid(C.tanhf, -16, 2 ^ -15)
    local util = require("luamemo.util")
    return util.to_hex(require("luamemo.native.sodium").sha256(table.concat(parts))):lower()
end

return M
