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
--   F.llama_spec(), F.bert_spec(), F.quant_spec(q)  → a gguf_write spec (eval/nn/gguf_write.lua)
--   F.QUANTS                       the quantised Llamas ({ name, seed, tok, types }): "quants", "quants2" …
--                                    "quants4"
--   F.KQ, F.kq_spec(q), F.KQ_RUNS  the Llamas for a Q8_0 K cache ({ name, seed, hd, shift }), and the runs with one
--   F.write(dir)                   → { llama = path, bert = path, and a path for each of F.QUANTS and F.KQ by its name }
--                                    (dir must exist)
--   F.QUANT_TOKENS, F.QUANT_RUNS   the quantised Llamas' tokens and runs ({ name, mode step | batch, n tokens })
--   F.LLAMA_TOKENS                 the token ids the Llama runs, one step each
--   F.LLAMA_RUNS                   { kv, ctx } of each run: the KV cache's type and the context
--   F.LLAMA_LONG                   { ctx, runs (kv types), tokens, rows }: the run across V's blocks and the
--                                  prompt's chunks, and the rows pinned in full
--   F.rows_sha(rows)               → hex: SHA-256 of rows of hex bits (each row's values joined by spaces, the rows
--                                  by newlines): the long run's every row in one pin
--   F.BERT_TEXTS                   lists of ids the BERT embeds, one text each
--   F.chat_llama_spec([more])      → the Llama with what its file leaves out, a vocabulary (a token a byte; 0, 1 and 2
--                                  <|endoftext|>, <|im_start|> and <|im_end|>, its eos) and a ChatML template with a
--                                  default turn, trained for F.CHAT_CTX positions: a language model luamemo can prompt,
--                                  and llama.cpp loads too. more: { [key] = { type, value }, or false to leave it out }
--   F.libm_fingerprint()           → hex: SHA-256 of what this machine's libm answers, called directly (never through
--                                  the kernels under test), for the calls the fixture's graphs make: powf, cosf and
--                                  sinf at RoPE's exact angles and on a dense grid, expf (an exp's tail over a
--                                  length that is no multiple of 16; no graph here has one left) and tanhf (GELU's
--                                  table) on dense grids. Equal fingerprints: the same libm answers, so bit-for-bit
--                                  agreement with the pins can be asked for; another C library (macOS) or another
--                                  version that rounds one of them otherwise gives another fingerprint.
--
-- The models (each type the engine computes appears, in the matmul arithmetic of a single row — the step path):
--   Llama  2 layers, n_embd 32, 4 heads, 2 KV heads (head size 8), n_ff 256, vocab 64, context 64; F32 norms;
--          layer 0: q F32, k F16, v BF16, output Q8_0, gate Q5_0, up Q8_0, down Q6_K;
--          layer 1: q Q8_0, k Q8_0, v F16, output F32, gate F16, up BF16, down Q4_K (32 rows: llama.cpp's repacked
--          kernel); token_embd Q8_0, output F16 (not tied); rope.freq_base 10000 written, epsilon 1e-5
--   BERT   2 layers, n_embd 32, 4 heads, n_ff 256, vocab 64, context 300, mean pooling; position_embd F16; layer 0:
--          q F32, k F16, v BF16, output Q8_0, up Q8_0, down Q6_K; layer 1: q Q8_0, k F32, v F16, output F16,
--          up BF16, down Q4_K (texts of 8+ tokens: the tiled and repacked batch arithmetic); every bias
--   Quants a Llama of n_embd 256 (head size 64), vocab 60, otherwise the Llama's sizes; layer 0: q, k, v, output,
--          up Q5_K, gate and down Q3_K; layer 1: q Q4_K, k Q6_K, v Q8_0, output Q5_K, gate Q5_0, up Q5_K, down Q4_K;
--          token_embd Q4_K, tied (plan
--          7.10: the types llama.cpp computes in blocks of 256, in every place; the head of 60 rows the Q4_K that is
--          not repacked)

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
-- twin; Q5_0 and the K-quants: random bytes with exact f16 scales (2^-e times a small whole number).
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
    -- (the scale's exponent: the largest code times the block's scales about 2^7, as the float types' 127)
    local e = shift + assert(({ q5_0 = 4, q4_0 = 0, iq4_nl = 4, q2_k = 2, q3_k = 3, q4_k = 7, q5_k = 8, q6_k = 9,
                                iq4_xs = 9 })[wt],
        "nn_fixture: no scale for " .. wt)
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
local BERT_CTX = 300   -- (past one block of V's 256 positions: kernels.KV_BLOCK)
M.VOCAB = VOCAB

-- A Llama of 2 layers: o.seed, o.d (n_embd), o.vocab, o.types[layer] (q, k, v, o, gate, up, down), o.tok
-- (token_embd's type), o.out (output.weight's type; nil: tied to token_embd), o.shift (each weight's exponent: tok, q,
-- k, v, o, gate, up, down, out), o.heads and o.kv_heads (default 4 on 2). The draws in one order, so a spec's bytes
-- depend on nothing else.
local function llama_build(o)
    local g = stream(o.seed)
    local d, s, vocab = o.d, o.shift, o.vocab
    local heads, kv_heads = o.heads or HEADS, o.kv_heads or KV_HEADS
    local hd = d / heads
    local nkv = kv_heads * hd
    local kv = {
        { "general.architecture", "string", "llama" },
        { "llama.embedding_length", "u32", d }, { "llama.block_count", "u32", 2 },
        { "llama.feed_forward_length", "u32", FF }, { "llama.attention.head_count", "u32", heads },
        { "llama.attention.head_count_kv", "u32", kv_heads }, { "llama.context_length", "u32", CTX },
        { "llama.attention.layer_norm_rms_epsilon", "f32", 1e-5 }, { "llama.rope.dimension_count", "u32", hd },
        { "llama.rope.freq_base", "f32", 10000 }, { "llama.vocab_size", "u32", vocab },
        { "tokenizer.ggml.model", "string", "none" },
    }
    local tensors = {}
    local function w(name, wt, d_in, d_out, shift)
        tensors[#tensors + 1] = { name = name, dims = { d_in, d_out }, type = TYPE_ID[wt], data = weight(g, wt, d_in, d_out, shift) }
    end
    local function v(name, n, around) tensors[#tensors + 1] = { name = name, dims = { n }, type = 0, data = vector(g, n, around) } end
    w("token_embd.weight", o.tok, d, vocab, s.tok)
    for l = 0, 1 do
        local p, t = "blk." .. l .. ".", o.types[l]
        v(p .. "attn_norm.weight", d, 1)
        w(p .. "attn_q.weight", t.q, d, d, s.q); w(p .. "attn_k.weight", t.k, d, nkv, s.k)
        w(p .. "attn_v.weight", t.v, d, nkv, s.v); w(p .. "attn_output.weight", t.o, d, d, s.o)
        v(p .. "ffn_norm.weight", d, 1)
        w(p .. "ffn_gate.weight", t.gate, d, FF, s.gate); w(p .. "ffn_up.weight", t.up, d, FF, s.up)
        w(p .. "ffn_down.weight", t.down, FF, d, s.down)
    end
    v("output_norm.weight", d, 1)
    if o.out then w("output.weight", o.out, d, vocab, s.out) end
    return { kv = kv, tensors = tensors }
end

function M.llama_spec()
    return llama_build({ seed = 20261212, d = D, vocab = VOCAB, tok = "q8_0", out = "f16",
        shift = { tok = 7, q = 9, k = 9, v = 10, o = 10, gate = 9, up = 10, down = 11, out = 8 },
        types = { [0] = { q = "f32", k = "f16", v = "bf16", o = "q8_0", gate = "q5_0", up = "q8_0", down = "q6_k" },
                  [1] = { q = "q8_0", k = "q8_0", v = "f16", o = "f32", gate = "f16", up = "bf16", down = "q4_k" } } })
end

-- The quantised Llamas (plan 7.10): n_embd 256, so every matmul's rows are whole K-quant blocks and each of the types
-- llama.cpp computes only in blocks of 256 can stand anywhere — in the attention and the FFN — and token_embd is also
-- the (tied) head. A vocabulary of 60: the head's rows no multiple of 8, so llama.cpp does not repack it and its
-- matmul is the type's plain kernel (a step) and its tiled one (a prompt) — for a type llama.cpp repacks (Q2_K, Q4_K,
-- IQ4_NL, Q4_0) no other tensor reaches those, as every other matmul's rows are a multiple of 8: hence one model per
-- such head type. Weights at 2^-2 below the small Llama's, for √8 times the row length. Every type 7.10 adds appears
-- here.
--   quants   token_embd Q4_K; layer 0: q, k, v, output, up Q5_K, gate and down Q3_K; layer 1: q Q4_K, k Q6_K, v
--            Q8_0, output Q5_K, gate Q5_0, up Q5_K, down Q4_K
--   quants2  token_embd Q2_K; layer 0: q, k, output, gate, up Q2_K (repacked), v Q3_K, down IQ4_XS; layer 1: q Q3_K,
--            k Q2_K, v IQ4_XS, output Q5_K, gate Q2_K, up Q6_K, down Q2_K (as a Q2_K file mixes them; IQ4_XS, which
--            llama.cpp never repacks, as an IQ4_XS file's body)
--   quants3  token_embd IQ4_NL (the head: a step its vec_dot, a prompt tinyBLAS); layer 0 all IQ4_NL (repacked);
--            layer 1: q IQ4_XS, k IQ4_NL, v Q8_0, output IQ4_NL, gate IQ4_NL, up IQ4_XS, down IQ4_NL
--   quants4  token_embd Q4_0 (the head not repacked); layer 0 all Q4_0 (repacked); layer 1 Q4_0 but v Q8_0 and down
--            Q6_K (as a Q4_0 file mixes them)
M.QUANT_D, M.QUANT_VOCAB = 256, 60
local QUANT_SHIFT = { tok = 7, q = 11, k = 11, v = 12, o = 12, gate = 11, up = 12, down = 13 }
M.QUANTS = {
    { name = "quants", seed = 20261220, tok = "q4_k",
      types = { [0] = { q = "q5_k", k = "q5_k", v = "q5_k", o = "q5_k", gate = "q3_k", up = "q5_k", down = "q3_k" },
                [1] = { q = "q4_k", k = "q6_k", v = "q8_0", o = "q5_k", gate = "q5_0", up = "q5_k", down = "q4_k" } } },
    { name = "quants2", seed = 20261221, tok = "q2_k",
      types = { [0] = { q = "q2_k", k = "q2_k", v = "q3_k", o = "q2_k", gate = "q2_k", up = "q2_k", down = "iq4_xs" },
                [1] = { q = "q3_k", k = "q2_k", v = "iq4_xs", o = "q5_k", gate = "q2_k", up = "q6_k", down = "q2_k" } } },
    { name = "quants3", seed = 20261222, tok = "iq4_nl",
      types = { [0] = { q = "iq4_nl", k = "iq4_nl", v = "iq4_nl", o = "iq4_nl", gate = "iq4_nl", up = "iq4_nl",
                        down = "iq4_nl" },
                [1] = { q = "iq4_xs", k = "iq4_nl", v = "q8_0", o = "iq4_nl", gate = "iq4_nl", up = "iq4_xs",
                        down = "iq4_nl" } } },
    { name = "quants4", seed = 20261223, tok = "q4_0",
      types = { [0] = { q = "q4_0", k = "q4_0", v = "q4_0", o = "q4_0", gate = "q4_0", up = "q4_0", down = "q4_0" },
                [1] = { q = "q4_0", k = "q4_0", v = "q8_0", o = "q4_0", gate = "q4_0", up = "q4_0",
                        down = "q6_k" } } },
}
--- the gguf_write spec of quantised Llama q (an entry of M.QUANTS)
function M.quant_spec(q)
    return llama_build({ seed = q.seed, d = M.QUANT_D, vocab = M.QUANT_VOCAB, tok = q.tok, shift = QUANT_SHIFT,
        types = q.types })
end

-- The Llamas for a cache with K in Q8_0 (plan 7.11), 2 heads on 1 kv head, vocab 64, tied Q8_0, small float and Q8_0
-- weights: the head size decides what llama.cpp does to q and k first (kernels.kv_rot) — 32: nothing; 128: a rotation
-- by the 128 × 128 matrix; 192: by the 64 × 64 one, three runs a head. (64, one run: the quantised Llama "quants".)
M.KQ = {
    { name = "kq32", seed = 20261224, hd = 32, shift = 9 }, { name = "kq128", seed = 20261225, hd = 128, shift = 10 },
    { name = "kq192", seed = 20261226, hd = 192, shift = 10 },
}
--- the gguf_write spec of an entry of M.KQ
function M.kq_spec(q)
    local s = q.shift
    return llama_build({ seed = q.seed, d = 2 * q.hd, heads = 2, kv_heads = 1, vocab = VOCAB, tok = "q8_0",
        shift = { tok = 7, q = s, k = s, v = s + 1, o = s + 1, gate = s, up = s + 1, down = 11 },
        types = { [0] = { q = "f32", k = "f16", v = "bf16", o = "q8_0", gate = "q8_0", up = "f16", down = "q8_0" },
                  [1] = { q = "q8_0", k = "q8_0", v = "f16", o = "f16", gate = "bf16", up = "q8_0", down = "f16" } } })
end

function M.bert_spec()
    local g = stream(20261213)
    local kv = {
        { "general.architecture", "string", "bert" },
        { "bert.embedding_length", "u32", D }, { "bert.block_count", "u32", 2 },
        { "bert.feed_forward_length", "u32", FF }, { "bert.attention.head_count", "u32", HEADS },
        { "bert.context_length", "u32", BERT_CTX }, { "bert.attention.layer_norm_epsilon", "f32", 1e-12 },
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
    w("position_embd.weight", "f16", D, BERT_CTX, 8)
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

-- The Llama's two runs: the KV cache's type and the context. llama.cpp rounds a context up to 256 positions and runs the
-- softmax and V·p over whole multiples of 256, so neither context may show in the numbers; the run of 50 steps fills
-- the context of 50.
M.LLAMA_RUNS = { { kv = "f16", ctx = 64 }, { kv = "f32", ctx = 50 } }

-- 50 steps (ctx 50 exactly), every token id reached at least once
M.LLAMA_TOKENS = {}
for i = 1, 50 do M.LLAMA_TOKENS[i] = (i * 37 + 11) % VOCAB end
M.LLAMA_TOKENS[1], M.LLAMA_TOKENS[2] = 0, VOCAB - 1

-- The long run (plan 7.4 (4)): 520 tokens in a context of 600 positions (past the file's context of 64, which
-- llama.cpp and the engine both accept), KV F16 and F32, as steps and as one prompt — so V's blocks of
-- kernels.KV_BLOCK positions are crossed (rows from 257 attend over two blocks, from 513 over three) and the prompt
-- runs in two of llama.cpp's chunks of 512 rows (llama.UBATCH: rows 513 … 520 attend to the first chunk's cache).
-- Pinned: every row's bits as one SHA-256 (checked where the libm is the pins'), and the rows around the boundaries in
-- full (LONG_ROWS: checked everywhere, within the cosine where the libm differs).
M.LLAMA_LONG = { ctx = 600, runs = { "f16", "f32" }, tokens = {},
                 rows = { 254, 255, 256, 257, 258, 259, 511, 512, 513, 514, 515, 520 } }
for i = 1, 520 do M.LLAMA_LONG.tokens[i] = (i * 29 + 7) % VOCAB end

-- The quantised Llama's runs, KV F16 at a context of 64: 24 steps (each matmul one row: the vec_dot kernels), the 24
-- tokens as one prompt (8 rows or more: ggml's tiled matmul for the K-quants, the outer product for Q8_0 / Q5_0) and
-- the first 6 as one (2–7 rows: row by row, Q8_0 / Q5_0's small tiles)
M.QUANT_TOKENS = {}
for i = 1, 24 do M.QUANT_TOKENS[i] = (i * 41 + 3) % M.QUANT_VOCAB end
M.QUANT_RUNS = { { name = "step", mode = "step", n = 24 }, { name = "batch", mode = "batch", n = 24 },
                 { name = "batch6", mode = "batch", n = 6 } }

-- The runs with K in Q8_0 (KV "q8_0", or an entry's kv), each { pin = its lines' name, model, its vocab (nil: VOCAB),
-- kv, ctx, tokens, runs = as QUANT_RUNS, rows = the rows pinned in full (nil: every row) next to every row's
-- SHA-256 }: the quantised Llama's three runs; the head size 32 over the long run's 520 tokens in its context of 600
-- (K·q across the padded lengths 256, 512, 768, V's blocks, the prompt's chunks); 128 and 192 over 8 tokens
local first8 = { unpack(M.LLAMA_TOKENS, 1, 8) }
local eight = { { name = "step", mode = "step", n = 8 }, { name = "batch", mode = "batch", n = 8 } }
M.KQ_RUNS = {
    { pin = "kq64", model = "quants", vocab = M.QUANT_VOCAB, ctx = 64, tokens = M.QUANT_TOKENS, runs = M.QUANT_RUNS },
    { pin = "kq32", model = "kq32", ctx = M.LLAMA_LONG.ctx, tokens = M.LLAMA_LONG.tokens, rows = M.LLAMA_LONG.rows,
      runs = { { name = "step", mode = "step", n = 520 }, { name = "batch", mode = "batch", n = 520 } } },
    { pin = "kq128", model = "kq128", ctx = 64, tokens = first8, runs = eight },
    { pin = "kq192", model = "kq192", ctx = 64, tokens = first8, runs = eight },
    -- the run that sees attention's last bits, and the context that must not show (plan 7.12): K in F16, a prompt of
    -- 127 tokens in a context of 127, which llama.cpp computes over 256 positions. The shorter runs' logits come out the
    -- same whichever kernel computes K·q (its rounding is lost before the head); here 34 rows change
    { pin = "kq192f16", model = "kq192", kv = "f16", ctx = 127, tokens = { unpack(M.LLAMA_LONG.tokens, 1, 127) },
      rows = { 1, 2, 16, 17, 64, 126, 127 }, runs = { { name = "batch", mode = "batch", n = 127 } } },
}

-- one token (row by row), 7 (below the tiled matmul's 8 rows), 8, 21 (two softmax groups and a tail), 64; 256 (V's
-- first block full), 257 (one position into the next) and 300 (the whole context)
M.BERT_TEXTS = {}
for t, n in ipairs({ 1, 7, 8, 21, 64, 256, 257, BERT_CTX }) do
    local ids = {}
    for i = 1, n do ids[i] = (i * 13 + t * 5) % VOCAB end
    M.BERT_TEXTS[t] = ids
end

function M.write(dir)
    local out = {}
    local specs = { { "llama", M.llama_spec() }, { "bert", M.bert_spec() } }
    for _, q in ipairs(M.QUANTS) do specs[#specs + 1] = { q.name, M.quant_spec(q) } end
    for _, q in ipairs(M.KQ) do specs[#specs + 1] = { q.name, M.kq_spec(q) } end
    for _, s in ipairs(specs) do
        local path = dir .. "/fixture_" .. s[1] .. ".gguf"
        local f = assert(io.open(path, "wb"))
        f:write(gw.bytes(s[2]))
        f:close()
        out[s[1]] = path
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
    local hds = { D / HEADS, M.QUANT_D / HEADS }   -- (the small models' head size 8, the quantised one's 64)
    for _, q in ipairs(M.KQ) do hds[#hds + 1] = q.hd end
    for _, hd in ipairs(hds) do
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
    end
    grid(C.cosf, 0, 2 ^ -14); grid(C.sinf, 0, 2 ^ -14)
    -- the libm tail of an exp (a softmax's expf of score − max ≤ 0): −128 … 0
    grid(C.expf, -128, 2 ^ -13)
    -- GELU's table (tanhf of √(2/π)·f·(1 + 0.044715·f²) for every half f; past ±10 tanhf is ±1): −16 … 16
    grid(C.tanhf, -16, 2 ^ -15)
    local util = require("luamemo.util")
    return util.to_hex(require("luamemo.native.sodium").sha256(table.concat(parts))):lower()
end

function M.rows_sha(rows)
    local util = require("luamemo.util")
    return util.to_hex(require("luamemo.native.sodium").sha256(table.concat(rows, "\n"))):lower()
end

M.CHAT_CTX = 2048
function M.chat_llama_spec(more)
    local corpus = require("eval.nn.bpe_corpus")
    local tokens, types = corpus.byte_vocab({ "<|endoftext|>", "<|im_start|>", "<|im_end|>" },
        "abcdefghijklmnopqrstuvwxyzACEILNORSTU0123456789 \n.,:{}\"'-[]", VOCAB)
    assert(#tokens == VOCAB)
    local set = { ["llama.context_length"] = { "u32", M.CHAT_CTX }, ["tokenizer.chat_template"] = { "string",
        "{% if messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nyou help<|im_end|>\n' }}{% endif %}"
        .. "{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n'}}{% endfor %}" } }
    for k, v in pairs(more or {}) do set[k] = v end
    local spec = M.llama_spec()
    local kv, at = {}, {}
    local function put(key, entry)
        at[key] = at[key] or #kv + 1
        kv[at[key]] = entry
    end
    for _, e in ipairs(spec.kv) do put(e[1], e) end
    for _, e in ipairs(corpus.vocab_gguf({ tokens = tokens, token_type = types, eos_token_id = 2 }).kv) do put(e[1], e) end
    for k, v in pairs(set) do put(k, v and { k, v[1], v[2] } or false) end
    spec.kv = {}
    for _, e in ipairs(kv) do if e then spec.kv[#spec.kv + 1] = e end end
    return spec
end

return M
