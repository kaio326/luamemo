-- luamemo.nn.llama — the decoder: a language model of one of the families in M.FAMILIES (Llama, Qwen3.5) from a GGUF file
-- (plan Phases 6.7, 7.4, 20.1, 20.2): llama.cpp b11829's graph with its arithmetic (D17) — a prompt as its batch path computes
-- it, generation one token at a time as its step path does; one graph over rows, a step being one row, and one graph
-- for every family, each described by what differs. (Gemma 4's "mobile" form is luamemo.nn.gemma4's: its matmuls are
-- whole-number arithmetic.) Lua decides, the kernels compute (luamemo.nn.kernels: native or the pure-Lua twin: the same
-- floats, on arm64 only with k.exact(true) — see kernels.lua); weights are read in place from the mapped file, never
-- copied.
--
--   local m, why = llama.load(g, opts)   g: an open luamemo.nn.gguf file (kept open while m is used)
--       opts.kernels: a luamemo.nn.kernels table (default kernels.load())
--       opts.ctx: the most positions a run may take (default: the file's context_length, at most 4096). A limit, not
--           a cost: memory goes to the positions a run writes, whatever ctx is, and the results do not depend on it
--       opts.kv: the KV cache's kind (kernels.KV): "f16" (default, llama.cpp's), "f32", or "q8_0" — K in Q8_0, V in F16
--           (llama.cpp's --cache-type-k q8_0): about three quarters of f16's memory; for heads of a multiple of 32
--           values, else refused
--   m:prompt(ids, opts) → float * to the logits of the last token (m.vocab_size floats), or with opts.logits = "all"
--                    every token's (#ids rows of m.vocab_size) — the model's own buffer: read it before the next call.
--                    ids (a list of token ids) are computed together from position m.pos on, as llama.cpp computes a
--                    prompt: in chunks of M.UBATCH tokens (its n_ubatch), each at once. "all" is for checking against
--                    llama.cpp's every-row logits; it holds #ids × vocab floats
--                    opts.cut: a function asked before every layer of every chunk; true ends the call there, which then
--                    gives nil and leaves m.pos where it was before the call (a time box: luamemo.nn.generate) — or
--                    resets a model with delta layers, whose states have by then moved on
--   m:step(token)  → float * to m.vocab_size logits (the same buffer as prompt's "last"): one token, generation's path
--                    (= m:prompt({ token }))
--                    A token outside the vocabulary, or more tokens than the context has left, is an error, raised
--                    before anything is computed: the position and the cache are as they were.
--   m:reset()      the next token is position 0 (the cache is kept, overwritten; a delta layer's state set to 0)
--   m.pos, m.ctx, m.vocab_size, m.constants (every number the graph uses, each from the file: a test checks it)
--   m.trace        a debugging hook, nil by default: m.trace(stage, layer, ptr, rows, width[, head, row]) is called
--                  with each intermediate result — stage is llama.cpp's tensor name without the layer (embd, attn_norm,
--                  Qcur, Kcur, Vcur, Qcur_rope, Kcur_rope, kq, kq_soft_max, kqv_out, attn_out, ffn_inp, ffn_norm,
--                  ffn_gate, ffn_up, ffn_swiglu, ffn_out, l_out, result_norm, result_output; where the family has them
--                  Qcur_normed, Kcur_normed, attn_gated, and a delta layer's: Model:_delta), layer nil outside the
--                  layers, ptr rows × width floats (valid during the call); kq / kq_soft_max come once per row and
--                  head: one row of width = the positions that row sees, with the head and the row's index
--
-- What llama.cpp computes (ggml-cpu/ops.cpp, vec.h, vec.cpp, llamafile/sgemm.cpp, llama-graph.cpp,
-- models/llama.cpp), each op a kernel, rows at once:
--   embedding     each token's row of token_embd, dequantised
--   RMS norm      kernels.rms_norm
--   matmul        the input converted once to the weight type's input type (kernels.VEC), shared by the matmuls that
--                 read it, then kernels.linear with the arithmetic llama.cpp uses for that many rows
--                 (kernels.batch_type). A matmul weight of a type llama.cpp repacks, with a multiple of 8 rows, is
--                 computed as its repacked kernel does (kernels.matmul_type: "…x8"); token_embd's rows
--                 are read as they are in the file, but a tied head is a matmul weight (llama.cpp duplicates
--                 token_embd for it), repacked as the others
--   RoPE          kernels.rope_cache for each row's position, kernels.rope on q and k: a Llama's NORM (adjacent pairs:
--                 GGUF's q / k are permuted per head, 6.3's layout trap), Qwen3.5's pairs (i, i + n_rot / 2) of the
--                 first n_rot values (q and k as Hugging Face has them)
--   attention     KV cache of kind opts.kv: K position by position, as llama.cpp's without flash attention; V
--                 transposed as llama.cpp's, in blocks of kernels.KV_BLOCK positions (so V takes memory as positions
--                 are used, like K); each layer's from kernels.kv_bytes in mapped buffers (tensor.mapped); for a
--                 quantised K, q and k first rotated by kernels.fwht where llama.cpp does (kernels.kv_rot); the rows'
--                 k and v written first (one call each: kernels.quant / a copy for K, kernels.store_v for V), then
--                 every row and head in one kernels.attention call (shared among the threads): scores = K·q, the
--                 causal softmax with kq_scale, V·p — flash attention off, each as llama.cpp computes that many
--                 rows. llama.cpp runs the softmax and V·p over n_kv positions — the
--                 positions used, padded to a multiple of 256 — with the rest masked; the kernels take that length
--                 (npad) because it decides their lanes. The cache holds whole multiples of 256 too (m.cells: ctx
--                 rounded up, as llama.cpp rounds its n_ctx), so npad never depends on ctx
--   last layer    after attn_out, only the rows whose logits are wanted go on (llama.cpp's out_ids): the residual,
--                 FFN, final norm and head run on those rows (a prompt's last token: one row, the step's kernels)
--   FFN           kernels.swiglu: silu(gate)·up
--   head          output.weight, or token_embd when the file has none (tied)
--   delta layer   Qwen3.5's three layers of four: a gated delta net (Model:_delta), whose kernels.delta goes token by
--                 token through a chunk, as llama.cpp's op does
-- A Llama's per-head layout of q / k (6.3, SmolLM2-135M, every tensor checked against its Hugging Face twin; hd: the file's
-- attention.key_length, or n_embd / n_head):
--   blk.N.attn_q.weight [n_embd, n_head·hd]    permuted per head: GGUF row h·hd + 2i + j = HF row h·hd + j·hd/2 + i
--   blk.N.attn_k.weight [n_embd, n_head_kv·hd] permuted the same way with n_head_kv         → RoPE NORM
--   attn_v, attn_output, ffn_gate, ffn_up, ffn_down: as HF; token_embd one row per token (also the tied head)
-- Refused by name (the engine does not compute them yet): rope scaling, experts, layers that predict further tokens, a
-- Llama's n_rot other than the head size, V's heads of another size than K's, and any tensor the graph does not read
-- (rope_freqs, a Llama's norm of q or k, …).

local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local tensor = require("luamemo.nn.tensor")
local lm = require("luamemo.nn.lm")
local floats = require("luamemo.native.floats")
local util = require("luamemo.util")

-- This module's functions are never compiled by LuaJIT (plan 7.9 (f)): the graph is straight-line Lua around dozens of
-- kernel calls a layer, with no per-value work, so the interpreter runs it as fast; compiled, a side trace leaving a
-- kernels.lua wrapper recorded on through the layer until it was too long, was retried and given up — 30–45 ms of
-- recording in a process's first prompt (the 15-token prompt 1.1–2.6× slower than the next). The kernels' Lua wrappers,
-- where the FFI calls are, stay compiled. test_nn_llama checks that no trace records this file.
jit.off(true, true)

local M = {}

local sqrt, floor, ceil, min, max = math.sqrt, math.floor, math.ceil, math.min, math.max

local f32 = floats.f32   -- (v rounded to a float, as C's float arithmetic rounds each step)

M.KV_PAD = 256   -- llama.cpp's n_kv padding (llama-kv-cache.cpp, get_n_kv)
M.UBATCH = 512   -- llama.cpp's default n_ubatch: a prompt is computed this many tokens at a time

local Model = { step = lm.step }
Model.__index = Model

-- The families this graph computes, by the file's general.architecture: what a file of the family leaves unsaid. What
-- it says (the sizes, the heads and their size, biases, a head of its own, RoPE's base, the scores' scale) is read from
-- it, under the family's own keys.
--   ffn_norm   the tensor with the norm before a layer's feed-forward
--   rope       how the values of a head are turned: a key of ROPE, below
--   qk_norm   each head's q and k pass an RMS norm before RoPE (attn_q_norm, attn_k_norm)
--   out_gate   attn_q gives each head's q and then, as many values, its output's gate: output · sigmoid(gate)
--   delta      layers of two kinds: attention, and gated delta nets (Model:_delta) — which is which by
--              attention.recurrent_layers, or every full_attention_interval-th one attention
-- The rest of the graph is the same for every entry: RMS norms, SwiGLU, no other scale. A family that differs in one of
-- them needs a field for it here first. A weight the graph leaves out refuses the file (L.all_read). No other difference
-- does by itself: it may stand in a key of the file that constants() does not read (a scale of the embedding or of the
-- logits), or nowhere (how RoPE pairs the values). So a new family's keys are compared with constants(), and
-- llama.cpp's answers for a file of it pinned (eval/nn/nn_fixture.lua).
M.FAMILIES = {
    llama = { ffn_norm = "ffn_norm", rope = "norm" },
    qwen35 = { ffn_norm = "post_attention_norm", rope = "imrope", qk_norm = true, out_gate = true, delta = true },
}
-- The kinds of RoPE:
--   norm     adjacent pairs, the whole head (llama.cpp's NORM)
--   imrope   pairs (i, i + n_rot / 2) of the head's first rope.dimension_count values (what llama.cpp's IMROPE is for
--            text, when the file's sections allow it: sections(), below)
local ROPE = { norm = { halves = false }, imrope = { halves = true, sections = true } }

-- llama.cpp's IMROPE deals the pairs in turn to three sections (time, height, width: pair i to section i mod 3, while it
-- has room), each turned by a position of its own. A text's three positions are the same, so each pair turns as in NEOX —
-- but for a pair no section has room for, which llama.cpp turns by position 0. → nil, why in that case
local function sections(g, arch, n_pairs)
    local s = g:array(arch .. ".rope.dimension_sections") or {}
    for i = 1, 4 do
        if #s ~= 4 or type(s[i]) ~= "number" or s[i] ~= floor(s[i]) or s[i] < 0 then
            return nil, "rope.dimension_sections is not a list of 4 whole numbers from 0 up"
        end
    end
    -- (section k has room for pairs k, k + 3, … up to 3 · its number: the first pair left without. Worked out, not
    -- looked for: n_pairs is whatever the file says)
    local first = min(3 * s[1], 3 * s[2] + 1, 3 * s[3] + 2)
    if first < n_pairs then
        return nil, ("rope.dimension_sections (%s) have no room for pair %d of %d: not computed"):format(
            table.concat(s, ", "), first, n_pairs)
    end
    return true
end

-- A gated delta net's sizes, and which layers are one: L.c.delta[i] is true for those, false for attention
local function delta_constants(g, arch, L)
    local c, need, refuse = L.c, L.need, L.refuse
    need("d_taps", "ssm.conv_kernel", nil, true, 2)
    need("d_inner", "ssm.inner_size", nil, true, 1)
    need("d_size", "ssm.state_size", nil, true, 1)       -- (a head's values: its state is d_size × d_size)
    need("d_heads", "ssm.time_step_rank", nil, true, 1)
    need("d_kheads", "ssm.group_count", nil, true, 1)    -- (the heads of q and of k)
    need("interval", "full_attention_interval", 4, true, 1)
    if L.err then return end
    if c.d_heads % c.d_kheads ~= 0 then return refuse("ssm.time_step_rank is not a multiple of ssm.group_count") end
    if c.d_inner ~= c.d_heads * c.d_size then
        return refuse(("ssm.inner_size %d is not time_step_rank × state_size (%d)"):format(c.d_inner, c.d_heads * c.d_size))
    end
    c.d_width = (2 * c.d_kheads + c.d_heads) * c.d_size   -- (a row of q, k and v)
    c.delta = {}
    local key = arch .. ".attention.recurrent_layers"
    if g:kind(key) then   -- (true or false for each layer, or 1 or 0: llama.cpp reads both and writes the numbers)
        local list = g:array(key) or {}
        for i = 0, max(c.n_layer, #list) - 1 do
            local v = list[i + 1]
            if i >= c.n_layer or type(v) ~= "boolean" and v ~= 0 and v ~= 1 then
                return refuse(("%s is not a yes or no for each of %d layers"):format(key, c.n_layer))
            end
            c.delta[i] = v == true or v == 1
        end
    else
        for i = 0, c.n_layer - 1 do c.delta[i] = (i + 1) % c.interval ~= 0 end
    end
end

-- Every number the graph uses, from the file's metadata, into L.c; L.err says what is not computed.
local function constants(g, arch, family, rope, L)
    local c, need, refuse = L.c, L.need, L.refuse
    need("n_embd", "embedding_length", nil, true, 1)
    L.layers()
    need("n_ff", "feed_forward_length", nil, true, 1)
    need("n_head", "attention.head_count", nil, true, 1)
    need("n_ctx_train", "context_length", nil, true, 1)
    need("eps", "attention.layer_norm_rms_epsilon", nil, false, 0)
    need("freq_base", "rope.freq_base", 10000, false, 0)   -- (llama.cpp's default when the file has none)
    need("n_head_kv", "attention.head_count_kv", c.n_head, true, 1)
    need("n_expert", "expert_count", 0, true, 0)
    need("n_mtp", "nextn_predict_layers", 0, true, 0)
    if L.err then return end
    -- (the heads' values: n_embd shared among them, unless the file gives their size, as Mistral Nemo's does)
    local share = c.n_embd / c.n_head
    need("hd", "attention.key_length", share, true, 1)
    need("hd_v", "attention.value_length", share, true, 1)
    need("n_rot", "rope.dimension_count", c.hd, true, 1)
    if L.err then return end
    if c.hd % 1 ~= 0 then return refuse("embedding_length is not a multiple of head_count") end
    if c.hd_v ~= c.hd then
        return refuse(("heads of another size in V (%s) than in K (%d) are not computed"):format(tostring(c.hd_v), c.hd))
    end
    if rope.sections then
        if c.n_rot > c.hd or c.n_rot % 2 ~= 0 then
            return refuse(("rope.dimension_count %d is odd or more than the head size %d"):format(c.n_rot, c.hd))
        end
        local ok, why = sections(g, arch, c.n_rot / 2)
        if not ok then return refuse(why) end
    else
        if c.n_rot ~= c.hd then
            return refuse(("rope.dimension_count %d is not the head size %d"):format(c.n_rot, c.hd))
        end
        if c.hd % 2 ~= 0 then return refuse("the head size is odd") end
    end
    if c.n_head % c.n_head_kv ~= 0 then return refuse("head_count is not a multiple of head_count_kv") end
    if c.n_expert > 0 then return refuse("a mixture of experts (expert_count > 0) is not computed") end
    if c.n_mtp > 0 then return refuse("layers that predict further tokens (nextn_predict_layers > 0) are not computed") end
    if c.freq_base <= 0 then return refuse("rope.freq_base is not positive") end
    local scaling = g:get(arch .. ".rope.scaling.type")
    if scaling ~= nil and scaling ~= "none" then
        return refuse(("rope scaling %s is not computed"):format(tostring(scaling)))
    end
    local scale = g:get(arch .. ".attention.scale")
    if scale ~= nil and (type(scale) ~= "number" or scale ~= scale or scale < 0) then
        return refuse("attention.scale is not a number ≥ 0")
    end
    -- llama.cpp: 1.0f/sqrtf(head size) unless the file sets a scale (0 means unset)
    c.kq_scale = (scale == nil or scale == 0) and f32(1 / f32(sqrt(c.hd))) or f32(scale)
    c.group = c.n_head / c.n_head_kv
    c.q_width, c.kv_width = c.n_head * c.hd, c.n_head_kv * c.hd   -- (a row of q, or of the heads' outputs; of k, or v)
    if family.delta then delta_constants(g, arch, L) end
end

-- How many values a row takes in each buffer that grows with the rows (Model:_rows makes them, under these names): x
-- (the residual), h (a norm's output), Q, Kt, Vt (q, k, v), A (the heads' outputs), O (a block's output), G, U (gate, up),
-- rope (the row's angles). Where the family has them: q_gate, gate (q and the outputs' gate as attn_q gives them, and the
-- gate alone); a delta net's convolved (q, k and v after the convolution), z (the outputs' gate), alpha, beta.
-- → those, and the most values a row of any matmul's input has
local function row_widths(c, family)
    local d, qw, kvw, ff = c.n_embd, c.q_width, c.kv_width, c.n_ff
    local aw = max(qw, c.d_inner or 0)   -- (a row of either kind of layer's heads)
    local w = { x = d, h = d, Q = qw, Kt = kvw, Vt = kvw, A = aw, O = d, G = ff, U = ff, rope = c.n_rot }
    if family.out_gate then w.q_gate, w.gate = 2 * qw, qw end
    if c.delta then w.convolved, w.z, w.alpha, w.beta = c.d_width, c.d_inner, c.d_heads, c.d_heads end
    return w, max(d, aw, ff)
end

-- The types a matmul's input is converted to (kernels.VEC), each once; a row takes at most 4 bytes a value in any (f16f
-- and bf16f, a batch's, rounded but kept as floats: 4; F16, BF16: 2, Q8_0: 34 per 32, Q8_K: 292 per 256)
local INPUTS = {}
do
    local seen = {}
    for _, t in pairs(kernels.VEC) do
        if not seen[t] then seen[t] = true; INPUTS[#INPUTS + 1] = t end
    end
end

-- The bytes that a prompt of `positions` tokens takes at most: what _rows makes for a chunk of UBATCH, every attention's
-- cache of those positions and what every delta net's layer keeps (Model:_cache). Left out: the logits, as long as the
-- file's token table, and the attention's scratch, which grows with the heads as Q does.
local function working_bytes(c, kv, positions, widths, widest)
    local rows = #INPUTS * widest
    for _, n in pairs(widths) do rows = rows + n end
    local k, v = kernels.kv_bytes(kv, positions, c.n_head_kv, c.hd)
    local sum = 4 * M.UBATCH * rows
    if not c.delta then return sum + c.n_layer * (k + v) end
    local back = (c.d_taps - 1) * c.d_width   -- (the rows the convolution reaches back to: in qkv, and kept by each layer)
    sum = sum + 4 * (M.UBATCH * c.d_width + back)
    for i = 0, c.n_layer - 1 do
        sum = sum + (c.delta[i] and 4 * (back + c.d_inner * c.d_size) or k + v)
    end
    return sum
end

-- Layer i's weights: an attention's, or a gated delta net's
local function attention_weights(p, c, family, W, V)
    local d, qw, kvw, hd = c.n_embd, c.q_width, c.kv_width, c.hd
    local qgw = family.out_gate and 2 * qw or qw   -- (each head's q, and its output's gate)
    return {
        q = W(p .. "attn_q.weight", d, qgw, true), k = W(p .. "attn_k.weight", d, kvw, true),
        v = W(p .. "attn_v.weight", d, kvw, true), o = W(p .. "attn_output.weight", qw, d, true),
        qb = V(p .. "attn_q.bias", qgw, true), kb = V(p .. "attn_k.bias", kvw, true),
        vb = V(p .. "attn_v.bias", kvw, true), ob = V(p .. "attn_output.bias", d, true),
        qn = family.qk_norm and V(p .. "attn_q_norm.weight", hd) or nil,
        kn = family.qk_norm and V(p .. "attn_k_norm.weight", hd) or nil,
    }
end
local function delta_weights(p, c, L)
    local W, V, d, heads = L.weight, L.vector, c.n_embd, c.d_heads
    return {
        delta = true,
        qkv = W(p .. "attn_qkv.weight", d, c.d_width, true), z = W(p .. "attn_gate.weight", d, c.d_inner, true),
        taps = L.taps(p .. "ssm_conv1d.weight", c.d_taps, c.d_width),
        alpha = W(p .. "ssm_alpha.weight", d, heads, true), beta = W(p .. "ssm_beta.weight", d, heads, true),
        dt = V(p .. "ssm_dt.bias", heads), decay = V(p .. "ssm_a", heads), on = V(p .. "ssm_norm.weight", c.d_size),
        o = W(p .. "ssm_out.weight", c.d_inner, d, true),
    }
end

function M.load(g, opts)
    opts = opts or {}
    local arch = g:get("general.architecture")
    local family = M.FAMILIES[arch]
    if not family then
        return nil, ("llama: the file's architecture is %s: this graph computes %s"):format(tostring(arch),
            util.names(M.FAMILIES))
    end
    local rope = assert(ROPE[family.rope], "llama: M.FAMILIES names no kind of RoPE for " .. arch)
    local L = tensor.loader(g, arch)
    constants(g, arch, family, rope, L)
    if L.err then return nil, L.err end
    local c = L.c

    local ctx, no = lm.context(opts.ctx, c.n_ctx_train)
    if not ctx then return L.refuse(no) end
    local kv = opts.kv or "f16"
    if not kernels.KV[kv] then
        return L.refuse(("no KV cache of kind %s (%s)"):format(tostring(kv), util.names(kernels.KV)))
    end
    -- (heads that are no whole blocks of K's type: llama.cpp aborts on them)
    local kok, kwhy = kernels.row_bytes(kernels.KV[kv].k, c.hd)
    if not kok then return L.refuse(("a %s KV cache does not fit this file's heads: %s"):format(kv, kwhy)) end
    local widths, widest = row_widths(c, family)
    local cells = ceil(ctx / M.KV_PAD) * M.KV_PAD   -- (the positions the cache is laid out for; ctx is the limit)
    -- (a context past the default is the caller's wish, not the file's)
    L.room(working_bytes(c, kv, min(cells, lm.DEFAULT_CTX), widths, widest))

    local vocab = L.rows("token_embd.weight")
    if L.err then return nil, L.err end
    -- (a weight; `true`: read by matmuls only, so llama.cpp repacks it when it can: kernels.matmul_type)
    local W, V = L.weight, L.vector
    local d = c.n_embd
    local m = setmetatable({ arch = arch, g = g, c = c, constants = c, ctx = ctx, kv = kv, vocab_size = vocab, pos = 0,
        halves = rope.halves, widths = widths, widest = widest }, Model)
    m.tok = W("token_embd.weight", d, vocab, false)
    -- (tied: llama.cpp loads token_embd a second time as the head — TENSOR_DUPLICATED, in the output layer's buffer,
    -- where only the matmul reads it, so it is repacked as any matmul weight; here a second view of the same bytes)
    m.out = W(g:tensor("output.weight") and "output.weight" or "token_embd.weight", d, vocab, true)
    m.out_norm = V("output_norm.weight", d)
    m.L = {}
    for i = 0, c.n_layer - 1 do
        local p = "blk." .. i .. "."
        local l = c.delta and c.delta[i] and delta_weights(p, c, L) or attention_weights(p, c, family, W, V)
        l.n1, l.n2 = V(p .. "attn_norm.weight", d), V(p .. family.ffn_norm .. ".weight", d)
        l.g, l.u = W(p .. "ffn_gate.weight", d, c.n_ff, true), W(p .. "ffn_up.weight", d, c.n_ff, true)
        l.dn = W(p .. "ffn_down.weight", c.n_ff, d, true)
        l.gb, l.ub = V(p .. "ffn_gate.bias", c.n_ff, true), V(p .. "ffn_up.bias", c.n_ff, true)
        l.db = V(p .. "ffn_down.bias", d, true)
        if L.err then return nil, L.err end
        m.L[i] = l
    end
    L.all_read()
    m.k = L.kernels(opts)
    if L.err then return nil, L.err end

    -- working buffers (native memory: luamemo.nn.tensor, calloc'd — pages nobody touches cost nothing): the rows' (m:_rows,
    -- grown to the most rows a call has computed), the attention's scratch (a slot per thread) and the logits
    m.cap = 0
    m:_rows(1)
    m.cells = cells
    m.S = tensor.floats(kernels.attn_scratch(m.cells, c.hd))
    m.logits = tensor.floats(vocab)
    return m
end

-- Room for `rows` rows in every per-row buffer: row_widths's, a delta net's qkv (q, k and v, after the rows the
-- convolution reaches back to) and xq, the input converted to each input type. What is added here counts in working_bytes.
-- Grown at least by doubling, up to a whole UBATCH: the buffers left behind wait for the GC, which does not see native
-- memory, so prompts each a little longer than the last must not leave a set each.
function Model:_rows(rows)
    if rows <= self.cap then return end
    rows = max(rows, min(2 * self.cap, M.UBATCH))
    local c = self.c
    for name, n in pairs(self.widths) do self[name] = tensor.floats(rows * n) end
    if c.delta then self.qkv = tensor.floats((c.d_taps - 1 + rows) * c.d_width) end
    self.xq = {}
    for _, t in ipairs(INPUTS) do self.xq[t] = tensor.bytes(4 * rows * self.widest) end
    self.cap = rows
end

-- The KV cache, allocated on first use: per layer K, position by position, [cells][n_head_kv][hd], and V transposed in
-- blocks of kernels.KV_BLOCK positions (kernels.store_v), each kernels.kv_bytes, mapped: a page takes memory once a
-- position written lands on it. A delta net's layer has, whatever the context, the rows its convolution reaches back to
-- (held: d_taps − 1 of them) and its heads' states (S: kernels.delta), both 0 before the first token.
function Model:_cache()
    local c = self.c
    local kbytes, vbytes = kernels.kv_bytes(self.kv, self.cells, c.n_head_kv, c.hd)
    self.kc, self.vc, self.held, self.states = {}, {}, {}, {}
    for i = 0, c.n_layer - 1 do
        if self.L[i].delta then
            self.held[i] = tensor.floats((c.d_taps - 1) * c.d_width)
            self.states[i] = tensor.floats(c.d_inner * c.d_size)
        else
            self.kc[i], self.vc[i] = tensor.mapped(kbytes), tensor.mapped(vbytes)
        end
    end
end

function Model:reset()
    local c = self.c
    self.pos = 0
    for i, held in pairs(self.held or {}) do
        ffi.fill(held, 4 * (c.d_taps - 1) * c.d_width)
        ffi.fill(self.states[i], 4 * c.d_inner * c.d_size)
    end
end

-- rows of x · W (+ bias), with the arithmetic llama.cpp uses for that many rows; the input converted once per input
-- type: `conv` remembers which types this input already has.
local function linear(m, conv, w, x, rows, out, bias)
    local wt = kernels.batch_type(w.type, rows, w.d_out)
    local vt = kernels.VEC[wt]
    if not vt then
        m.k.linear(wt, x, rows, w.d_in, w.ptr, w.d_out, bias, out)
        return
    end
    local xq = m.xq[vt]
    if not conv[vt] then m.k.quant(vt, x, rows, w.d_in, xq); conv[vt] = true end
    m.k.linear(wt, xq, rows, w.d_in, w.ptr, w.d_out, bias, out)
end

-- Layer li's attention for n rows at positions pos … pos + n − 1: h (attn_norm's output) → self.O (attn_out). On the
-- way it writes self.Q, self.Kt, self.Vt (the rows' q, k, v), those positions of the layer's cache, the scratch
-- self.S and self.A (every head's output); self.rope holds the rows' angles.
function Model:_attention(l, li, pos, n, h)
    local c, k, tr = self.c, self.k, self.trace
    local qw, kvw, hd, nh, nk, cells = c.q_width, c.kv_width, c.hd, c.n_head, c.n_head_kv, self.cells
    local Q, Kt, Vt, A, O = self.Q, self.Kt, self.Vt, self.A, self.O
    local npos = pos + n
    local npad = ceil(npos / M.KV_PAD) * M.KV_PAD   -- (≤ cells: npos ≤ ctx)
    local conv = {}   -- (h converted once per input type, shared by q, k and v)
    linear(self, conv, l.q, h, n, self.q_gate or Q, l.qb)
    if self.q_gate then tensor.split(self.q_gate, n * nh, hd, Q, self.gate) end
    linear(self, conv, l.k, h, n, Kt, l.kb)
    linear(self, conv, l.v, h, n, Vt, l.vb)
    if tr then tr("Qcur", li, Q, n, qw); tr("Kcur", li, Kt, n, kvw); tr("Vcur", li, Vt, n, kvw) end
    if l.qn then
        k.rms_norm(Q, n * nh, hd, c.eps, l.qn, Q)
        k.rms_norm(Kt, n * nk, hd, c.eps, l.kn, Kt)
        if tr then tr("Qcur_normed", li, Q, n, qw); tr("Kcur_normed", li, Kt, n, kvw) end
    end
    k.rope(Q, n, nh, hd, c.n_rot, self.halves, self.rope)
    k.rope(Kt, n, nk, hd, c.n_rot, self.halves, self.rope)
    if tr then tr("Qcur_rope", li, Q, n, qw); tr("Kcur_rope", li, Kt, n, kvw) end
    local rot = kernels.kv_rot(self.kv, hd)   -- (a quantised K: q and k rotated alike, llama.cpp's default)
    if rot then k.fwht(Q, n, qw, rot); k.fwht(Kt, n, kvw, rot) end
    -- into the cache at positions pos …: the rows' k as they come ([cells][n_head_kv][hd]) in K's type, their v as
    -- channels of those positions (kernels.store_v: V transposed in blocks)
    local kc, vc, kt = self.kc[li], self.vc[li], kernels.KV[self.kv].k
    local kr = kernels.row_bytes(kt, kvw)   -- (a position's K)
    if kt == "f32" then ffi.copy(kc + pos * kr, Kt, n * kr)
    else k.quant(kt, Kt, n, kvw, kc + pos * kr) end
    k.store_v(self.kv, Vt, n, kvw, vc, pos, cells)
    -- every row and head (head i reads kv head floor(i / group)) in one call: K·q, the softmax, V·p
    local kq, kp
    if tr then kq, kp = tensor.floats(n * nh * npad), tensor.floats(n * nh * npad) end
    k.attention(self.kv, true, Q, n, nh, c.group, hd, kc, vc, cells, npos, npad, c.kq_scale, self.S, kq, kp, A)
    if tr then
        for t = 0, n - 1 do
            local vis = pos + t + 1
            for i = 0, nh - 1 do
                local r = (t * nh + i) * npad
                tr("kq", li, kq + r, 1, vis, i, t); tr("kq_soft_max", li, kp + r, 1, vis, i, t)
            end
        end
        tr("kqv_out", li, A, n, qw)
    end
    if self.gate then
        k.gate(A, self.gate, n * qw)
        if tr then tr("attn_gated", li, A, n, qw) end
    end
    linear(self, {}, l.o, A, n, O, l.ob)
    if tr then tr("attn_out", li, O, n, c.n_embd) end
end

-- Layer li's gated delta net for n rows (llama.cpp's build_layer_attn_linear): h (attn_norm's output) → self.O. Each
-- head carries a state from token to token in place of a cache: q, k and v in one projection, convolved with the rows
-- before them, silu; alpha says how much of the state a token keeps, beta how much of its correction it writes
-- (kernels.delta_gates, kernels.delta); the heads' answers normed, times silu(z). The rows after the last call's: the
-- state goes forward only.
function Model:_delta(l, li, n, h)
    local c, k, tr = self.c, self.k, self.trace
    local w, heads, size, inner = c.d_width, c.d_heads, c.d_size, c.d_inner
    local qkv, convolved, z, alpha, beta = self.qkv, self.convolved, self.z, self.alpha, self.beta
    local A, O = self.A, self.O
    local before = (c.d_taps - 1) * w   -- (the floats of the rows before these)
    local conv = {}   -- (h converted once per input type, shared by the four)
    ffi.copy(qkv, self.held[li], 4 * before)
    linear(self, conv, l.qkv, h, n, qkv + before, nil)
    linear(self, conv, l.z, h, n, z, nil)
    linear(self, conv, l.alpha, h, n, alpha, nil)
    linear(self, conv, l.beta, h, n, beta, nil)
    if tr then
        tr("linear_attn_qkv_mixed", li, qkv + before, n, w); tr("z", li, z, n, inner)
        tr("alpha", li, alpha, n, heads); tr("beta", li, beta, n, heads)
    end
    k.conv(qkv, n, w, l.taps, c.d_taps, convolved)
    ffi.copy(self.held[li], qkv + n * w, 4 * before)
    k.silu(convolved, n, w, convolved)
    if tr then tr("conv_output_silu", li, convolved, n, w) end
    k.delta_gates(alpha, beta, n, heads, l.dt, l.decay)
    k.delta(self.states[li], convolved, alpha, beta, n, heads, c.d_kheads, size, c.eps, A)
    if tr then tr("attn_output", li, A, n, inner) end
    k.rms_norm(A, n * heads, size, c.eps, l.on, A)
    k.swiglu(z, A, n * heads, size, A)
    if tr then tr("final_output", li, A, n, inner) end
    linear(self, {}, l.o, A, n, O, nil)
    if tr then tr("linear_attn_out", li, O, n, c.n_embd) end
end

-- Layer li's feed-forward for n rows: h (ffn_norm's output) → self.O (ffn_out), through self.G (gate) and self.U (up,
-- then silu(gate)·up).
function Model:_ffn(l, li, n, h)
    local c, k, tr = self.c, self.k, self.trace
    local G, U, O = self.G, self.U, self.O
    local conv = {}   -- (h converted once per input type, shared by gate and up)
    linear(self, conv, l.g, h, n, G, l.gb)
    linear(self, conv, l.u, h, n, U, l.ub)
    if tr then tr("ffn_gate", li, G, n, c.n_ff); tr("ffn_up", li, U, n, c.n_ff) end
    k.swiglu(G, U, n, c.n_ff, U)
    if tr then tr("ffn_swiglu", li, U, n, c.n_ff) end
    linear(self, {}, l.dn, U, n, O, l.db)
    if tr then tr("ffn_out", li, O, n, c.n_embd) end
end

-- The graph for ids[i0 .. i0 + n − 1] at positions self.pos …: out says which rows' logits are wanted — "last" (into
-- self.logits), "all" (into dst, n rows of vocab floats) or "none" (a prompt's chunk before its last: only the cache
-- is needed, so the last layer stops after attention). → the logits (nil for "none"), and true when `cut` ended it: the
-- position is then as it was, and what was written to the cache is past it.
function Model:_forward(ids, i0, n, out, dst, cut)
    local c, k, tr = self.c, self.k, self.trace
    self:_rows(n)
    if not self.kc then self:_cache() end
    local pos = self.pos
    local d, x, h, O = c.n_embd, self.x, self.h, self.O
    for t = 0, n - 1 do tensor.row(k, self.tok, ids[i0 + t], x + t * d) end   -- each token's row
    k.rope_cache(pos, n, c.freq_base, c.n_rot, self.rope)
    if tr then tr("embd", nil, x, n, d) end
    local rows, last = n, c.n_layer - 1
    for li = 0, last do
        if cut and cut() then return nil, true end
        local l = self.L[li]
        k.rms_norm(x, n, d, c.eps, l.n1, h)
        if tr then tr("attn_norm", li, h, n, d) end
        if l.delta then self:_delta(l, li, n, h) else self:_attention(l, li, pos, n, h) end
        if li == last then
            -- llama.cpp's out_ids: after attn_out only the rows whose logits are wanted go on
            if out == "none" then
                self.pos = pos + n
                return nil
            elseif out == "last" and n > 1 then
                ffi.copy(O, O + (n - 1) * d, 4 * d)
                ffi.copy(x, x + (n - 1) * d, 4 * d)
                rows = 1
            end
        end
        k.add(x, O, rows * d)
        if tr then tr("ffn_inp", li, x, rows, d) end
        k.rms_norm(x, rows, d, c.eps, l.n2, h)
        if tr then tr("ffn_norm", li, h, rows, d) end
        self:_ffn(l, li, rows, h)
        k.add(x, O, rows * d)
        if tr then tr("l_out", li, x, rows, d) end
    end
    k.rms_norm(x, rows, d, c.eps, self.out_norm, h)
    if tr then tr("result_norm", nil, h, rows, d) end
    local logits = out == "all" and dst or self.logits
    linear(self, {}, self.out, h, rows, logits, nil)
    if tr then tr("result_output", nil, logits, rows, self.vocab_size) end
    self.pos = pos + n
    return logits
end

function Model:prompt(ids, opts)
    local want = opts and opts.logits or "last"
    if want ~= "last" and want ~= "all" then error(self.arch .. ": prompt's logits are \"last\" or \"all\"", 2) end
    local n = lm.tokens(self, ids)
    local all
    if want == "all" then
        local cap = self.all_cap or 0
        if cap < n then   -- (grown as _rows grows, never past what the context can ask for)
            cap = max(n, min(2 * cap, self.ctx))
            self.all, self.all_cap = tensor.floats(cap * self.vocab_size), cap
        end
        all = self.all
    end
    local i, start, cut = 1, self.pos, opts and opts.cut
    while i <= n do
        local rows = min(M.UBATCH, n - i + 1)
        local out = want == "all" and "all" or (i + rows > n and "last" or "none")
        local _, ended = self:_forward(ids, i, rows, out, all and all + (i - 1) * self.vocab_size, cut)
        if ended then   -- (the chunks before it do not count either; a delta net's state can't go back)
            if self.c.delta then self:reset() else self.pos = start end
            return nil
        end
        i = i + rows
    end
    return all or self.logits
end

return M
