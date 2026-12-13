-- luamemo.nn.llama — a Llama-architecture language model from a GGUF file (plan Phase 6.7): the generation path of
-- llama.cpp b11829, one token at a time, with its arithmetic (D17). Lua decides, the kernels compute
-- (luamemo.nn.kernels: native or the pure-Lua twin, the same floats); weights are read in place from the mapped file,
-- never copied.
--
--   local m, why = llama.load(g, opts)   g: an open luamemo.nn.gguf file (kept open while m is used)
--       opts.kernels: a luamemo.nn.kernels table (default kernels.load())
--       opts.ctx: the positions the KV cache holds (default: the file's context_length, at most 4096)
--       opts.kv: "f16" (default, llama.cpp's) or "f32" — the KV cache's type
--   m:step(token)  → float * to m.vocab_size logits (the model's own buffer: read it before the next step); a token
--                    outside the vocabulary, or a step past ctx positions, is an error
--   m:reset()      the next step is position 0 (the cache is kept, overwritten)
--   m.pos, m.ctx, m.vocab_size, m.constants (every number the graph uses, each from the file: a test checks it)
--   m.trace        a debugging hook, nil by default: m.trace(stage, layer, ptr, n, head) is called with each
--                  intermediate result — stage is llama.cpp's tensor name without the layer (embd, attn_norm, Qcur,
--                  Kcur, Vcur, Qcur_rope, Kcur_rope, kq, kq_soft_max, kqv_out, attn_out, ffn_inp, ffn_norm, ffn_gate,
--                  ffn_up, ffn_swiglu, ffn_out, l_out, result_norm, result_output), layer nil outside the layers, ptr
--                  the n floats (valid during the call), head the head of kq / kq_soft_max (their n is the positions)
--
-- What llama.cpp computes, step by step (ggml-cpu/ops.cpp, vec.h, vec.cpp, llama-graph.cpp), each op a kernel:
--   embedding     the token's row of token_embd, dequantised
--   RMS norm      kernels.rms_norm
--   matmul        the input converted once to the weight type's input type (kernels.VEC: Q8_0 for Q8_0 / Q5_0,
--                 Q8_K for Q4_K / Q6_K, F16, BF16), shared by the matmuls that read it, then kernels.linear. A Q4_K
--                 matmul weight with a multiple of 8 rows is computed as llama.cpp's repacked kernel does
--                 ("q4_kx8"); token_embd is never repacked, so a tied head of Q4_K is not either
--   RoPE          NORM (adjacent pairs: GGUF's q / k are permuted per head, 6.3's layout trap): kernels.rope_cache
--                 for the position, kernels.rope_norm on q and k
--   attention     KV cache of type opts.kv; scores = K·q (q converted to F16 for an F16 cache) by kernels.linear;
--                 kernels.softmax with kq_scale; then V·p with V stored transposed (p converted to F16 for an F16
--                 cache) by kernels.dots: flash attention off. llama.cpp runs the softmax and V·p over n_kv
--                 positions — the positions used, padded to a multiple of 256, at most the cache's ctx — with the
--                 rest masked; the kernels take that length (npad) because it decides their lanes
--   FFN           kernels.swiglu: silu(gate)·up
--   head          output.weight, or token_embd when the file has none (tied)
-- The per-head layout of q / k (6.3, SmolLM2-135M, every tensor checked against its Hugging Face twin):
--   blk.N.attn_q.weight [n_embd, n_head·hd]   permuted per head: GGUF row h·hd + 2i + j = HF row h·hd + j·hd/2 + i
--   blk.N.attn_k.weight [n_embd, n_kv·hd]     permuted the same way with n_head_kv          → RoPE NORM
--   attn_v, attn_output, ffn_gate, ffn_up, ffn_down: as HF; token_embd one row per token (also the tied head)
-- Refused by name (the engine does not compute them yet): rope scaling, rope_freqs factors, experts, an n_rot other
-- than the head size.

local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local tensor = require("luamemo.nn.tensor")
local floats = require("luamemo.native.floats")

local M = {}

local sqrt, floor, ceil, min, max = math.sqrt, math.floor, math.ceil, math.min, math.max

local f32 = floats.f32   -- (v rounded to a float, as C's float arithmetic rounds each step)

M.MAX_DEFAULT_CTX = 4096
M.KV_PAD = 256   -- llama.cpp's n_kv padding (llama-kv-cache.cpp, get_n_kv)

local Model = {}
Model.__index = Model

function M.load(g, opts)
    opts = opts or {}
    local arch = g:get("general.architecture")
    if arch ~= "llama" then return nil, ("llama: the file's architecture is %s, not llama"):format(tostring(arch)) end
    local L = tensor.loader(g, "llama")
    local c, need = L.c, L.need
    need("n_embd", "embedding_length", nil, true, 1)
    need("n_layer", "block_count", nil, true, 1)
    need("n_ff", "feed_forward_length", nil, true, 1)
    need("n_head", "attention.head_count", nil, true, 1)
    need("n_ctx_train", "context_length", nil, true, 1)
    need("eps", "attention.layer_norm_rms_epsilon", nil, false, 0)
    need("freq_base", "rope.freq_base", 10000, false, 0)   -- (llama.cpp's default when the file has none)
    if L.err then return nil, L.err end
    need("n_head_kv", "attention.head_count_kv", c.n_head, true, 1)
    if L.err then return nil, L.err end
    if c.n_embd % c.n_head ~= 0 then return nil, "llama: embedding_length is not a multiple of head_count" end
    c.hd = c.n_embd / c.n_head
    need("n_rot", "rope.dimension_count", c.hd, true, 1)
    need("n_expert", "expert_count", 0, true, 0)
    if L.err then return nil, L.err end
    if c.n_rot ~= c.hd then return nil, ("llama: rope.dimension_count %d is not the head size %d"):format(c.n_rot, c.hd) end
    if c.hd % 2 ~= 0 then return nil, "llama: the head size is odd" end
    if c.n_head % c.n_head_kv ~= 0 then return nil, "llama: head_count is not a multiple of head_count_kv" end
    if c.n_expert > 0 then return nil, "llama: a mixture of experts (expert_count > 0) is not computed" end
    if c.freq_base <= 0 then return nil, "llama: rope.freq_base is not positive" end
    local scaling = g:get("llama.rope.scaling.type")
    if scaling ~= nil and scaling ~= "none" then
        return nil, ("llama: rope scaling %s is not computed"):format(tostring(scaling))
    end
    if g:tensor("rope_freqs.weight") then return nil, "llama: rope_freqs factors are not computed" end
    local scale = g:get("llama.attention.scale")
    if scale ~= nil and (type(scale) ~= "number" or scale ~= scale or scale < 0) then
        return nil, "llama: attention.scale is not a number ≥ 0"
    end
    -- llama.cpp: 1.0f/sqrtf(head size) unless the file sets a scale (0 means unset)
    c.kq_scale = (scale == nil or scale == 0) and f32(1 / f32(sqrt(c.hd))) or f32(scale)
    c.group = c.n_head / c.n_head_kv

    local ctx = opts.ctx or min(c.n_ctx_train, M.MAX_DEFAULT_CTX)
    if type(ctx) ~= "number" or ctx < 1 or ctx ~= floor(ctx) then return nil, "llama: ctx must be a whole number ≥ 1" end
    local kv = opts.kv or "f16"
    if kv ~= "f16" and kv ~= "f32" then return nil, "llama: kv must be f16 or f32" end

    local vocab = L.rows("token_embd.weight")
    if L.err then return nil, L.err end
    -- (a weight; `true`: read by matmuls only, so llama.cpp repacks it when it can — Q4_K, rows a multiple of 8)
    local W, V = L.weight, L.vector
    local d, nkv = c.n_embd, c.n_head_kv * c.hd
    local m = setmetatable({ g = g, c = c, constants = c, ctx = ctx, kv = kv, vocab_size = vocab, pos = 0 }, Model)
    m.tok = W("token_embd.weight", d, vocab, false)
    m.out = g:tensor("output.weight") and W("output.weight", d, vocab, true) or m.tok
    m.out_norm = V("output_norm.weight", d)
    m.L = {}
    for i = 0, c.n_layer - 1 do
        local p = "blk." .. i .. "."
        m.L[i] = {
            n1 = V(p .. "attn_norm.weight", d), n2 = V(p .. "ffn_norm.weight", d),
            q = W(p .. "attn_q.weight", d, d, true), k = W(p .. "attn_k.weight", d, nkv, true),
            v = W(p .. "attn_v.weight", d, nkv, true), o = W(p .. "attn_output.weight", d, d, true),
            qb = V(p .. "attn_q.bias", d, true), kb = V(p .. "attn_k.bias", nkv, true),
            vb = V(p .. "attn_v.bias", nkv, true), ob = V(p .. "attn_output.bias", d, true),
            g = W(p .. "ffn_gate.weight", d, c.n_ff, true), u = W(p .. "ffn_up.weight", d, c.n_ff, true),
            dn = W(p .. "ffn_down.weight", c.n_ff, d, true),
            gb = V(p .. "ffn_gate.bias", c.n_ff, true), ub = V(p .. "ffn_up.bias", c.n_ff, true),
            db = V(p .. "ffn_down.bias", d, true),
        }
    end
    m.k = L.kernels(opts)
    if L.err then return nil, L.err end

    -- working buffers (native memory: luamemo.nn.tensor)
    local big = max(d, c.n_ff)
    m.x, m.h, m.Q, m.Kt, m.Vt = tensor.floats(d), tensor.floats(d), tensor.floats(d), tensor.floats(nkv), tensor.floats(nkv)
    m.A, m.O, m.G, m.U = tensor.floats(d), tensor.floats(d), tensor.floats(c.n_ff), tensor.floats(c.n_ff)
    m.S = tensor.floats(ctx)
    m.logits = tensor.floats(vocab)
    -- the input converted to each input type the weights need (F16 / BF16: 2 bytes a value, Q8_0: 34 per 32, Q8_K:
    -- 292 per 256 — never more than 4 bytes a value)
    m.xq = {}
    for _, t in pairs(kernels.VEC) do if not m.xq[t] then m.xq[t] = tensor.bytes(4 * big) end end
    m.hq = tensor.bytes(2 * max(ctx, c.hd))   -- q or p converted to F16 for an F16 cache
    m.rope = tensor.floats(c.n_rot)           -- this position's cos, sin pairs
    return m
end

-- The KV cache, allocated on first use: per layer K [n_head_kv][ctx][hd] and V transposed [n_head_kv][hd][ctx].
function Model:_cache()
    local c, width = self.c, self.kv == "f16" and 2 or 4
    local n = c.n_head_kv * self.ctx * c.hd * width
    self.kc, self.vc = {}, {}
    for i = 0, c.n_layer - 1 do self.kc[i], self.vc[i] = tensor.bytes(n), tensor.bytes(n) end
end

function Model:reset() self.pos = 0 end

-- in · W (+ bias), the input converted once per input type: `conv` remembers which types this input already has.
local function linear(m, conv, w, x, rows, out, bias)
    local vt = kernels.VEC[w.type]
    if not vt then
        m.k.linear(w.type, x, rows, w.d_in, w.ptr, w.d_out, bias, out)
        return
    end
    local xq = m.xq[vt]
    if not conv[vt] then m.k.quant(vt, x, rows, w.d_in, xq); conv[vt] = true end
    m.k.linear(w.type, xq, rows, w.d_in, w.ptr, w.d_out, bias, out)
end

-- Layer li's attention at position pos: h (attn_norm's output) → self.O (attn_out). On the way it writes self.Q,
-- self.Kt, self.Vt (this position's q, k, v), position pos of the layer's cache, self.S (one head's scores), self.hq
-- and self.A (every head's output); self.rope holds the position's angles.
function Model:_attention(l, li, pos, h)
    local c, k, tr = self.c, self.k, self.trace
    local d, hd, nh, nk, ctx = c.n_embd, c.hd, c.n_head, c.n_head_kv, self.ctx
    local Q, Kt, Vt, S, A, O = self.Q, self.Kt, self.Vt, self.S, self.A, self.O
    local f16 = self.kv == "f16"
    local width = f16 and 2 or 4
    local npos = pos + 1
    local npad = min(ctx, max(M.KV_PAD, ceil(npos / M.KV_PAD) * M.KV_PAD))
    local conv = {}   -- (h converted once per input type, shared by q, k and v)
    linear(self, conv, l.q, h, 1, Q, l.qb)
    linear(self, conv, l.k, h, 1, Kt, l.kb)
    linear(self, conv, l.v, h, 1, Vt, l.vb)
    if tr then tr("Qcur", li, Q, d); tr("Kcur", li, Kt, nk * hd); tr("Vcur", li, Vt, nk * hd) end
    k.rope_norm(Q, nh, hd, self.rope)
    k.rope_norm(Kt, nk, hd, self.rope)
    if tr then tr("Qcur_rope", li, Q, d); tr("Kcur_rope", li, Kt, nk * hd) end
    -- into the cache: K at [kvh][pos], V transposed at [kvh][dim][pos]
    local kc, vc = self.kc[li], self.vc[li]
    for kvh = 0, nk - 1 do
        local kdst = kc + ((kvh * ctx + pos) * hd) * width
        if f16 then k.quant("f16", Kt + kvh * hd, 1, hd, kdst) else ffi.copy(kdst, Kt + kvh * hd, 4 * hd) end
        for j = 0, hd - 1 do
            local vdst = vc + ((kvh * hd + j) * ctx + pos) * width
            if f16 then k.quant("f16", Vt + kvh * hd + j, 1, 1, vdst)
            else ffi.cast("float *", vdst)[0] = Vt[kvh * hd + j] end
        end
    end
    -- head by head (head i reads kv head floor(i / group))
    for i = 0, nh - 1 do
        local kvh = floor(i / c.group)
        local qh = Q + i * hd
        local krows, vrows = kc + (kvh * ctx * hd) * width, vc + (kvh * hd * ctx) * width
        if f16 then
            k.quant("f16", qh, 1, hd, self.hq)
            k.linear("f16", self.hq, 1, hd, krows, npos, nil, S)
        else
            k.linear("f32", qh, 1, hd, krows, npos, nil, S)
        end
        if tr then tr("kq", li, S, npos, i) end
        k.softmax(S, npos, npad, c.kq_scale)
        if tr then tr("kq_soft_max", li, S, npos, i) end
        if f16 then
            k.quant("f16", S, 1, npos, self.hq)
            k.dots("f16", self.hq, npos, npad, vrows, ctx, hd, A + i * hd)
        else
            k.dots("f32", S, npos, npad, vrows, ctx, hd, A + i * hd)
        end
    end
    if tr then tr("kqv_out", li, A, d) end
    linear(self, {}, l.o, A, 1, O, l.ob)
    if tr then tr("attn_out", li, O, d) end
end

-- Layer li's feed-forward: h (ffn_norm's output) → self.O (ffn_out), through self.G (gate) and self.U (up, then
-- silu(gate)·up).
function Model:_ffn(l, li, h)
    local c, k, tr = self.c, self.k, self.trace
    local G, U, O = self.G, self.U, self.O
    local conv = {}   -- (h converted once per input type, shared by gate and up)
    linear(self, conv, l.g, h, 1, G, l.gb)
    linear(self, conv, l.u, h, 1, U, l.ub)
    if tr then tr("ffn_gate", li, G, c.n_ff); tr("ffn_up", li, U, c.n_ff) end
    k.swiglu(G, U, c.n_ff, U)
    if tr then tr("ffn_swiglu", li, U, c.n_ff) end
    linear(self, {}, l.dn, U, 1, O, l.db)
    if tr then tr("ffn_out", li, O, c.n_embd) end
end

function Model:step(token)
    local c, k = self.c, self.k
    if type(token) ~= "number" or token ~= floor(token) or token < 0 or token >= self.vocab_size then
        error(("llama: token %s is not an id of this vocabulary (0..%d)"):format(tostring(token), self.vocab_size - 1), 2)
    end
    local pos = self.pos
    if pos >= self.ctx then error(("llama: the context is full (%d positions)"):format(self.ctx), 2) end
    if not self.kc then self:_cache() end
    local d, x, h, O = c.n_embd, self.x, self.h, self.O

    tensor.row(k, self.tok, token, x)   -- the token's row
    k.rope_cache(pos, c.freq_base, c.n_rot, self.rope)
    local tr = self.trace
    if tr then tr("embd", nil, x, d) end
    for li = 0, c.n_layer - 1 do
        local l = self.L[li]
        k.rms_norm(x, d, c.eps, l.n1, h)
        if tr then tr("attn_norm", li, h, d) end
        self:_attention(l, li, pos, h)
        for i = 0, d - 1 do x[i] = x[i] + O[i] end
        if tr then tr("ffn_inp", li, x, d) end
        k.rms_norm(x, d, c.eps, l.n2, h)
        if tr then tr("ffn_norm", li, h, d) end
        self:_ffn(l, li, h)
        for i = 0, d - 1 do x[i] = x[i] + O[i] end
        if tr then tr("l_out", li, x, d) end
    end
    k.rms_norm(x, d, c.eps, self.out_norm, h)
    if tr then tr("result_norm", nil, h, d) end
    linear(self, {}, self.out, h, 1, self.logits, nil)
    if tr then tr("result_output", nil, self.logits, self.vocab_size) end
    self.pos = pos + 1
    return self.logits
end

return M
