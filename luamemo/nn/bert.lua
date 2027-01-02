-- luamemo.nn.bert — a BERT encoder from a GGUF file (plan Phase 6.7): what llama.cpp b11829 computes to embed a text
-- with a "bert" model (MiniLM, bge, …): every token at once, attention in both directions, mean pooling. Lua decides,
-- the kernels compute (luamemo.nn.kernels: native or the pure-Lua twin: the same floats, on arm64 only with
-- k.exact(true) — see kernels.lua); weights are read in place from the mapped file, never copied.
--
--   local m, why = bert.load(g, opts)    g: an open luamemo.nn.gguf file (kept open while m is used)
--       opts.kernels: a luamemo.nn.kernels table (default kernels.load())
--   m:embed(ids)  → float * to m.dim values: the mean of the last layer's rows, L2-normalised (the model's own buffer:
--                   read it before the next call). ids: a list of token ids as the tokenizer gives them, [CLS] and
--                   [SEP] included (luamemo.nn.wordpiece: tok.cls_id, tok.sep_id); 1 to m.n_ctx of them. An id
--                   outside the vocabulary, or too many ids, is an error
--   m.dim, m.n_ctx, m.vocab_size, m.constants (every number the graph uses, each from the file: a test checks it)
--   m.trace        a debugging hook, nil by default: m.trace(stage, layer, ptr, rows, width) with each intermediate
--                  result (llama.cpp's tensor names: inp_embd, inp_norm, Qcur, Kcur, Vcur, kqv_out, attn_out,
--                  ffn_inp, ffn_up, ffn_gelu, ffn_out, l_out, result_embd, then pooled); ptr: rows × width floats, row
--                  after row (valid during the call)
--
-- What llama.cpp computes (src/models/bert.cpp, llama-graph.cpp, ggml-cpu), each op a kernel:
--   input         token_embd's row + token_types' row 0 ("sentence A"), then position_embd's row for the position
--                 added (positions are learned: no RoPE)
--   layer norm    kernels.layer_norm with the norm's weight and bias (token_embd_norm, then per layer
--                 attn_output_norm and layer_output_norm), eps from the file
--   matmul        the rows converted to the weight type's input type (kernels.VEC), kernels.linear + the bias, in
--                 the arithmetic llama.cpp uses for that many rows (kernels.batch_type: a batch of F32 / F16 / BF16
--                 goes through llamafile's tinyBLAS) and for that weight (kernels.matmul_type: a type
--                 llama.cpp repacks, with a multiple of 8 rows)
--   attention     kernels.attention, every head in one call: every query against every key (no causal mask: one
--                 text, both directions): K·q, scale 1/sqrtf(head size), the softmax, V·p; llama.cpp pads the keys
--                 and values to a multiple of 256 (masked), which decides the softmax's and V·p's lanes
--   FFN           up + bias, kernels.gelu (ggml's table), down + bias
--   residuals     attention output + the layer's input → attn_output_norm; FFN output + that → layer_output_norm
--   pooling       MEAN (the file's pooling_type 1): a matmul of the rows' columns with n values of 1/n
--   normalised    L2, the sum of squares in a double (llama.cpp's lmembed and llama_ref do the same)
-- llama.cpp embeds with flash attention on (its "auto"), which sums the attention in another order; this computes
-- its plain attention path. The difference is rounding: plan 6.7 measures both against this (G-ENG, MiniLM).
-- Refused by name (not computed): another pooling (CLS, last, rank, none), causal attention, experts, and any tensor the
-- graph does not read (a norm of q or k, …). A file whose q, k and v are fused (attn_qkv) is refused for the attn_q it lacks.

local kernels = require("luamemo.nn.kernels")
local tensor = require("luamemo.nn.tensor")
local floats = require("luamemo.native.floats")

local M = {}

local floor, ceil, max, sqrt = math.floor, math.ceil, math.max, math.sqrt

M.KV_PAD = 256   -- llama.cpp pads the keys and values of a batch without a cache as it pads its cache (llama-graph.cpp)

local f32 = floats.f32

M.POOLING = { [0] = "none", [1] = "mean", [2] = "cls", [3] = "last", [4] = "rank" }

local Model = {}
Model.__index = Model

function M.load(g, opts)
    opts = opts or {}
    local arch = g:get("general.architecture")
    if arch ~= "bert" then return nil, ("bert: the file's architecture is %s, not bert"):format(tostring(arch)) end
    local L = tensor.loader(g, "bert")
    local c, need = L.c, L.need
    need("n_embd", "embedding_length", nil, true, 1)
    L.layers()
    need("n_ff", "feed_forward_length", nil, true, 1)
    need("n_head", "attention.head_count", nil, true, 1)
    need("n_ctx_train", "context_length", nil, true, 1)
    need("eps", "attention.layer_norm_epsilon", nil, false, 0)
    need("pooling", "pooling_type", nil, true, 0)
    need("n_expert", "expert_count", 0, true, 0)
    if L.err then return nil, L.err end
    need("n_head_kv", "attention.head_count_kv", c.n_head, true, 1)
    if L.err then return nil, L.err end
    if c.pooling ~= 1 then
        return nil, ("bert: pooling %s is not computed (mean only)"):format(M.POOLING[c.pooling] or tostring(c.pooling))
    end
    local causal = g:get("bert.attention.causal")
    if causal ~= nil and causal ~= false then return nil, "bert: causal attention is not computed" end
    if c.n_expert > 0 then return nil, "bert: a mixture of experts (expert_count > 0) is not computed" end
    if c.n_embd % c.n_head ~= 0 then return nil, "bert: embedding_length is not a multiple of head_count" end
    if c.n_head_kv ~= c.n_head then return nil, "bert: head_count_kv other than head_count is not computed" end
    c.hd = c.n_embd / c.n_head
    c.kq_scale = f32(1 / f32(sqrt(c.hd)))   -- llama.cpp: 1.0f/sqrtf(float(n_embd_head))

    -- the working buffers, for a text of n_ctx_train tokens: the values a row takes in each, the input converted to an
    -- input type (xq: never more than 4 bytes a value, kernels.VEC), V in its blocks (kernels.store_v) and the
    -- attention's scratch, a slot for each thread, for npad positions at most
    local n, widest = c.n_ctx_train, max(c.n_embd, c.n_ff)
    local npad_max = ceil(n / M.KV_PAD) * M.KV_PAD
    local _, vbytes = kernels.kv_bytes("f32", npad_max, c.n_head, c.hd)
    local widths = { U = c.n_ff }
    for _, name in ipairs({ "X", "H", "Q", "K", "V", "A", "cols" }) do widths[name] = c.n_embd end
    local row = widest
    for _, w in pairs(widths) do row = row + w end
    local scratch = kernels.attn_scratch(npad_max, c.hd)
    L.room(4 * (n * row + scratch) + vbytes)

    local vocab = L.rows("token_embd.weight")
    local n_types = L.rows("token_types.weight", true)   -- (optional: without it, no type row is added)
    if L.err then return nil, L.err end
    local W, V = L.weight, L.vector
    -- (MW: a weight only matmuls read, computed as llama.cpp computes it — repacked when it can be)
    local function MW(name, d_in, d_out) return W(name, d_in, d_out, true) end
    local d, ff = c.n_embd, c.n_ff
    local m = setmetatable({ g = g, c = c, constants = c, dim = d, n_ctx = c.n_ctx_train, vocab_size = vocab }, Model)
    m.tok = W("token_embd.weight", d, vocab)
    m.pos_embd = W("position_embd.weight", d, c.n_ctx_train)
    m.types = n_types and W("token_types.weight", d, n_types) or nil
    m.norm_w, m.norm_b = V("token_embd_norm.weight", d), V("token_embd_norm.bias", d)
    m.L = {}
    for i = 0, c.n_layer - 1 do
        local p = "blk." .. i .. "."
        m.L[i] = {
            q = MW(p .. "attn_q.weight", d, d), k = MW(p .. "attn_k.weight", d, d), v = MW(p .. "attn_v.weight", d, d),
            qb = V(p .. "attn_q.bias", d, true), kb = V(p .. "attn_k.bias", d, true), vb = V(p .. "attn_v.bias", d, true),
            o = MW(p .. "attn_output.weight", d, d), ob = V(p .. "attn_output.bias", d, true),
            n1w = V(p .. "attn_output_norm.weight", d), n1b = V(p .. "attn_output_norm.bias", d),
            u = MW(p .. "ffn_up.weight", d, ff), ub = V(p .. "ffn_up.bias", ff, true),
            dn = MW(p .. "ffn_down.weight", ff, d), db = V(p .. "ffn_down.bias", d, true),
            n2w = V(p .. "layer_output_norm.weight", d), n2b = V(p .. "layer_output_norm.bias", d),
        }
        if L.err then return nil, L.err end
    end
    L.all_read()
    local k = L.kernels(opts)
    if L.err then return nil, L.err end
    m.k = k
    if m.types then m.trow = tensor.floats(d); tensor.row(k, m.types, 0, m.trow) end   -- token type 0 ("sentence A")

    -- the working buffers, in native memory (luamemo.nn.tensor). Attention (kernels.attention) reads the rows' K as they
    -- are (position by position, every head: the cache layout); S is its scratch
    for name, w in pairs(widths) do m[name] = tensor.floats(n * w) end
    m.xq, m.Vc, m.ctx = tensor.bytes(4 * n * widest), tensor.mapped(vbytes), npad_max
    m.S = tensor.floats(scratch)
    m.row, m.mean, m.out = tensor.floats(d), tensor.floats(n), tensor.floats(d)
    return m
end

-- rows × d_in input · W (+ bias) → out (rows × d_out), in llama.cpp's arithmetic for that many rows
local function linear(m, w, x, rows, out, bias)
    local wt = kernels.batch_type(w.type, rows, w.d_out)
    local vt = kernels.VEC[wt]
    if not vt then
        m.k.linear(wt, x, rows, w.d_in, w.ptr, w.d_out, bias, out)
    else
        m.k.quant(vt, x, rows, w.d_in, m.xq)
        m.k.linear(wt, m.xq, rows, w.d_in, w.ptr, w.d_out, bias, out)
    end
end

-- Layer li's attention over the n rows of self.X → self.H (attn_out). On the way it writes self.Q, self.K, self.V
-- (every row's q, k, v), self.Vc (V in its blocks) and self.A (every head's output). The attention is llama.cpp's
-- build_attn_mha without a cache, the same arithmetic as a language model's (kernels.attention) with a mask that hides
-- only the padding: every row sees the n positions (causal false). K·q row by row in F32 (q is a permuted view, which
-- tinyBLAS declines), the softmax in a row of npad, V·p a batch (tinyBLAS) — one call, every head over the threads.
function Model:_attention(l, li, n, npad)
    local c, k, tr = self.c, self.k, self.trace
    local d, hd, nh = c.n_embd, c.hd, c.n_head
    local X, Q, K, V, A, Hb = self.X, self.Q, self.K, self.V, self.A, self.H
    linear(self, l.q, X, n, Q, l.qb)
    linear(self, l.k, X, n, K, l.kb)
    linear(self, l.v, X, n, V, l.vb)
    if tr then tr("Qcur", li, Q, n, d); tr("Kcur", li, K, n, d); tr("Vcur", li, V, n, d) end
    k.store_v("f32", V, n, d, self.Vc, 0, self.ctx)
    k.attention("f32", false, Q, n, nh, 1, hd, K, self.Vc, self.ctx, n, npad, c.kq_scale, self.S, nil, nil, A)
    if tr then tr("kqv_out", li, A, n, d) end
    linear(self, l.o, A, n, Hb, l.ob)
    if tr then tr("attn_out", li, Hb, n, d) end
end

-- Layer li's feed-forward over the n rows of self.H (ffn_inp) → self.X (ffn_out), through self.U (up, then GELU).
function Model:_ffn(l, li, n)
    local c, k, tr = self.c, self.k, self.trace
    local Hb, U, X = self.H, self.U, self.X
    linear(self, l.u, Hb, n, U, l.ub)
    if tr then tr("ffn_up", li, U, n, c.n_ff) end
    k.gelu(U, n * c.n_ff, U)
    if tr then tr("ffn_gelu", li, U, n, c.n_ff) end
    linear(self, l.dn, U, n, X, l.db)
    if tr then tr("ffn_out", li, X, n, c.n_embd) end
end

function Model:embed(ids)
    local c, k = self.c, self.k
    if type(ids) ~= "table" or #ids < 1 or #ids > self.n_ctx then
        error(("bert: 1 to %d token ids, not %s"):format(self.n_ctx, type(ids) == "table" and #ids or type(ids)), 2)
    end
    for i, id in ipairs(ids) do
        if type(id) ~= "number" or id ~= floor(id) or id < 0 or id >= self.vocab_size then
            error(("bert: token %d is %s, not an id of this vocabulary (0..%d)"):format(i, tostring(id),
                self.vocab_size - 1), 2)
        end
    end
    local n, d = #ids, c.n_embd
    local npad = ceil(n / M.KV_PAD) * M.KV_PAD   -- llama.cpp's attention length without a cache (see the header)
    local X, Hb, row = self.X, self.H, self.row
    local tr = self.trace

    -- input: (token + type 0) + position
    local trow = self.trow
    for t = 0, n - 1 do
        local x = X + t * d
        tensor.row(k, self.tok, ids[t + 1], x)
        if trow then for j = 0, d - 1 do x[j] = x[j] + trow[j] end end
        tensor.row(k, self.pos_embd, t, row)
        for j = 0, d - 1 do x[j] = row[j] + x[j] end
    end
    if tr then tr("inp_embd", nil, X, n, d) end
    for t = 0, n - 1 do k.layer_norm(X + t * d, d, c.eps, self.norm_w, self.norm_b, X + t * d) end
    if tr then tr("inp_norm", nil, X, n, d) end

    for li = 0, c.n_layer - 1 do
        local l = self.L[li]
        self:_attention(l, li, n, npad)   -- X → Hb (attn_out)
        for i = 0, n * d - 1 do Hb[i] = Hb[i] + X[i] end
        for t = 0, n - 1 do k.layer_norm(Hb + t * d, d, c.eps, l.n1w, l.n1b, Hb + t * d) end
        if tr then tr("ffn_inp", li, Hb, n, d) end
        self:_ffn(l, li, n)   -- Hb → X (ffn_out)
        for i = 0, n * d - 1 do X[i] = X[i] + Hb[i] end
        for t = 0, n - 1 do k.layer_norm(X + t * d, d, c.eps, l.n2w, l.n2b, X + t * d) end
        if tr then tr("l_out", li, X, n, d) end
    end
    if tr then tr("result_embd", nil, X, n, d) end

    -- MEAN pooling: each dimension's column · (1/n, …, 1/n), as llama.cpp's matmul with its mean matrix
    local cols, mean, out = self.cols, self.mean, self.out
    for t = 0, n - 1 do for j = 0, d - 1 do cols[j * n + t] = X[t * d + j] end end
    local inv = f32(1 / n)
    for t = 0, n - 1 do mean[t] = inv end
    k.linear("f32", mean, 1, n, cols, d, nil, out)
    if tr then tr("pooled", nil, out, 1, d) end
    local ss = 0
    for j = 0, d - 1 do ss = ss + out[j] * out[j] end
    local scale = ss > 0 and 1 / sqrt(ss) or 1
    for j = 0, d - 1 do out[j] = out[j] * scale end
    return out
end

return M
