-- luamemo.nn.gemma4 — Gemma 4's language model in Google's "mobile" form (plan Phase 8.7b: E2B, text only), from
-- luamemo's own safetensors file. The model was trained with every matmul's input and output rounded to 8-bit codes, a
-- fixed scale for each, and weights of 2, 4 or 8 bits: its matmuls are whole-number arithmetic (nnkern/codes.h). Lua
-- decides, the kernels compute (luamemo.nn.kernels); the weights are read in place from the mapped file.
--
--   local m, why = gemma4.load(w, opts)   w: an open luamemo.nn.safetensors file (kept open while m is used)
--       opts.kernels: a luamemo.nn.kernels table (default kernels.load())
--       opts.ctx: the most positions a run may take (default: the file's n_ctx, at most 4096). A limit, not a cost:
--           memory goes to the positions a run writes, and the results do not depend on it
--   m:prompt(ids, opts) → float * to the last token's logits (m.vocab_size floats, the model's own buffer: read them
--                    before the next call). ids (a list of token ids) go from position m.pos on, UBATCH at a time. The
--                    logits are those before the model's last step, 30·tanh(x / 30), which keeps their order.
--                    opts.cut: a function asked before every layer; true ends the call there: it gives nil, and the
--                    model is reset (a layer with a window has by then let go of what an earlier position would need)
--   m:step(token)  → the same for one token
--   m:reset()      the next token is position 0
--                    A token outside the vocabulary, or more tokens than the context has left, is an error raised
--                    before anything is computed. A value that turns out to be no number (a broken file) is one too.
--   m.pos, m.ctx, m.vocab_size, m.constants
--   m.trace        a debugging hook, nil by default: m.trace(stage, layer, ptr, rows, width) with each intermediate
--                  result, by llama.cpp's names (inp_scaled, Qcur_pos, Kcur_pos, Vcur_normed, kqv_out, attn_out, pe_in,
--                  l_out, result_norm, result_output); layer nil outside the layers, ptr valid during the call
-- The interface is luamemo.nn.llama's, so luamemo.nn.generate runs either.
--
-- The graph (E = n_embd; codes(x, s) = x / s rounded half to even, clipped to −128 … 127; a matmul's own output is made
-- a code and multiplied by its scale; norm = RMS norm):
--   x = the token's row of the word table · √E
--   each layer:
--     h = codes(norm1(x), attn_in);  q = norm(Q·h), k = norm(K·h), v = norm(V·h, no weights);  q and k turned (RoPE)
--     a = attention(q, k, v), scores not scaled, one K/V head for all;  x += norm2(O · codes(a, o_in))
--     h = codes(norm3(x), ffn_in);  x += norm4(D · codes(gelu(G·h) · (U·h), d_in))
--     x = (x + norm5(PP · codes(gelu(PG · codes(x, pg_in)) · p, pp_in))) · the layer's scale
--   logits = the word table · norm(x)   (the input as 16-bit codes: this one has no trained scale)
--   p, the token's own input to a layer: (norm(P·x₀ / √E) + its row of the per-layer table · √n_ple) / √2, with x₀ the
--   embedding.
--   Both gelus are of a code: a table of 256 (gate) that holds the other factor's scale and the next input's too.
--   Layers are "global" (attention over every position) or "window" (over the last c.window). The first n_own layers have
--   K and V of their own; each later one reads those of the last own layer of its kind. So after the last own layer
--   only the last token's row matters, and only it is computed; a chunk of a prompt before the last ends there.
--
-- Kept as the model has it, not as it is written there:
--   RoPE turns pairs (i, i + hd/2) in Google's files, (2i, 2i + 1) in our file: the converter permutes the rows
--     of Q and K and the weights of their norms, and nothing after the scores sees the order. A global layer turns only
--     the first n_rot of its hd values, by angles base^(−2i/hd) = (base^(n_rot/hd))^(−2i/n_rot).
--   P·x₀ / √E, normed: the norm undoes the factor all but in eps, so eps · E without it.
--   A window's K and V: room for the positions a chunk can see, moved down by whole blocks of 256 when full.
--
-- The file (written by the converter; test_nn_gemma4 writes small ones). __metadata__.gemma4 is JSON:
--   { format = "gemma4/1", n_embd, n_head, n_ple, n_own, n_ctx, eps, window, layers = "wwwwg…" (a letter a layer: w
--     window, g global), kinds = { w = { hd, base, n_rot }, g = … } }
--   tok.w, tok.m           the word table, 2 bits (a "weight", below), and its rows' scales; also the head
--   norm                   F32 [E]
--   plp.w, plp.norm        BF16 [layers · n_ple, E]: P, a layer's rows together; F32 [n_ple]
--   ple                    U8 [vocab, layers · (4 + n_ple / 2)]: a token's row: a float scale a layer, then each layer's
--                          n_ple codes of 4 bits (code + 8; 4 bytes hold 4 values low, the next 4 high)
--   for layer N: N.q N.o N.g N.u N.d N.pg N.pp (own layers: N.k N.v), each a weight: ".w" U8 [d_out, d_in · bits / 8] in
--     kernels.code_tile's layout, ".m" F32 [d_out], the factor from the whole sum to the output's code
--   N.n1 … N.n5 F32 [E];  N.qn (own: N.kn) F32 [hd];  N.scales F32 [#SCALES], in that order
--   tokenizer.* and __metadata__.tokenizer: luamemo.nn.spbpe's

local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local kernels = require("luamemo.nn.kernels")
local tensor = require("luamemo.nn.tensor")
local lm = require("luamemo.nn.lm")
local floats = require("luamemo.native.floats")

-- (straight-line Lua around kernel calls, never compiled: luamemo.nn.llama says why)
jit.off(true, true)

pcall(ffi.cdef, "void *memmove(void *dst, const void *src, size_t n);")

local M = {}

local sqrt, floor, ceil, min, max = math.sqrt, math.floor, math.ceil, math.min, math.max

M.FORMAT = "gemma4/1"
M.UBATCH = 128   -- a prompt is computed this many tokens at a time
-- N.scales: the scale of each matmul's input and output (q, k and v read one input, and g and u), and the layer's own
M.SCALES = { "attn_in", "q", "k", "v", "o_in", "o", "ffn_in", "g", "u", "d_in", "d", "pg_in", "pg", "pp_in", "pp", "layer" }

local BLOCK = kernels.KV_BLOCK
local KV = "f16"                   -- the caches' kind, and how a position's K is written in it
local KV_K = kernels.KV[KV].k

local Model = { arch = "gemma4", step = lm.step }
Model.__index = Model

local function whole(v, lo, hi) return type(v) == "number" and v == floor(v) and v >= lo and v <= hi end
local function positive(v) return type(v) == "number" and v > 0 and v < math.huge end

-- The file's description (the text of __metadata__.gemma4), every value checked → c | nil, why. (The converter asks too,
-- as it does with M.check_words, M.check_scales and M.reader: what one refuses the other does.)
function M.constants(text)
    if not text then return nil, "the file holds no Gemma 4 model" end
    local c = json.decode(text)
    if type(c) ~= "table" or c.format ~= M.FORMAT then return nil, "its model is not in the format " .. M.FORMAT end
    local function bad(what) return nil, ("its %s is not usable"):format(what) end
    for _, name in ipairs({ "n_embd", "n_head", "n_ple", "n_own", "n_ctx", "window" }) do
        if not whole(c[name], 1, 2 ^ 24) then return bad(name) end
    end
    if not positive(c.eps) then return bad("eps") end
    if c.n_ple % 8 ~= 0 then return bad("n_ple") end
    if type(c.layers) ~= "string" or not c.layers:find("^[wg]+$") or #c.layers > 1024 or c.n_own > #c.layers then
        return bad("layers")
    end
    c.n_layer = #c.layers
    local kinds = {}   -- (the ones its layers have)
    for kind in c.layers:gmatch(".") do
        local t = type(c.kinds) == "table" and c.kinds[kind]
        if type(t) ~= "table" or not whole(t.hd, 2, 65536) or t.hd % 2 ~= 0 or not positive(t.base)
            or not whole(t.n_rot, 2, t.hd) or t.n_rot % 2 ~= 0 then
            return bad("kinds." .. kind)
        end
        -- (a layer without its own K and V reads the last own one of its kind)
        if not c.layers:sub(1, c.n_own):find(kind, 1, true) then return bad("n_own") end
        kinds[kind] = t
    end
    c.kinds = kinds
    return c
end

-- What the graph needs of the word table, and of a layer's scales (by SCALES' names) → true | nil, why
function M.check_words(name, bits, E)
    if bits ~= 2 or E > kernels.CODE_MAX_WIDE then
        return nil, ("%s is not a word table of 2 bits and at most %d values a row"):format(name, kernels.CODE_MAX_WIDE)
    end
    return true
end
function M.check_scales(name, s)
    for _, scale in ipairs(M.SCALES) do
        if not (s[scale] > 0) then return nil, ("%s: %s is not positive"):format(name, scale) end
    end
    return true
end

-- A size R.tensor takes as it finds it. No number: a size read from a file or a setting can never say it.
M.ANY = "?"

-- What load reads from w, each checked against the shape the graph needs; only the first refusal is kept (R.err), and
-- nothing is read after one.
function M.reader(w)
    local R = {}
    local function refuse(why) R.err = why end
    -- the tensor, when its dtype is `dtype` and its shape the sizes given (each a number or M.ANY; its bytes are then
    -- what the shape says: luamemo.nn.safetensors)
    function R.tensor(name, dtype, ...)
        if R.err then return end
        local t, why = w:tensor(name)
        if not t then return refuse(why) end
        local want = { ... }
        local same = t.dtype == dtype and #t.shape == #want
        for i = 1, #want do same = same and (want[i] == M.ANY or t.shape[i] == want[i]) end
        if not same then
            return refuse(("%s is %s %s, not %s %s"):format(name, t.dtype, table.concat(t.shape, "x"), dtype,
                table.concat(want, "x")))
        end
        return t
    end
    -- a copy of n floats, all finite (the copy is checked, not the file)
    function R.vector(name, n)
        local t = R.tensor(name, "F32", n)
        if not t then return end
        local out = tensor.floats(n)
        ffi.copy(out, t.ptr, 4 * n)
        local ok, why = tensor.finite(name, out, n)
        if not ok then return refuse(why) end
        return out
    end
    -- a weight of codes as kernels.codes_linear takes it: d_in inputs, d_out outputs (nil: as many as it has)
    function R.codes(name, d_in, d_out)
        local t = R.tensor(name .. ".w", "U8", d_out or M.ANY, M.ANY)
        if not t then return end
        d_out = t.shape[1]
        local bits = t.shape[2] * 8 / d_in
        local size, tile = kernels.code_tile(bits, d_in, d_out)
        if not size then return refuse(name .. ".w: " .. tile) end
        return { ptr = t.ptr, m = R.vector(name .. ".m", d_out), bits = bits, d_in = d_in, d_out = d_out, tile = tile }
    end
    return R
end

-- Gemma's gelu (the tanh form)
local GELU = sqrt(2 / math.pi)
local function gelu(x) return 0.5 * x * (1 + math.tanh(GELU * (x + 0.044715 * x * x * x))) end

-- a gate's table: gelu(code · its scale) · what the product is multiplied by, for the codes −128 … 127
local function gate(scale, by)
    local T = tensor.floats(256)
    for i = -128, 127 do T[i + 128] = gelu(i * scale) * by end
    return T
end

local function layer(R, c, li)
    local E, p = c.n_embd, li .. "."
    local kind = c.layers:sub(li + 1, li + 1)
    local hd, own = c.kinds[kind].hd, li < c.n_own
    local s, v = {}, R.vector(p .. "scales", #M.SCALES)
    if v then
        for i, name in ipairs(M.SCALES) do s[name] = v[i - 1] end
        local ok, why = M.check_scales(p .. "scales", s)
        if not ok then R.err = why end
    end
    local l = { kind = kind, hd = hd, own = own, s = s }
    l.q, l.o = R.codes(p .. "q", E, c.n_head * hd), R.codes(p .. "o", c.n_head * hd, E)
    if own then l.k, l.v, l.kn = R.codes(p .. "k", E, hd), R.codes(p .. "v", E, hd), R.vector(p .. "kn", hd) end
    l.g = R.codes(p .. "g", E)
    l.ff = l.g and l.g.d_out
    l.u, l.d = R.codes(p .. "u", E, l.ff), l.ff and R.codes(p .. "d", l.ff, E)
    l.pg, l.pp = R.codes(p .. "pg", E, c.n_ple), R.codes(p .. "pp", c.n_ple, E)
    l.qn = R.vector(p .. "qn", hd)
    for i = 1, 5 do l["n" .. i] = R.vector(p .. "n" .. i, E) end
    if R.err then return end
    l.T, l.Tp = gate(s.g, s.u / s.d_in), gate(s.pg, 1 / s.pp_in)
    return l
end

function M.load(w, opts)
    opts = opts or {}
    local function refuse(why) return nil, "gemma4: " .. why end
    local c, no = M.constants(w.metadata.gemma4)
    if not c then return refuse(no) end
    local ctx
    ctx, no = lm.context(opts.ctx, c.n_ctx)
    if not ctx then return refuse(no) end

    local R = M.reader(w)
    local E, P = c.n_embd, c.n_ple
    local m = setmetatable({ w = w, c = c, constants = c, ctx = ctx, pos = 0 }, Model)
    m.tok = R.codes("tok", E)
    if R.err then return refuse(R.err) end
    local ok, why = M.check_words("tok.w", m.tok.bits, E)
    if not ok then return refuse(why) end
    m.vocab_size = m.tok.d_out
    m.norm = R.vector("norm", E)
    m.plp, m.plp_norm = R.tensor("plp.w", "BF16", c.n_layer * P, E), R.vector("plp.norm", P)
    m.ple_row = c.n_layer * (4 + P / 2)
    m.ple = R.tensor("ple", "U8", m.vocab_size, m.ple_row)
    m.L = {}
    for li = 0, c.n_layer - 1 do m.L[li] = layer(R, c, li) end
    if R.err then return refuse(R.err) end
    for i = 0, P - 1 do m.plp_norm[i] = m.plp_norm[i] * sqrt(0.5) end   -- (p's 1/√2)
    w:random("ple")   -- (over half the file, read a row a token)
    m.k, no = tensor.kernels(opts)
    if not m.k then return refuse(no) end
    m:_buffers()
    return m
end

-- The working memory (native: luamemo.nn.tensor; a page nobody touches costs nothing), for UBATCH rows:
-- x (the residual), h (a norm's or a block's output), q, a (the heads), kt, vt (k, v), p (a layer's own input), e, e1 (the
-- embedding in P's input type, and its last row), c_in (a matmul's input codes) with sum, gc, uc (gate and up as codes),
-- ones (the norm of v has no weights), a rope table a kind and turn, S (attention's scratch), logits, and the caches: per
-- own layer K [cells][hd] and V in blocks of positions (kernels.store_v), mapped, kb and vb bytes a position; base: the
-- position in cell 0.
function Model:_buffers()
    local c, n = self.c, M.UBATCH
    local E, hd, ff = c.n_embd, 2, 0
    for li = 0, c.n_layer - 1 do hd, ff = max(hd, self.L[li].hd), max(ff, self.L[li].ff) end
    -- (wide: the most codes a row of a matmul's input or output has, but for the heads. Each of the three can be the
    -- largest: the file says how large they are)
    local F, heads, wide = tensor.floats, c.n_head * hd, max(E, ff, c.n_ple)
    self.x, self.h, self.q, self.a = F(n * E), F(n * E), F(n * heads), F(n * heads)
    self.kt, self.vt, self.p, self.e, self.e1 = F(n * hd), F(n * hd), F(n * c.n_ple), F(n * E), F(E)
    self.held = {}   -- (the buffers behind the cast pointers: a cast alone does not keep its memory)
    local function cast(ctype, size)
        local b = tensor.bytes(size)
        self.held[#self.held + 1] = b
        return ffi.cast(ctype, b)
    end
    self.c_in = cast("int8_t *", max(n * max(wide, heads), 2 * E))
    self.gc, self.uc, self.sum = cast("int8_t *", n * wide), cast("int8_t *", n * wide), cast("int32_t *", 4 * max(n, 2))
    self.ones, self.logits = F(hd), F(self.vocab_size)
    for i = 0, hd - 1 do self.ones[i] = 1 end
    self.rope = {}
    for kind, t in pairs(c.kinds) do self.rope[kind] = F(n * t.hd) end
    self.turn = F(n * hd)   -- (a global layer's angles before they are spread over its rows)
    local cells = ceil(self.ctx / BLOCK) * BLOCK
    self.S = F(kernels.attn_scratch(cells, hd))
    -- (a window layer's cells: the window − 1 positions before a chunk, up to a block less one that is not yet a whole
    -- block to let go of, and the chunk)
    local near = ceil((c.window - 1 + BLOCK - 1 + n) / BLOCK) * BLOCK
    local last = {}
    for li = 0, c.n_own - 1 do
        local l = self.L[li]
        local size = l.kind == "w" and min(near, cells) or cells
        local kb, vb = kernels.kv_bytes(KV, size, 1, l.hd)
        l.cache = { k = tensor.mapped(kb), v = tensor.mapped(vb), kb = kb / size, vb = vb / size, cells = size, base = 0,
                    window = l.kind == "w" and c.window or nil }
        last[l.kind] = l.cache
    end
    for li = c.n_own, c.n_layer - 1 do self.L[li].cache = last[self.L[li].kind] end
end

function Model:reset()
    self.pos = 0
    for li = 0, self.c.n_own - 1 do self.L[li].cache.base = 0 end
end

-- Room in a layer's cache for n positions from pos on: a window's moves down by whole blocks, keeping the window − 1
-- positions before pos. (_buffers sizes it so that there is always a block to let go of; a global one holds ctx.)
local function room(ca, pos, n)
    if pos + n - ca.base <= ca.cells then return end
    local by = floor((pos - (ca.window - 1) - ca.base) / BLOCK) * BLOCK
    local keep = ceil((pos - ca.base - by) / BLOCK) * BLOCK
    ffi.C.memmove(ca.k, ca.k + by * ca.kb, keep * ca.kb)
    ffi.C.memmove(ca.v, ca.v + by * ca.vb, keep * ca.vb)
    ca.base = ca.base + by
end

-- (nans: how many a kernel met while it made codes)
local function stop_on_nan(nans)
    if nans > 0 then error("gemma4: a value of the model is no number — a broken model file", 0) end
end

-- the angles of positions pos … pos + n − 1 for a kind of layer: rows of hd values, those past n_rot not turned
function Model:_angles(kind, pos, n)
    local t, k = self.c.kinds[kind], self.k
    local out = self.rope[kind]
    if t.n_rot == t.hd then k.rope_cache(pos, n, t.base, t.hd, out); return end
    k.rope_cache(pos, n, t.base ^ (t.n_rot / t.hd), t.n_rot, self.turn)
    for r = 0, n - 1 do
        local row = out + r * t.hd
        ffi.copy(row, self.turn + r * t.n_rot, 4 * t.n_rot)
        for i = t.n_rot, t.hd - 2, 2 do row[i], row[i + 1] = 1, 0 end
    end
end

-- Layer li's attention for n rows at positions pos …: x → x. The rows' k and v go into the layer's own cache first; then,
-- where `only` says so, all but the last row are done. → the rows and the position that go on, nil when none does.
function Model:_attention(l, li, pos, n, only)
    local c, k, tr, s = self.c, self.k, self.trace, l.s
    local E, hd, nh, x, h, cin, sum, rope = c.n_embd, l.hd, c.n_head, self.x, self.h, self.c_in, self.sum, self.rope[l.kind]
    local ca = l.cache
    k.rms_norm(x, n, E, c.eps, l.n1, h)
    stop_on_nan(k.codes(h, n, E, 1 / s.attn_in, cin, sum))
    if l.own then
        local kt, vt = self.kt, self.vt
        k.codes_linear(l.k, cin, sum, n, "codes", s.k, nil, kt)
        k.codes_linear(l.v, cin, sum, n, "codes", s.v, nil, vt)
        k.rms_norm(kt, n, hd, c.eps, l.kn, kt)
        k.rms_norm(vt, n, hd, c.eps, self.ones, vt)
        k.rope(kt, n, 1, hd, hd, false, rope)
        if tr then tr("Kcur_pos", li, kt, n, hd); tr("Vcur_normed", li, vt, n, hd) end
        room(ca, pos, n)
        k.quant(KV_K, kt, n, hd, ca.k + (pos - ca.base) * ca.kb)
        k.store_v(KV, vt, n, hd, ca.v, pos - ca.base, ca.cells)
        if only == "none" then return end
        if only == "last" and n > 1 then pos, n = self:_last_row(pos, n), 1 end
    end
    local q, a = self.q, self.a
    k.codes_linear(l.q, cin, sum, n, "codes", s.q, nil, q)
    k.rms_norm(q, n * nh, hd, c.eps, l.qn, q)
    k.rope(q, n, nh, hd, hd, false, rope)
    if tr then tr("Qcur_pos", li, q, n, nh * hd) end
    local npos = pos + n - ca.base
    k.attention(KV, true, q, n, nh, nh, hd, ca.k, ca.v, ca.cells, npos, ceil(npos / BLOCK) * BLOCK, 1, self.S, nil, nil,
        a, ca.window)
    if tr then tr("kqv_out", li, a, n, nh * hd) end
    stop_on_nan(k.codes(a, n, nh * hd, 1 / s.o_in, cin, sum))
    k.codes_linear(l.o, cin, sum, n, "codes", s.o, nil, h)
    k.rms_norm(h, n, E, c.eps, l.n2, h)
    k.add(x, h, n * E)
    if tr then tr("attn_out", li, x, n, E) end
    return n, pos
end

-- The last of n rows becomes the first and only one, in everything a later step reads: x, the input's codes, the angles
-- and the embedding (e1, as one row's input to P). → its position.
function Model:_last_row(pos, n)
    local E, r = self.c.n_embd, n - 1
    ffi.copy(self.x, self.x + r * E, 4 * E)
    ffi.copy(self.c_in, self.c_in + r * E, E)
    self.sum[0] = self.sum[r]
    for kind, t in pairs(self.c.kinds) do ffi.copy(self.rope[kind], self.rope[kind] + r * t.hd, 4 * t.hd) end
    self:_embedded(self.e1, 1)
    return pos + r
end

-- n rows of the embedding as P's input
function Model:_embedded(x, n)
    self.plp_type = kernels.batch_type("bf16", n, self.c.n_ple)
    self.k.quant(kernels.VEC[self.plp_type], x, n, self.c.n_embd, self.e)
end

-- Layer li's feed-forward and what the tokens ids[i0 …] give it by themselves, for n rows: x → x
function Model:_feed(l, li, ids, i0, n)
    local c, k, tr, s = self.c, self.k, self.trace, l.s
    local E, P, x, h, cin, sum, gc, uc = c.n_embd, c.n_ple, self.x, self.h, self.c_in, self.sum, self.gc, self.uc
    k.rms_norm(x, n, E, c.eps, l.n3, h)
    stop_on_nan(k.codes(h, n, E, 1 / s.ffn_in, cin, sum))
    k.codes_linear(l.g, cin, sum, n, "codes", 1, gc, nil)
    k.codes_linear(l.u, cin, sum, n, "codes", 1, uc, nil)
    stop_on_nan(k.codes_gate(gc, uc, l.T, n, l.ff, cin, sum))
    k.codes_linear(l.d, cin, sum, n, "codes", s.d, nil, h)
    k.rms_norm(h, n, E, c.eps, l.n4, h)
    k.add(x, h, n * E)
    if tr then tr("pe_in", li, x, n, E) end

    local p = self.p
    k.linear(self.plp_type, self.e, n, E, self.plp.ptr + li * P * E * 2, P, nil, p)
    k.rms_norm(p, n, P, c.eps * E, self.plp_norm, p)
    for r = 0, n - 1 do
        local row = self.ple.ptr + ids[i0 + r] * self.ple_row
        local scale = floats.get(ffi.cast("const uint32_t *", row), li)
        k.codes_row(row + 4 * c.n_layer + li * P / 2, 4, 4, P, scale * sqrt(P / 2), true, p + r * P)
    end
    stop_on_nan(k.codes(x, n, E, 1 / s.pg_in, cin, sum))
    k.codes_linear(l.pg, cin, sum, n, "codes", 1, gc, nil)
    stop_on_nan(k.codes_gatef(gc, p, l.Tp, n, P, cin, sum))
    k.codes_linear(l.pp, cin, sum, n, "codes", s.pp, nil, h)
    k.rms_norm(h, n, E, c.eps, l.n5, h)
    k.add(x, h, n * E)
    k.scale(x, n * E, s.layer)
    if tr then tr("l_out", li, x, n, E) end
end

-- ids[i0 … i0 + n − 1] at positions self.pos …; only: "last" (→ the last one's logits) or "none" (a chunk that only leaves
-- its K and V). → nil, true when `cut` ended it.
function Model:_forward(ids, i0, n, only, cut)
    local c, k, tr, tok = self.c, self.k, self.trace, self.tok
    local E, x, pos = c.n_embd, self.x, self.pos
    for r = 0, n - 1 do
        local id = ids[i0 + r]
        k.codes_row(tok.ptr + floor(id / 16) * tok.tile + id % 16 * 4, 64, tok.bits, E, tok.m[id] * sqrt(E), false, x + r * E)
    end
    if tr then tr("inp_scaled", nil, x, n, E) end
    self:_embedded(x, n)
    ffi.copy(self.e1, x + (n - 1) * E, 4 * E)
    for kind in pairs(c.kinds) do self:_angles(kind, pos, n) end
    local rows, at = n, pos
    for li = 0, c.n_layer - 1 do
        if cut and cut() then return nil, true end
        local l = self.L[li]
        rows, at = self:_attention(l, li, at, rows, li == c.n_own - 1 and only or nil)
        if not rows then self.pos = pos + n; return end
        self:_feed(l, li, ids, i0 + n - rows, rows)
    end
    local h = self.h
    k.rms_norm(x, 1, E, c.eps, self.norm, h)
    if tr then tr("result_norm", nil, h, 1, E) end
    local step = k.codes16(h, E, self.c_in, self.sum)
    stop_on_nan(step ~= step and 1 or 0)
    k.codes_linear(tok, self.c_in, self.sum, 2, "wide", step, nil, self.logits)
    if tr then tr("result_output", nil, self.logits, 1, self.vocab_size) end
    self.pos = pos + n
    return self.logits
end

function Model:prompt(ids, opts)
    if opts and opts.logits and opts.logits ~= "last" then error("gemma4: prompt gives the last token's logits only", 2) end
    local n = lm.tokens(self, ids)
    local i, cut, logits, ended = 1, opts and opts.cut, nil, nil
    while i <= n do
        local rows = min(M.UBATCH, n - i + 1)
        logits, ended = self:_forward(ids, i, rows, i + rows > n and "last" or "none", cut)
        if ended then self:reset(); return nil end
        i = i + rows
    end
    return logits
end

return M
