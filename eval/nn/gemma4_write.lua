-- eval/nn/gemma4_write.lua — Google's Gemma 4 "mobile" file (transformers' names and packing) as the file
-- luamemo.nn.gemma4 reads, whose header describes it. Never shipped: for eval/nn/gemma4_convert.lua (the real model) and
-- eval/tests/test_nn_gemma4.lua (a tiny one of Google's form). The same input gives the same bytes.
--
--   W.convert(w, config)       → entries, metadata | nil, why
--       w: Google's file, an open luamemo.nn.safetensors (entries read from it: close it after W.save) · config: its
--       config.json, decoded
--       entries: { { name, dtype, shape, size, write(put) }, … }: write gives the tensor's bytes to put(pointer, n), in
--       order, a piece at a time (the file is larger than the memory some machines have)
--   W.save(path, entries, metadata, tensors)
--                              → bytes written | nil, why. tensors: further ones as eval/nn/safetensors_write.lua takes
--                              them (the tokenizer's). The data starts at a multiple of 64 bytes and those of a multiple
--                              of 64 come first, so every weight lies on one
--
-- What luamemo.nn.gemma4 does not compute is refused by name, never dropped: every setting of the language model must be
-- one named below, and every tensor of the file must be read, or be one of those left out below, each for a reason.

local ffi = require("luamemo.native.loader").ffi
local floats = require("luamemo.native.floats")
local json = require("luamemo.json")
local kernels = require("luamemo.nn.kernels")
local tensor = require("luamemo.nn.tensor")
local gemma4 = require("luamemo.nn.gemma4")
local NT = require("eval.nn.nn_test")
local spill = require("eval.nn.safetensors_write")
local bit = require("bit")

pcall(ffi.cdef, "int memcmp(const void *a, const void *b, size_t n);")

local W = {}

local u8, u32 = ffi.typeof("uint8_t[?]"), ffi.typeof("uint32_t[?]")
local floor = math.floor
local LM = "model.language_model."
local ANY = gemma4.ANY

local function sorted(t)
    local names = {}
    for name in pairs(t) do names[#names + 1] = name end
    table.sort(names)
    return names
end

-- ── the settings ──────────────────────────────────────────────────────────────────────────────────────────────────

-- A setting (of config.json's text_config) with no line in ONLY, READ or LEFT_OUT is refused.
local NO = {}   -- (false, null or not there)
local ONLY = {   -- computed with this value alone
    model_type = "gemma4_text", hidden_activation = "gelu_pytorch_tanh", num_key_value_heads = 1, attention_bias = NO,
    attention_k_eq_v = NO, num_global_key_value_heads = NO, use_bidirectional_attention = NO, enable_moe_block = NO,
    num_experts = NO, top_k_experts = NO, moe_intermediate_size = NO,
}
local NUMBERS = { "hidden_size", "num_attention_heads", "hidden_size_per_layer_input", "num_hidden_layers", "num_kv_shared_layers",
    "max_position_embeddings", "rms_norm_eps", "sliding_window", "head_dim", "global_head_dim", "intermediate_size",
    "vocab_size", "vocab_size_per_layer_input" }
local READ = { layer_types = true, rope_parameters = true, use_double_wide_mlp = true }
for _, name in ipairs(NUMBERS) do READ[name] = true end
local LEFT_OUT = {
    attention_dropout = "training only",
    initializer_range = "training only",
    dtype = "each tensor says its own",
    use_cache = "a K/V cache changes no result",
    tie_word_embeddings = "whether the head is the word table is looked up in the file, byte for byte",
    bos_token_id = "the tokenizer's, from generation_config.json",
    eos_token_id = "the tokenizer's, from generation_config.json",
    pad_token_id = "fills the short rows of a batch of prompts; the engine takes one prompt",
    final_logit_softcapping = "s · tanh(logit / s) keeps the logits' order: luamemo.nn.gemma4 gives them without it, as its header says",
}
local ROPE = { rope_type = true, rope_theta = true, partial_rotary_factor = true }

local function refused(name, v) return nil, ("its %s is %s: not computed"):format(name, json.encode(v)) end

-- What config says → the constants of the file as text, and x: what only the converter needs | nil, why
local function constants(config)
    local q, c = config.quantization_config, config.text_config
    if type(c) ~= "table" then return nil, "its config has no text_config" end
    if type(q) ~= "table" or q.quant_method ~= "gemma" then return refused("quant_method", type(q) == "table" and q.quant_method) end
    for _, name in ipairs(sorted(c)) do
        if ONLY[name] == nil and not READ[name] and not LEFT_OUT[name] then
            return nil, ("its setting %s is not one the converter knows"):format(name)
        end
    end
    for _, name in ipairs(sorted(ONLY)) do
        local v, want = c[name], ONLY[name]
        if want == NO then
            if v and v ~= json.null then return refused(name, v) end
        elseif v ~= want then return refused(name, v) end
    end
    for _, name in ipairs(NUMBERS) do
        if type(c[name]) ~= "number" then return nil, ("its %s is no number"):format(name) end
    end
    if type(c.layer_types) ~= "table" or #c.layer_types ~= c.num_hidden_layers then return nil, "its layer_types are not one a layer" end
    local letters = {}
    for i, t in ipairs(c.layer_types) do
        letters[i] = t == "sliding_attention" and "w" or t == "full_attention" and "g"
        if not letters[i] then return refused("layer type", t) end
    end
    local rope = type(c.rope_parameters) == "table" and c.rope_parameters or {}
    local near, far = rope.sliding_attention, rope.full_attention
    if type(near) ~= "table" or type(far) ~= "table" then return nil, "its rope_parameters are not those of two kinds of layer" end
    for _, r in ipairs({ near, far }) do
        for _, name in ipairs(sorted(r)) do if not ROPE[name] then return refused("rope setting " .. name, r[name]) end end
    end
    if near.rope_type ~= "default" or near.partial_rotary_factor ~= nil then return refused("sliding rope", near) end
    if far.rope_type ~= "proportional" or type(far.partial_rotary_factor) ~= "number" then return refused("full rope", far) end
    local n_own = c.num_hidden_layers - c.num_kv_shared_layers
    local text = json.encode({
        format = gemma4.FORMAT, n_embd = c.hidden_size, n_head = c.num_attention_heads, n_ple = c.hidden_size_per_layer_input,
        n_own = n_own, n_ctx = c.max_position_embeddings, eps = c.rms_norm_eps, window = c.sliding_window,
        layers = table.concat(letters),
        kinds = {
            w = { hd = c.head_dim, base = near.rope_theta, n_rot = c.head_dim },
            g = { hd = c.global_head_dim, base = far.rope_theta, n_rot = c.global_head_dim * far.partial_rotary_factor },
        },
    }, true)
    return text, {
        vocab = c.vocab_size, vocab_ple = c.vocab_size_per_layer_input,
        -- (how many values layer li's feed-forward has: twice as many in one that shares its K and V)
        ff = function(li) return c.intermediate_size * (c.use_double_wide_mlp == true and li >= n_own and 2 or 1) end,
    }
end

-- ── the tensors ───────────────────────────────────────────────────────────────────────────────────────────────────

-- Read by nothing here: the parts that see and hear (the engine reads text only), and the scales for a K/V cache in 8
-- bits, which Google's own code does not load either ("consumed by external tooling": transformers' quantizer_gemma.py)
local OTHER = { "^model%.vision_tower%.", "^model%.embed_vision%.", "^model%.audio_tower%.", "^model%.embed_audio%.",
                "^model%.language_model%.layers%.%d+%.self_attn%.[kv]_cache_scale$" }
local function left_out(name, c)
    for _, pattern in ipairs(OTHER) do if name:find(pattern) then return true end end
    -- (a layer that shares its K and V has weights for its own, which the model never reads)
    local li = tonumber(name:match("^model%.language_model%.layers%.(%d+)%.self_attn%.[kv]_proj%."))
    return li ~= nil and li >= c.n_own and li < c.n_layer
end

-- A conversion under way: c (the engine's constants), x (above), entries (what is written), R (the engine's own reader:
-- it checks each shape, keeps the first refusal in R.err and reads nothing after one), read (the names asked for).
local C = {}
C.__index = C

function C:refuse(why) self.R.err = self.R.err or why end

-- the tensor of the shape given (sizes, or ANY), its dtype one of `dtypes` ("U8 I8")
function C:tensor(name, dtypes, ...)
    self.read[name] = true
    local dtype, t = dtypes:match("^%S+"), self.w:tensor(name)
    if t then for d in dtypes:gmatch("%S+") do if d == t.dtype then dtype = d end end end
    return self.R.tensor(name, dtype, ...)
end

-- the values of a F32 or BF16 tensor of that shape, all finite, as the bits of floats
function C:values(name, ...)
    local t = self:tensor(name, "F32 BF16", ...)
    if not t then return end
    local bits = u32(t.numel)
    if t.dtype == "F32" then ffi.copy(bits, t.ptr, 4 * t.numel)
    else
        local s = ffi.cast("const uint16_t *", t.ptr)
        for i = 0, t.numel - 1 do bits[i] = s[i] * 65536 end
    end
    local ok, why = tensor.finite(name, bits, t.numel)
    if not ok then return self:refuse(why) end
    return bits
end

function C:entry(name, dtype, shape, size, write)
    self.entries[#self.entries + 1] = { name = name, dtype = dtype, shape = shape, size = size, write = write }
end

-- Rows of Q and K, whose values RoPE turns in pairs (i, i + hd/2), put so that a pair's are neighbours: the row of the
-- file that becomes row j
local function paired(hd)
    return function(j)
        local at = j % hd
        return j - at + floor(at / 2) + at % 2 * hd / 2
    end
end
local function same_row(j) return j end

-- the n values of `from`, its value row(j) as value j
function C:vector(name, from, n, row)
    local bits = self:values(from, n)
    if not bits then return end
    local out = u32(n)
    for j = 0, n - 1 do out[j] = bits[(row or same_row)(j)] end
    self:entry(name, "F32", { n }, 4 * n, function(put) put(out, 4 * n) end)
end
function C:floats(name, n, get)
    local out = ffi.new("float[?]", n)
    for j = 0, n - 1 do out[j] = get(j) end
    local ok, why = tensor.finite(name, out, n)   -- (a product of finite scales can be too large for a float)
    if not ok then return self:refuse(why) end
    self:entry(name, "F32", { n }, 4 * n, function(put) put(out, 4 * n) end)
end

-- A weight of d_in inputs and d_out outputs → the scales of its matmul's input and output. from: its name in the file;
-- row: which of its rows becomes row j; rounded: whether the matmul's input and output are, as the graph has it (the
-- head's are not). Its ".m" is what gemma4.lua multiplies a row's whole sum by.
function C:weight(name, from, d_in, d_out, row, rounded)
    local t, scale = self:tensor(from .. ".weight", "U8 I8", d_out, ANY), self:values(from .. ".weight_scale", d_out, 1)
    local a, b = self:values(from .. ".input_activation_scale"), self:values(from .. ".output_activation_scale")
    if self.R.err then return end
    local rb = t.shape[2]
    local bits = rb * 8 / d_in
    local size, tile = kernels.code_tile(bits, d_in, d_out)
    if not size then return self:refuse(("%s.weight: %s"):format(from, tile)) end
    if t.dtype ~= (bits == 8 and "I8" or "U8") then return self:refuse(("%s.weight is %s of %d bits"):format(from, t.dtype, bits)) end
    -- (a scale of 0: Google's sign for one that is not rounded)
    local si, so = floats.get(a, 0), floats.get(b, 0)
    if rounded and not (si > 0 and so > 0) then return self:refuse(from .. ": its input or output is not rounded: not computed") end
    if not rounded and (si ~= 0 or so ~= 0) then return self:refuse(from .. ": its input or output is rounded: not computed") end
    -- (in the file a value's bits follow the one before it, the first lowest; 8 bits are signed bytes)
    local S, half, flip, mask = 8 / bits, 2 ^ (bits - 1), bits == 8 and 128 or 0, 2 ^ bits - 1
    local src = t.ptr
    local function code(j, i)
        return bit.band(bit.rshift(bit.bxor(src[row(j) * rb + floor(i / S)], flip), i % S * bits), mask) - half
    end
    self:entry(name .. ".w", "U8", { d_out, rb }, size, function(put)
        local out = u8(tile)
        for first = 0, d_out - 1, 16 do
            NT.pack_tile(out, first, code, bits, d_in)
            put(out, tile)
        end
    end)
    self:floats(name .. ".m", d_out, function(j)
        local m = floats.get(scale, row(j))
        return rounded and si * m / so or m
    end)
    return si, so
end

-- The word table, which is the head too: the file has it twice
function C:words()
    local E, vocab = self.c.n_embd, self.x.vocab
    local head, words = self:tensor("lm_head.weight", "U8", vocab, ANY), self:tensor(LM .. "embed_tokens.embedding_quantized", "U8", vocab, ANY)
    local hs, ws = self:tensor("lm_head.weight_scale", "F32", vocab, 1), self:tensor(LM .. "embed_tokens.embedding_scale", "F32", vocab, 1)
    if self.R.err then return end
    if head.bytes ~= words.bytes or ffi.C.memcmp(head.ptr, words.ptr, head.bytes) ~= 0 or ffi.C.memcmp(hs.ptr, ws.ptr, hs.bytes) ~= 0 then
        return self:refuse("the head is not the word table: not computed")
    end
    local ok, why = gemma4.check_words("lm_head.weight", head.shape[2] * 8 / E, E)
    if not ok then return self:refuse(why) end
    self:weight("tok", "lm_head", E, vocab, same_row, false)
end

local NORMS = { "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                "post_per_layer_input_norm" }
function C:layer(li)
    local c, from, p = self.c, LM .. "layers." .. li .. ".", li .. "."
    local E, P, ff, hd = c.n_embd, c.n_ple, self.x.ff(li), c.kinds[c.layers:sub(li + 1, li + 1)].hd
    local heads, turned = c.n_head * hd, paired(hd)
    local s = {}
    -- a matmul; `input`: the name in gemma4.SCALES of its input's scale, which matmuls of one input share
    local function part(name, module, input, d_in, d_out, row)
        local si, so = self:weight(p .. name, from .. module, d_in, d_out, row or same_row, true)
        if not si then return end
        if s[input] and s[input] ~= si then return self:refuse(from .. module .. " reads its input by another scale than its neighbour") end
        s[input], s[name] = si, so
    end
    part("q", "self_attn.q_proj", "attn_in", E, heads, turned)
    if li < c.n_own then
        part("k", "self_attn.k_proj", "attn_in", E, hd, turned)
        part("v", "self_attn.v_proj", "attn_in", E, hd)
        self:vector(p .. "kn", from .. "self_attn.k_norm.weight", hd, turned)
    else s.k, s.v = 1, 1 end   -- (none: never read)
    part("o", "self_attn.o_proj", "o_in", heads, E)
    part("g", "mlp.gate_proj", "ffn_in", E, ff)
    part("u", "mlp.up_proj", "ffn_in", E, ff)
    part("d", "mlp.down_proj", "d_in", ff, E)
    part("pg", "per_layer_input_gate", "pg_in", E, P)
    part("pp", "per_layer_projection", "pp_in", P, E)
    self:vector(p .. "qn", from .. "self_attn.q_norm.weight", hd, turned)
    for i, norm in ipairs(NORMS) do self:vector(p .. "n" .. i, from .. norm .. ".weight", E) end
    local layer = self:values(from .. "layer_scalar", 1)
    if self.R.err then return end
    s.layer = floats.get(layer, 0)
    local ok, why = gemma4.check_scales(from:sub(1, -2), s)
    if not ok then return self:refuse(why) end
    self:floats(p .. "scales", #gemma4.SCALES, function(i) return s[gemma4.SCALES[i + 1]] end)
end

-- What each token gives a layer by itself: P (plp) and the per-layer table (ple)
function C:tables()
    local c, vocab = self.c, self.x.vocab
    local L, row = c.n_layer, c.n_layer * c.n_ple / 2
    if self.x.vocab_ple ~= vocab then return self:refuse("its per-layer table is not of the same vocabulary") end
    self:vector("norm", LM .. "norm.weight", c.n_embd)
    self:vector("plp.norm", LM .. "per_layer_projection_norm.weight", c.n_ple)
    local plp = self:tensor(LM .. "per_layer_model_projection.weight", "BF16", L * c.n_ple, c.n_embd)
    local codes = self:tensor(LM .. "embed_tokens_per_layer.embedding_quantized", "U8", vocab, row)
    local scales = self:tensor(LM .. "embed_tokens_per_layer.embedding_scale", "F32", vocab, L)
    if self.R.err then return end
    self:entry("plp.w", plp.dtype, plp.shape, plp.bytes, function(put) put(plp.ptr, plp.bytes) end)
    self:entry("ple", "U8", { vocab, 4 * L + row }, vocab * (4 * L + row), function(put)
        local out = u8(4 * L + row)
        local o = out + 4 * L
        for id = 0, vocab - 1 do
            ffi.copy(out, scales.ptr + id * 4 * L, 4 * L)
            local s = codes.ptr + id * row
            -- (4 bytes: values 01 23 45 67 there, 04 15 26 37 here, the first of each pair low; n_ple is a multiple of 8)
            for i = 0, row - 1, 4 do
                for a = 0, 1 do
                    local x, y = s[i + a], s[i + a + 2]
                    o[i + 2 * a] = bit.bor(bit.band(x, 15), bit.lshift(bit.band(y, 15), 4))
                    o[i + 2 * a + 1] = bit.bor(bit.rshift(x, 4), bit.band(y, 240))
                end
            end
            put(out, 4 * L + row)
        end
    end)
end

function W.convert(w, config)
    local function no(why) return nil, "gemma4_write: " .. why end
    local text, x = constants(config)
    if not text then return no(x) end
    local c, why = gemma4.constants(text)
    if not c then return no(why) end
    local o = setmetatable({ w = w, c = c, x = x, entries = {}, R = gemma4.reader(w), read = {} }, C)
    o:words()
    for li = 0, c.n_layer - 1 do o:layer(li) end
    o:tables()
    for _, name in ipairs(o.R.err and {} or w:names()) do
        if not o.read[name] and not left_out(name, c) then o:refuse(name .. " is not a tensor the converter knows") end
    end
    if o.R.err then return no(o.R.err) end
    return o.entries, { gemma4 = text }
end

-- ── the file ──────────────────────────────────────────────────────────────────────────────────────────────────────

function W.save(path, entries, metadata, tensors)
    local all, rest = {}, {}
    local function add(e) local to = e.size % 64 == 0 and all or rest; to[#to + 1] = e end
    for _, e in ipairs(entries) do add(e) end
    for _, t in ipairs(tensors or {}) do
        add({ name = t.name, dtype = t.dtype, shape = t.shape, size = #t.bytes, write = function(put) put(t.bytes, #t.bytes) end })
    end
    for _, e in ipairs(rest) do all[#all + 1] = e end
    local tmp = path .. ".tmp"
    local f, why = io.open(tmp, "wb")
    if not f then return nil, why end
    local written, failed = 0, nil
    local function put(p, n)
        if failed then return end
        local ok, no = f:write(type(p) == "string" and p or ffi.string(p, n))
        if ok then written = written + n else failed = no end
    end
    local head = spill.header(all, metadata, 64)
    put(head, #head)
    for _, e in ipairs(all) do
        local before = written
        e.write(put)
        if not failed and written - before ~= e.size then failed = e.name .. ": another size than it said" end
    end
    local ok, no = f:close()
    if failed or not ok then os.remove(tmp); return nil, failed or no end
    ok, no = os.rename(tmp, path)
    if not ok then return nil, no end
    return written
end

return W
