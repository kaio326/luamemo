-- eval/tests/test_nn_gemma4.lua — Gemma 4's graph (luamemo/nn/gemma4.lua, plan 8.7b) and the converter that makes its file
-- (eval/nn/gemma4_write.lua), on a small random model written in Google's own form: its names, its packing of the
-- codes, its order of the values RoPE turns.
--
-- The reference below is the model as Google's code defines it, in doubles, read from that form and not from
-- luamemo's file: so a fault in the converter, the graph or a kernel shows as a difference. Rounding to codes makes any
-- two correct programs drift apart (a value next to a half falls to either side), so each layer is compared on its own:
-- the reference computes it from the rows the engine itself gave it. The twin and the C library must agree bit for bit;
-- the library as it ships (faster on arm64, there not to the bit) is held to the reference too.
--
--   luajit eval/tests/run.lua --only nn_gemma4

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn gemma4")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local util = require("luamemo.util")
local kernels = require("luamemo.nn.kernels")
local tensor = require("luamemo.nn.tensor")
local safetensors = require("luamemo.nn.safetensors")
local spbpe = require("luamemo.nn.spbpe")
local gemma4 = require("luamemo.nn.gemma4")
local generate = require("luamemo.nn.generate")
local NT = require("eval.nn.nn_test")
local W = require("eval.nn.gemma4_write")
local spill = require("eval.nn.safetensors_write")
local f32 = require("luamemo.native.floats").f32

local base = H.project("nn_gemma4")
local NAT = NT.native(base)
local K = NAT.K
local BEST = NAT.N or K   -- (for the checks of the graph: the C library where there is a compiler, it is faster)
local rnd, _, irand = NT.random(20261230)

-- ── a model in Google's form ──────────────────────────────────────────────────────────────────────────────────────

local LM = "model.language_model."
local function bytes(ctype, list)
    local b = ffi.new(ctype .. "[?]", #list)
    for i = 1, #list do b[i - 1] = list[i] end
    return ffi.string(b, ffi.sizeof(b))
end
-- values that a BF16 holds exactly: k / 64, 0 < k < 256
local function bf16(list)
    local f, out = ffi.new("union { float f; uint32_t u; }"), {}
    for i, v in ipairs(list) do f.f = v; assert(f.u % 65536 == 0); out[i] = f.u / 65536 end
    return bytes("uint16_t", out)
end
-- rows of codes packed as Google packs them: the first value in the lowest bits; 8 bits as signed bytes
local function pack(codes, bits)
    if bits == 8 then return bytes("int8_t", codes), "I8" end
    local out, S = {}, 8 / bits
    for i = 0, #codes - 1 do
        local at = math.floor(i / S) + 1
        out[at] = (out[at] or 0) + (codes[i + 1] + 2 ^ (bits - 1)) * 2 ^ (bits * (i % S))
    end
    return bytes("uint8_t", out), "U8"
end

-- G: a model — config (Google's config.json, the model's own settings in its text_config), weights as plain values
-- (G.w[name] = { codes, scale (a row's), d_in, d_out }), norms and scalars (G.v), the scales of the matmuls (G.s[layer]),
-- set by the reference's first run
local function google(letters, n_own, o)
    o = o or {}
    local G = { E = 32, nh = 2, P = 16, vocab = 320, L = #letters, n_own = n_own, w = {}, v = {}, s = {}, window = 24, eps = 1e-6,
                kinds = { w = { hd = 16, base = 10000, turned = 1 }, g = { hd = 32, base = 1000000, turned = 0.25 } } }
    for k, v in pairs(o) do G[k] = v end
    local types = {}
    for l = 0, G.L - 1 do types[l + 1] = letters:sub(l + 1, l + 1) == "w" and "sliding_attention" or "full_attention" end
    G.letters = letters
    -- (every setting Google's file has, with its value where that is not a size)
    G.config = {
        model_type = "gemma4", vision_config = {}, audio_config = {},
        quantization_config = { quant_method = "gemma", num_bits = 4 },
        text_config = {
            model_type = "gemma4_text", hidden_activation = "gelu_pytorch_tanh", num_key_value_heads = 1, attention_bias = false,
            attention_k_eq_v = false, num_global_key_value_heads = json.null, use_bidirectional_attention = json.null,
            enable_moe_block = false, num_experts = json.null, top_k_experts = json.null, moe_intermediate_size = json.null,
            hidden_size = G.E, num_attention_heads = G.nh, hidden_size_per_layer_input = G.P, num_hidden_layers = G.L,
            num_kv_shared_layers = G.L - n_own, max_position_embeddings = 100000, rms_norm_eps = G.eps,
            sliding_window = G.window, layer_types = types, head_dim = G.kinds.w.hd, global_head_dim = G.kinds.g.hd,
            intermediate_size = 48, use_double_wide_mlp = true, vocab_size = G.vocab, vocab_size_per_layer_input = G.vocab,
            rope_parameters = {
                sliding_attention = { rope_type = "default", rope_theta = G.kinds.w.base },
                full_attention = { rope_type = "proportional", rope_theta = G.kinds.g.base, partial_rotary_factor = 0.25 },
            },
            attention_dropout = 0, initializer_range = 0.02, dtype = "bfloat16", use_cache = true, tie_word_embeddings = false,
            bos_token_id = 2, eos_token_id = 1, pad_token_id = 0, final_logit_softcapping = 30,
        },
    }
    local function weight(name, bits, d_in, d_out)
        local half, codes, scale = 2 ^ (bits - 1), {}, {}
        for i = 1, d_in * d_out do codes[i] = irand(2 * half) - half end
        for j = 1, d_out do scale[j] = f32((0.5 + rnd()) / half / math.sqrt(d_in)) end
        G.w[name] = { codes = codes, scale = scale, bits = bits, d_in = d_in, d_out = d_out }
    end
    local function vector(name, n)
        local v = {}
        for i = 1, n do v[i] = (40 + irand(60)) / 64 end
        G.v[name] = v
    end
    weight("tok", 2, G.E, G.vocab)
    vector("norm", G.E); vector("plp_norm", G.P)
    G.plp, G.table, G.table_scale = {}, {}, {}
    for i = 1, G.L * G.P * G.E do G.plp[i] = (irand(255) - 127) / 512 end
    for i = 1, G.vocab * G.L * G.P do G.table[i] = irand(16) - 8 end
    for i = 1, G.vocab * G.L do G.table_scale[i] = f32((0.5 + rnd()) / 60) end
    for l = 0, G.L - 1 do
        local hd, own = G.kinds[letters:sub(l + 1, l + 1)].hd, l < n_own
        local mlp, ff = own and 4 or 2, own and 48 or 96
        weight(l .. "q", 4, G.E, G.nh * hd)
        if own then weight(l .. "k", 4, G.E, hd); weight(l .. "v", 4, G.E, hd); vector(l .. "kn", hd) end
        weight(l .. "o", 4, G.nh * hd, G.E)
        weight(l .. "g", mlp, G.E, ff); weight(l .. "u", mlp, G.E, ff); weight(l .. "d", mlp, ff, G.E)
        weight(l .. "pg", 8, G.E, G.P); weight(l .. "pp", 8, G.P, G.E)
        vector(l .. "qn", hd)
        for i = 1, 5 do vector(l .. "n" .. i, G.E) end
        G.v[l .. "scale"] = { (48 + irand(17)) / 64 }
        G.s[l] = {}
    end
    return G
end

local MODULES = { q = "self_attn.q_proj", k = "self_attn.k_proj", v = "self_attn.v_proj", o = "self_attn.o_proj",
                  g = "mlp.gate_proj", u = "mlp.up_proj", d = "mlp.down_proj", pg = "per_layer_input_gate", pp = "per_layer_projection" }
local INPUT = { q = "attn_in", k = "attn_in", v = "attn_in", o = "o_in", g = "ffn_in", u = "ffn_in", d = "d_in", pg = "pg_in", pp = "pp_in" }
local NORMS = { n1 = "input_layernorm", n2 = "post_attention_layernorm", n3 = "pre_feedforward_layernorm",
                n4 = "post_feedforward_layernorm", n5 = "post_per_layer_input_norm", qn = "self_attn.q_norm", kn = "self_attn.k_norm" }

-- G as the tensors of Google's file, { name = { name, dtype, shape, bytes } } and their order
local function google_tensors(G)
    local by, list = {}, {}
    local function put(name, dtype, shape, b)
        by[name] = { name = name, dtype = dtype, shape = shape, bytes = b }
        list[#list + 1] = by[name]
    end
    local function matmul(name, w, si, so)
        local b, dtype = pack(w.codes, w.bits)
        put(name .. ".weight", dtype, { w.d_out, w.d_in * w.bits / 8 }, b)
        put(name .. ".weight_scale", "F32", { w.d_out, 1 }, bytes("float", w.scale))
        put(name .. ".input_activation_scale", "F32", {}, bytes("float", { si }))
        put(name .. ".output_activation_scale", "F32", {}, bytes("float", { so }))
    end
    matmul("lm_head", G.w.tok, 0, 0)
    local tok = pack(G.w.tok.codes, 2)
    put(LM .. "embed_tokens.embedding_quantized", "U8", { G.vocab, G.E / 4 }, tok)
    put(LM .. "embed_tokens.embedding_scale", "F32", { G.vocab, 1 }, bytes("float", G.w.tok.scale))
    put(LM .. "embed_tokens_per_layer.embedding_quantized", "U8", { G.vocab, G.L * G.P / 2 }, (pack(G.table, 4)))
    put(LM .. "embed_tokens_per_layer.embedding_scale", "F32", { G.vocab, G.L }, bytes("float", G.table_scale))
    put(LM .. "norm.weight", "BF16", { G.E }, bf16(G.v.norm))
    put(LM .. "per_layer_projection_norm.weight", "BF16", { G.P }, bf16(G.v.plp_norm))
    put(LM .. "per_layer_model_projection.weight", "BF16", { G.L * G.P, G.E }, bf16(G.plp))
    for l = 0, G.L - 1 do
        local p = LM .. "layers." .. l .. "."
        for name, module in pairs(MODULES) do
            if G.w[l .. name] then matmul(p .. module, G.w[l .. name], G.s[l][INPUT[name]], G.s[l][name]) end
        end
        for name, norm in pairs(NORMS) do
            if G.v[l .. name] then put(p .. norm .. ".weight", "BF16", { #G.v[l .. name] }, bf16(G.v[l .. name])) end
        end
        put(p .. "layer_scalar", "BF16", { 1 }, bf16(G.v[l .. "scale"]))
        -- what Google's file has and the model never reads: scales for a K/V cache in 8 bits, and a K and V of its own in
        -- a layer that shares another's
        for _, name in ipairs({ "k", "v" }) do
            put(p .. "self_attn." .. name .. "_cache_scale", "F32", {}, bytes("float", { 0.05 }))
            if not G.w[l .. name] then matmul(p .. MODULES[name], G.w[(G.n_own - 1) .. name], 1, 1) end
        end
    end
    for _, name in ipairs({ "vision_tower.x", "embed_vision.x", "audio_tower.x", "embed_audio.x" }) do   -- (the other senses)
        put("model." .. name, "F32", { 1 }, bytes("float", { 1 }))
    end
    return by, list
end

-- ── the reference: rows are 1-based lists of doubles ──────────────────────────────────────────────────────────────

local code_of = NT.code_of
local function norm(x, eps, w)
    local sum, out = 0, {}
    for i = 1, #x do sum = sum + x[i] * x[i] end
    local r = 1 / math.sqrt(sum / #x + eps)
    for i = 1, #x do out[i] = x[i] * r * (w and w[i] or 1) end
    return out
end
local function gelu(x) return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ^ 3))) end

-- (attention in the engine is over halves, as llama.cpp's: the cache, the query and the weights of the sum. The one thing
-- in here that is the engine's and not the model's, since what a half leaves out, up to 5e-4 of a value, is enough to
-- move one of a hundred codes)
local function halves(x)
    local n = #x
    local a, h = ffi.new("float[?]", n), ffi.new("uint8_t[?]", 2 * n)
    for i = 1, n do a[i - 1] = x[i] end
    K.quant("f16", a, 1, n, h)
    K.dequant("f16", h, n, a)
    return NT.floats_of(a, n)
end

local R = {}
R.__index = R
local function reference(G) return setmetatable({ G = G, cache = {} }, R) end

-- a list of rows made codes and back by the scale s[name]. A first run (R.first) sets it, so that the largest value has
-- code 100: a few of later ones are clipped, as in the real model
function R:rounded(l, name, rows)
    local s = self.G.s[l]
    if self.first and not s[name] then
        local top = 0
        for _, x in ipairs(rows) do for i = 1, #x do top = math.max(top, math.abs(x[i])) end end
        s[name] = f32(top / 100)
    end
    local scale = s[name]
    for _, x in ipairs(rows) do for i = 1, #x do x[i] = code_of(x[i] / scale) * scale end end
    return rows
end
function R:matmul(l, name, rows)
    local w, out = self.G.w[l .. name], {}
    for r, x in ipairs(rows) do
        local y = {}
        for j = 0, w.d_out - 1 do
            local sum = 0
            for i = 1, w.d_in do sum = sum + w.codes[j * w.d_in + i] * x[i] end
            y[j + 1] = sum * w.scale[j + 1]
        end
        out[r] = y
    end
    return self:rounded(l, name, out)
end
-- Google's RoPE: value i of a head with value i + hd/2, the first `turned` part of the pairs, by position / base^(2i/hd)
local function turn(kind, x, at, hd, pos)
    local pairs_turned = hd / 2 * kind.turned
    for i = 0, pairs_turned - 1 do
        local a = pos / kind.base ^ (2 * i / hd)
        local u, v = x[at + i], x[at + i + hd / 2]
        x[at + i], x[at + i + hd / 2] = u * math.cos(a) - v * math.sin(a), v * math.cos(a) + u * math.sin(a)
    end
end

function R:embed(ids)
    local G, out = self.G, {}
    for t, id in ipairs(ids) do
        local x = {}
        for i = 1, G.E do x[i] = G.w.tok.codes[id * G.E + i] * G.w.tok.scale[id + 1] * math.sqrt(G.E) end
        out[t] = x
    end
    return out
end
-- layer l on the rows X of positions first … (0; a layer with K and V of its own needs them all) → its outputs
function R:layer(l, X, ids, embedded, first)
    first = first or 0
    local G = self.G
    local letter = G.letters:sub(l + 1, l + 1)
    local kind = G.kinds[letter]
    local hd, E = kind.hd, G.E
    local function each(rows, f) local out = {}; for r, x in ipairs(rows) do out[r] = f(x, r) end; return out end
    local h = self:rounded(l, "attn_in", each(X, function(x) return norm(x, G.eps, G.v[l .. "n1"]) end))
    if l < G.n_own then
        local k = each(self:matmul(l, "k", h), function(x) return norm(x, G.eps, G.v[l .. "kn"]) end)
        local v = each(self:matmul(l, "v", h), function(x) return norm(x, G.eps) end)
        for r, x in ipairs(k) do turn(kind, x, 1, hd, r - 1) end
        self.cache[letter] = { k = each(k, halves), v = each(v, halves) }
    end
    local cache = self.cache[letter]
    local q = self:matmul(l, "q", h)
    local a = each(q, function(x, r)
        local out, last = {}, first + r   -- (the cache's row of this position, the last one it sees)
        local from = letter == "w" and math.max(1, last - G.window + 1) or 1
        for i = 0, G.nh - 1 do
            local head = {}
            for c = 1, hd do head[c] = x[i * hd + c] end
            head = norm(head, G.eps, G.v[l .. "qn"])
            turn(kind, head, 1, hd, last - 1)
            head = halves(head)
            local score, top = {}, -math.huge
            for j = from, last do
                local s = 0
                for c = 1, hd do s = s + head[c] * cache.k[j][c] end
                score[j] = s
                top = math.max(top, s)
            end
            local sum = 0
            for j = from, last do score[j] = math.exp(score[j] - top); sum = sum + score[j] end
            local p = {}
            for j = from, last do p[j - from + 1] = score[j] / sum end
            p = halves(p)
            for c = 1, hd do
                local s = 0
                for j = from, last do s = s + p[j - from + 1] * cache.v[j][c] end
                out[i * hd + c] = s
            end
        end
        return out
    end)
    local function add(rows, name)   -- (the block's output normed, added to the residual)
        X = each(X, function(x, r)
            local y, out = norm(rows[r], G.eps, G.v[l .. name]), {}
            for i = 1, E do out[i] = x[i] + y[i] end
            return out
        end)
    end
    add(self:matmul(l, "o", self:rounded(l, "o_in", a)), "n2")
    h = self:rounded(l, "ffn_in", each(X, function(x) return norm(x, G.eps, G.v[l .. "n3"]) end))
    local g, u = self:matmul(l, "g", h), self:matmul(l, "u", h)
    h = each(g, function(x, r) local out = {}; for i = 1, #x do out[i] = gelu(x[i]) * u[r][i] end; return out end)
    add(self:matmul(l, "d", self:rounded(l, "d_in", h)), "n4")
    h = self:rounded(l, "pg_in", each(X, function(x) local out = {}; for i = 1, E do out[i] = x[i] end; return out end))
    g = self:matmul(l, "pg", h)
    h = each(g, function(x, r)
        local p, out = {}, {}
        for j = 0, G.P - 1 do
            local sum = 0
            for i = 1, E do sum = sum + G.plp[(l * G.P + j) * E + i] * embedded[first + r][i] end
            p[j + 1] = sum / math.sqrt(E)
        end
        p = norm(p, G.eps, G.v.plp_norm)
        local id = ids[first + r]
        for j = 1, G.P do
            local own = G.table[(id * G.L + l) * G.P + j] * G.table_scale[id * G.L + l + 1] * math.sqrt(G.P)
            out[j] = gelu(x[j]) * (p[j] + own) / math.sqrt(2)
        end
        return out
    end)
    add(self:matmul(l, "pp", self:rounded(l, "pp_in", h)), "n5")
    return each(X, function(x) local out = {}; for i = 1, E do out[i] = x[i] * G.v[l .. "scale"][1] end; return out end)
end
function R:logits(x)
    local G, h, out = self.G, norm(x, self.G.eps, self.G.v.norm), {}
    for id = 0, G.vocab - 1 do
        local sum = 0
        for i = 1, G.E do sum = sum + G.w.tok.codes[id * G.E + i] * h[i] end
        out[id + 1] = sum * G.w.tok.scale[id + 1]
    end
    return out
end

-- ── the models of the tests ───────────────────────────────────────────────────────────────────────────────────────

local function tokens(n, vocab) local t = {}; for i = 1, n do t[i] = irand(vocab) end; return t end
-- the scales of G's matmuls, from the values the reference meets on some text
local function calibrated(G)
    local r, ids = reference(G), tokens(40, G.vocab)
    r.first = true
    local e = r:embed(ids)
    local X = e
    for l = 0, G.L - 1 do X = r:layer(l, X, ids, e) end
    return G
end
-- G written in Google's form, first changed by edit(its text_config, its tensors by name, its whole config.json) or as it
-- is, and converted: use(entries, metadata | nil, why) → its result (Google's file is open until then: the entries read it)
local function convert(G, edit, use)
    local config, tensors, list = json.decode(json.encode(G.config)), google_tensors(G), {}
    if edit then edit(config.text_config, tensors, config) end
    for _, t in pairs(tensors) do list[#list + 1] = t end
    local from = base .. "/google.safetensors"
    H.write_file(from, spill.bytes(list))
    local w = assert(safetensors.open(from))
    local result = use(W.convert(w, config))
    w:close()
    return result
end
local seq = 0
-- G in Google's form, converted, saved: → the file's path; change(entries, metadata) before it is saved
local function converted(G, change)
    seq = seq + 1
    local to = ("%s/model%d.safetensors"):format(base, seq)
    convert(G, nil, function(entries, metadata)
        assert(entries, metadata)
        if change then entries, metadata = change(entries, metadata) end
        assert(W.save(to, entries, metadata))
    end)
    return to
end
local function loaded(path, k, ctx) return assert(gemma4.load(assert(safetensors.open(path)), { kernels = k, ctx = ctx })) end
local function row(p, n) return NT.floats_of(p, n) end

-- G: the shape of the real one (the last own layer is a global one, later ones share); S: nothing shared, one of each
-- (an eps far above the real one's, which no result here would show)
local G = calibrated(google("wwgwgwwg", 5, { eps = 1e-3 }))
local S = calibrated(google("wg", 2))
local G_FILE, S_FILE = converted(G), converted(S)

-- ids through m, at once or (`steps`) a token at a time → the rows it computed on the way, rows[l][position + 1], rows[-1]
-- the embedding (a prompt at once: from the last own layer on only its last one); a copy of the logits
local function traced(m, ids, steps)
    local rows, logits, chunk = {}, nil, nil
    m.trace = function(stage, l, p, n, width)
        if stage == "inp_scaled" then l, chunk = -1, n elseif stage ~= "l_out" then return end
        rows[l] = rows[l] or {}
        for r = 1, n do rows[l][m.pos + chunk - n + r] = row(p + (r - 1) * width, width) end
    end
    if steps then for i = 1, #ids do logits = m:step(ids[i]) end else logits = m:prompt(ids) end
    m.trace = nil
    return rows, row(logits, m.vocab_size)
end

-- How far the engine's rows are from what the reference makes of the rows the engine gave each layer: per layer a list
-- of relative distances, one for each row it computed; and whether the logits are the reference's for its last row
local function distances(model, ids, rows, logits)
    local r, out, N = reference(model), {}, #ids
    local e = r:embed(ids)
    for l = 0, model.L - 1 do
        local first = l < model.n_own and 0 or (rows[l - 1][1] and 0 or N - 1)
        local X = {}
        for t = first + 1, N do X[t - first] = rows[l - 1][t] end
        local want = r:layer(l, X, ids, e, first)
        out[l] = {}
        for t = first + 1, N do
            local y, z, dd, yy = rows[l][t], want[t - first], 0, 0
            if y then
                for i = 1, model.E do dd, yy = dd + (y[i] - z[i]) ^ 2, yy + z[i] ^ 2 end
                out[l][#out[l] + 1] = math.sqrt(dd / yy)
            end
        end
    end
    local want, dd, yy = r:logits(rows[model.L - 1][N]), 0, 0
    for i = 1, model.vocab do dd, yy = dd + (logits[i] - want[i]) ^ 2, yy + want[i] ^ 2 end
    return out, math.sqrt(dd / yy) < 1e-4   -- (their input is rounded too, to 16 bits)
end
-- Nearly every row is the reference's to the last bits of a float (a graph that is wrong anywhere has none); in the
-- others some value fell on the other side of a half and became the next code. (Measured: 95 % or more of every list are
-- the same, the worst of all rows 0.10 off; the limits leave a list its tenth and one, and the worst twice that.)
local function agree(list)
    local same, worst = 0, 0
    for _, d in ipairs(list) do
        if d < 1e-6 then same = same + 1 end
        worst = math.max(worst, d)
    end
    return #list > 0 and same >= 0.9 * #list - 1 and worst < 0.2, ("%d of %d rows, the worst %.3f"):format(same, #list, worst)
end
-- The library as it ships, whose attention computes in halves on arm64: then most rows have some other code. (Exact
-- outputs with noise of up to 0.003 of their size, more than halves make: the median row at most 0.03 off, the worst 0.23.)
local function near(list)
    local by = { unpack(list) }
    table.sort(by)
    return #by > 0 and by[math.ceil(#by / 2)] < 0.06 and by[#by] < 0.5, ("the median %.3f, the worst %.3f"):format(
        by[math.ceil(#by / 2)] or -1, by[#by] or -1)
end

section("each layer is the model's own definition", function()
    for _, c in ipairs({ { "shared layers", G, G_FILE }, { "no shared layer", S, S_FILE } }) do
        local ids = tokens(120, c[2].vocab)
        local rows, logits = traced(loaded(c[3], BEST, 130), ids, true)
        local e = reference(c[2]):embed(ids)
        local worst = 0
        for t = 1, #ids do for i = 1, c[2].E do worst = math.max(worst, math.abs(rows[-1][t][i] - e[t][i])) end end
        check(c[1] .. ": the embedding", worst < 1e-5, worst)
        local far, same = distances(c[2], ids, rows, logits)
        for l = 0, c[2].L - 1 do
            check(("%s: layer %d (%s)"):format(c[1], l, c[2].letters:sub(l + 1, l + 1)), agree(far[l]))
        end
        check(c[1] .. ": the logits", same)
    end
end)

section("a prompt at once", function()
    -- (a layer's only row, of every prompt: from the last own layer on. Prompts of one chunk and of more apart: only the
    -- second show whether the chunks before the last one left their K and V)
    local one, more = {}, {}
    local U = gemma4.UBATCH
    for _, n in ipairs({ 1, 2, 3, 5, 30, 60, 90, U, U + 1, U + 20, U + 77, 2 * U, 2 * U + 3, 2 * U + 50, 3 * U - 1 }) do
        local ids = tokens(n, G.vocab)
        local m = loaded(G_FILE, BEST, 400)
        local rows, logits = traced(m, ids)
        local far, same = distances(G, ids, rows, logits)
        local all, last = {}, n > U and more or one
        for l = 0, G.L - 1 do for _, d in ipairs(far[l]) do table.insert(l < G.n_own - 1 and all or last, d) end end
        local ok, how = agree(all)
        check(("%d tokens: the layers that compute every row"):format(n), ok and same and m.pos == n, how)
    end
    for _, x in ipairs({ { "one chunk", one, 8 }, { "more chunks", more, 7 } }) do
        local ok, how = agree(x[2])
        check("the last row through the layers after them, prompts of " .. x[1], #x[2] == x[3] * (G.L - G.n_own + 1) and ok, how)
    end
end)

section("a window that moves on", function()
    -- (more tokens than a window layer has cells: its cache moves down, more than once)
    local ids = tokens(900, G.vocab)
    local m = loaded(G_FILE, BEST, 1000)
    local near = m.L[0].cache
    check("a window layer keeps fewer cells than the context", near.cells < m.ctx and m.L[2].cache.cells >= m.ctx)
    for _, steps in ipairs({ true, false }) do
        m:reset()
        local rows, logits = traced(m, ids, steps)
        local how = steps and "token by token" or "at once"
        check(how .. ": its cache moved twice", near.base == 512, near.base)
        local far, same = distances(G, ids, rows, logits)
        for l = 0, steps and G.L - 1 or G.n_own - 2 do
            check(("%s: layer %d (%s)"):format(how, l, G.letters:sub(l + 1, l + 1)), agree(far[l]))
        end
        check(how .. ": the logits", same)
    end
end)

section("the library as it ships", function()
    if not NAT.S then check("no C compiler: skipped", true); return end
    local ids = tokens(600, G.vocab)
    for _, steps in ipairs({ true, false }) do
        local how = steps and "token by token" or "at once"
        local rows, logits = traced(loaded(G_FILE, NAT.S, 700), ids, steps)
        local far, same = distances(G, ids, rows, logits)
        local held, last = NAT.fast and near or agree, {}
        for l = 0, G.L - 1 do
            if #far[l] == 1 then last[#last + 1] = far[l][1]   -- (a prompt's last row, from the last own layer on)
            else check(("%s: layer %d (%s)"):format(how, l, G.letters:sub(l + 1, l + 1)), held(far[l])) end
        end
        if not steps then check(how .. ": the last row through the layers after them", held(last)) end
        check(how .. ": the logits", same)
    end
end)

section("the results depend on neither the context nor what came before", function()
    local ids = tokens(300, G.vocab)
    local a, b = loaded(G_FILE, BEST, 300), loaded(G_FILE, BEST, 3000)
    local want = NT.bits_of(a:prompt(ids), G.vocab)
    check("another context, the same bits", NT.same_bits(NT.bits_of(b:prompt(ids), G.vocab), want))
    b:prompt(tokens(700, G.vocab))
    b:reset()
    check("after a reset, the same bits", NT.same_bits(NT.bits_of(b:prompt(ids), G.vocab), want))
    check("the default context", loaded(G_FILE, BEST).ctx == 4096)
end)

section("the twin and the C library, bit for bit", function()
    if not NAT.built then check("no C compiler: skipped", true); return end
    local ids = tokens(150, G.vocab)
    local function run(k)
        local m, out = loaded(G_FILE, k, 200), {}
        out[1] = NT.bits_of(m:prompt(ids), G.vocab)
        for i = 1, 6 do out[1 + i] = NT.bits_of(m:step(ids[i]), G.vocab) end
        return out
    end
    local want = run(K)
    for _, threads in ipairs({ 1, 3 }) do
        NAT.N.threads(threads)
        local got, same = run(NAT.N), true
        for i = 1, #want do same = same and NT.same_bits(got[i], want[i]) end
        check(("a prompt and 6 steps, %d thread(s)"):format(threads), same)
    end
    NAT.N.threads(1)
end)

section("whatever sizes a file gives: no write past a buffer", function()
    -- (every buffer of the engine ends where memory with no access begins. A file may make any of its widths the largest)
    local FENCE = NT.fenced()
    local function fenced(path, k, ctx)
        local floats, bytes, mapped = tensor.floats, tensor.bytes, tensor.mapped
        tensor.floats = function(n) return FENCE.alloc(4 * n, "float *") end
        tensor.bytes = function(n) return FENCE.alloc(n, "uint8_t *") end
        tensor.mapped = tensor.bytes
        local ok, m = pcall(loaded, path, k, ctx)
        tensor.floats, tensor.bytes, tensor.mapped = floats, bytes, mapped
        return assert(ok and m, m)
    end
    for _, x in ipairs({ { "the per-layer input", { P = 128, vocab = 64 } }, { "the residual", { E = 160, vocab = 64 } },
        { "the feed-forward", { vocab = 64, nh = 1 } }, { "the heads", { nh = 8, vocab = 64 } } }) do
        local model = calibrated(google("wgwg", 2, x[2]))
        local path, ids, want = converted(model), tokens(gemma4.UBATCH + 140, model.vocab), nil
        for _, k in ipairs(BEST == K and { K } or { K, BEST }) do
            local m = fenced(path, k, 400)
            local got = NT.bits_of(m:prompt(ids), model.vocab)
            m:step(1)
            want = want or got
            check(("%s the widest, %s kernels"):format(x[1], k == K and "the twin's" or "the C"), NT.same_bits(got, want) and m.pos == #ids + 1)
        end
        FENCE.release(0)
    end
end)

section("the per-layer table is read here and there: the system is told", function()
    local w, told = assert(safetensors.open(G_FILE)), {}
    w.random = function(self, name) told[#told + 1] = name; return getmetatable(self).__index.random(self, name) end
    assert(gemma4.load(w, { kernels = BEST }))
    check("of it alone", table.concat(told, " ") == "ple", table.concat(told, " "))
end)

section("time box, limits and wrong calls", function()
    local ids = tokens(200, G.vocab)
    local m = loaded(G_FILE, BEST, 260)
    local want = NT.bits_of(m:prompt(ids), G.vocab)
    m:reset()
    for _, at in ipairs({ 1, 4, 9, 13 }) do   -- (a chunk's 5 own layers, then all 8 for the last chunk)
        local asked = 0
        local got = m:prompt(ids, { cut = function() asked = asked + 1; return asked == at end })
        check(("cut before layer %d of the work"):format(at), got == nil and asked == at and m.pos == 0)
    end
    check("and then the whole prompt gives what it gave", NT.same_bits(NT.bits_of(m:prompt(ids), G.vocab), want))
    -- (late in a prompt whose window layers' caches have moved down: they start over too)
    local far, long = loaded(G_FILE, BEST, 1000), tokens(900, G.vocab)
    want = NT.bits_of(far:prompt(long), G.vocab)
    far:reset()
    local moved
    check("cut late in a long prompt", far:prompt(long, { cut = function() moved = far.L[0].cache.base; return moved == 512 end }) == nil
        and moved == 512 and far.pos == 0 and far.L[0].cache.base == 0, moved)
    check("and then the whole prompt gives what it gave", far.L[0].cache.base == 0
        and NT.same_bits(NT.bits_of(far:prompt(long), G.vocab), want))
    local function refused(name, pattern, fn)
        local ok, why = pcall(fn)
        check(name, not ok and tostring(why):find(pattern) ~= nil and m.pos == 200, why)
    end
    refused("more tokens than are left", "context is full", function() m:prompt(tokens(61, G.vocab)) end)
    refused("a token past the vocabulary", "not an id", function() m:step(G.vocab) end)
    refused("a negative token", "not an id", function() m:prompt({ 1, -1 }) end)
    refused("no token", "one token id or more", function() m:prompt({}) end)
    refused("every row's logits", "last token's logits only", function() m:prompt(ids, { logits = "all" }) end)
    m:prompt(tokens(60, G.vocab))
    check("the context can be filled to the last position", m.pos == 260)
end)

section("the token loop writes with it", function()
    local m = loaded(G_FILE, BEST, 300)
    local ids = tokens(30, G.vocab)
    local tok = { n_vocab = G.vocab, encode = function() return ids end, piece = function(_, id) return "<" .. id .. ">" end }
    local r = assert(generate.run(m, tok, "x", { stops = {}, max_tokens = 12 }))
    local n = loaded(G_FILE, BEST, 300)
    local logits, same = n:prompt(ids), #r.ids == 12 and r.ended == "length"
    for i = 1, 12 do
        local id = generate.greedy(logits, G.vocab)
        same = same and id == r.ids[i]
        logits = n:step(id)
    end
    check("12 tokens, the ones steps give", same)
    check("ended by a stop token", generate.run(m, tok, "x", { stops = { [r.ids[3]] = true } }).ended == "stop")
end)

-- ── files that are not such a model ───────────────────────────────────────────────────────────────────────────────

section("a broken or hostile file is refused by name", function()
    local function refused(name, pattern, change)
        local path = converted(S, change)
        local m, why = gemma4.load(assert(safetensors.open(path)), { kernels = BEST, ctx = 100 })
        check(name, m == nil and tostring(why):find(pattern) ~= nil, why)
    end
    local function meta(edit)
        return function(entries, metadata)
            local c = json.decode(metadata.gemma4)
            edit(c)
            return entries, { gemma4 = json.encode(c, true) }
        end
    end
    refused("no model", "holds no Gemma 4 model", function(e) return e, {} end)
    refused("text that is no JSON", "not in the format", function(e) return e, { gemma4 = "{" } end)
    refused("another format", "not in the format", meta(function(c) c.format = "gemma4/2" end))
    for _, x in ipairs({ { "n_embd", 0 }, { "n_embd", 31.5 }, { "n_head", -1 }, { "n_ple", 12 }, { "n_own", 0 }, { "n_own", 3 },
        { "n_own", 1 }, { "window", 0 }, { "window", 2 ^ 40 }, { "n_ctx", "9" }, { "eps", 0 }, { "layers", "wx" }, { "layers", "" } }) do
        refused(("%s = %s"):format(x[1], tostring(x[2])), "not usable", meta(function(c) c[x[1]] = x[2] end))
    end
    for _, x in ipairs({ { "hd", 15 }, { "hd", 2 ^ 20 }, { "base", 0 }, { "n_rot", 3 }, { "n_rot", 64 } }) do
        refused(("kinds.g.%s = %s"):format(x[1], tostring(x[2])), "kinds.g is not usable", meta(function(c) c.kinds.g[x[1]] = x[2] end))
    end
    refused("no kinds", "kinds.w is not usable", meta(function(c) c.kinds = 5 end))
    refused("more heads than the weights have", "0.q.w is U8", meta(function(c) c.n_head = 4 end))
    refused("another width than the weights have", "tok", meta(function(c) c.n_embd = 64 end))

    local function entry(name, edit)
        return function(entries, metadata)
            local out = {}
            for _, e in ipairs(entries) do
                if e.name == name then e = edit(e) end
                out[#out + 1] = e
            end
            return out, metadata
        end
    end
    local function floats(list) return function(e) e.write = function(put) put(bytes("float", list), 4 * #list) end; return e end end
    for _, name in ipairs({ "tok.w", "tok.m", "norm", "plp.w", "plp.norm", "ple", "0.scales", "0.q.w", "0.k.m", "1.v.w", "1.kn", "0.n5" }) do
        refused("without " .. name, "no tensor " .. name:gsub("%.", "%%."), entry(name, function() end))
    end
    refused("a weight of another shape", "0.o.w is U8", entry("0.o.w", function(e) e.shape = { e.shape[1] * 2, e.shape[2] / 2 }; return e end))
    refused("a weight of another type", "0.o.w is I8", entry("0.o.w", function(e) e.dtype = "I8"; return e end))
    refused("rows that are no codes' width", "0.g.w", entry("0.g.w", function(e) e.shape = { e.shape[1] / 3, e.shape[2] * 3 }; return e end))
    refused("a norm that holds a NaN", "norm holds a value", entry("norm", function(e)
        local v = {}
        for i = 1, S.E do v[i] = i == 7 and 0 / 0 or 1 end
        return floats(v)(e)
    end))
    refused("scales of 0: the first is named", "scales: o_in is not positive", entry("1.scales", function(e)
        local v = {}
        for i = 1, #gemma4.SCALES do v[i] = (i == 5 or i == 9) and 0 or 1 end
        return floats(v)(e)
    end))
    refused("a per-layer table of another shape", "ple is U8", entry("ple", function(e) e.shape = { e.shape[1] / 2, e.shape[2] * 2 }; return e end))
    refused("P of another shape", "plp.w is BF16", entry("plp.w", function(e) e.shape = { e.shape[1] / 2, e.shape[2] * 2 }; return e end))
    local function table_of(bits, d_in)   -- (a word table of zeros of 16 tokens)
        return function(entries, metadata)
            local size = 16 * d_in * bits / 8
            return { { name = "tok.w", dtype = "U8", shape = { 16, d_in * bits / 8 }, size = size, write = function(put) put(("\0"):rep(size), size) end },
                     { name = "tok.m", dtype = "F32", shape = { 16 }, size = 64, write = function(put) put(("\0"):rep(64), 64) end } }, metadata
        end
    end
    refused("a word table of 4 bits", "not a word table of 2 bits", table_of(4, S.E))
    local wide = kernels.CODE_MAX_WIDE + 16
    refused("one wider than the head's sums hold", "not a word table of 2 bits", function(entries, metadata)
        return table_of(2, wide)(meta(function(c) c.n_embd = wide end)(entries, metadata))
    end)
    for _, ctx in ipairs({ 0, 2.5, "8", 2 ^ 24 + 1 }) do
        local m, why = gemma4.load(assert(safetensors.open(S_FILE)), { kernels = BEST, ctx = ctx })
        check(("ctx %s"):format(tostring(ctx)), m == nil and tostring(why):find("ctx must be a whole number", 1, true) ~= nil, why)
    end
    -- the per-layer table is read a row a token, never checked as a whole: what is no number in it is met in use
    local path = converted(S, entry("ple", function(e)
        local write = e.write
        e.write = function(put)
            local id = 0
            write(function(p, n)
                local b = ffi.new("uint8_t[?]", n, 0)
                ffi.copy(b, p, n)
                if id == 9 then ffi.cast("uint32_t *", b)[1] = 0x7fa12345 end
                id = id + 1
                put(b, n)
            end)
        end
        return e
    end))
    local m = loaded(path, BEST, 100)
    check("a NaN in a row of the table: other tokens are computed", pcall(m.prompt, m, { 1, 2, 3 }))
    local ok, why = pcall(m.step, m, 9)
    check("its own token is an error", not ok and tostring(why):find("broken model file") ~= nil, why)
end)

section("the converter refuses what the graph does not compute", function()
    local function refused(name, pattern, edit, model)   -- (model: S unless one is given)
        convert(model or S, edit, function(e, why) check(name, e == nil and tostring(why):find(pattern) ~= nil, why) end)
    end
    -- the settings: each with a value the graph does not compute (`all` is the whole config.json)
    for name, v in pairs({ model_type = "gemma3_text", hidden_activation = "gelu", num_key_value_heads = 2, attention_bias = true,
        attention_k_eq_v = true, num_global_key_value_heads = 2, use_bidirectional_attention = "all", enable_moe_block = true,
        num_experts = 4, top_k_experts = 2, moe_intermediate_size = 64 }) do
        refused(("%s = %s"):format(name, tostring(v)), "its " .. name .. " is ", function(c) c[name] = v end)
    end
    for _, name in ipairs({ "model_type", "hidden_activation", "num_key_value_heads" }) do
        refused("no " .. name, "its " .. name .. " is null", function(c) c[name] = nil end)
    end
    for _, name in ipairs({ "hidden_size", "num_attention_heads", "hidden_size_per_layer_input", "num_hidden_layers",
        "num_kv_shared_layers", "max_position_embeddings", "rms_norm_eps", "sliding_window", "head_dim", "global_head_dim",
        "intermediate_size", "vocab_size", "vocab_size_per_layer_input" }) do
        refused("no " .. name, "its " .. name .. " is no number", function(c) c[name] = nil end)
        refused(name .. " in quotes", "its " .. name .. " is no number", function(c) c[name] = tostring(c[name]) end)
    end
    refused("a setting nobody knows", "its setting layer_drop is not one", function(c) c.layer_drop = 0.1 end)
    refused("another kind of layer", "layer type", function(c) c.layer_types[1] = "conv" end)
    refused("fewer kinds than layers", "layer_types are not one a layer", function(c) c.layer_types[2] = nil end)
    refused("another rope", "its full rope", function(c) c.rope_parameters.full_attention.rope_type = "yarn" end)
    refused("a full rope that does not say how much it turns", "its full rope", function(c)
        c.rope_parameters.full_attention.partial_rotary_factor = nil
    end)
    refused("a window's rope that is not the plain one", "its sliding rope", function(c)
        c.rope_parameters.sliding_attention.partial_rotary_factor = 0.5
    end)
    refused("a rope setting nobody knows", "its rope setting factor", function(c) c.rope_parameters.full_attention.factor = 8 end)
    refused("no rope", "rope_parameters", function(c) c.rope_parameters = nil end)
    refused("weights packed in another way", "its quant_method is \"gptq\"", function(_, _, all) all.quantization_config.quant_method = "gptq" end)
    refused("weights that are not packed", "its quant_method", function(_, _, all) all.quantization_config = nil end)
    refused("no language model", "no text_config", function(_, _, all) all.text_config = nil end)
    refused("a size the engine refuses", "its window is not usable", function(c) c.sliding_window = 0 end)

    -- the tensors: every one is read, or one of those Google's file has beside the model (google_tensors writes them all)
    local function add(name) return function(_, t) t[name] = { name = name, dtype = "F32", shape = { 1 }, bytes = bytes("float", { 1 }) } end end
    for _, name in ipairs({ LM .. "layers.0.self_attn.q_proj.bias", LM .. "layers.2.layer_scalar", LM .. "layers.2.self_attn.k_proj.weight",
        LM .. "layers.0.mlp.gate_proj.lora", "model.depth_tower.x", "lm_head.bias" }) do
        refused("a tensor nobody knows: " .. name, name:gsub("%p", "%%%0") .. " is not a tensor the converter knows", add(name))
    end
    refused("a head of its own", "not the word table", function(_, t)
        t["lm_head.weight"].bytes = t["lm_head.weight"].bytes:sub(1, -2) .. "\1"
    end)
    refused("a head with scales of its own", "not the word table", function(_, t)
        t["lm_head.weight_scale"].bytes = t["lm_head.weight_scale"].bytes:sub(1, -2) .. "\1"
    end)
    refused("a word table of 4 bits", "lm_head.weight is not a word table of 2 bits", function(_, t)
        for _, name in ipairs({ "lm_head.weight", LM .. "embed_tokens.embedding_quantized" }) do
            local e = t[name]
            e.shape, e.bytes = { e.shape[1], 2 * e.shape[2] }, e.bytes .. e.bytes
        end
    end)
    for name, b in pairs({ ["0"] = "\0\0", ["-1"] = "\128\191" }) do   -- (BF16)
        refused("a layer's own scale of " .. name, "layers.1: layer is not positive", function(_, t) t[LM .. "layers.1.layer_scalar"].bytes = b end)
    end
    refused("a factor too large for a float", "0.pg.m holds a value", function(_, t)
        t[LM .. "layers.0.per_layer_input_gate.output_activation_scale"].bytes = bytes("float", { 2 ^ -149 })
    end)
    refused("a head that rounds", "lm_head: its input or output is rounded", function(_, t) t["lm_head.output_activation_scale"].bytes = bytes("float", { 1 }) end)
    refused("a matmul that does not round", "layers.1.mlp.down_proj: its input or output is not rounded", function(_, t)
        t[LM .. "layers.1.mlp.down_proj.output_activation_scale"].bytes = bytes("float", { 0 })
    end)
    refused("two scales for one input", "another scale than its neighbour", function(_, t)
        t[LM .. "layers.0.mlp.up_proj.input_activation_scale"].bytes = bytes("float", { 9 })
    end)
    refused("a missing tensor", "no tensor", function(_, t) t[LM .. "layers.1.mlp.down_proj.weight"] = nil end)
    refused("8 bits that are not signed bytes", "per_layer_projection.weight is U8 of 8 bits", function(_, t)
        t[LM .. "layers.0.per_layer_projection.weight"].dtype = "U8"
    end)
    refused("a norm that holds a NaN", "input_layernorm.weight holds a value", function(_, t)
        local n = t[LM .. "layers.0.input_layernorm.weight"]
        n.bytes = n.bytes:sub(1, 6) .. "\193\127" .. n.bytes:sub(9)
    end)

    -- sizes that are not the weights': refused by the first tensor they disagree with, before a value of it is read
    for _, x in ipairs({ { "head_dim", 32, "layers%.0%.self_attn%.q_proj%.weight is U8 32x16, not U8 64x%?" },
        { "global_head_dim", 16, "layers%.1%.self_attn%.q_proj" }, { "num_attention_heads", 4, "layers%.0%.self_attn%.q_proj" },
        { "hidden_size", 64, "lm_head%.weight" }, { "intermediate_size", 64, "layers%.0%.mlp%.gate_proj" },
        { "hidden_size_per_layer_input", 32, "layers%.0%.per_layer_input_gate" }, { "vocab_size", 160, "lm_head%.weight" },
        { "vocab_size_per_layer_input", 160, "not of the same vocabulary" },
        -- (0 is a size like any other: it had been read as "any", and the two tables of scales compared past the end of one)
        { "vocab_size", 0, "lm_head%.weight is U8 320x8, not U8 0x%?" },
        { "intermediate_size", 0, "layers%.0%.mlp%.gate_proj%.weight is U8 48x16, not U8 0x%?" } }) do
        refused(("%s = %d beside other weights"):format(x[1], x[2]), x[3], function(c) c[x[1]] = x[2] end)
    end
    refused("feed-forwards of one width, a sharing layer's weights of two", "layers%.5%.mlp%.gate_proj%.weight is U8 96x8, not U8 48x%?",
        function(c) c.use_double_wide_mlp = false end, G)
    local function cut(name, shape)   -- (the tensor's first values only)
        return function(_, t)
            local e, n = t[name], 1
            for i = 1, #shape do n = n * shape[i] end
            local had = 1
            for i = 1, #e.shape do had = had * e.shape[i] end
            e.shape, e.bytes = shape, e.bytes:sub(1, #e.bytes / had * n)
        end
    end
    for name, shape in pairs({ ["layers.0.self_attn.q_proj.weight_scale"] = { 16, 1 }, ["layers.0.self_attn.k_norm.weight"] = { 8 },
        ["layers.0.self_attn.q_norm.weight"] = { 8 }, ["layers.0.input_layernorm.weight"] = { 16 }, ["norm.weight"] = { 16 },
        ["per_layer_projection_norm.weight"] = { 8 }, ["per_layer_model_projection.weight"] = { 16, 32 },
        ["embed_tokens_per_layer.embedding_quantized"] = { 160, 16 }, ["embed_tokens_per_layer.embedding_scale"] = { 320, 1 } }) do
        refused("too few values: " .. name, name:gsub("%p", "%%%0") .. " is ", cut(LM .. name, shape))
    end

    -- shared layers, and what the model does not read or need: nothing of it is missed, or changes a byte
    local function same(name, model, edit)
        local to = base .. "/same.safetensors"
        convert(model, edit, function(e, meta)
            check(name, e ~= nil and W.save(to, e, meta) ~= nil and H.slurp(to) == H.slurp(model == G and G_FILE or S_FILE), meta)
        end)
    end
    same("the scales of an 8-bit cache, a shared layer's own K and V, the other senses: left out", G, function(_, t)
        for name in pairs(t) do
            local li = tonumber(name:match("layers%.(%d+)%.self_attn%.[kv]_proj"))
            if name:find("_cache_scale$") or name:find("_tower") or name:find("%.embed_%a+%.x$") or li and li >= G.n_own then t[name] = nil end
        end
    end)
    same("settings of training, of the tokenizer and of the last step: left out", S, function(c)
        for _, name in ipairs({ "attention_dropout", "initializer_range", "dtype", "use_cache", "tie_word_embeddings", "bos_token_id",
            "eos_token_id", "pad_token_id", "final_logit_softcapping" }) do c[name] = nil end
    end)
end)

section("the file is written whole or not at all", function()
    local path = base .. "/whole.safetensors"
    local function entry(size, n) return { name = "x", dtype = "U8", shape = { size }, size = size, write = function(put) put(("x"):rep(n), n) end } end
    check("a file of its entries", W.save(path, { entry(9, 9) }, {}) == #H.slurp(path) and H.slurp(path):sub(-9) == ("x"):rep(9))
    for _, n in ipairs({ 8, 10 }) do
        local ok, why = W.save(path, { entry(9, n) }, {})
        check(("%d bytes where 9 were said: refused, the file as it was"):format(n), ok == nil and why:find("x: another size", 1, true)
            and H.slurp(path):sub(-9) == ("x"):rep(9) and not util.exists(path .. ".tmp"), why)
    end
    check("a folder that is not there", W.save(base .. "/none/x", { entry(9, 9) }, {}) == nil)
    -- (weights first, each at a multiple of 64 bytes; the others keep their order)
    local e = { entry(9, 9), entry(128, 128), entry(3, 3), entry(64, 64) }
    for i, x in ipairs(e) do x.name = "t" .. i end
    assert(W.save(path, e, {}, { { name = "t5", dtype = "U8", shape = { 64 }, bytes = ("y"):rep(64) } }))
    local text, order = H.slurp(path), {}
    for name in text:gmatch('"(t%d)":') do order[#order + 1] = name end
    check("whole multiples of 64 bytes first", table.concat(order, " ") == "t2 t4 t5 t1 t3" and text:find(("x"):rep(128), 1, true) % 64 == 1,
        table.concat(order, " "))
end)

section("the script: Google's four files into one the engine and the tokenizer open", function()
    local q = util.shell_quote
    local TOKENIZER = "eval/fixtures/spbpe/tokenizer.json"
    local model = calibrated(google("wg", 2, { vocab = 1472 }))   -- (the fixture's 1,460 tokens and 12 more: whole tiles)
    local tokenizer = json.decode(H.slurp(TOKENIZER))
    for id = 1460, 1471 do tokenizer.model.vocab["filler" .. id] = id end
    local dir = H.project("nn_gemma4_convert", {
        ["config.json"] = json.encode(model.config), ["tokenizer.json"] = json.encode(tokenizer),
        ["generation_config.json"] = json.encode({ bos_token_id = 2, eos_token_id = { 1, 106 } }),
        ["model.safetensors"] = spill.bytes((select(2, google_tensors(model)))),
    })
    local function script(args) return H.sh(("%s eval/nn/gemma4_convert.lua %s"):format(q(H.lua_bin()), args)) end
    local out, code = script(q(dir) .. " " .. q(dir .. "/out.safetensors"))
    check("it writes the file and says how large it is", code == 0 and out:find(("%d bytes"):format(#(H.slurp(dir .. "/out.safetensors") or "")), 1, true),
        out)
    local w = assert(safetensors.open(dir .. "/out.safetensors"))
    local tok = assert(spbpe.from_safetensors(w))
    local m = assert(gemma4.load(w, { kernels = BEST, ctx = 100 }))
    local ids = tok:encode("a text for the model")
    check("its tokenizer reads a text, its model computes it", #ids > 0 and NT.finite(m:prompt(ids), model.vocab), #ids)
    check("its ends are the model's", tok.ends[1] and tok.ends[106] and not tok.ends[2])
    -- the same file as MEMO_GEN_MODEL's folder: the whole way from luamemo.llm to an answer, the graph not a stand-in
    -- (test_llm_nn's is one). Random weights write nonsense, always the same: what the token loop itself writes with this
    -- file and its tokenizer. Both on the library as it ships (fast on arm64): luamemo.llm loads the file NAT.N came from,
    -- which NT.native left computing exactly for this whole process
    if NAT.built then
        NAT.N.exact(not NAT.fast)
        H.put(dir, "as-setting/model.safetensors", H.slurp(dir .. "/out.safetensors"))
        H.setenv("XDG_DATA_HOME", base .. "/data")
        local llm, cfg = require("luamemo.llm"), { gen_model = dir .. "/as-setting", gguf_threads = 2 }
        local text, why = llm.chat("a text for the model", cfg, { max_tokens = 20 })
        local again = llm.chat("a text for the model", cfg, { max_tokens = 20 })
        local want = assert(require("luamemo.nn.generate").run(assert(gemma4.load(w, { kernels = NAT.N })), tok,
            (llm.prompt("a text for the model", cfg)), { stops = tok.ends, max_tokens = 20 }))
        check("named by MEMO_GEN_MODEL it answers what the engine gives for that prompt, twice", #want.ids > 0 and want.text ~= ""
            and text == want.text and text == again, ("%s, not %q but %q"):format(tostring(why), want.text, tostring(text)))
        local values, refusal = llm.fields("a text for the model", { "title", "body" }, cfg, { max_tokens = 20 })
        check("nonsense is no summary: the limit is named", values == nil and refusal:find("20 tokens", 1, true) ~= nil, refusal)
        llm.release()
        NAT.N.exact(true)
    end
    script(q(dir) .. " " .. q(dir .. "/again.safetensors"))
    check("the same input, the same bytes", H.slurp(dir .. "/again.safetensors") == H.slurp(dir .. "/out.safetensors"))
    for _, args in ipairs({ "", q(dir), "--help x" }) do
        out, code = script(args)
        check(("called with %q: how it is used, exit 2"):format(args:gsub(dir, "DIR")), code == 2 and out:find("usage:", 1, true) ~= nil, out)
    end
    assert(os.remove(dir .. "/tokenizer.json"))
    out, code = script(q(dir) .. " " .. q(dir .. "/none.safetensors"))
    check("a file missing: named, exit 1, nothing written", code == 1 and out:find("tokenizer.json", 1, true) ~= nil
        and not util.exists(dir .. "/none.safetensors"), out)
end)

T.finish()
