-- luamemo.embedders.static — a Model2Vec static embedder (potion) in pure Lua (plan Phase 5.3): each token has a row in
-- one table of vectors; a text's vector is the mean of its tokens' rows, L2-normalised. No native code, no network:
-- the tokenizer is luamemo.nn.wordpiece, the table is read through luamemo.nn.safetensors (a read-only mapping —
-- a row costs memory only once it is read).
--
--   local model, err = static.load(dir, opts)  → a model | nil, why
--       dir: a Model2Vec folder — model.safetensors (an F32 or F16 "embeddings" tensor, one row per token id; or
--       luamemo's 8-bit form: an I8 "embeddings" table and "scales", one F32 per row, a value being byte × scale),
--       tokenizer.json (BERT's uncased WordPiece, what luamemo.nn.wordpiece reads) or, read first when there,
--       tokenizer.wordpiece (its compact form: the listed models carry it), config.json (optional: "normalize")
--       opts.max_tokens: how many tokens of a text count (default MAX_TOKENS = 512, as Model2Vec's encode; 0 = all)
--   model:embed(text) → { number, … } (model.dim of them), cut (more tokens than max_tokens) | nil, why (a row the
--       text uses holds a value that is not a finite number: a damaged or hostile file)
--   model.dim, model.vocab_size, model.max_tokens, model.dtype ("F32" | "F16" | "I8")          model:close()
--
-- As luamemo's embedder (MEMO_EMBEDDER=static, the model MEMO_STATIC_MODEL — plan Phase 5.4), the interface
-- luamemo.embed calls: static.embed(text, cfg) → vec, nil, truncated; static.dim(cfg) → dim | nil, why;
-- static.reset(); static.selftest(cfg). static.locate(cfg) → dir, entry, spec | nil, why, spec: the folder the
-- setting names (a listed model installed, or a path), without loading it.
--
-- What it computes is what Model2Vec 0.12's encode computes (checked by eval/nn/static_check.lua against the
-- reference): the text's token ids without [CLS]/[SEP], the first max_tokens of them, [UNK] dropped AFTER that cut,
-- the mean of the remaining rows, L2-normalised when config.json says normalize (potion does). A text with no known
-- token gives the zero vector — never a NaN. A model with a per-token "weights" tensor is refused: none of the
-- models luamemo names has one, and an untested formula would be a guess.
--
-- Every value is looked at as bits each time a text uses its row, and the number made from the bits read
-- (luamemo.native.floats says why): a row holding a NaN or an infinity makes that embed fail, even when the file was
-- rewritten after an earlier embed read the row (the mapping shows the file's pages as they are now). Not the whole
-- table at load: that read 1.1 s and all 129 MB of potion-32M. Each form's reading is picked once, at load (FORMS):
--   F32  each value's bits, then the float from those bits
--   F16  each half widened exactly through floats.f16_table (luamemo's own memory): no float is read from the file at
--        all. Half the file of F32 (plan 6.9: potion-base-8M's vectors from F16 and F32 differ by at most 3·10⁻⁸ in
--        cosine), a little slower an embed (one table read more per value)
--   I8   whole numbers, safe to read as they are, times the row's scale: its bits, then the float from those bits. A
--        quarter of F32's file (plan 6.9: potion-base-8M within 8·10⁻⁵ in cosine, the same golden-set results)

local ffi = require("luamemo.native.loader").ffi
local floats = require("luamemo.native.floats")
local util = require("luamemo.util")
local safetensors = require("luamemo.nn.safetensors")
local wordpiece = require("luamemo.nn.wordpiece")

local M = {}

M.MAX_TOKENS = 512

local Model = {}
Model.__index = Model

local band, from_bits = require("bit").band, floats.from_bits

-- The table's forms, the one list of what load accepts. views(t, s): the views an embed reads, from the "embeddings"
-- tensor t (and "scales" s, for I8). add(f, sum, id, dim): row `id` added into sum[1..dim] through those views f →
-- true | false (a value that is not a finite number).
local FORMS = {
    F32 = {
        views = function(t) return { bits = ffi.cast("const uint32_t *", t.ptr) } end,
        add = function(f, sum, id, dim)
            local bits, base = f.bits, id * dim - 1   -- (a whole offset, not a pointer made per token: that would allocate)
            for j = 1, dim do
                local u = bits[base + j]
                if band(u, 0x7f800000) == 0x7f800000 then return false end
                sum[j] = sum[j] + from_bits(u)
            end
            return true
        end,
    },
    F16 = {
        views = function(t) return { half = ffi.cast("const uint16_t *", t.ptr), wide = floats.f16_table() } end,
        add = function(f, sum, id, dim)
            local half, wide, base = f.half, f.wide, id * dim - 1
            for j = 1, dim do
                local h = half[base + j]
                if band(h, 0x7c00) == 0x7c00 then return false end
                sum[j] = sum[j] + wide[h]
            end
            return true
        end,
    },
    I8 = {
        views = function(t, s)
            return { q8 = ffi.cast("const int8_t *", t.ptr), scale_bits = ffi.cast("const uint32_t *", s.ptr) }
        end,
        add = function(f, sum, id, dim)
            local u = f.scale_bits[id]
            if band(u, 0x7f800000) == 0x7f800000 then return false end
            local s, q8, base = from_bits(u), f.q8, id * dim - 1
            for j = 1, dim do sum[j] = sum[j] + q8[base + j] * s end
            return true
        end,
    },
}

function Model:embed(text)
    local dim = self.dim
    -- (the tokenizer stops one token past the cut: what comes later never counts, and one more says there was more)
    local ids = self.tok:ids(text, self.max_tokens > 0 and self.max_tokens + 1 or nil)
    local n, cut = #ids, false
    if self.max_tokens > 0 and n > self.max_tokens then n, cut = self.max_tokens, true end
    local sum, used = {}, 0
    for j = 1, dim do sum[j] = 0 end
    local unk, add, form = self.tok.unk_id, self.add, self.form
    for i = 1, n do
        local id = ids[i]
        if id ~= unk then
            if not add(form, sum, id, dim) then
                return nil, ("static: the model's row for token %d holds a value that is not a finite number (a "
                    .. "damaged or hostile model file)"):format(id)
            end
            used = used + 1
        end
    end
    if used == 0 then return sum, cut end   -- (all zeros: nothing known in the text)
    local inv = 1 / used
    for j = 1, dim do sum[j] = sum[j] * inv end
    if self.normalize then
        local ss = 0
        for j = 1, dim do ss = ss + sum[j] * sum[j] end
        if ss > 0 then
            local s = 1 / math.sqrt(ss)
            for j = 1, dim do sum[j] = sum[j] * s end
        end
    end
    return sum, cut
end

function Model:close()
    if self.weights then self.weights:close(); self.weights = nil end
    self.form = nil
end

--- Load a Model2Vec folder → a model | nil, why.
function M.load(dir, opts)
    opts = opts or {}
    local max_tokens = opts.max_tokens == nil and M.MAX_TOKENS or tonumber(opts.max_tokens)
    if not max_tokens or max_tokens < 0 or max_tokens ~= math.floor(max_tokens) then
        return nil, "static: max_tokens must be a whole number ≥ 0 (0: all)"
    end
    local vocab_file = dir .. "/tokenizer.wordpiece"
    if not util.exists(vocab_file) then vocab_file = dir .. "/tokenizer.json" end
    local tok, terr = wordpiece.load(vocab_file)
    if not tok then return nil, "static: " .. tostring(terr) end
    local w, werr = safetensors.open(dir .. "/model.safetensors")
    if not w then return nil, "static: " .. tostring(werr) end
    local names, has_scales = w:names(), false
    for _, name in ipairs(names) do
        if name == "scales" then has_scales = true
        elseif name ~= "embeddings" then
            w:close()
            return nil, ("static: %s/model.safetensors holds a %q tensor (a per-token weighting luamemo does not "
                .. "implement); only \"embeddings\" is read (and \"scales\", for an I8 table)"):format(dir, name)
        end
    end
    local t, err = w:tensor("embeddings")
    if not t then w:close(); return nil, "static: " .. tostring(err or "no \"embeddings\" tensor") end
    if not FORMS[t.dtype] or #t.shape ~= 2 then
        w:close()
        return nil, ("static: \"embeddings\" is %s %s, not an F32, F16 or I8 table of rows"):format(t.dtype,
            table.concat(t.shape, "x"))
    end
    local nrows, dim = t.shape[1], t.shape[2]
    if dim < 1 then w:close(); return nil, "static: \"embeddings\" has rows of no width (shape " .. nrows .. "x0)" end
    -- (an I8 table is luamemo's 8-bit form: each row's values are whole numbers times its own scale)
    local s
    if t.dtype == "I8" then
        if not has_scales then
            w:close()
            return nil, "static: an I8 \"embeddings\" table needs its \"scales\" tensor (one F32 per row); there is none"
        end
        s = w:tensor("scales")
        if not s or s.dtype ~= "F32" or #s.shape ~= 1 or s.shape[1] ~= nrows then
            w:close()
            return nil, ("static: \"scales\" must be one F32 per row of \"embeddings\" (%d), not %s %s"):format(nrows,
                s and s.dtype or "?", s and table.concat(s.shape, "x") or "?")
        end
    elseif has_scales then
        w:close()
        return nil, ("static: a \"scales\" tensor goes with an I8 \"embeddings\" table, not an %s one"):format(t.dtype)
    end
    -- (every id the tokenizer can give must have a row: a vocabulary larger than the table would read past it)
    local max_id = -1
    for _, id in pairs(tok.vocab) do if id > max_id then max_id = id end end
    if max_id >= nrows then
        w:close()
        return nil, ("static: the tokenizer has ids up to %d but the table has %d rows"):format(max_id, nrows)
    end
    local model_config = util.read_json(dir .. "/config.json") or {}   -- (the model folder's own, not luamemo's settings)
    local form = FORMS[t.dtype]
    local m = { tok = tok, weights = w, dim = dim, vocab_size = nrows, dtype = t.dtype, add = form.add,
        form = form.views(t, s), max_tokens = max_tokens, normalize = model_config.normalize == true }
    return setmetatable(m, Model)
end

-- ── As luamemo's embedder (MEMO_EMBEDDER=static) ─────────────────────────────────────────────────────────────
-- The model is MEMO_STATIC_MODEL (settings.static_model): a name luamemo lists, installed by memo model install,
-- or a Model2Vec folder's path. It is found and loaded once per setting and kept for the process (an embed costs no
-- file system call); another setting named later replaces it. A reinstall renames a new folder into place, so the
-- loaded model keeps its own (mapped) files until the process starts again.

local _model, _spec

--- Where the static embedder's model is for `cfg` → its folder, the listed entry (nil for a folder's path), the
--- setting's value | nil, why, the setting's value (nil when unset: there is no default model). The one rule
--- calibrate, doctor, memo model, memo eval and the runners use.
function M.locate(cfg)
    local spec = require("luamemo.settings").static_model(cfg)
    if not spec then
        return nil, "MEMO_STATIC_MODEL is not set — memo calibrate picks the model for this machine (or memo config "
            .. "set MEMO_STATIC_MODEL NAME; listed: " .. require("luamemo.models").names("static") .. ")"
    end
    local dir, entry_or_why = require("luamemo.models").resolve(spec, "static")
    if not dir then return nil, tostring(entry_or_why), spec end
    return dir, entry_or_why, spec
end

local function current(cfg)
    local spec = require("luamemo.settings").static_model(cfg)
    if _model and _spec == spec then return _model end
    local dir, why = M.locate(cfg)
    if not dir then return nil, "static: " .. why end
    M.reset()
    local m, lerr = M.load(dir)
    if not m then return nil, lerr end
    _model, _spec = m, spec
    return m
end

--- Embed text → a vector (L2-normalised; all zeros when no token is known), nil, truncated (the text had more
--- tokens than the model reads: only its first max_tokens count) | nil, err.
function M.embed(text, cfg)
    local m, err = current(cfg)
    if not m then return nil, err end
    local vec, cut = m:embed(text or "")
    if not vec then return nil, cut end
    return vec, nil, cut
end

--- The configured model's vector size (loads it) → dim | nil, why.
function M.dim(cfg)
    local m, err = current(cfg)
    if not m then return nil, err end
    return m.dim
end

function M.reset()
    if _model then _model:close() end
    _model, _spec = nil, nil
end

function M.selftest(cfg)
    local v, err = M.embed("the quick brown fox", cfg)
    return (type(v) == "table" and #v > 0), err
end

return M
