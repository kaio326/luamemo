-- luamemo.embedders.static — a Model2Vec static embedder (potion) in pure Lua (plan Phase 5.3): each token has a row in
-- one table of vectors; a text's vector is the mean of its tokens' rows, L2-normalised. No native code, no network:
-- the tokenizer is luamemo.nn.wordpiece, the table is read through luamemo.nn.safetensors (a read-only mapping —
-- a row costs memory only once it is read).
--
--   local model, err = static.load(dir, opts)  → a model | nil, why
--       dir: a Model2Vec folder — model.safetensors (an F32 "embeddings" tensor, one row per token id), tokenizer.json
--       (BERT's uncased WordPiece, what luamemo.nn.wordpiece reads), config.json (optional: "normalize")
--       opts.max_tokens: how many tokens of a text count (default MAX_TOKENS = 512, as Model2Vec's encode; 0 = all)
--   model:embed(text) → { number, … } (model.dim of them), cut (more tokens than max_tokens)
--   model.dim, model.vocab_size, model.max_tokens          model:close()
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

local ffi = require("luamemo.native.loader").ffi
local util = require("luamemo.util")
local safetensors = require("luamemo.nn.safetensors")
local wordpiece = require("luamemo.nn.wordpiece")

local M = {}

M.MAX_TOKENS = 512

local Model = {}
Model.__index = Model

function Model:embed(text)
    local dim, rows = self.dim, self.rows
    -- (the tokenizer stops one token past the cut: what comes later never counts, and one more says there was more)
    local ids = self.tok:ids(text, self.max_tokens > 0 and self.max_tokens + 1 or nil)
    local n, cut = #ids, false
    if self.max_tokens > 0 and n > self.max_tokens then n, cut = self.max_tokens, true end
    local sum, used = {}, 0
    for j = 1, dim do sum[j] = 0 end
    local unk = self.tok.unk_id
    for i = 1, n do
        local id = ids[i]
        if id ~= unk then
            local base = id * dim - 1   -- (a whole offset, not a pointer made per token: that would allocate)
            for j = 1, dim do sum[j] = sum[j] + rows[base + j] end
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
    self.rows = nil
end

--- Load a Model2Vec folder → a model | nil, why.
function M.load(dir, opts)
    opts = opts or {}
    local max_tokens = opts.max_tokens == nil and M.MAX_TOKENS or tonumber(opts.max_tokens)
    if not max_tokens or max_tokens < 0 or max_tokens ~= math.floor(max_tokens) then
        return nil, "static: max_tokens must be a whole number ≥ 0 (0: all)"
    end
    local tok, terr = wordpiece.load(dir .. "/tokenizer.json")
    if not tok then return nil, "static: " .. tostring(terr) end
    local w, werr = safetensors.open(dir .. "/model.safetensors")
    if not w then return nil, "static: " .. tostring(werr) end
    local names = w:names()
    for _, name in ipairs(names) do
        if name ~= "embeddings" then
            w:close()
            return nil, ("static: %s/model.safetensors holds a %q tensor (a per-token weighting luamemo does not "
                .. "implement); only \"embeddings\" is read"):format(dir, name)
        end
    end
    local t, err = w:tensor("embeddings")
    if not t then w:close(); return nil, "static: " .. tostring(err or "no \"embeddings\" tensor") end
    if t.dtype ~= "F32" or #t.shape ~= 2 then
        w:close()
        return nil, ("static: \"embeddings\" is %s %s, not an F32 table of rows"):format(t.dtype, table.concat(t.shape, "x"))
    end
    local nrows, dim = t.shape[1], t.shape[2]
    if dim < 1 then w:close(); return nil, "static: \"embeddings\" has rows of no width (shape " .. nrows .. "x0)" end
    -- (every id the tokenizer can give must have a row: a vocabulary larger than the table would read past it)
    local max_id = -1
    for _, id in pairs(tok.vocab) do if id > max_id then max_id = id end end
    if max_id >= nrows then
        w:close()
        return nil, ("static: the tokenizer has ids up to %d but the table has %d rows"):format(max_id, nrows)
    end
    local model_config = util.read_json(dir .. "/config.json") or {}   -- (the model folder's own, not luamemo's settings)
    return setmetatable({ tok = tok, weights = w, rows = ffi.cast("const float *", t.ptr), dim = dim,
        vocab_size = nrows, max_tokens = max_tokens, normalize = model_config.normalize == true }, Model)
end

-- ── As luamemo's embedder (MEMO_EMBEDDER=static) ─────────────────────────────────────────────────────────────
-- The model is MEMO_STATIC_MODEL (settings.static_model): a name luamemo lists, installed by memo model install,
-- or a Model2Vec folder's path. It is found and loaded once per setting and kept for the process (an embed costs no
-- file system call); another setting named later replaces it. A reinstall renames a new folder into place, so the
-- loaded model keeps its own (mapped) files until the process starts again.

local _model, _spec

--- Where the static embedder's model is for `cfg` → its folder, the listed entry (nil for a folder's path), the
--- setting's value | nil, why, the setting's value. The one rule calibrate, doctor, memo model, memo eval and the
--- runners use.
function M.locate(cfg)
    local spec = require("luamemo.settings").static_model(cfg)
    local dir, entry_or_why = require("luamemo.models").resolve(spec)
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
