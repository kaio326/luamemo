-- luamemo.embedders.gguf_ffi  (Phase 7 — in-process embedder, the durability play)
--
-- Embeds text IN-PROCESS via LuaJIT FFI over gguf_shim.so (llama.cpp + ANY
-- llama.cpp-compatible GGUF embedding model) — no HTTP, no sidecar, no vendor
-- API. The recommended default model is EmbeddingGemma 2 (the 300M model before
-- it still works), but it is fully swappable: point embedder_model at any
-- open-weights GGUF embedding model as more capable ones appear. Achieves
-- "win 1" (drop the embedder service) and hosts fast inline learning ("win 2").
--
-- Config (cfg or env; MEMO_GEMMA_* accepted as back-compat aliases):
--   embedder_model / MEMO_GGUF_MODEL   path to the .gguf  (required)
--   gguf_shim_path / MEMO_GGUF_SHIM    path to gguf_shim.so (default: <data dir>/native/gguf_shim.so)
--   embed_dim                          Matryoshka truncation dim (<= model dim; renormalised)
--   gguf_n_ctx / MEMO_GGUF_NCTX        context length (unset: the model's trained length, at most 8192)

local ffi     = require("luamemo.native.loader").ffi
local floats  = require("luamemo.native.floats")
local ffishim = require("luamemo.embedders.native.ffi_shim")

local M = {}

ffi.cdef [[
    void * lmembed_load(const char * path, int n_ctx, int n_gpu_layers);
    int    lmembed_dim(void * handle);
    int    lmembed_embed(void * handle, const char * text, float * out, int max_dim);
    void   lmembed_free(void * handle);
]]
pcall(ffi.cdef, "void lmembed_set_threads(void * handle, int n, int n_batch);")   -- (a newer shim's; ffi_shim.set_threads checks)

local function env(name)  -- MEMO_GGUF_<name>, falling back to MEMO_GEMMA_<name>
    local v = os.getenv("MEMO_GGUF_" .. name)
    if v and v ~= "" then return v end
    v = os.getenv("MEMO_GEMMA_" .. name)
    if v and v ~= "" then return v end
    return nil
end

local _handle, _dim, _outbuf, _bits

local function ensure_handle(cfg)
    if _handle then return _handle end
    local lib = ffishim.load(cfg)
    local model = require("luamemo.settings").gguf_model(cfg)
    if not model or model == "" then
        error("gguf_ffi: model path required (cfg.embedder_model or MEMO_GGUF_MODEL)")
    end
    -- 0: the context the model was trained with, at most 8192 (the shim reads it)
    local n_ctx = tonumber((cfg and cfg.gguf_n_ctx) or env("NCTX")) or 0
    -- GPU offload for the embedder: 0 = CPU (default), N = N layers, -1 = all.
    -- No-op on a CPU-only libllama; MEMO_GGUF_NGL activates it after a CUDA build.
    local n_gpu = tonumber((cfg and cfg.gguf_n_gpu) or env("NGL")) or 0
    local h = lib.lmembed_load(model, n_ctx, n_gpu)
    if h == nil then
        error("gguf_ffi: failed to load model: " .. model .. " (a missing or damaged file — or a model newer than "
            .. "the runtime's llama.cpp: EmbeddingGemma 2 needs b11829 or newer; memo gguf install, or rebuild)")
    end
    ffishim.set_threads(lib, "lmembed_set_threads", h, cfg)
    _handle = h
    _dim    = lib.lmembed_dim(h)
    _outbuf = ffi.new("float[?]", _dim)
    _bits   = ffi.cast("const uint32_t *", _outbuf)   -- (_outbuf keeps the memory alive)
    return _handle
end

--- Embed text -> Lua array of floats (L2-normalised), nil, truncated — true when
--- the text was longer than the context and only its start was embedded.
--- Returns nil, err on failure.
function M.embed(text, cfg)
    local truncated = false
    local ok, res = pcall(function()
        local lib = ffishim.load(cfg)
        local h   = ensure_handle(cfg)
        local n   = lib.lmembed_embed(h, text or "", _outbuf, _dim)
        if n < 0 then   -- (what else an older shim can't do is no reason for a failure)
            local too_old = ffishim.too_old(lib, "lmembed_last_truncated")
            error("embed failed" .. (too_old and " — " .. too_old or ""))
        end
        -- (looked at as bits before a value becomes a Lua number: a model whose weights are crafted NaNs gives NaNs
        -- that LuaJIT would read as values of other types — luamemo.native.floats)
        if floats.first_nonfinite(_bits, 0, _dim) then
            error("the model gave a value that is not a finite number (a damaged or hostile model file)")
        end
        -- (a shim built before lmembed_last_truncated existed can't tell)
        pcall(function() truncated = lib.lmembed_last_truncated(h) == 1 end)

        local want = tonumber(cfg and cfg.embed_dim) or _dim
        if want > _dim then want = _dim end
        local out = {}
        if want < _dim then
            -- Matryoshka: truncate to `want` dims, then re-normalise.
            local ss = 0
            for i = 0, want - 1 do local v = _outbuf[i]; out[i + 1] = v; ss = ss + v * v end
            if ss > 0 then local inv = 1 / math.sqrt(ss); for i = 1, want do out[i] = out[i] * inv end end
        else
            for i = 0, _dim - 1 do out[i + 1] = _outbuf[i] end
        end
        return out
    end)
    if not ok then return nil, "gguf_ffi: " .. tostring(res) end
    return res, nil, truncated
end

--- Native embedding dim of the loaded model (loads it if needed).
function M.dim(cfg)
    local ok = pcall(ensure_handle, cfg); if not ok then return nil end
    return _dim
end

function M.reset()
    if _handle then pcall(function() ffishim.load().lmembed_free(_handle) end) end
    _handle, _dim, _outbuf, _bits = nil, nil, nil, nil
end

function M.selftest(cfg)
    local v, err = M.embed("the quick brown fox", cfg)
    return (type(v) == "table" and #v > 0), err
end

return M
