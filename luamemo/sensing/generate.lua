-- luamemo.sensing.generate  (Phase 9 — in-process generation for "dreams" extraction)
--
-- A general complete(prompt) primitive via LuaJIT FFI over the SAME gguf_shim.so
-- (llama.cpp) used by the embedder — an instruct GGUF (e.g. gemma-4-E4B-it; Gemma 1–3 work too)
-- loaded ON-DEMAND (cached, not resident during normal embedding). Greedy /
-- deterministic. Without a model or the shim it is unavailable and the sensing
-- pipeline degrades to heuristics-only.
--
-- Config (cfg or env): gen_model / MEMO_GEN_MODEL (instruct .gguf, required);
--   gen_n_ctx / MEMO_GEN_NCTX (4096); gguf_shim_path / MEMO_GGUF_SHIM;
--   gen_n_gpu / MEMO_GEN_NGL (0 = CPU, N = offload N layers, -1 = all — requires a
--   CUDA-built libllama; harmless no-op on a CPU-only build).

local ffi = require("luamemo.native.loader").ffi

local M = {}

-- Only the generation symbols (the embedder's lmembed_* may already be cdef'd
-- by gguf_ffi.lua; re-declaring identical names would error — these are distinct).
pcall(ffi.cdef, [[
    void * lmgen_load(const char * path, int n_ctx, int n_gpu_layers);
    int    lmgen_complete(void * handle, const char * prompt, char * out, int max_out, int max_tokens);
    void   lmgen_free(void * handle);
]])
-- (apart: a shim built before this symbol still loads; asking for it is what fails, and markup() catches that)
pcall(ffi.cdef, "const char * lmgen_chat_template(void * handle);")

local ffishim = require("luamemo.embedders.native.ffi_shim")

local function env(name)
    local v = os.getenv("MEMO_GEN_" .. name)
    if v and v ~= "" then return v end
    return nil
end

local function model_path(cfg)
    return require("luamemo.llm").model(cfg)   -- (luamemo.llm: the one place the model is named)
end

--- `text` as a user turn in the model's own markup (`markup`: M.markup(cfg) — "gemma4", Gemma 4's `<|turn>` turns, or
--- "gemma", Gemma 1–3's `<start_of_turn>`), ready for M.complete. The shim tokenizes with special tokens parsed, so
--- a control marker inside `text` (a stored memory, a user's turn) would be read as one and could close the turn and
--- write the model's own: every `<…>` tag-looking token in it is defanged first (`< …>`; a token has no space in
--- it, so `<|"|>` is one and `<a href="…">` is not), and a NUL is dropped (the prompt is a C string: it would end there,
--- cutting off the closing markup).
function M.wrap(text, markup)
    local body = (tostring(text):gsub("%z", ""):gsub("<([^<>%s]+>)", "< %1"))
    if markup == "gemma4" then return "<|turn>user\n" .. body .. "<turn|>\n<|turn>model\n" end
    return "<start_of_turn>user\n" .. body .. "<end_of_turn>\n<start_of_turn>model\n"
end

local _handle, _outbuf
local OUTCAP = 8192

local function ensure(cfg)
    if _handle then return _handle end
    local lib   = ffishim.load(cfg)
    local model = model_path(cfg)
    if not model or model == "" then error("gen model required (cfg.gen_model or MEMO_GEN_MODEL)") end
    local n_ctx = tonumber((cfg and cfg.gen_n_ctx) or env("NCTX")) or 4096
    -- GPU offload: 0 = CPU (default), N = N layers, -1 = all. A CUDA-built
    -- libllama + a 4B model here is the "good extraction" path; no-op on CPU builds.
    local n_gpu = tonumber((cfg and cfg.gen_n_gpu) or env("NGL")) or 0
    local h = lib.lmgen_load(model, n_ctx, n_gpu)
    if h == nil then error("failed to load gen model: " .. model) end
    _handle = h
    _outbuf = ffi.new("char[?]", OUTCAP)
    return _handle
end

--- Is in-process generation usable right now? (shim + model both present.)
function M.available(cfg)
    local m = model_path(cfg)
    return (m ~= nil and m ~= "") and not ffishim.missing(cfg) and require("luamemo.util").exists(m)
end

--- Load the shim and model once (cached in _handle) -> true | nil, err.
function M.load(cfg)
    local ok, err = pcall(ensure, cfg)
    if not ok then return nil, "generate: " .. tostring(err) end
    return true
end

--- complete(prompt, cfg, opts) -> string | nil, err. Greedy/deterministic. opts.max_tokens (cfg.max_tokens, 256).
function M.complete(prompt, cfg, opts)
    local ok, res = pcall(function()
        local lib = ffishim.load(cfg)
        local h   = ensure(cfg)
        local max_tokens = tonumber(opts and opts.max_tokens) or tonumber(cfg and cfg.max_tokens) or 256
        local n = lib.lmgen_complete(h, prompt or "", _outbuf, OUTCAP, max_tokens)
        if n < 0 then error("generation failed") end
        return ffi.string(_outbuf, n)
    end)
    if not ok then return nil, "generate: " .. tostring(res) end
    return res
end

--- The turn markup of the model's own chat template: "gemma4" (`<|turn>user … <turn|>`) or
--- "gemma" (`<start_of_turn>`, Gemma 1–3 — also when the template can't be read: a
--- shim built before lmgen_chat_template, or a model without one).
function M.markup(cfg)
    local ok, tmpl = pcall(function()
        local lib = ffishim.load(cfg)
        local p = lib.lmgen_chat_template(ensure(cfg))
        return p ~= nil and ffi.string(p) or ""
    end)
    if ok and tmpl:find("<|turn>", 1, true) then return "gemma4" end
    return "gemma"
end

function M.reset()
    if _handle then pcall(function() ffishim.load().lmgen_free(_handle) end) end
    _handle, _outbuf = nil, nil
end

return M
