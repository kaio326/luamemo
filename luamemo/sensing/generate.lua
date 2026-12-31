-- luamemo.sensing.generate  (Phase 9 — in-process generation for "dreams" extraction)
--
-- The llama.cpp side of the language model: a .gguf on the GGUF shim. Its callers go through luamemo.llm, which picks
-- between this and luamemo's own engine (luamemo.llm_nn) by what MEMO_GEN_MODEL names.
--
-- A general complete(prompt) primitive via LuaJIT FFI over the SAME gguf_shim.so
-- (llama.cpp) used by the embedder — an instruct GGUF (e.g. gemma-4-E4B-it; Gemma 1–3 work too)
-- loaded ON-DEMAND (cached, not resident during normal embedding). Greedy /
-- deterministic. Without a model or the shim it is unavailable and the sensing
-- pipeline degrades to heuristics-only. The chat formats themselves (the markers, the defang rule, what a template
-- writes unasked) are luamemo.chat's: this module finds the model's template and asks chat what it says.
--
-- Config (cfg or env): gen_model / MEMO_GEN_MODEL (instruct .gguf, required);
--   gen_n_ctx / MEMO_GEN_NCTX (4096); gguf_shim_path / MEMO_GGUF_SHIM;
--   gen_markup / MEMO_GEN_MARKUP (the chat format: unset = read from the model's template, see M.markup);
--   gen_n_gpu / MEMO_GEN_NGL (0 = CPU, N = offload N layers, -1 = all — requires a
--   CUDA-built libllama; harmless no-op on a CPU-only build).

local ffi = require("luamemo.native.loader").ffi
local chat = require("luamemo.chat")

local M = {}

-- Only the generation symbols (the embedder's lmembed_* may already be cdef'd
-- by gguf_ffi.lua; re-declaring identical names would error — these are distinct).
pcall(ffi.cdef, [[
    void * lmgen_load(const char * path, int n_ctx, int n_gpu_layers);
    int    lmgen_complete(void * handle, const char * prompt, char * out, int max_out, int max_tokens);
    void   lmgen_free(void * handle);
]])
-- (apart: a shim built before these symbols still loads; asking for one is what fails, and markup() /
-- template_of() catch that)
pcall(ffi.cdef, "const char * lmgen_chat_template(void * handle);")
pcall(ffi.cdef, "int lmgen_template_of(const char * path, char * out, int max_out);")
pcall(ffi.cdef, [[
    int  lmgen_complete2(void * handle, const char * prompt, char * out, int max_out, int max_tokens,
                         double deadline_epoch, int * stopped);
    void lmgen_set_threads(void * handle, int n, int n_batch);
]])

local ffishim = require("luamemo.embedders.native.ffi_shim")
local llm = require("luamemo.llm")   -- (the one place the model, its context and its time limit are read)

local function env(name)
    local v = os.getenv("MEMO_GEN_" .. name)
    if v and v ~= "" then return v end
    return nil
end

-- MEMO_GEN_MARKUP (cfg.gen_markup, else the environment): the name, nil when unset, or nil and why.
local function markup_setting(cfg)
    local v = cfg and cfg.gen_markup
    if v == nil or v == "" then v = env("MARKUP") end
    if v == nil then return nil end
    if not chat.known(v) then
        return nil, ("MEMO_GEN_MARKUP=%s is not a chat format luamemo writes (%s)"):format(v, chat.NAMES)
    end
    return v
end

local _handle, _outbuf
local OUTCAP = 8192

local function ensure(cfg, lib)   -- (lib: the shim, when the caller has it already)
    if _handle then return _handle end
    lib = lib or ffishim.load(cfg)
    local model = llm.model(cfg)
    if not model then error("gen model required (cfg.gen_model or MEMO_GEN_MODEL)") end
    -- GPU offload: 0 = CPU (default), N = N layers, -1 = all. A CUDA-built
    -- libllama + a 4B model here is the "good extraction" path; no-op on CPU builds.
    local n_gpu = tonumber((cfg and cfg.gen_n_gpu) or env("NGL")) or 0
    local h = lib.lmgen_load(model, llm.n_ctx(cfg), n_gpu)
    if h == nil then error("failed to load gen model: " .. model) end
    ffishim.set_threads(lib, "lmgen_set_threads", h, cfg)
    _handle = h
    _outbuf = ffi.new("char[?]", OUTCAP)
    return _handle
end

--- Why in-process generation can't be used right now, and what to do → text | nil (the shim and the model are there).
function M.problem(cfg)
    local m = llm.model(cfg)
    if not m then return "no language model (MEMO_GEN_MODEL unset)" end
    if not require("luamemo.util").exists(m) then return "there is no file " .. m end
    return ffishim.missing(cfg)
end

function M.available(cfg) return M.problem(cfg) == nil end

--- Load the shim and model once (cached in _handle) -> true | nil, err.
function M.load(cfg)
    local ok, err = pcall(ensure, cfg)
    if not ok then return nil, "generate: " .. tostring(err) end
    return true
end

local has = ffishim.has

--- complete(prompt, cfg, opts) -> string | nil, err, stopped. Greedy/deterministic. opts.max_tokens (cfg.max_tokens,
--- 256); opts.deadline: an os.time() the generation stops at — between tokens, and inside the prompt's own
--- computation — giving nil, llm.STOPPED, true: a fragment is never an answer (memo maintain --max-seconds). A shim
--- built before lmgen_complete2 can't stop inside a generation: it runs to the end, as before.
function M.complete(prompt, cfg, opts)
    local deadline = tonumber(opts and opts.deadline)
    -- (a time box already over: nothing to start — not even the model's load, gigabytes for an answer cut at once)
    if llm.over(opts) then return nil, llm.STOPPED, true end
    local ok, res, stopped = pcall(function()
        local lib = ffishim.load(cfg)
        local h   = ensure(cfg, lib)
        local max_tokens = tonumber(opts and opts.max_tokens) or tonumber(cfg and cfg.max_tokens) or 256
        local n, cut
        if deadline and has(lib, "lmgen_complete2") then
            local flag = ffi.new("int[1]")
            n = lib.lmgen_complete2(h, prompt or "", _outbuf, OUTCAP, max_tokens, deadline, flag)
            cut = flag[0] == 1
        else
            n = lib.lmgen_complete(h, prompt or "", _outbuf, OUTCAP, max_tokens)
        end
        if n < 0 then error("generation failed") end
        if cut then return nil, true end
        return ffi.string(_outbuf, n)
    end)
    if not ok then return nil, "generate: " .. tostring(res) end
    if stopped then return nil, llm.STOPPED, true end
    return res
end

-- A shim built before lmgen_chat_template (luamemo 0.5.2) can't say which format the model was trained on. luamemo
-- wrote Gemma 1–3's markers before it could read the template, so that is what such a shim keeps getting.
local ASSUMED = "assumed: this GGUF runtime can't read a chat template — memo gguf install, or rebuild it (gguf/build.sh)"

-- ── which format: one answer, { name, how, defaults } | { refused, mark } ────────────────────────────────────────
-- A format: name; how — where it came from, as memo doctor prints it; defaults — what the template writes unasked
-- (chat.wrap's: its default system turn, its answer's opening), nil when none; mark "assumed" for the old shim's
-- answer. No format: refused — why (markup caches it too); mark "unchecked" for a shim that can't read a template
-- before a load (format only). from_setting and chat.of_template build the answers, template_of_file and
-- template_of_loaded read the template; the two fixed ones are here.
local ASSUMED_ANSWER = { name = "gemma", how = ASSUMED, mark = "assumed" }
local UNCHECKED_ANSWER = { refused = "not checked: this GGUF runtime reads the template only when the model loads — "
    .. "memo gguf install, or rebuild it (gguf/build.sh)", mark = "unchecked" }

-- MEMO_GEN_MARKUP, when set → the answer | nil, why (a value luamemo doesn't write) | nil (unset). The setting reads no
-- template, so no default comes with it.
local function from_setting(cfg)
    local set, serr = markup_setting(cfg)
    if serr then return nil, serr end
    if set then return { name = set, how = "MEMO_GEN_MARKUP" } end
end

local TEMPLATE_CAP = 65536   -- bytes; a longer template is read again into a buffer of its size

-- The template of the model file, read without its weights (lmgen_template_of: the GGUF header alone) → text | nil, why.
local function template_of_file(lib, model)
    local cap = TEMPLATE_CAP
    for _ = 1, 2 do
        local buf = ffi.new("char[?]", cap)
        local n = lib.lmgen_template_of(model, buf, cap)
        if n < 0 then return nil, "can't read " .. model end
        if n < cap then return ffi.string(buf, n) end
        cap = n + 1
    end
    return nil, "the chat template of " .. model .. " changed size while it was read"
end

-- The template of the model as loaded (this loads it) → text | false (a shim without lmgen_chat_template).
local function template_of_loaded(lib, cfg)
    local h = ensure(cfg, lib)
    if not has(lib, "lmgen_chat_template") then return false end
    local p = lib.lmgen_chat_template(h)
    return p ~= nil and ffi.string(p) or ""
end

-- (one answer per model file and process: llm.chat asks before every generation)
local _formats = {}

--- The chat format to write the model's turns in → name, how, defaults | nil, err. MEMO_GEN_MARKUP when set; else the
--- format of the chat template the model ships — read from the file, without its weights, when the runtime can
--- (so a model luamemo can't prompt is refused before gigabytes are loaded for nothing), else from the loaded model;
--- no template, or one in a format luamemo can't write, is an error that names MEMO_GEN_MARKUP. `how` says where the
--- answer came from; `defaults` is what the template writes unasked, for chat.wrap — `system`, its default system
--- turn (chat.system_of_template), and `opening`, how it opens the answer (chat.opening_of_template) — or nil (always
--- with the setting, which reads no template).
function M.markup(cfg)
    local f, ferr = from_setting(cfg)
    if ferr then return nil, ferr end
    if not f then
        local model = llm.model(cfg) or ""
        f = _formats[model]
        if not f then
            local ok, tmpl, terr = pcall(function()
                local lib = ffishim.load(cfg)
                if not _handle and has(lib, "lmgen_template_of") then return template_of_file(lib, model) end
                return template_of_loaded(lib, cfg)
            end)
            if not ok then return nil, "generate: " .. tostring(tmpl) end
            if tmpl == nil then return nil, "generate: " .. tostring(terr) end
            if tmpl == false then f = ASSUMED_ANSWER
            else
                local why
                f, why = chat.of_template(tmpl)
                f = f or { refused = why }   -- (a refusal is an answer too: not read again at every call)
            end
            _formats[model] = f
        end
    end
    if f.refused then return nil, f.refused end
    return f.name, f.how, f.defaults
end

--- `text` as a prompt for the model of `cfg`, in its own format (M.markup, then chat.wrap) → prompt, name, how |
--- nil, err. Called by luamemo.llm (prompt, chat) for a .gguf; everything else that prompts the model calls those.
function M.prompt(text, cfg)
    local name, how, defaults = M.markup(cfg)
    if not name then return nil, how end
    return chat.wrap(text, name, defaults), name, how
end

--- Like M.markup, but never loading the model's weights (memo doctor): → name, how | nil, why, and a third value for
--- the two answers that are not a plain yes or no: "assumed" (an old shim: gemma, as M.markup gives it) and
--- "unchecked" (nil: a shim without lmgen_template_of can't check before a load).
function M.format(cfg)
    local f, ferr = from_setting(cfg)
    if ferr then return nil, ferr end
    if f then return f.name, f.how end
    local model = llm.model(cfg)
    if not model then return nil, "no language model (MEMO_GEN_MODEL unset)" end
    local ok, tmpl, terr = pcall(function()
        local lib = ffishim.load(cfg)
        if has(lib, "lmgen_template_of") then return template_of_file(lib, model) end
        return false, has(lib, "lmgen_chat_template")
    end)
    if not ok then return nil, tostring(tmpl) end
    if tmpl == nil then return nil, terr end
    if tmpl == false then f = terr and UNCHECKED_ANSWER or ASSUMED_ANSWER
    else
        local why
        f, why = chat.of_template(tmpl)
        if not f then return nil, why end
    end
    if f.refused then return nil, f.refused, f.mark end
    return f.name, f.how, f.mark
end

function M.reset()
    if _handle then pcall(function() ffishim.load().lmgen_free(_handle) end) end
    _handle, _outbuf, _formats = nil, nil, {}
end

return M
