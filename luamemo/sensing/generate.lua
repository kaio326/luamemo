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
--   gen_markup / MEMO_GEN_MARKUP (the chat format: unset = read from the model's template, see M.markup);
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

local function env(name)
    local v = os.getenv("MEMO_GEN_" .. name)
    if v and v ~= "" then return v end
    return nil
end

local function model_path(cfg)
    return require("luamemo.llm").model(cfg)   -- (luamemo.llm: the one place the model is named)
end

-- The chat formats luamemo can write, each as the text before and after a user's turn (the second ends by opening
-- the model's turn). `mark` is the marker that identifies the format in a model's chat template; the list is in the
-- order they are tried (Gemma 4's template is told apart first). `system` wraps a system turn, in the one format
-- whose templates insert a default one when none is given (SmolLM2's, Qwen 2.5's: see M.system_of_template).
local MARKUPS = {
    { name = "gemma4", mark = "<|turn>",         open = "<|turn>user\n",         close = "<turn|>\n<|turn>model\n" },
    { name = "gemma",  mark = "<start_of_turn>", open = "<start_of_turn>user\n", close = "<end_of_turn>\n<start_of_turn>model\n" },
    { name = "chatml", mark = "<|im_start|>",    open = "<|im_start|>user\n",    close = "<|im_end|>\n<|im_start|>assistant\n",
      system = { "<|im_start|>system\n", "<|im_end|>\n" } },
}
local BY_NAME = {}
for _, m in ipairs(MARKUPS) do BY_NAME[m.name] = m end

--- The format names, in the order they are tried ("gemma4", "gemma", "chatml").
function M.markups()
    local out = {}
    for i, m in ipairs(MARKUPS) do out[i] = m.name end
    return out
end

local NAMES = table.concat(M.markups(), ", ")
local UNKNOWN = "set MEMO_GEN_MARKUP (" .. NAMES .. ") to the format the model was trained on"

--- `text` as a user turn in the model's own format (`markup`: a name M.markup(cfg) answers — "gemma4", Gemma 4's
--- `<|turn>` turns; "gemma", Gemma 1–3's `<start_of_turn>`; "chatml", `<|im_start|>` turns), ready for M.complete.
--- An unknown name is an error: a guess sends the model markers it was never trained on, and it answers nonsense.
--- The shim tokenizes with special tokens parsed, so a control marker inside `text` (a stored memory, a user's turn)
--- would be read as one and could close the turn and write the model's own: every `<…>` tag-looking token in it is
--- defanged first (`< …>`; a token has no space in it, so `<|"|>` and `<|im_end|>` are ones and `<a href="…">` is
--- not), and a NUL is dropped (the prompt is a C string: it would end there, cutting off the closing markup).
--- `system` (optional, chatml only): a system turn first — the model's own default, M.system_of_template's text,
--- which holds no marker by construction.
function M.wrap(text, markup, system)
    local m = BY_NAME[markup]
    if not m then error("generate.wrap: unknown chat format " .. tostring(markup) .. " (" .. NAMES .. ")", 2) end
    if system and not m.system then error("generate.wrap: the " .. markup .. " format has no default system turn", 2) end
    local body = (tostring(text):gsub("%z", ""):gsub("<([^<>%s]+>)", "< %1"))
    local head = system and (m.system[1] .. system .. m.system[2]) or ""
    return head .. m.open .. body .. m.close
end

--- The format a chat template is written in: its name, or nil and why (no template, or one luamemo can't write).
function M.markup_of_template(tmpl)
    if type(tmpl) ~= "string" or tmpl == "" then return nil, "the model has no chat template: " .. UNKNOWN end
    for _, m in ipairs(MARKUPS) do
        if tmpl:find(m.mark, 1, true) then return m.name end
    end
    return nil, "the model's chat template is in a format luamemo can't write: " .. UNKNOWN
end

--- The system turn a ChatML template writes when it is given none (SmolLM2's "You are a helpful AI assistant named
--- SmolLM …", Qwen 2.5's "You are Qwen …") → its text | nil. The model only ever saw prompts that start with it, and
--- without it a small one loses the task (SmolLM2-360M summarized the instructions instead of the notes: 6 % of the
--- notes' facts kept against 33 % with it, plan Phase 3.1). Only a literal text counts — `<|im_start|>system`, a newline (or the
--- template's `\n` escape), then plain words up to `<|im_end|>`; one built from the messages is not a default.
function M.system_of_template(tmpl)
    if type(tmpl) ~= "string" then return nil end
    for _, nl in ipairs({ "\n", "\\n" }) do
        local s = tmpl:match("<|im_start|>system" .. nl:gsub("\\", "%%\\") .. "([^{}'\"<>+\\\n]+)<|im_end|>")
        s = s and s:match("^%s*(.-)%s*$")
        if s and s ~= "" then return s end
    end
end

-- MEMO_GEN_MARKUP (cfg.gen_markup, else the environment): the name, nil when unset, or nil and why.
local function markup_setting(cfg)
    local v = cfg and cfg.gen_markup
    if v == nil or v == "" then v = env("MARKUP") end
    if v == nil then return nil end
    if not BY_NAME[v] then return nil, ("MEMO_GEN_MARKUP=%s is not a chat format luamemo writes (%s)"):format(v, NAMES) end
    return v
end

local _handle, _outbuf
local OUTCAP = 8192

local function ensure(cfg, lib)   -- (lib: the shim, when the caller has it already)
    if _handle then return _handle end
    lib = lib or ffishim.load(cfg)
    local model = model_path(cfg)
    if not model or model == "" then error("gen model required (cfg.gen_model or MEMO_GEN_MODEL)") end
    local n_ctx = tonumber((cfg and cfg.gen_n_ctx) or env("NCTX")) or 4096
    -- GPU offload: 0 = CPU (default), N = N layers, -1 = all. A CUDA-built
    -- libllama + a 4B model here is the "good extraction" path; no-op on CPU builds.
    local n_gpu = tonumber((cfg and cfg.gen_n_gpu) or env("NGL")) or 0
    local h = lib.lmgen_load(model, n_ctx, n_gpu)
    if h == nil then error("failed to load gen model: " .. model) end
    ffishim.set_threads(lib, "lmgen_set_threads", h, cfg)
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

local has = ffishim.has

M.STOPPED = "generate: stopped at the time limit — the answer was cut short, and is not used"

--- complete(prompt, cfg, opts) -> string | nil, err, stopped. Greedy/deterministic. opts.max_tokens (cfg.max_tokens,
--- 256); opts.deadline: an os.time() the generation stops at — between tokens, and inside the prompt's own
--- computation — giving nil, M.STOPPED, true: a fragment is never an answer (memo maintain --max-seconds). A shim
--- built before lmgen_complete2 can't stop inside a generation: it runs to the end, as before.
function M.complete(prompt, cfg, opts)
    local deadline = tonumber(opts and opts.deadline)
    -- (a time box already over: nothing to start — not even the model's load, gigabytes for an answer cut at once)
    if deadline and os.time() >= deadline then return nil, M.STOPPED, true end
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
    if stopped then return nil, M.STOPPED, true end
    return res
end

-- A shim built before lmgen_chat_template (luamemo 0.5.2) can't say which format the model was trained on. luamemo
-- wrote Gemma 1–3's markers before it could read the template, so that is what such a shim keeps getting.
local ASSUMED = "assumed: this GGUF runtime can't read a chat template — memo gguf install, or rebuild it (gguf/build.sh)"

-- ── which format: one answer, { name, how, system } | { refused, mark } ──────────────────────────────────────────
-- A format: name; how — where it came from, as memo doctor prints it; system — the template's default system turn
-- (chatml only); mark "assumed" for the old shim's answer. No format: refused — why (markup caches it too); mark
-- "unchecked" for a shim that can't read a template before a load (format only). from_setting and from_template
-- build the answers, template_of_file and template_of_loaded read the template; the two fixed ones are here.
local ASSUMED_ANSWER = { name = "gemma", how = ASSUMED, mark = "assumed" }
local UNCHECKED_ANSWER = { refused = "not checked: this GGUF runtime reads the template only when the model loads — "
    .. "memo gguf install, or rebuild it (gguf/build.sh)", mark = "unchecked" }

-- MEMO_GEN_MARKUP, when set → the answer | nil, why (a value luamemo doesn't write) | nil (unset). The setting reads no
-- template, so no default system turn comes with it.
local function from_setting(cfg)
    local set, serr = markup_setting(cfg)
    if serr then return nil, serr end
    if set then return { name = set, how = "MEMO_GEN_MARKUP" } end
end

-- A template's text → the answer | nil, why (none, or a format luamemo can't write).
local function from_template(tmpl)
    local name, why = M.markup_of_template(tmpl)
    if not name then return nil, why end
    local system = BY_NAME[name].system and M.system_of_template(tmpl) or nil
    return { name = name, how = "the model's chat template" .. (system and ", with its default system turn" or ""),
             system = system }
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

--- The chat format to write the model's turns in → name, how, system | nil, err. MEMO_GEN_MARKUP when set; else the
--- format of the chat template the model ships — read from the file, without its weights, when the runtime can
--- (so a model luamemo can't prompt is refused before gigabytes are loaded for nothing), else from the loaded model;
--- no template, or one in a format luamemo can't write, is an error that names MEMO_GEN_MARKUP. `how` says where the
--- answer came from; `system` is the template's default system turn (M.system_of_template; never with the setting,
--- which reads no template).
function M.markup(cfg)
    local f, ferr = from_setting(cfg)
    if ferr then return nil, ferr end
    if not f then
        local model = model_path(cfg) or ""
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
                f, why = from_template(tmpl)
                f = f or { refused = why }   -- (a refusal is an answer too: not read again at every call)
            end
            _formats[model] = f
        end
    end
    if f.refused then return nil, f.refused end
    return f.name, f.how, f.system
end

--- `text` as a prompt for the model of `cfg`, in its own format (M.markup, then M.wrap) → prompt, name, how | nil, err.
--- What every caller that prompts the model uses: llm.chat, sensing's generative step, the summarizer bench.
function M.prompt(text, cfg)
    local name, how, system = M.markup(cfg)
    if not name then return nil, how end
    return M.wrap(text, name, system), name, how
end

--- Like M.markup, but never loading the model's weights (memo doctor): → name, how | nil, why, and a third value for
--- the two answers that are not a plain yes or no: "assumed" (an old shim: gemma, as M.markup gives it) and
--- "unchecked" (nil: a shim without lmgen_template_of can't check before a load).
function M.format(cfg)
    local f, ferr = from_setting(cfg)
    if ferr then return nil, ferr end
    if f then return f.name, f.how end
    local model = model_path(cfg)
    if not model or model == "" then return nil, "no language model (MEMO_GEN_MODEL unset)" end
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
        f, why = from_template(tmpl)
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
