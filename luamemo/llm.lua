-- luamemo.llm
--
-- The language model luamemo uses for everything generative, behind ONE setting: MEMO_GEN_MODEL. Picking a model once
-- picks it for every feature that needs one — sensing's generative step, the summarizer (adapter `gguf`, and `auto` when
-- this is set) and with it consolidate's merge and the digest's synthesis; a feature's own setting
-- (MEMO_SUMMARIZER_ADAPTER=ollama, its URL and model) overrides only when it is set. The reranker stays opt-in (an LLM
-- rerank costs seconds per search), and if turned on it is the one that names its own model.
--
-- What the setting names says what runs it, always in this process:
--   a model luamemo lists (gemma-4-E2B), or the path of a folder with one   luamemo's own engine (luamemo.llm_nn)
--   an instruct .gguf, or the path of a file with any other name            what MEMO_GEN_BACKEND says: llama.cpp, through
--                                                                           the embedder's shim (luamemo.sensing.generate),
--                                                                           or the own engine
-- Both have problem, markup, format, room, complete and reset; only the own engine has fields.
-- An engine that can't run the model is a problem(), never a reason to take the other.
--
--   setting(cfg, key)      → a setting: the config's, else the environment's, else its default (nil: none); second, why,
--                            for a value the settings registry refuses (the first is then the default). This module and
--                            both engines read theirs here
--   model(cfg)             → what the setting names | nil
--   is_gguf(model)         → is that a .gguf (or the path of a file), not a listed model or a folder?
--   engine(cfg)            → what runs it: "nn" (luamemo's own) | "llama" | nil, why none does (no model, or a
--                            MEMO_GEN_BACKEND that is none of them)
--   own(cfg)               → engine(cfg) == "nn"
--   problem(cfg)           → why it can't be used, for a person to read | nil (it can)
--   available(cfg)         → problem(cfg) == nil
--   n_ctx(cfg)             → the context asked for, in tokens (MEMO_GEN_NCTX, or that setting's default)
--   over(opts)             → is opts.deadline, an os.time(), past? What asks before it starts something costly
--   STOPPED                → what every answer that ran into its deadline is refused with
--   chat(prompt, cfg, opts)→ the model's answer to `prompt` (wrapped in the model's own turn markup) | nil, err
--                            opts.max_tokens (default 600); opts.deadline: an os.time() the answer stops at
--                            (cut short: nil, STOPPED, true — never a fragment)
--   fields(prompt, names, cfg, opts) → the answer as named strings | nil, err, stopped (as chat); always 4th, the text:
--                            the whole answer as JSON, or what was written of one refused. Only with the own engine,
--                            which reads the answer as it is written
--   room(prompt, cfg)      → the tokens left for an answer to `prompt` (< 0: it does not fit) | nil (it can't be said: no
--                            format, or a GGUF runtime from before it could count). Opens the model
--   prompt(text, cfg)      → `text` in the model's own turn markup, the format's name, where that is known from | nil, err
--   format(cfg)            → the format's name, where from | nil, why; third, sensing.generate's mark. On llama.cpp the
--                            weights are not loaded for it; on the own engine a .gguf is opened, and stays so until release()
--   markup_setting(cfg)    → MEMO_GEN_MARKUP, as a format's answer: { name, how } | nil (unset) | nil, why (any other value)
--   basename(cfg)          → the model's name, or its file's or folder's, for metadata
--   release()              → the own engine's model is let go, with its memory. A process that lives on after an answer
--                            calls it (the MCP server, after each tool call): opening that model again takes well
--                            under a second. One on llama.cpp stays loaded: some gigabytes take up to half a minute.

local util = require("luamemo.util")

local M = {}

M.STOPPED = "stopped at the time limit — the answer was cut short, and is not used"

function M.setting(cfg, key)
    local S = require("luamemo.settings")
    local e = S.get(key)
    local v, why = cfg and cfg[key], nil
    if v == nil or v == "" then v = os.getenv(e.env) end
    if v ~= nil and v ~= "" then
        v, why = S.parse(e, v)
        if v ~= nil then return v end
    end
    return S.implied(e), why
end

function M.model(cfg) return (M.setting(cfg, "gen_model")) end

--- A name (models.is_path) that is no .gguf is taken for a listed model's, whatever lies in the working directory, so a
--- mistyped one is answered with the names there are.
function M.is_gguf(m)
    return m:lower():find("%.gguf$") ~= nil or (require("luamemo.models").is_path(m) and not util.is_dir(m))
end

function M.engine(cfg)
    local m = M.model(cfg)
    if not m then return nil, "no language model (MEMO_GEN_MODEL unset)" end
    if not M.is_gguf(m) then return "nn" end
    local backend, why = M.setting(cfg, "gen_backend")
    if why then return nil, why end
    return backend == "nn" and "nn" or "llama"
end

function M.own(cfg) return M.engine(cfg) == "nn" end

local MODULE = { nn = "luamemo.llm_nn", llama = "luamemo.sensing.generate" }
-- the engine's module | nil, why none runs the model
local function module(cfg)
    local name, why = M.engine(cfg)
    if not name then return nil, why end
    return require(MODULE[name])
end

function M.problem(cfg)
    local ok, why = pcall(function()
        local e, none = module(cfg)
        if not e then return none end
        return e.problem(cfg)
    end)
    if ok then return why end
    return tostring(why)   -- (the error that kept it from saying)
end

function M.available(cfg) return M.problem(cfg) == nil end

function M.n_ctx(cfg) return (M.setting(cfg, "gen_n_ctx")) end

function M.over(opts)
    local deadline = tonumber(opts and opts.deadline)
    return deadline ~= nil and os.time() >= deadline
end

function M.basename(cfg)
    local m = M.model(cfg)
    return m and m:match("([^/]+)/*$") or nil
end

--- (The setting reads no template, so no default turn comes with it.)
function M.markup_setting(cfg)
    local name, why = M.setting(cfg, "gen_markup")
    if not name then return nil, why end
    return { name = name, how = "MEMO_GEN_MARKUP" }
end

function M.format(cfg)
    local e, why = module(cfg)
    if not e then return nil, why end
    return e.format(cfg)
end

function M.prompt(text, cfg)
    local e, why = module(cfg)
    if not e then return nil, why end
    local name, how, defaults = e.markup(cfg)
    if not name then return nil, how end
    return require("luamemo.chat").wrap(text, name, defaults), name, how
end

-- `prompt` in the model's own format, under the call's limits, to the engine's `call` → its answer
local function ask(prompt, cfg, opts, call)
    local e, none = module(cfg)
    if not e then return nil, "llm: " .. none end
    -- (a time box already over: no format to read either — with an older runtime, reading it loads the model)
    if M.over(opts) then return nil, M.STOPPED, true end
    local cfg_ = cfg or {}
    local wrapped, err = M.prompt(prompt, cfg_)
    if not wrapped then return nil, "llm: " .. tostring(err) end
    return call(e, wrapped, cfg_,
        { max_tokens = tonumber(opts and opts.max_tokens) or 600, deadline = tonumber(opts and opts.deadline) })
end

function M.chat(prompt, cfg, opts)
    return ask(prompt, cfg, opts, function(e, wrapped, c, o) return e.complete(wrapped, c, o) end)
end

function M.fields(prompt, names, cfg, opts)
    if M.engine(cfg) == "llama" then return nil, "llm: only luamemo's own engine reads an answer in fields" end
    return ask(prompt, cfg, opts, function(e, wrapped, c, o) return e.fields(wrapped, names, c, o) end)
end

function M.room(prompt, cfg)
    local wrapped = M.prompt(prompt, cfg)
    if not wrapped then return nil end
    return (module(cfg).room(wrapped, cfg))
end

function M.release()
    local own = package.loaded["luamemo.llm_nn"]
    if own then own.reset() end
end

return M
