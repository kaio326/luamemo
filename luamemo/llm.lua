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
--   an instruct .gguf, or the path of a file with any other name            llama.cpp, through the embedder's shim
--                                                                           (luamemo.sensing.generate)
-- Both have problem, available, prompt, format, complete and reset; what only the own engine has (fields, room) says so.
--
--   model(cfg)             → what the setting names | nil
--   own(cfg)               → does luamemo's own engine run it?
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
--   room(prompt, cfg)      → the tokens left for an answer to `prompt` | nil (llama.cpp's shim does not say)
--   prompt(text, cfg)      → `text` in the model's own turn markup, the format's name, where that is known from | nil, err
--   format(cfg)            → the format's name, where from, without loading the model (sensing.generate's format)
--   basename(cfg)          → the model's name, or its file's or folder's, for metadata
--   release()              → the own engine's model is let go, with its memory. A process that lives on after an answer
--                            calls it (the MCP server, after each tool call): opening that model again takes well
--                            under a second. A .gguf stays loaded: one of some gigabytes takes up to half a minute.

local util = require("luamemo.util")

local M = {}

M.STOPPED = "stopped at the time limit — the answer was cut short, and is not used"

function M.model(cfg)
    local m = cfg and cfg.gen_model
    if m == nil or m == "" then m = os.getenv("MEMO_GEN_MODEL") end
    if m == nil or m == "" then return nil end
    return m
end

--- A name (models.is_path) that is no .gguf is taken for a listed model's, whatever lies in the working directory, so a
--- mistyped one is answered with the names there are.
function M.own(cfg)
    local m = M.model(cfg)
    if not m or m:lower():find("%.gguf$") then return false end
    return not require("luamemo.models").is_path(m) or util.is_dir(m)
end

local function engine(cfg)
    return M.own(cfg) and require("luamemo.llm_nn") or require("luamemo.sensing.generate")
end

function M.problem(cfg)
    if not M.model(cfg) then return "no language model (MEMO_GEN_MODEL unset)" end
    local ok, why = pcall(function() return engine(cfg).problem(cfg) end)
    if ok then return why end
    return tostring(why)   -- (the error that kept it from saying)
end

function M.available(cfg) return M.problem(cfg) == nil end

function M.n_ctx(cfg)
    return tonumber(cfg and cfg.gen_n_ctx) or tonumber(os.getenv("MEMO_GEN_NCTX") or "")
        or require("luamemo.settings").number({}, "gen_n_ctx")
end

function M.over(opts)
    local deadline = tonumber(opts and opts.deadline)
    return deadline ~= nil and os.time() >= deadline
end

function M.basename(cfg)
    local m = M.model(cfg)
    return m and m:match("([^/]+)/*$") or nil
end

function M.format(cfg) return engine(cfg).format(cfg) end
function M.prompt(text, cfg) return engine(cfg).prompt(text, cfg) end

-- `prompt` in the model's own format, under the call's limits, to the engine's `call` → its answer
local function ask(prompt, cfg, opts, call)
    if not M.model(cfg) then return nil, "llm: no language model configured (MEMO_GEN_MODEL)" end
    -- (a time box already over: no format to read either — with an older runtime, reading it loads the model)
    if M.over(opts) then return nil, M.STOPPED, true end
    local cfg_ = cfg or {}
    local wrapped, err = M.prompt(prompt, cfg_)
    if not wrapped then return nil, "llm: " .. tostring(err) end
    return call(engine(cfg), wrapped, cfg_,
        { max_tokens = tonumber(opts and opts.max_tokens) or 600, deadline = tonumber(opts and opts.deadline) })
end

function M.chat(prompt, cfg, opts)
    return ask(prompt, cfg, opts, function(e, wrapped, c, o) return e.complete(wrapped, c, o) end)
end

function M.fields(prompt, names, cfg, opts)
    if not M.own(cfg) then return nil, "llm: only luamemo's own engine reads an answer in fields" end
    return ask(prompt, cfg, opts, function(e, wrapped, c, o) return e.fields(wrapped, names, c, o) end)
end

function M.room(prompt, cfg)
    if not M.own(cfg) then return nil end
    return engine(cfg).room((M.prompt(prompt, cfg)), cfg)
end

function M.release()
    local own = package.loaded["luamemo.llm_nn"]
    if own then own.reset() end
end

return M
