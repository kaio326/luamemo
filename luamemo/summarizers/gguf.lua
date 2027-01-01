-- luamemo.summarizers.gguf
--
-- The in-process summarizer: the shared language model (MEMO_GEN_MODEL, luamemo.llm) answers the prompt the Ollama
-- adapter sends too (_common.summary_prompt), with nothing to run beside luamemo. Chosen over Ollama as the default by
-- measuring both on twelve batches of real notes (eval/summarizer_bench.lua), here gemma-4-E4B on llama.cpp: slower on
-- a CPU (78 s a batch against 17 s on a GPU), but it invents fewer facts (3.9 % of its tokens against 9.4 %) and needs
-- no server or GPU memory — and scheduled maintenance runs in a background process, where speed matters less.
--
-- The model runs on llama.cpp, a GGUF (what the adapter is named after), or on luamemo's own engine (luamemo.llm says
-- which). The two are asked a little differently:
--   llama.cpp        the answer comes back as one text, often with its JSON wrapped (a code fence, a sentence before
--                    it): the object is taken from the first {…} of it.
--   the own engine   the answer is read as it is written (luamemo.fields), so its JSON always parses. The prompt also
--                    asks for a body under BODY_LIMIT characters. Gemma 4 E2B needs that: without it 1 answer in 12 ran
--                    into the token limit, and a batch took up to twice as long (plan Phase 8.6).
-- The prompt has to fit the context the model was loaded with (MEMO_GEN_NCTX, 4096 unless set), so each memory's body
-- is clipped to its share of what is left: by an estimate first, then, as the model counts its tokens (llm.room), on
-- until the answer has its room. Notes in Chinese, or full of symbols, hold far fewer characters a token.
--
-- Contract: summarize(memories, cfg [, opts]) -> { title, body, metadata }, err. opts.deadline: an os.time() the model's
-- answer stops at (memo maintain's time box); one cut short is an error, never a summary.

local json    = require("luamemo.json")
local llm     = require("luamemo.llm")
local _common = require("luamemo.summarizers._common")

local M = {}

local MAX_TOKENS = 600     -- the answer: a title and a note
local PER_TOKEN  = 3.5     -- characters a token holds, on average, in these notes (a clip errs short)
local OVERHEAD   = 300     -- tokens of instructions and turn markup
local MIN_CLIP   = 200     -- characters of a memory always sent
local BODY_LIMIT = 1500    -- characters the own engine's model is asked to stay under

--- How many characters of each memory fit a context of n_ctx tokens: less the answer and the instructions, shared out;
--- never above the usual 1,500 nor below MIN_CLIP.
function M._fit_clip(n_memories, n_ctx)
    local budget = math.max(0, n_ctx - MAX_TOKENS - OVERHEAD) * PER_TOKEN
    local clip = math.floor(budget / math.max(n_memories, 1))
    return math.max(MIN_CLIP, math.min(1500, clip))
end

--- The {title, body} object an answer holds (a summary _common.summary_of accepts), or nil.
function M._parse(text)
    local s = tostring(text or ""):gsub("^%s*```%a*%s*", ""):gsub("%s*```%s*$", "")
    local a, b = s:find("%b{}")
    if not a then return nil end
    return (_common.summary_of(json.decode(s:sub(a, b))))
end

--- What summarize asks the model: the prompt for these memories, each body clipped to fit cfg's context, and the
--- answer's token limit (eval/summarizer_bench.lua --full times exactly this request). This opens the model, to count;
--- a prompt that is too long even at MIN_CLIP is returned as it is, for the engine to refuse.
function M.request(memories, cfg)
    local clip = M._fit_clip(#memories, llm.n_ctx(cfg))
    local body_limit = llm.own(cfg) and BODY_LIMIT or nil
    while true do
        local prompt = _common.summary_prompt(memories, clip, body_limit)
        local room = llm.room(prompt, cfg)   -- (nil: a GGUF runtime too old to count, and the estimate stays)
        if not room or room >= MAX_TOKENS or clip <= MIN_CLIP then return prompt, MAX_TOKENS end
        clip = math.max(MIN_CLIP, math.floor(clip * 0.8))
    end
end

--- The model's answer to a request's prompt → { title, body } | nil, why; always third, the answer's text (nil when there
--- was none). opts: max_tokens, deadline.
function M.ask(prompt, cfg, opts)
    if llm.own(cfg) then
        local values, err, _, text = llm.fields(prompt, { "title", "body" }, cfg, opts)
        if not values then return nil, err, text end
        local sum, why = _common.summary_of(values)
        if not sum then return nil, "the model's answer holds " .. why, text end
        return sum, nil, text
    end
    local out, err = llm.chat(prompt, cfg, opts)
    if not out then return nil, err end
    local parsed = M._parse(out)
    if not parsed then return nil, "the model's answer holds no {title, body} object", out end
    return parsed, nil, out
end

function M.summarize(memories, cfg, opts)
    if type(memories) ~= "table" or #memories == 0 then return nil, "gguf.summarize: no memories" end
    local problem = llm.problem(cfg)
    if problem then
        return nil, "gguf.summarize: no language model (set MEMO_GEN_MODEL; memo doctor says what is missing): " .. problem
    end
    -- (a time box already over: the request is not built either — it would open the model)
    if llm.over(opts) then return nil, "gguf.summarize: " .. llm.STOPPED end
    local prompt, max_tokens = M.request(memories, cfg)
    local sum, err = M.ask(prompt, cfg, { max_tokens = max_tokens, deadline = opts and opts.deadline })
    if not sum then return nil, "gguf.summarize: " .. tostring(err) end
    return {
        title    = sum.title,
        body     = sum.body,
        metadata = { summarizer = "gguf", model = llm.basename(cfg), source_count = #memories },
    }
end

return M
