-- luamemo.llm_nn — the language model on luamemo's own engine (plan Phases 8.7d, 9.1). luamemo.llm picks this module, and
-- is what every caller goes through, for
--   * a model luamemo lists, or a folder that holds one (model.safetensors, in luamemo.nn.gemma4's format): Gemma 4 E2B,
--     as `memo model install gemma-4-E2B` puts it in place
--   * a .gguf, with MEMO_GEN_BACKEND=nn: what luamemo.nn.llama computes and luamemo.nn.bpe reads, today the SmolLM2
--     and Qwen3.5 models. Any other is refused with what in the file the engine does not do. (Else a .gguf is
--     luamemo.sensing.generate's, over llama.cpp.)
-- fields and threads are only here.
--
-- Besides the model's file it needs the C kernels (nnkern.so), and no GGUF runtime or server. The pure-Lua kernels give
-- the same answers, but a summary would take hours, and memo maintain stops at its time limit: every run would compute
-- for nothing. Without the C ones the model is not usable, and problem() says how to get them.
--
--   problem(cfg)              why the model can't be used here → text | nil (it can). A .gguf is opened for it, in some
--                             tens of milliseconds: only the file says whether the engine runs it
--   markup(cfg)               the chat format its turns are written in → name, where from, defaults (chat.wrap's) | nil, why
--                             (a template luamemo can't write; MEMO_GEN_MARKUP names the format of a .gguf by hand)
--   format(cfg)               → the first two of them | nil, why
--   complete(prompt, cfg, { max_tokens, deadline })   → the answer's text (cut at max_tokens without a word, as the GGUF
--                             runtime does) | nil, why, true when the deadline stopped it
--   fields(prompt, names, cfg, { max_tokens, deadline })   the answer as named strings (luamemo.fields) → { name = string }
--                             | nil, why, true when the deadline stopped it; always 4th, the text: the object as JSON, or
--                             what was written of an answer that is refused. Only a whole answer is one
--   room(prompt, cfg)         → the tokens left for the answer once the context holds the prompt (< 0: it does not fit)
--   threads(cfg)              the CPU threads it computes with: MEMO_GGUF_THREADS (inside memo maintain,
--                             MEMO_MAINTAIN_THREADS), else 4, or as many as the machine has when that is less
--   reset()                   let go of the model and its memory
-- The model stays open between calls, until reset() or until the settings name another one, another context or format.
--   max_tokens: unset, luamemo.nn.generate's. deadline: an os.time() to stop at. cfg: gen_model, gen_n_ctx (MEMO_GEN_NCTX;
--   at most what the model was trained with), gen_markup, gguf_threads.

local ffi = require("luamemo.native.loader").ffi
local util = require("luamemo.util")
local llm = require("luamemo.llm")
local nn_kernels = require("luamemo.nn.kernels")

local M = {}

pcall(ffi.cdef, "long sysconf(int name);")
pcall(ffi.cdef, "int malloc_trim(size_t pad);")

local DEFAULT_THREADS = 4
local NPROCESSORS_ONLN = ffi.os == "OSX" and 58 or 84   -- (_SC_NPROCESSORS_ONLN)

local MAX_REASON = 400   -- bytes: a file's own strings (up to 64 MB each) stand in the reasons it is refused with

local _kernels, _run   -- the C kernels; the open model: what its opener gives (OPEN), and { path, asked, markup, file }

-- (kept once loaded; asked again until then: a user may build them while an MCP server runs)
local function kernels()
    if not _kernels then
        local k, why = nn_kernels.load({ kernels = "native" })
        if not k then return nil, why end
        _kernels = k
    end
    return _kernels
end

-- → the model's file, what opens it ("gguf" | "gemma4", OPEN's names) | nil, why
local function locate(cfg)
    local model = llm.model(cfg)
    if llm.is_gguf(model) then
        if not util.exists(model) then return nil, "there is no file " .. model end
        return model, "gguf"
    end
    local dir, why = require("luamemo.models").resolve(model, "language")
    if not dir then return nil, why end
    local path = dir .. "/model.safetensors"
    if not util.exists(path) then return nil, dir .. " holds no model.safetensors" end
    return path, "gemma4"
end

function M.threads(cfg)
    local n = require("luamemo.embedders.native.ffi_shim").threads(cfg)
    if not n then
        local cpus = tonumber(ffi.C.sysconf(NPROCESSORS_ONLN))
        n = cpus >= 1 and math.min(cpus, DEFAULT_THREADS) or DEFAULT_THREADS
    end
    return math.min(n, nn_kernels.MAX_THREADS)
end

function M.reset()
    if not _run then return end
    _run.file:close()
    _run = nil
    collectgarbage()   -- (its buffers lie outside Lua's heap: small to the collector, which would let them lie for long)
    -- glibc keeps what was freed for later, here 40 MB of the 44 in use, until it is told to give it back to the system.
    -- (Another C library has no such function: then nothing is asked.)
    pcall(function() ffi.C.malloc_trim(0) end)
end

local function must(value, why)
    if not value then error(why, 0) end
    return value, why
end

-- why a file is refused, as text safe to print; path: the file's, when `why` holds it — its length is not the reason's
local function printable(why, path) return util.printable(util.clip(tostring(why), MAX_REASON + #(path or ""))) end

-- The two kinds of file: reader, the module that opens one; load(file, kernels, asked, markup) → { m, tok: its tokenizer,
-- format: as chat.of_template gives one, stops: the ids an answer ends at }, or with no_format, why there is none, in
-- the place of the last two. It raises why not, which `refusal` makes a sentence of, with the path. asked: the context's
-- positions, here at most what the model was trained with; markup: llm.markup_setting's answer.
local GEMMA4 = { name = "gemma4", how = "luamemo's own engine" }
local OPEN = {
    gemma4 = { reader = "luamemo.nn.safetensors", refusal = "%s: %s", load = function(w, k, asked)
        local gemma4 = require("luamemo.nn.gemma4")
        local c = must(gemma4.constants(w.metadata.gemma4))
        local tok = must(require("luamemo.nn.spbpe").from_safetensors(w))
        local m = must(gemma4.load(w, { kernels = k, ctx = math.min(asked, c.n_ctx) }))
        return { m = m, tok = tok, format = GEMMA4, stops = tok.ends }
    end },
    gguf = { reader = "luamemo.nn.gguf", refusal = "luamemo's own engine (MEMO_GEN_BACKEND=nn) can't run %s: %s. "
        .. "The GGUF runtime may: MEMO_GEN_BACKEND=llama", load = function(g, k, asked, markup)
        -- (a family, or a number, that is none: refused by load)
        local trained = tonumber(g:get(tostring(g:get("general.architecture")) .. ".context_length"))
        local m = must(require("luamemo.nn.llama").load(g, { kernels = k, ctx = math.min(asked, trained or asked) }))
        local tok = must(require("luamemo.nn.bpe").from_gguf(g))
        local chat = require("luamemo.chat")
        local format, why = markup, nil
        if not format then format, why = chat.of_template(g:get("tokenizer.chat_template")) end
        if not format then return { m = m, tok = tok, no_format = why } end
        return { m = m, tok = tok, format = format, stops = chat.stops(g, tok, format.name) }
    end },
}

-- The open model, opened when it is not, or when the settings name another → _run. Raises why not.
local function open(cfg)
    local path, kind = must(locate(cfg))
    local asked = llm.n_ctx(cfg)
    local markup, bad
    if kind == "gguf" then markup, bad = llm.markup_setting(cfg) end
    if bad then error(bad, 0) end
    local markup_name = markup and markup.name
    if not (_run and _run.path == path and _run.asked == asked and _run.markup == markup_name) then
        M.reset()
        local k = must(kernels())
        local file, why = require(OPEN[kind].reader).open(path)
        if not file then error(printable(why, path), 0) end
        local ok, run = pcall(OPEN[kind].load, file, k, asked, markup)
        if not ok then
            file:close()
            error(OPEN[kind].refusal:format(path, printable(run)), 0)
        end
        run.path, run.asked, run.markup, run.file = path, asked, markup_name, file
        _run = run
    end
    -- (each time: memo maintain asks for fewer than a search beside it; the pool is one a process)
    kernels().threads(M.threads(cfg))
    return _run
end

function M.problem(cfg)
    local path, kind_or_why = locate(cfg)
    if not path then return kind_or_why end
    local k, no_kernels = kernels()
    if not k then return no_kernels end
    if kind_or_why ~= "gguf" then return nil end   -- (the model luamemo made for the engine)
    local ok, why = pcall(open, cfg)
    return not ok and tostring(why) or nil
end

function M.markup(cfg)
    local f = GEMMA4   -- (known: nothing is opened)
    if llm.is_gguf(llm.model(cfg)) then
        local ok, run = pcall(open, cfg)
        if not ok then return nil, tostring(run) end
        if run.no_format then return nil, run.no_format end
        f = run.format
    end
    return f.name, f.how, f.defaults
end

function M.format(cfg)
    local name, how = M.markup(cfg)
    return name, how
end

-- what a message about a full context ends with: the setting to raise, if the model takes more
local function raise_it(run) return run.m.ctx < run.asked and ", all this model takes" or " (MEMO_GEN_NCTX)" end

-- One answer: write(run, opts) → generate.run's result, under a time box → the result | nil, why, stopped, its text
local function answer(cfg, opts, write)
    if llm.over(opts) then return nil, llm.STOPPED, true end   -- (not even the model is opened)
    local ok, r, why = pcall(function()
        local run = open(cfg)
        local res, no, what = write(run, { stops = must(run.stops, run.no_format), deadline = tonumber(opts and opts.deadline),
            max_tokens = tonumber(opts and opts.max_tokens) })
        if what == "context" then no = no .. raise_it(run) end
        return res, no
    end)
    if not ok then return nil, tostring(r) end
    if not r then return nil, why end
    if r.ended == "deadline" then return nil, llm.STOPPED, true, r.text end
    return r
end

function M.complete(prompt, cfg, opts)
    local r, why, stopped = answer(cfg, opts, function(run, o)
        return require("luamemo.nn.generate").run(run.m, run.tok, prompt, o)
    end)
    if not r then return nil, why, stopped end
    return r.text
end

-- why an answer in fields is not whole, by generate.run's and fields.run's `ended`
local NOT_WHOLE = {
    length = "the answer was cut short at its limit of %d tokens",
    context = "the answer was cut short after %d tokens: the context is full",
    partial = "the answer, %d tokens, does not hold the texts asked for",
}

function M.fields(prompt, names, cfg, opts)
    local r, why, stopped, text = answer(cfg, opts, function(run, o)
        return require("luamemo.fields").run(run.m, run.tok, prompt, names, o)
    end)
    if not r then return nil, why, stopped, text end
    if r.ended ~= "stop" then
        return nil, NOT_WHOLE[r.ended]:format(#r.ids) .. (r.ended == "context" and raise_it(_run) or ""), nil, r.text
    end
    return r.values, nil, nil, r.text
end

function M.room(prompt, cfg)
    local ok, n = pcall(function()
        local run = open(cfg)
        return run.m.ctx - #run.tok:encode(prompt, { parse_special = true })
    end)
    if not ok then return nil, tostring(n) end
    return n
end

return M
