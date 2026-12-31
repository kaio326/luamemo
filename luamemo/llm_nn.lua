-- luamemo.llm_nn — the language model on luamemo's own engine (plan Phase 8.7d): Gemma 4 E2B, from the file
-- `memo model install gemma-4-E2B` puts in place. luamemo.llm picks this module when MEMO_GEN_MODEL names a model
-- luamemo lists, or a folder that holds one (model.safetensors, in luamemo.nn.gemma4's format), and is what every caller
-- goes through; a .gguf file is luamemo.sensing.generate's, over llama.cpp. fields, room and threads are only here.
--
-- Besides the model's file it needs the C kernels (nnkern.so), and no GGUF runtime or server. The pure-Lua kernels give
-- the same answers, but a summary would take hours, and memo maintain stops at its time limit: every run would compute
-- for nothing. Without the C ones the model is not usable, and problem() says how to get them.
--
--   problem(cfg)              why the model can't be used here → text | nil (it can). Looks at the files, opens no model
--   available(cfg)            problem(cfg) == nil
--   prompt(text, cfg)         `text` as the user's turn in the model's chat format → prompt, format's name, where from
--   format(cfg)               → the format's name, where from
--   complete(prompt, cfg, { max_tokens, deadline })   → the answer's text (cut at max_tokens without a word, as the GGUF
--                             runtime does) | nil, why, true when the deadline stopped it
--   fields(prompt, names, cfg, { max_tokens, deadline })   the answer as named strings (luamemo.fields) → { name = string }
--                             | nil, why, true when the deadline stopped it; always 4th, the text: the object as JSON, or
--                             what was written of an answer that is refused. Only a whole answer is one
--   room(prompt, cfg)         → the tokens left for the answer once the context holds the prompt (< 0: it does not fit)
--   threads(cfg)              the CPU threads it computes with: MEMO_GGUF_THREADS (inside memo maintain,
--                             MEMO_MAINTAIN_THREADS), else 4, or as many as the machine has when that is less
--   reset()                   let go of the model and its memory
-- The model stays open between calls, until reset() or until the settings name another one or another context.
--   max_tokens: unset, luamemo.nn.generate's. deadline: an os.time() to stop at. cfg: gen_model, gen_n_ctx (MEMO_GEN_NCTX;
--   at most what the model was trained with), gguf_threads.

local ffi = require("luamemo.native.loader").ffi
local util = require("luamemo.util")
local llm = require("luamemo.llm")
local nn_kernels = require("luamemo.nn.kernels")

local M = {}

pcall(ffi.cdef, "long sysconf(int name);")
pcall(ffi.cdef, "int malloc_trim(size_t pad);")

local FORMAT, FORMAT_FROM = "gemma4", "luamemo's own engine"
local DEFAULT_THREADS = 4
local NPROCESSORS_ONLN = ffi.os == "OSX" and 58 or 84   -- (_SC_NPROCESSORS_ONLN)

local _kernels, _run   -- the C kernels; the open model: { dir, asked, w, m, tok }

-- (kept once loaded; asked again until then: a user may build them while an MCP server runs)
local function kernels()
    if not _kernels then
        local k, why = nn_kernels.load({ kernels = "native" })
        if not k then return nil, why end
        _kernels = k
    end
    return _kernels
end

-- → the model's file, its folder | nil, why
local function locate(cfg)
    local dir, why = require("luamemo.models").resolve(llm.model(cfg), "language")
    if not dir then return nil, why end
    local path = dir .. "/model.safetensors"
    if not util.exists(path) then return nil, dir .. " holds no model.safetensors" end
    return path, dir
end

function M.problem(cfg)
    local path, why = locate(cfg)
    if not path then return why end
    local k
    k, why = kernels()
    if not k then return why end
end

function M.available(cfg) return M.problem(cfg) == nil end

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
    _run.w:close()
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

-- The open model, opened when it is not, or when the settings name another → { m, tok, … }. Raises why not.
local function open(cfg)
    local path, dir = must(locate(cfg))
    local asked = llm.n_ctx(cfg)
    if not (_run and _run.dir == dir and _run.asked == asked) then
        M.reset()
        local gemma4 = require("luamemo.nn.gemma4")
        local k = must(kernels())
        local w = must(require("luamemo.nn.safetensors").open(path))
        local ok, m, tok = pcall(function()
            local c = must(gemma4.constants(w.metadata.gemma4))
            local tok = must(require("luamemo.nn.spbpe").from_safetensors(w))
            return must(gemma4.load(w, { kernels = k, ctx = math.min(asked, c.n_ctx) })), tok
        end)
        if not ok then
            w:close()
            error(path .. ": " .. tostring(m), 0)
        end
        _run = { dir = dir, asked = asked, w = w, m = m, tok = tok }
    end
    -- (each time: memo maintain asks for fewer than a search beside it; the pool is one a process)
    kernels().threads(M.threads(cfg))
    return _run
end

function M.prompt(text) return require("luamemo.chat").wrap(text, FORMAT), FORMAT, FORMAT_FROM end
function M.format() return FORMAT, FORMAT_FROM end

-- One answer: write(run, opts) → generate.run's result, under a time box → the result | nil, why, stopped, its text
local function answer(cfg, opts, write)
    if llm.over(opts) then return nil, llm.STOPPED, true end   -- (not even the model is opened)
    local ok, r, why = pcall(function()
        local run = open(cfg)
        return write(run, { stops = run.tok.ends, deadline = tonumber(opts and opts.deadline),
            max_tokens = tonumber(opts and opts.max_tokens) })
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
    context = "the answer was cut short after %d tokens: the context is full (MEMO_GEN_NCTX)",
    partial = "the answer, %d tokens, does not hold the texts asked for",
}

function M.fields(prompt, names, cfg, opts)
    local r, why, stopped, text = answer(cfg, opts, function(run, o)
        return require("luamemo.fields").run(run.m, run.tok, prompt, names, o)
    end)
    if not r then return nil, why, stopped, text end
    if r.ended ~= "stop" then return nil, NOT_WHOLE[r.ended]:format(#r.ids), nil, r.text end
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
