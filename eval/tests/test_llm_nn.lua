-- eval/tests/test_llm_nn.lua — the language model on luamemo's own engine (luamemo/llm_nn.lua, plan 8.7d), from the
-- setting to a stored summary.
--
-- What MEMO_GEN_MODEL names picks the engine; why a model can't be used is said by name; the summarizer sends the length
-- rule, reads the answer as fields, and stores a whole answer or nothing; the prompt is made to fit by counting; the
-- time box; one model for the summaries and for sensing; `memo maintain`, `memo doctor`, the MCP server and the bench as
-- processes of their own.
--
-- The model here is a stand-in for luamemo.nn.gemma4 that writes what $STAND_REPLY says (a test can't ship 2 GB): the
-- file, its tokenizer (the fixture's), the C kernels, the token loop and the reader of the answer are the real ones. The
-- real graph under this same path is test_nn_gemma4's last section.
--
--   luajit eval/tests/run.lua --only llm_nn

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("llm nn")
local check, section = T.check, T.section
local json = require("luamemo.json")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.project("llm_nn")
local REPO = (H.sh("pwd"))
local NT = require("eval.nn.nn_test")
local NAT = NT.native(base)
if not NAT.built then
    check("the C kernels built (needs cc)", false, NAT.out)
    T.finish()
    return
end

-- ── the stand-in: in this process, and by LUA_INIT in a child's ───────────────────────────────────────────────────────

local STAND = base .. "/stand_in.lua"
H.write_file(STAND, ([[
package.preload["luamemo.nn.gemma4"] = function()
    local function note(line)
        local f = io.open(os.getenv("STAND_LOG"), "a")
        f:write(line, "\n"); f:close()
    end
    return {
        constants = function(text) if text ~= "stand-in" then return nil, "not the stand-in" end; return { n_ctx = 6000 } end,
        load = function(w, opts)
            note("load ctx " .. opts.ctx .. " " .. opts.kernels.name)
            local NT = dofile("%s/eval/nn/nn_test.lua")
            local tok = require("luamemo.nn.spbpe").from_safetensors(w)
            local m, script = { vocab_size = tok.n_vocab, ctx = opts.ctx, pos = 0 }, nil
            function m:reset()   -- (each answer: what the variable says now, then the end of the turn)
                local ids = tok:encode(os.getenv("STAND_REPLY") or "", { add_special = false })
                if not os.getenv("STAND_ENDLESS") then ids[#ids + 1] = 16 end
                script, self.pos = NT.scripted(ids, tok.n_vocab, opts.ctx), 0
            end
            function m:prompt(p, o)
                note(("prompt %%d threads %%d"):format(#p, opts.kernels.threads()))
                local f = io.open(os.getenv("STAND_LOG") .. ".prompt", "wb")
                for _, id in ipairs(p) do f:write(tok:text(id)) end
                f:close()
                if os.getenv("STAND_SLOW") then
                    local till = os.time() + tonumber(os.getenv("STAND_SLOW"))
                    while os.time() < till do if o and o.cut and o.cut() then return nil end end
                end
                local logits = script:prompt(p, o)
                self.pos = script.pos
                return logits
            end
            function m:step(id)
                if os.getenv("STAND_CRAWL") then require("socket").sleep(0.05) end
                local logits = script:step(id)
                self.pos = script.pos
                return logits
            end
            return m
        end,
    }
end
]]):format(REPO))
dofile(STAND)

-- two folders with the "model": the fixture's tokenizer in a file of the right kind
local FOLDER, SECOND = base .. "/my-model", base .. "/second-model"
do
    local writer = require("eval.nn.spbpe_write")
    local tensors, metadata = assert(writer.tables(json.decode(H.slurp("eval/fixtures/spbpe/tokenizer.json")), { bos = 2, ends = { 1, 16 } }))
    metadata.gemma4 = "stand-in"
    for _, folder in ipairs({ FOLDER, SECOND }) do
        H.put(folder, "model.safetensors", require("eval.nn.safetensors_write").bytes(tensors, metadata))
    end
end

local LOG = base .. "/stand.log"
H.setenv("STAND_LOG", LOG)
H.setenv("XDG_DATA_HOME", base .. "/data")   -- (where NT.native built the kernels, as a user's)
H.unsetenv("MEMO_GEN_MODEL")
local function log() return H.slurp(LOG) or "" end
local function sent() return ((H.slurp(LOG .. ".prompt") or ""):gsub(require("luamemo.nn.spbpe").SPACE, " ")) end
-- what the model says next; fresh: the log emptied
local function says(reply) H.setenv("STAND_REPLY", reply); os.remove(LOG); os.remove(LOG .. ".prompt") end

local llm = require("luamemo.llm")
local llm_nn = require("luamemo.llm_nn")
local gguf = require("luamemo.summarizers.gguf")
local common = require("luamemo.summarizers._common")
local CFG = { gen_model = FOLDER, summarizer_adapter = "auto", gguf_threads = 2 }
local function with(extra) local c = {}; for k, v in pairs(CFG) do c[k] = v end; for k, v in pairs(extra) do c[k] = v end; return c end

local GOOD = [[The port", "body": "The staging port is 8081."} ]]
local MEMS = { { title = "port", body = "The staging port moved to 8081 on 2026-03-02." }, { title = "host", body = "Staging runs on the old host." } }

section("what the setting names picks the engine", function()
    H.write_file(base .. "/blob", "x")
    for _, c in ipairs({ { "gemma-4-E2B", true, "a listed model" }, { FOLDER, true, "a folder" }, { FOLDER .. "/", true, "a folder, with its /" },
        { "gemma-4-e2b-it", true, "a name nobody lists (it is answered with the names there are)" },
        { "/models/gemma-4-E4B-it-Q4_0.gguf", false, "a .gguf" }, { "model.GGUF", false, "a .GGUF beside us" },
        { base .. "/blob", false, "a file with no ending (a GGUF can have any name)" }, { "/no/such/file", false, "a path to nothing" } }) do
        check(c[3] .. ": " .. (c[2] and "the own engine" or "llama.cpp"), llm.own({ gen_model = c[1] }) == c[2])
    end
    -- (the runner starts every test in the repository, so plugin.json is a file beside us and luamemo a folder. A name
    -- stays a name: a project that holds a file called gemma-4-E2B must not switch the listed model off)
    check("a file beside us, named without a /: a name all the same", llm.own({ gen_model = "plugin.json" }) == true)
    check("… and by its path, llama.cpp's", llm.own({ gen_model = "./plugin.json" }) == false)
    local why = llm.problem({ gen_model = "luamemo" })
    check("a folder beside us, named without a /: refused, with the path to write", llm.own({ gen_model = "luamemo" }) == true
        and tostring(why):find("one here: ./luamemo", 1, true), why)
    why = llm.problem({ gen_model = "./luamemo" })
    check("… which is then looked into", tostring(why):find("./luamemo holds no model.safetensors", 1, true), why)
    why = llm.problem({ gen_model = "/no/such/model.gguf" })
    check("a .gguf that is not there: said", why == "there is no file /no/such/model.gguf", why)
    H.write_file(base .. "/here.gguf", "x")
    why = llm.problem({ gen_model = base .. "/here.gguf", gguf_shim_path = "/no/such/shim.so" })
    check("a .gguf without the runtime: where it is looked for, and how to get it", tostring(why):find("/no/such/shim.so", 1, true)
        and why:find("memo gguf install", 1, true), why)
    check("llama.cpp's side does not say how much room there is", llm.room("x", { gen_model = "/no/such/model.gguf" }) == nil)
    check("nothing set: neither", llm.own({}) == false and llm.available({}) == false and llm.problem({}):find("MEMO_GEN_MODEL", 1, true))
    check("a folder's name for the metadata, with a / at its end or not", llm.basename(CFG) == "my-model"
        and llm.basename({ gen_model = FOLDER .. "/" }) == "my-model" and llm.basename({ gen_model = "gemma-4-E2B" }) == "gemma-4-E2B")
end)

section("why a model can't be used, by name", function()
    local function problem(name, want, what)
        local cfg = { gen_model = name, summarizer_adapter = "auto" }
        local why = llm.problem(cfg)
        check(what .. ": says so", type(why) == "string" and why:find(want, 1, true) ~= nil, why)
        check("… not available, and `auto` is noop", llm.available(cfg) == false and common.adapter_name(cfg) == "noop")
        local s, serr = gguf.summarize(MEMS, cfg)
        check("… and the summarizer's error says it too", s == nil and serr:find(want, 1, true) ~= nil, serr)
    end
    problem("gemma-4-E2B", "memo model install gemma-4-E2B", "listed, not installed")
    problem("gemma-4-e2b-it", "gemma-4-E2B", "a mistyped name")
    problem("potion-base-8M", "not a language one", "an embedder's model")
    util.exec_ok(os.execute("mkdir -p " .. q(base .. "/empty")))
    problem(base .. "/empty", "holds no model.safetensors", "a folder without the file")
    check("the folder with it: nothing in the way, and `auto` is the in-process summarizer", llm.problem(CFG) == nil
        and llm.available(CFG) == true and common.adapter_name(CFG) == "gguf", llm.problem(CFG))
    -- the kernels: missing, and built for something else (each in a process of its own: a loaded library stays)
    local function elsewhere(data)
        return H.sh(("XDG_DATA_HOME=%s %s -e %s 2>&1"):format(q(data), q(H.lua_bin()),
            q(('package.path = "./?.lua;./?/init.lua;" .. package.path; print(require("luamemo.llm").problem({ gen_model = %q }))'):format(FOLDER))))
    end
    local out = elsewhere(base .. "/none")
    check("no C kernels: not usable (the pure-Lua ones would take hours), and how to get them", out:find("no native library", 1, true)
        and out:find("memo nn install", 1, true), out)
    H.put(base, "stale/luamemo/native/nnkern.so","not a library")
    out = elsewhere(base .. "/stale")
    check("a library that does not load: said, no crash, and how to get another", out:find("can't be loaded", 1, true)
        and out:find("memo nn install", 1, true), out)
    -- (what the refusal tells the user to do must work without restarting a server that runs for days)
    H.write_file(base .. "/late.lua", ([[
package.path = "./?.lua;./?/init.lua;" .. package.path
local util, llm = require("luamemo.util"), require("luamemo.llm")
local function ask() print(tostring(llm.problem({ gen_model = %q })):match("no native library") or "usable") end
ask()
assert(util.exec_ok(os.execute(%q)))
ask()
]]):format(FOLDER, ("mkdir -p %s && cp %s %s"):format(q(base .. "/late/luamemo/native"), q(NAT.path), q(base .. "/late/luamemo/native/"))))
    out = H.sh(("XDG_DATA_HOME=%s %s %s 2>&1"):format(q(base .. "/late"), q(H.lua_bin()), q(base .. "/late.lua")))
    check("kernels built while a process runs are picked up by it", out:find("^no native library\nusable") ~= nil, out)
    check("none of it opened the model", log() == "", log())
end)

section("a batch becomes a summary", function()
    says(GOOD)
    local sum, err = gguf.summarize(MEMS, CFG)
    check("the title, the body and where it is from", sum and sum.title == "The port" and sum.body == "The staging port is 8081."
        and sum.metadata.summarizer == "gguf" and sum.metadata.model == "my-model" and sum.metadata.source_count == 2, tostring(err))
    local p = sent()
    check("the prompt is one turn of Gemma 4's, opened inside the object", p:find("^<bos><|turn>user\n") and p:find('<turn|>\n<|turn>model\n{ "title": "', 1, true), p)
    check("it holds the memories", p:find("The staging port moved to 8081", 1, true) and p:find("[2] host", 1, true), p)
    check("and the length rule, where it was measured: the second line",
        p:find("into a single concise note.\nKeep the body under 1500 characters: the most important facts only.\nPreserve", 1, true), p)
    check("a .gguf's prompt has no such rule (it was measured without)", not gguf.request(MEMS, { gen_model = "/m/x.gguf" }):find("Keep the body", 1, true))
    check("with the C kernels, 4096 positions and the 2 threads asked for", log():find("load ctx 4096 native", 1, true) and log():find("threads 2", 1, true), log())
    says(GOOD)
    assert(gguf.summarize(MEMS, with({ gguf_threads = 3 })))
    check("the model is opened once; the threads are each call's", not log():find("load", 1, true) and log():find("threads 3", 1, true), log())
    says(GOOD)
    assert(gguf.summarize(MEMS, with({ gen_n_ctx = 3000 })))
    check("another MEMO_GEN_NCTX opens it again", log():find("load ctx 3000", 1, true), log())
    says(GOOD)
    assert(gguf.summarize(MEMS, with({ gen_n_ctx = 1000000 })))
    check("one above what the model was trained with is cut to that", log():find("load ctx 6000", 1, true), log())
    local n, cpus = llm_nn.threads({}), tonumber((H.sh("getconf _NPROCESSORS_ONLN")))
    check("no thread count set: 4, or the machine's when it has fewer", n == math.min(4, cpus), ("%s of %s"):format(n, cpus))
    check("more than the kernels take: their most", llm_nn.threads({ gguf_threads = 500 }) == 64)
    says(GOOD)
    local s, serr, text = gguf.ask("x", CFG, { max_tokens = 600 })
    check("gguf.ask: the summary, no reason, the answer's text", s and s.title == "The port" and serr == nil
        and tostring(text):find("8081", 1, true), tostring(serr) .. " " .. tostring(text))
    local v, verr, cut, vtext = llm.fields("x", { "title" }, CFG, { max_tokens = 600 })
    check("llm.fields: the values, no reason, not stopped, the text", v and v.title == "The port" and verr == nil and cut == nil
        and tostring(vtext):find("The port", 1, true), tostring(verr) .. " " .. tostring(vtext))
end)

section("the context asked for", function()
    check("unset: the setting's default", llm.n_ctx({}) == 4096 and llm.n_ctx(nil) == 4096, llm.n_ctx({}))
    H.setenv("MEMO_GEN_NCTX", "2048")
    local env, set = llm.n_ctx({}), llm.n_ctx({ gen_n_ctx = 3000 })
    local small = #gguf.request({ { title = "t", body = ("word "):rep(400) }, { title = "u", body = ("word "):rep(400) },
        { title = "v", body = ("word "):rep(400) } }, { gen_model = "/m/x.gguf" })
    H.unsetenv("MEMO_GEN_NCTX")
    local usual = #gguf.request({ { title = "t", body = ("word "):rep(400) }, { title = "u", body = ("word "):rep(400) },
        { title = "v", body = ("word "):rep(400) } }, { gen_model = "/m/x.gguf" })
    check("the environment's, and the caller's before it", env == 2048 and set == 3000, ("%s %s"):format(env, set))
    check("a .gguf's prompt is clipped for the context it will have, the environment's too", small < usual, small .. " " .. usual)
end)

section("what is not a whole summary is an error, never one", function()
    local function refused(reply, want, what, cfg)
        says(reply)
        local s, err = gguf.summarize(MEMS, cfg or CFG)
        check(what, s == nil and tostring(err):find(want, 1, true) ~= nil, s and json.encode(s) or err)
    end
    refused([[The port", "body": ["8081", "2026-03-02"]} ]], "does not hold the texts asked for", "a body that is a list")
    refused([[The port"} ]], "does not hold the texts asked for", "no body")
    refused([[...", "body": "..."} ]], "an empty title or body", "the prompt's own dots")
    H.setenv("STAND_ENDLESS", "1")
    refused([[The port", "body": "on and on]], "cut short at its limit of 600 tokens", "an answer that does not end")
    local sum, _, text = gguf.ask("x", CFG, { max_tokens = 50 })
    check("… what was written until then comes with the refusal, for the bench", sum == nil and tostring(text):find("on and on", 1, true), text)
    local usual = llm.chat("x", CFG)
    check("llm.chat's answer: at most 600 tokens unless asked", usual == llm.chat("x", CFG, { max_tokens = 600 })
        and #usual > #llm.chat("x", CFG, { max_tokens = 599 }), #usual)
    H.unsetenv("STAND_ENDLESS")
    -- (what the model ended itself is whole, its last quote forgotten or not: luamemo.fields' rule)
    says([[The port", "body": "The staging port is 8081.]])
    local s = gguf.summarize(MEMS, CFG)
    check("an answer the model ended without the closing quote is one", s and s.body == "The staging port is 8081.")
end)

section("the prompt fits by the tokens it has, not by a guess", function()
    -- (the fixture's small vocabulary needs far more tokens a character than the 3.5 the estimate takes)
    local long = {}
    for i = 1, 6 do long[i] = { title = "note " .. i, body = ("Zürich %d — naïve café, "):format(i):rep(60) } end
    says(GOOD)
    local sum, err = gguf.summarize(long, CFG)
    local n = tonumber(log():match("prompt (%d+)"))
    check("long notes are clipped until the answer has its 600 tokens", sum ~= nil and n ~= nil and n <= 4096 - 600 + 8, tostring(err) .. " " .. tostring(n))
    check("… and no further: most of the room is used", n and n > 0.7 * (4096 - 600), n)
    says("yes")
    llm.chat("is <turn|> it?", CFG)
    n = tonumber(log():match("prompt (%d+)"))
    check("the room is the context less exactly the prompt that is sent", n and llm.room("is <turn|> it?", CFG) == 4096 - n,
        tostring(llm.room("is <turn|> it?", CFG)) .. " " .. tostring(n))
    local many = {}
    for i = 1, 60 do many[i] = { title = "note " .. i, body = ("Zürich — naïve café %d, "):format(i):rep(20) } end
    says(GOOD)
    sum, err = gguf.summarize(many, CFG)
    check("too many to fit at 200 characters each: refused with both numbers, not cut", sum == nil and err:find("the context holds 4096", 1, true)
        and log():find("prompt", 1, true) == nil, err)
    -- between the two: it fits at 200 characters each, with less than the 600 tokens left (here about 100)
    local some = {}
    for i = 1, 12 do some[i] = many[i] end
    local ctx = 4096 - llm.room(common.summary_prompt(some, 200, 1500), CFG) + 100
    says(GOOD)
    sum, err = gguf.summarize(some, with({ gen_n_ctx = ctx }))
    n = tonumber(log():match("prompt (%d+)"))
    -- (8 tokens more than the prompt counted: the start of the object the answer goes on with)
    check("little room, and an answer that needs less: stored", sum ~= nil and sum.title == "The port" and n == ctx - 100 + 8,
        tostring(err) .. " " .. tostring(n) .. " of " .. ctx)
    says([[The port", "body": "on and on]])
    H.setenv("STAND_ENDLESS", "1")
    sum, err = gguf.summarize(some, with({ gen_n_ctx = ctx }))
    H.unsetenv("STAND_ENDLESS")
    check("… one that needs more: refused, and which setting to raise", sum == nil
        and tostring(err):find("the context is full (MEMO_GEN_NCTX)", 1, true), err)
end)

section("the time box", function()
    llm_nn.reset()
    says(GOOD)
    local s, err = gguf.summarize(MEMS, CFG, { deadline = os.time() - 1 })
    local c, cerr, cut = llm.chat("hi", CFG, { deadline = os.time() - 1 })
    check("over before it starts: nothing is opened", s == nil and err:find("time limit", 1, true) and c == nil and cerr == llm.STOPPED
        and cut == true and log() == "", tostring(err) .. log())
    c, cerr, cut = llm_nn.complete((llm_nn.prompt("hi")), CFG, { deadline = os.time() - 1 })
    check("… nor when the engine is asked directly", c == nil and cerr == llm.STOPPED and cut == true and log() == "", tostring(cerr) .. log())
    H.setenv("STAND_SLOW", "20")
    local t0 = os.time()
    s, err = gguf.summarize(MEMS, CFG, { deadline = os.time() + 2 })
    check("over while the prompt is computed: stopped there, no summary", s == nil and err:find("time limit", 1, true) and os.time() - t0 < 8, err)
    H.unsetenv("STAND_SLOW")
    H.setenv("STAND_CRAWL", "1"); H.setenv("STAND_ENDLESS", "1")
    says([[The port", "body": "on and on]])
    local text
    s, err, text = gguf.ask("x", CFG, { max_tokens = 600, deadline = os.time() + 3 })
    check("over while the answer is written: no summary, and what was written until then", s == nil and err == llm.STOPPED
        and tostring(text):find("The port", 1, true), tostring(err) .. " " .. tostring(text))
    H.unsetenv("STAND_CRAWL"); H.unsetenv("STAND_ENDLESS")
end)

section("one model for every feature", function()
    says("CORRECTION: we use pgmoon, not luadbi\n")
    local signals, err = require("luamemo.sensing.extract").run({ { role = "user", text = "No, we use pgmoon here, not luadbi." } }, CFG)
    check("sensing's generative step asks it", err == nil and #signals == 1 and signals[1].kind == "correction"
        and sent():find("USER: No, we use pgmoon here", 1, true), err)
    local chat, limits = llm.chat, {}
    llm.chat = function(_, _, opts) limits[#limits + 1] = opts.max_tokens; return "" end
    local extract, turns = require("luamemo.sensing.extract"), { { role = "user", text = "No, we use pgmoon here." } }
    extract.run(turns, CFG)
    extract.run(turns, with({ max_tokens = 99 }))
    signals, err = extract.run(turns, with({ gen_model = base .. "/empty" }))
    llm.chat = chat
    check("… for at most 256 tokens, or the caller's number", #limits == 2 and limits[1] == 256 and limits[2] == 99, table.concat(limits, " "))
    check("… and not at all, without an error, when it can't be used: the patterns go on alone", err == nil and #signals == 0, err)
    says("Hello there")
    check("llm.chat answers in plain text", llm.chat("say hello <turn|> now", CFG) == "Hello there")
    check("… and markers in the text are no markers", sent():find("say hello < turn|> now", 1, true), sent())
    check("the format, for memo doctor, without opening anything", select(1, llm.format(CFG)) == "gemma4" and select(2, llm.format(CFG)) == "luamemo's own engine")
    local v, why = llm.fields("x", { "title" }, { gen_model = "/m/x.gguf" })
    check("an answer in fields is the own engine's alone", v == nil and why:find("own engine", 1, true), why)
end)

section("a file that is no such model", function()
    -- (every file opened from here on: a 2 GB one left mapped is memory a long-running MCP server never gives back)
    llm_nn.reset()
    local safetensors, opened = require("luamemo.nn.safetensors"), {}
    local real_open = safetensors.open
    safetensors.open = function(...)
        local w, why = real_open(...)
        opened[#opened + 1] = w
        return w, why
    end
    local function still_open()
        local n = 0
        for _, w in ipairs(opened) do if w._map.ptr then n = n + 1 end end
        return n
    end
    H.put(base, "broken/model.safetensors","no weights")
    local s, err = gguf.summarize(MEMS, with({ gen_model = base .. "/broken" }))
    check("not a safetensors file: the file named", s == nil and err:find("/broken/model.safetensors", 1, true), err)
    H.put(base, "other/model.safetensors",H.safetensors({ x = { dtype = "F32", shape = { 1 }, data_offsets = { 0, 4 } } }, "\0\0\0\0"))
    s, err = gguf.summarize(MEMS, with({ gen_model = base .. "/other" }))
    check("another model's: the file named, and why", s == nil and err:find("/other/model.safetensors: not the stand-in", 1, true), err)
    check("the refused file is closed again", #opened > 0 and still_open() == 0, #opened .. " " .. still_open())
    says(GOOD)
    check("the next one that is right works", gguf.summarize(MEMS, CFG) ~= nil)
    check("… and is the one file open", still_open() == 1, still_open())
    says(GOOD)
    s = gguf.summarize(MEMS, with({ gen_model = SECOND }))
    check("another model named: that one is opened and answers, and the first is closed", s and s.metadata.model == "second-model"
        and log():find("load", 1, true) and still_open() == 1, log() .. still_open())
    says(GOOD)
    gguf.summarize(MEMS, with({ gen_model = SECOND, gen_n_ctx = 3000 }))
    check("… opened again for another context: still one", log():find("load ctx 3000", 1, true) and still_open() == 1, log() .. still_open())
    llm.release()
    check("letting go of the model closes its file", still_open() == 0, still_open())
    safetensors.open = real_open
    local gemma4, models = require("luamemo.nn.gemma4"), setmetatable({}, { __mode = "v" })
    local real_load = gemma4.load
    gemma4.load = function(...) models[1] = assert(real_load(...)); return models[1] end
    collectgarbage("stop")   -- (so that only release can have collected it)
    says(GOOD)
    assert(gguf.summarize(MEMS, CFG))
    local there = models[1] ~= nil
    llm.release()
    collectgarbage("restart")
    gemma4.load = real_load
    check("… the model is collected at once, its buffers with it", there and models[1] == nil)
    -- the memory too. glibc keeps freed blocks that lie below one still in use, as the engine's do: here 40 MB of them
    local ffi = require("luamemo.native.loader").ffi
    ffi.cdef("void *malloc(size_t n);")
    pcall(ffi.cdef, "void free(void *p);")
    local function private_mb()
        return tonumber((H.slurp("/proc/self/status") or ""):match("RssAnon:%s+(%d+) kB") or 0) / 1024
    end
    if not pcall(function() return ffi.C.malloc_trim end) or private_mb() == 0 then
        print("[SKIP] the memory given back: only glibc keeps it, and Linux shows it")
        return
    end
    assert(gguf.summarize(MEMS, CFG))
    local blocks = {}
    for i = 1, 400 do blocks[i] = ffi.C.malloc(100000); ffi.fill(blocks[i], 100000, 1) end
    local last = ffi.C.malloc(100000)   -- (above them all: a smaller one could go into a gap below them)
    for i = 1, 400 do ffi.C.free(blocks[i]) end
    local before = private_mb()
    llm.release()
    local after = private_mb()
    ffi.C.free(last)
    check("… and gives its memory back to the system", before - after > 30, ("%.0f MB, then %.0f"):format(before, after))
end)

section("memo maintain, memo doctor and the MCP server", function()
    local p = H.summarized_project(base .. "/project", ("XDG_DATA_HOME=%s MEMO_GEN_MODEL=%s LUA_INIT=@%s"):format(
        q(base .. "/data"), q(FOLDER), STAND))
    local NOTES = { "The staging port is 8081", "The staging port is 8082", "The staging port is 8083" }
    p.write("repo:one", NOTES)
    says([[The port", "body": ["8081"]} ]])
    local out, code = p.memo("maintain --scope repo:one --summarize --max-seconds 30")
    local s, n = p.rows("repo:one")
    check("maintain, an answer that is not whole: no summary, the three notes as they were, and it says why", #s == 0 and n == 3
        and out:find("does not hold the texts asked for", 1, true), ("exit %d, %d, %d: %s"):format(code, #s, n, out))
    says(GOOD)
    out, code = p.memo("maintain --scope repo:one --summarize --max-seconds 30")
    s, n = p.rows("repo:one")
    check("maintain (MEMO_SUMMARIZER_ADAPTER unset): the summary is stored, the notes folded behind it", code == 0 and #s == 1 and n == 0
        and s[1].title == "The port" and s[1].body == "The staging port is 8081." and s[1].model == "my-model", out)
    check("… with MEMO_MAINTAIN_THREADS, 2", log():find("threads 2", 1, true), log())

    says(GOOD)
    out = p.memo("doctor")
    check("doctor names the model, its engine and the summarizer", out:find("language model: my-model\n", 1, true)
        and out:find("gemma4  (luamemo's own engine)", 1, true) and out:find("summarizer:   gguf", 1, true), out)
    check("… without opening it", log() == "", log())
    out = p.memo("doctor", "MEMO_GEN_MODEL=/no/such/model.gguf")
    check("doctor says that a .gguf is not there", out:find("model.gguf  (there is no file /no/such/model.gguf)", 1, true), out)
    out = p.memo("doctor", "MEMO_GEN_MODEL=gemma-4-E2B")
    check("doctor says why a model can't be used", out:find("gemma-4-E2B  (gemma-4-E2B: not installed — memo model install gemma-4-E2B)", 1, true)
        and out:find("summarizer:   noop", 1, true), out)
    check("… and names no chat format for it", not out:find("format:", 1, true), out)

    p.write("repo:two", NOTES)
    p.write("repo:three", NOTES)
    says(GOOD)
    local r, stderr = H.mcp(p.env, { { "memory_summarize", { scope = "repo:two" } }, { "memory_summarize", { scope = "repo:three" } } })
    for i, scope in ipairs({ "repo:two", "repo:three" }) do
        s, n = p.rows(scope)
        check("the MCP server's memory_summarize stores one too (" .. scope .. ")", #s == 1 and n == 0 and s[1].model == "my-model",
            json.encode(r[i] or {}) .. stderr)
    end
    -- (the prompt's length is counted, then it is asked: one open model serves both)
    check("… the model opened once for each call, not kept between them", H.count_of(log(), "load ctx") == 2, log())
end)

section("the bench measures this same path", function()
    local dbfile = base .. "/bench-tiny.db"
    H.bench_db(dbfile, { "The staging port is 8081", "The staging port is 8082", "The staging port is 8083", "The staging port is 8084" })
    local function bench(flags, model)
        return H.sh(("LUA_INIT=@%s %s eval/summarizer_bench.lua --db %s --batches 2 --size 2 --backend gguf --gguf-model %s %s 2>&1"):format(
            q(STAND), q(H.lua_bin()), q(dbfile), q(model or FOLDER), flags))
    end
    says(GOOD)
    local out, code = bench("--threads 1")
    check("its summaries are the summarizer's", code == 0 and out:find("in-process my-model", 1, true) and out:find("parsed 100 %% strict, 100 %% lenient") and out:find("format gemma4", 1, true), out)
    check("… asked with the length rule, in the bench's context, with its threads", sent():find("Keep the body under 1500", 1, true)
        and log():find("load ctx 6000", 1, true) and log():find("threads 1", 1, true), log())
    says([[The port", "body": 5} ]])
    out, code = bench("--full")
    check("an answer that is none: not parsed, and why", code == 0 and out:find("NOT parsed: the answer", 1, true) and log():find("load ctx 4096", 1, true), out)
    check("… and with no summary at all, no share of facts kept is claimed", out:find("no summary to measure", 1, true) and not out:find("keeps", 1, true), out)
    says("The port\nThe staging port is 8081.")
    out, code = bench("--prompt plain")
    check("--prompt plain: the answer's first line is the title", code == 0 and out:find("parsed 100 %% strict"), out)
    check("… its line in place of the JSON one, beside the length rule", sent():find("Write the note as plain text", 1, true)
        and sent():find("Keep the body under 1500", 1, true) and not sent():find("Output JSON", 1, true), sent())
    out, code = bench("", base .. "/empty")
    check("a model that can't be used: the reason and exit 1, no result about it", code == 1 and out:find("holds no model.safetensors", 1, true)
        and not out:find("parsed", 1, true), out)
end)

T.finish()
