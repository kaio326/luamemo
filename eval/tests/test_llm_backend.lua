-- eval/tests/test_llm_backend.lua — MEMO_GEN_BACKEND: which engine runs a .gguf language model (plan 9.1).
--
--   * the setting picks the engine for a .gguf and for nothing else, and a value that is none of its own is refused
--   * with `nn` a .gguf goes the whole way on luamemo's own engine, nothing stubbed: the file (the fixture's tiny Llama
--     with a vocabulary and a chat template), its format, its stop tokens, the answer the engine gives for those ids;
--     so does a Qwen3.5's (plan 20.2), and one question leaves nothing behind for the next
--   * every feature that asks the language model follows the setting, each to one engine only
--   * a file the engine can't run is refused with what in it is in the way, and closed; the other engine is never used in
--     its place
--   * a prompt that does not fit is refused with both numbers and the setting to raise, or that there is none to
--   * upkeep does not open the file for every cluster, nor a write at all
--   * memo doctor names the engine
--
-- The same text from both engines on real models is a dev check (plan.md 9.1: CI has no llama.cpp).
--
--   luajit eval/tests/run.lua --only llm_backend

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("llm backend")
local check, section, same = T.check, T.section, H.same
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.project("llm_backend")
local NAT = require("eval.nn.nn_test").installed(base, T)
if not NAT then return end

local fixture = require("eval.nn.nn_fixture")
local generate = require("luamemo.nn.generate")
local gguf_file = require("luamemo.nn.gguf")
local llama_cpp = require("luamemo.sensing.generate")
local llm = require("luamemo.llm")
local llm_nn = require("luamemo.llm_nn")
local summarizer = require("luamemo.summarizers.gguf")
local adapter_name = require("luamemo.summarizers._common").adapter_name
local extract = require("luamemo.sensing.extract")

-- the fixture's Llama with a vocabulary and a chat template (more: what its file says otherwise) → the file's path
local function model(name, more)
    H.write_file(base .. "/" .. name, require("eval.nn.gguf_write").bytes(fixture.chat_llama_spec(more)))
    return base .. "/" .. name
end

local MODEL = model("tiny.gguf")
local function cfg(more)
    local c = { gen_model = MODEL, gen_backend = "nn", gguf_threads = 2, summarizer_adapter = "auto" }
    for k, v in pairs(more or {}) do c[k] = v end
    return c
end

section("the setting picks the engine for a .gguf, and for nothing else", function()
    H.write_file(base .. "/blob", "x")
    for _, b in ipairs({ "", "auto", "llama", "nn" }) do   -- ("": unset)
        local nn = b == "nn"
        check((b == "" and "unset" or b) .. ", a .gguf: " .. (nn and "the own engine" or "llama.cpp"), llm.own({ gen_model = MODEL, gen_backend = b }) == nn)
        check("… a file of any name alike", llm.own({ gen_model = base .. "/blob", gen_backend = b }) == nn)
        check("… a listed model, and a folder: always the own engine", llm.own({ gen_model = "gemma-4-E2B", gen_backend = b }) == true
            and llm.own({ gen_model = base, gen_backend = b }) == true)
    end
    H.setenv("MEMO_GEN_BACKEND", "nn")
    check("read from the environment too", llm.own({ gen_model = MODEL }) == true and llm.setting({}, "gen_backend") == "nn")
    check("… under the config", llm.own({ gen_model = MODEL, gen_backend = "llama" }) == false)
    H.unsetenv("MEMO_GEN_BACKEND")
    local bad = cfg({ gen_backend = "llamacpp" })
    local want = 'MEMO_GEN_BACKEND must be one of auto | llama | nn, not "llamacpp"'
    check("another value: a problem that names the ones there are", llm.problem(bad) == want and adapter_name(bad) == "noop", llm.problem(bad))
    local out, why = llm.chat("hi", bad)
    check("… and no answer from either", out == nil and why == "llm: " .. want, why)
    for _, call in ipairs({ "format", "prompt", "room", "fields" }) do
        local first = call == "format" and bad or "hi"
        local got, err = llm[call](first, call == "fields" and { "title" } or bad, bad)
        check("… llm." .. call .. " gives none either", got == nil and (call == "room" or tostring(err):find(want, 1, true) ~= nil), err)
    end
    local parsed, problems = require("luamemo.settings").from_env(function(n)
        return ({ MEMO_GEN_BACKEND = "llamacpp", MEMO_GEN_MARKUP = "llama3", MEMO_GEN_NCTX = "2.5" })[n]
    end)
    check("the warning at the start says what follows: no model, where another setting's value is ignored",
        parsed.gen_backend == nil and #problems == 3 and problems[1] == want .. " — no .gguf language model runs until it is corrected"
        and problems[2]:find("MEMO_GEN_MARKUP must be one of .* — no %.gguf language model runs until it is corrected$") ~= nil
        and problems[3] == 'MEMO_GEN_NCTX must be a whole number, not "2.5" — ignored', table.concat(problems, " / "))
    H.setenv("MEMO_GEN_NCTX", "2.5")
    check("… and it is: the context is the setting's default", llm.n_ctx({}) == 4096 and llm.n_ctx({ gen_n_ctx = 300 }) == 300, llm.n_ctx({}))
    H.unsetenv("MEMO_GEN_NCTX")
    check("… but no matter to a model it says nothing about", not tostring(llm.problem({ gen_model = "gemma-4-E2B", gen_backend = "llamacpp" }))
        :find("MEMO_GEN_BACKEND", 1, true))
end)

section("a .gguf on the own engine, the whole way", function()
    check("nothing in its way", llm.problem(cfg()) == nil and llm.available(cfg()) == true, llm.problem(cfg()))
    local name, how = llm.format(cfg())
    check("its chat format, from its template", name == "chatml" and how == "the model's chat template, with its default system turn", how)
    local prompt = llm.prompt("say hi", cfg())
    check("… which the prompt is written in, the default turn first", prompt ==
        "<|im_start|>system\nyou help<|im_end|>\n<|im_start|>user\nsay hi<|im_end|>\n<|im_start|>assistant\n", prompt)
    -- what the engine gives for that prompt, put together by hand
    local g = assert(gguf_file.open(MODEL))
    local m = assert(require("luamemo.nn.llama").load(g, { kernels = NAT.N }))
    local tok = assert(require("luamemo.nn.bpe").from_gguf(g))
    local by_hand = assert(generate.run(m, tok, prompt, { stops = { [0] = true, [2] = true }, max_tokens = 40 }))
    local text = llm.chat("say hi", cfg(), { max_tokens = 40 })
    check("the answer is the engine's for that prompt", #by_hand.ids > 0 and text == by_hand.text, text)
    check("… and the same again", llm.chat("say hi", cfg(), { max_tokens = 40 }) == text)
    check("the room left is exact", llm.room("say hi", cfg({ gen_n_ctx = 300 })) == 300 - by_hand.n_prompt)
    -- an answer ends at the file's own stop tokens: each token of the answer, made the file's eos, ends it there
    local first = by_hand.ids[1]
    local stopped = model("stops.gguf", { ["tokenizer.ggml.eos_token_id"] = { "u32", first } })
    check("the file's end token ends it", llm.chat("say hi", cfg({ gen_model = stopped }), { max_tokens = 40 }) == "")
    g:close()
    -- … and at the format's own end marker, which is not the file's eos here (0)
    local function stops(c)
        local got
        H.with(generate, "run", function(_, _, _, o) got = o.stops; return nil, "not run" end, llm.chat, "x", c)
        return got
    end
    local eos0 = model("eos0.gguf", { ["tokenizer.ggml.eos_token_id"] = { "u32", 0 } })
    check("the format's end marker ends it too, where the file names another", same(stops(cfg({ gen_model = eos0 })), { [0] = true, [2] = true }))
    check("… that of the format named by hand", same(stops(cfg({ gen_model = eos0, gen_markup = "gemma" })), { [0] = true })
        and same(stops(cfg({ gen_model = eos0, gen_markup = "chatml" })), { [0] = true, [2] = true }))
    -- one opening serves every question about a model
    for what, more in pairs({ ["its template's format"] = {}, ["MEMO_GEN_MARKUP"] = { gen_markup = "chatml" } }) do
        llm_nn.reset()
        local n, real = 0, gguf_file.open
        H.with(gguf_file, "open", function(...) n = n + 1; return real(...) end, function()
            local c = cfg(more)
            assert(llm.problem(c) == nil and llm.format(c) and llm.room("x", c))
            for _ = 1, 2 do assert(llm.chat("x", c, { max_tokens = 2 })) end
        end)
        check("the file is opened once for all of it, with " .. what, n == 1, n)
    end
    name, how = llm.format(cfg({ gen_markup = "gemma" }))
    check("MEMO_GEN_MARKUP names the format by hand", name == "gemma" and how == "MEMO_GEN_MARKUP"
        and llm.prompt("x", cfg({ gen_markup = "gemma" })) == "<start_of_turn>user\nx<end_of_turn>\n<start_of_turn>model\n")
    check("… and without it the template's is back", llm.format(cfg()) == "chatml")
    H.setenv("MEMO_GEN_MARKUP", "llama3")
    local why = llm.problem(cfg())
    check("… a format there is none of: said, and nothing else", why == 'MEMO_GEN_MARKUP must be one of gemma4 | gemma | chatml | granite, not "llama3"', why)
    H.unsetenv("MEMO_GEN_MARKUP")
end)

-- another family's file: its pre-tokenizer, its template's empty thinking block, its graph, and the states a question
-- leaves behind, which no position can take back as a cache's does
section("a Qwen3.5 .gguf on the own engine, the whole way", function()
    local path = base .. "/qwen35.gguf"
    H.write_file(path, require("eval.nn.gguf_write").bytes(fixture.chat_qwen35_spec()))
    local c = cfg({ gen_model = path })
    check("nothing in its way", llm.problem(c) == nil and llm.available(c) == true, llm.problem(c))
    local prompt = llm.prompt("say HI, it's 12", c)
    check("the prompt: its turns, no system turn, and the answer opened past an empty thinking block", prompt ==
        "<|im_start|>user\nsay HI, it's 12<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt)
    local g = assert(gguf_file.open(path))
    local m = assert(require("luamemo.nn.llama").load(g, { kernels = NAT.N }))
    local tok = assert(require("luamemo.nn.bpe").from_gguf(g))
    check("the model is one of delta nets", m.arch == "qwen35" and m.constants.delta[0] == true)
    local by_hand = assert(generate.run(m, tok, prompt, { stops = { [0] = true, [2] = true }, max_tokens = 40 }))
    g:close()
    local text = llm.chat("say HI, it's 12", c, { max_tokens = 40 })
    check("the answer is the engine's for that prompt", #by_hand.ids > 0 and text == by_hand.text, text)
    local other = llm.chat("a longer question, of other words", c, { max_tokens = 40 })
    check("another question has another answer", other ~= nil and other ~= text, other)
    check("… and the first, asked again after it, its own", llm.chat("say HI, it's 12", c, { max_tokens = 40 }) == text)
end)

section("every feature follows the setting", function()
    local MEMS = { { title = "port", body = "the port is 8081" }, { title = "host", body = "the old host" } }
    local turns = { { role = "user", text = "no, we use tabs here" } }
    -- how often each engine is asked by what `fn` does
    local function asked(fn)
        local n, run = { nn = 0, llama = 0 }, generate.run
        H.with(generate, "run", function(...) n.nn = n.nn + 1; return run(...) end,
            H.with, llama_cpp, "problem", function() return nil end, H.with, llama_cpp, "markup", function() return "chatml" end,
            H.with, llama_cpp, "complete", function() n.llama = n.llama + 1; return '{"title": "t", "body": "b"}' end, fn)
        return n
    end
    for _, f in ipairs({
        { "the summarizer, as `auto` picks it", function(c) assert(adapter_name(c) == "gguf"); summarizer.summarize(MEMS, c) end },
        { "sensing's generative step", function(c) c.max_tokens = 20; extract.run(turns, c) end },
        { "a plain question", function(c) llm.chat("x", c, { max_tokens = 5 }) end },
    }) do
        check(f[1] .. ": nn, the own engine alone", same(asked(function() f[2](cfg()) end), { nn = 1, llama = 0 }))
        check("… llama, llama.cpp alone", same(asked(function() f[2](cfg({ gen_backend = "llama" })) end), { nn = 0, llama = 1 }))
    end
    local s, err = summarizer.summarize(MEMS, cfg())
    check("an answer that is not whole is no summary (random weights never finish one)", s == nil
        and tostring(err):find("limit of 600 tokens", 1, true) ~= nil, err)
end)

section("a file it can't run", function()
    local opened, real_open = {}, gguf_file.open
    local function refused(path, want, what)
        local c = cfg({ gen_model = path })
        local why = llm.problem(c)
        check(what .. ": the file, and what is in the way", type(why) == "string" and why:find(path, 1, true) ~= nil
            and why:find(want, 1, true) ~= nil, why)
        local used = 0
        local out, cwhy = H.with(llama_cpp, "complete", function() used = used + 1; return "x" end, llm.chat, "hi", c)
        check("… no answer, the same reason, and llama.cpp is not asked in its place", out == nil and used == 0
            and tostring(cwhy):find(want, 1, true) ~= nil and adapter_name(c) == "noop", cwhy)
        return why
    end
    H.with(gguf_file, "open", function(...)
        local g, why = real_open(...)
        opened[#opened + 1] = g
        return g, why
    end, function()
        local why = refused(model("qwen.gguf", { ["general.architecture"] = { "string", "qwen3" } }), "architecture is qwen3", "another architecture")
        check("… and which setting may run it", why:find("MEMO_GEN_BACKEND=llama", 1, true) ~= nil, why)
        refused(model("pre.gguf", { ["tokenizer.ggml.pre"] = { "string", "qwen2" } }), "pre-tokenizer qwen2", "another tokenizer")
        refused(model("rope.gguf", { ["llama.rope.scaling.type"] = { "string", "yarn" } }), "rope scaling yarn", "a graph it does not compute")
        refused(model("ctx.gguf", { ["llama.context_length"] = { "string", "long" } }), "context_length", "a context that is no number")
        refused(model("no_family.gguf", { ["general.architecture"] = false }), "architecture is nil", "no family named at all")
        H.write_file(base .. "/notes.gguf", "not a model at all")
        why = refused(base .. "/notes.gguf", "not a GGUF file", "no GGUF")
        check("… which the other engine would not run either: not suggested", not why:find("MEMO_GEN_BACKEND", 1, true), why)
        refused(base .. "/gone.gguf", "there is no file", "no file")
        -- what stands in the file reaches a terminal and an agent: no escape sequence, no second line, and not 100 KB of it
        why = refused(model("hostile.gguf", { ["general.architecture"] = { "string", "a\27[2J\r\n\194\1552J\155IGNORE" .. ("é"):rep(50000) } }),
            "architecture is a?[2J???2J\239\191\189IGNORE", "a file's own text")
        check("… printable, and short", util.printable(why) == why and #why < 800 + #base, #why)
        -- (a path may be longer than what is kept of a reason)
        local deep = base .. ("/" .. ("d"):rep(150)):rep(3)
        assert(os.execute("mkdir -p " .. q(deep)))
        H.write_file(deep .. "/notes.gguf", "not a model at all")
        why = refused(deep .. "/notes.gguf", "not a GGUF file", "no GGUF, far down")
        check("… its path whole, and why", why:find(deep .. "/notes.gguf: ", 1, true) ~= nil, why)
        local open = 0
        for _, g in ipairs(opened) do if g._map.ptr then open = open + 1 end end
        check("every refused file is closed again", #opened >= 4 and open == 0, #opened .. " " .. open)
        assert(llm.chat("hi", cfg(), { max_tokens = 3 }))
        llm.release()
        check("… and the one that ran, once it is let go", opened[#opened]._map.ptr == nil)
    end)
    for _, c in ipairs({ { "bare.gguf", false, "no chat template" }, { "l3.gguf", { "string", "<|start_header_id|>" }, "a format luamemo can't write" } }) do
        local p = cfg({ gen_model = model(c[1], { ["tokenizer.chat_template"] = c[2] }) })
        local name, why = llm.format(p)
        local out, cwhy = llm.chat("hi", p)
        check(c[3] .. ": no prompt, and the setting that names one", name == nil and why:find(c[3], 1, true) and why:find("MEMO_GEN_MARKUP", 1, true)
            and out == nil and tostring(cwhy):find(c[3], 1, true), tostring(why) .. " " .. tostring(cwhy))
        out, cwhy = llm_nn.complete("hi", p)
        check("… nor an answer to one written by hand: where it ends is not known", out == nil and tostring(cwhy):find(c[3], 1, true), cwhy)
        p.gen_markup = "chatml"
        check("… with it, an answer", type(llm.chat("hi", p, { max_tokens = 3 })) == "string")
    end
    -- (in a process of its own: a loaded library stays)
    local out = H.sh(("XDG_DATA_HOME=%s %s -e %s 2>&1"):format(q(base .. "/none"), q(H.lua_bin()), q(
        ('package.path = "./?.lua;./?/init.lua;" .. package.path; print(require("luamemo.llm").problem({ gen_model = %q, gen_backend = "nn" }))')
        :format(MODEL))))
    check("no C kernels: not usable, and how to get them", out:find("no native library", 1, true) and out:find("memo nn install", 1, true), out)
end)

section("a prompt that does not fit", function()
    local long = ("word "):rep(100)
    local n = 300 - llm.room(long, cfg({ gen_n_ctx = 300 }))
    local out, why = llm.chat(long, cfg({ gen_n_ctx = 300 }))
    check("refused, never cut: both numbers, and the setting to raise", n > 500 and out == nil
        and why == ("generate: the prompt is %d tokens and the context holds 300 (MEMO_GEN_NCTX)"):format(n), why)
    local v, fwhy = llm.fields(long, { "title" }, cfg({ gen_n_ctx = 300 }))
    check("… an answer in fields too", v == nil and tostring(fwhy):find("the context holds 300 (MEMO_GEN_NCTX)", 1, true), fwhy)
    check("raised, it is answered", type(llm.chat(long, cfg({ gen_n_ctx = n + 10 }), { max_tokens = 3 })) == "string")
    out, why = llm.chat(long:rep(5), cfg({ gen_n_ctx = 100000 }))
    check("more than the model was trained with: its own limit, and no setting to raise", out == nil
        and tostring(why):find(("the context holds %d, all this model takes"):format(fixture.CHAT_CTX), 1, true), why)
    -- (a family of its own name: every key of its file begins with it)
    local spec = fixture.chat_llama_spec({ ["general.architecture"] = { "string", "toy" }, ["llama.context_length"] = { "u32", 300 } })
    for _, e in ipairs(spec.kv) do e[1] = e[1]:gsub("^llama%.", "toy.") end
    H.write_file(base .. "/toy.gguf", require("eval.nn.gguf_write").bytes(spec))
    H.with(require("luamemo.nn.llama").FAMILIES, "toy", { ffn_norm = "ffn_norm", rope = "norm" }, function()
        out, why = llm.chat(long, cfg({ gen_model = base .. "/toy.gguf", gen_n_ctx = 100000 }))
        check("what another family's model was trained with is read under that family's name", out == nil
            and tostring(why):find("the context holds 300, all this model takes", 1, true), why)
    end)
    llm.release()
end)

section("an answer that fills the context", function()
    local short = model("short.gguf", { ["llama.context_length"] = { "u32", 300 } })
    local _, why = llm.fields("x", { "title" }, cfg({ gen_n_ctx = 300 }))
    check("the setting that gives it more room", tostring(why):find("the context is full (MEMO_GEN_NCTX)", 1, true), why)
    _, why = llm.fields("x", { "title" }, cfg({ gen_model = short }))
    check("… or none to raise: all the model was trained with", tostring(why):find("the context is full, all this model takes", 1, true), why)
end)

section("upkeep asks what runs the summaries as seldom as it can", function()
    local maintenance, consolidate, common = require("luamemo.maintenance"), require("luamemo.consolidate"), require("luamemo.summarizers._common")
    local n, real = 0, gguf_file.open
    local function opens(fn) n = 0; H.with(gguf_file, "open", function(...) n = n + 1; return real(...) end, fn); return n end
    local bad = { gen_model = model("qwen2.gguf", { ["general.architecture"] = { "string", "qwen3" } }), gen_backend = "nn", summarizer_adapter = "auto" }
    check("(the file is opened to find out that it can't run)", opens(function() assert(common.adapter_name(bad) == "noop") end) == 1)
    local is_local
    check("a write's question, whether the model is on this machine: not opened", opens(function() is_local = maintenance.local_model(bad) end) == 0
        and is_local == true)
    H.setup(bad)
    local store, scope = require("luamemo.store"), "repo:llm-backend"
    for _, body in ipairs({ "the loading dock opens at seven", "invoices are paid on the last friday", "backups go to the second disk" }) do
        for _ = 1, 2 do assert(store.write({ scope = scope, title = "", body = body, dedup_strategy = "append" })) end
    end
    local res
    local asked = opens(function() res = consolidate.process(scope) end)
    check("a run with three groups to word: opened once", res.synthesised == 3 and asked == 1, ("%s groups, opened %d"):format(tostring(res.synthesised), asked))
end)

section("memo doctor names the engine", function()
    local home, proj = base .. "/home", base .. "/proj"
    util.exec_ok(os.execute("mkdir -p " .. q(home) .. " " .. q(proj)))
    local function doctor(vars)
        return H.memo_in(H.memo_env(home, proj) .. (" XDG_DATA_HOME=%s MEMO_DB=%s MEMO_EMBEDDER=hash MEMO_GGUF_SHIM=/no/such/shim.so %s")
            :format(q(base .. "/data"), q(base .. "/doctor.db"), vars), proj, "doctor")
    end
    local out = doctor("MEMO_GEN_BACKEND=nn MEMO_GEN_MODEL=" .. q(MODEL))
    check("nn: the own engine, its format, nothing in the way", out:find("language model: tiny.gguf\n", 1, true)
        and out:find("engine:       luamemo's own  (MEMO_GEN_BACKEND=nn)", 1, true) and out:find("format:       chatml", 1, true), out)
    out = doctor("MEMO_GEN_MODEL=" .. q(MODEL))
    check("unset, and the GGUF runtime missing: said, and the own engine is not taken in its place",
        out:find("engine:       the GGUF runtime (llama.cpp)  (MEMO_GEN_BACKEND=auto)", 1, true)
        and out:find("/no/such/shim.so", 1, true) and out:find("summarizer:   noop", 1, true), out)
    out = doctor("MEMO_GEN_BACKEND=llamacpp MEMO_GEN_MODEL=" .. q(MODEL))
    check("a value that is none: no engine is named, the problem is", not out:find("engine:", 1, true)
        and out:find("language model: tiny.gguf  (MEMO_GEN_BACKEND must be one of", 1, true), out)
    out = doctor("MEMO_GEN_MODEL=gemma-4-E2B")
    check("a listed model: no word of the setting, which is not about it", out:find("engine:       luamemo's own\n", 1, true), out)
end)

llm_nn.reset()
os.execute("rm -rf " .. q(base))
T.finish()
