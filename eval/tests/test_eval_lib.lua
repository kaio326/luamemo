-- eval/tests/test_eval_lib.lua — the helpers every eval runner shares (eval/lib.lua): the seeded generator gives the
-- same numbers as the copies it replaced (results that depend on a seed must not move), the shuffle is a
-- deterministic permutation, JSON Lines errors name the bad line, the mean and the median are those, text for a
-- terminal loses its escape sequences, and every runner's --embedder is set up one way (embedder_setup).
--
-- Run: luajit eval/tests/run.lua --only eval_lib   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("eval lib")
local check, section = T.check, T.section
local lib = require("eval.lib")

section("the seeded generator: the same sequence as the runners' own copies had", function()
    -- the copy corpus_run.lua and corpus/sources.lua carried (state 0 becomes 1)
    local function old_lcg(seed)
        local state = (tonumber(seed) or 1) % 2147483647
        if state == 0 then state = 1 end
        return function(n) state = (state * 48271) % 2147483647; return (state % n) + 1 end
    end
    local same = true
    for _, seed in ipairs({ 1, 7, 42, 0, 2147483647, 123456789, -5, "17" }) do
        local a, b = lib.rng(seed), old_lcg(seed)
        for _ = 1, 50 do if a(97) ~= b(97) then same = false end end
    end
    check("rng matches the old copy for every seed tried (0, the modulus, negative and text included)", same)
    -- the float copy corpus/simulate.lua carried
    local function old_float(seed)
        local state = (tonumber(seed) or 1) % 2147483647
        if state == 0 then state = 1 end
        return function() state = (state * 48271) % 2147483647; return state / 2147483647 end
    end
    local fa, fb, fsame = lib.uniform(99), old_float(99), true
    for _ = 1, 50 do local x, y = fa(), fb(); if x ~= y or x <= 0 or x >= 1 then fsame = false end end
    check("uniform matches the old float copy and stays in (0, 1)", fsame)
    local r1, r2, differ = lib.rng(1), lib.rng(2), false
    for _ = 1, 20 do if r1(1000) ~= r2(1000) then differ = true end end
    check("another seed gives other numbers", differ)
end)

section("shuffle", function()
    local list = {}
    for i = 1, 30 do list[i] = i end
    local a, b = lib.shuffle(list, lib.rng(5)), lib.shuffle(list, lib.rng(5))
    check("deterministic for one seed", table.concat(a, ",") == table.concat(b, ","))
    check("a permutation that changed the order", #a == 30 and table.concat(a, ",") ~= table.concat(list, ","))
    local seen, all = {}, true
    for _, v in ipairs(a) do seen[v] = true end
    for i = 1, 30 do if not seen[i] then all = false end end
    check("…holding every element once", all)
    check("the input is left as it was", list[1] == 1 and list[30] == 30)
    -- the in-place copy corpus/sources.lua carried
    local old = { unpack(list) }
    local state = 11 % 2147483647
    for i = #old, 2, -1 do
        state = (state * 48271) % 2147483647
        local j = (state % i) + 1
        old[i], old[j] = old[j], old[i]
    end
    check("the same order as the old in-place shuffle for the same seed", table.concat(lib.shuffle(list, lib.rng(11)), ",") == table.concat(old, ","))
end)

section("JSON Lines", function()
    local path = H.tmp_path("lib_jsonl_" .. os.time())
    H.write_file(path, '{"a":1}\n\n  \n{"b":"x"}\n')
    local rows = lib.read_jsonl(path)
    check("blank lines are skipped, objects read in order", #rows == 2 and rows[1].a == 1 and rows[2].b == "x")
    H.write_file(path, '{"a":1}\nnot json\n')
    local ok, err = pcall(lib.read_jsonl, path)
    check("a corrupt line is an error naming the file and the line", not ok and tostring(err):find(":2: not a JSON object", 1, true) ~= nil, err)
    for _, bad in ipairs({ "[1,2]", "[]", "7", '"x"', "true", "null" }) do
        H.write_file(path, '{"a":1}\n' .. bad .. "\n")
        local bok, berr = pcall(lib.read_jsonl, path)
        check(("non-object JSON (%s) fails on line 2"):format(bad),
            not bok and tostring(berr):find(":2: not a JSON object", 1, true) ~= nil, berr)
    end
    H.write_file(path, '{"a":1}\n{}\n')
    check("an empty JSON object is accepted", #lib.read_jsonl(path) == 2)
    os.remove(path)
    check("a missing file is an error", not pcall(lib.read_jsonl, path))
    check("…unless missing_ok, then it is empty", #lib.read_jsonl(path, { missing_ok = true }) == 0)
end)

section("mean and median", function()
    check("the mean, and nil for none (never 0, which would read as a measurement)", lib.mean({ 1, 2, 6 }) == 3 and lib.mean({}) == nil)
    check("odd count", lib.median({ 3, 1, 2 }) == 2)
    check("even count: the mean of the two middle values", lib.median({ 4, 1, 3, 2 }) == 2.5)
    check("none: nil", lib.median({}) == nil)
    local t = { 5, 1, 4 }
    lib.median(t)
    check("the input is not sorted in place", t[1] == 5 and t[2] == 1 and t[3] == 4)
end)

section("text for a terminal", function()
    local s = lib.screen("ok\27[2J\27]0;title\7 done\r\nnext\tcol\0end")
    check("escape, bell, carriage return and NUL become '?'", not s:find("[\27\7\r%z]") and s:find("ok?[2J?]0;title? done?", 1, true) ~= nil, s)
    check("line breaks and tabs stay", s:find("\nnext\tcol", 1, true) ~= nil)
    local c1 = lib.screen("a\194\1552J\194\1570;pwn\194\156\194\128\194\159b")
    check("UTF-8 C1 control characters become '?'", c1 == "a?2J?0;pwn???b", c1)
    check("non-breaking space and UTF-8 are unchanged", lib.screen("a\194\160b café — naïve") == "a\194\160b café — naïve")
    check("nil is an empty string", lib.screen(nil) == "")
end)

section("the runners' --embedder (one setup for all of them)", function()
    local function setup(name, vars)
        return H.with(os, "getenv", function(k) return (vars or {})[k] end, lib.embedder_setup, name, { keep = 1 })
    end
    local s = setup("hash")
    check("hash: in process at 384, the caller's own settings kept", s and s.embedder_local == "hash" and s.embed_dim == 384
        and s.keep == 1)
    s = setup("gguf", { MEMO_GGUF_MODEL = "/m/x.gguf", MEMO_GGUF_DIM = "512" })
    check("gguf: MEMO_GGUF_MODEL at MEMO_GGUF_DIM", s and s.embedder_local == "gguf_ffi" and s.embedder_model == "/m/x.gguf"
        and s.embed_dim == 512)
    s = setup("tei", { TEI_URL = "" })
    check("tei: an empty variable counts as unset; the defaults and the long timeout", s and s.embedder_adapter == "tei"
        and s.embedder_url == "http://127.0.0.1:8081/embed" and s.embed_dim == 1024 and s.embed_timeout_ms == 120000)
    s = setup("ollama", { OLLAMA_MODEL = "m", OLLAMA_DIM = "64" })
    check("ollama: its _MODEL and _DIM", s and s.embedder_adapter == "ollama" and s.embedder_model == "m" and s.embed_dim == 64)
    local none, why = setup("openai")
    check("openai without OPENAI_API_KEY: refused", none == nil and tostring(why):find("OPENAI_API_KEY", 1, true) ~= nil, why)
    none, why = setup("static", { MEMO_STATIC_MODEL = "/nowhere/model" })
    check("static whose model isn't there: refused, said", none == nil and tostring(why):find("--embedder static", 1, true) ~= nil
        and tostring(why):find("not a folder", 1, true) ~= nil, why)
    local b = lib.blend_setup({ keep = 1 }, "0.5")
    check("--weights 0.5: vector 0.5, fts 0.5, the caller's settings kept", b and b.hybrid_weights.vector == 0.5
        and b.hybrid_weights.fts == 0.5 and b.keep == 1)
    local bad, bwhy = lib.blend_setup({}, "1.5")
    check("--weights outside 0..1 (or not a number): refused", bad == nil and lib.blend_setup({}, "x") == nil
        and lib.blend_setup({}, "-0.1") == nil and tostring(bwhy):find("from 0 to 1", 1, true) ~= nil, bwhy)
    none, why = setup("word2vec")
    check("an unknown name: refused, the known ones named", none == nil
        and tostring(why):find("hash, static, gguf, ollama, tei, openai", 1, true) ~= nil, why)
end)

section("a SPEC's embedder as a project runs it (spec_setup; the grammar is test_golden_run's)", function()
    local s = lib.spec_setup(lib.parse_spec("hash"), { keep = 1 })
    check("hash: as --embedder hash, the caller's own kept", s and s.embedder_local == "hash" and s.embed_dim == 384 and s.keep == 1)
    s = lib.spec_setup(lib.parse_spec("gguf:/m/x.gguf:512:auto"), { embed_prompts = "none" })
    check("gguf: the model, its dimension, the SPEC's prompts", s and s.embedder_local == "gguf_ffi"
        and s.embedder_model == "/m/x.gguf" and s.embed_dim == 512 and s.embed_prompts == "auto")
    local none, why = lib.spec_setup(lib.parse_spec("static:/nowhere/model"), {})
    check("static whose model isn't there: refused with resolve's reason", none == nil
        and tostring(why):find("doesn't load", 1, true) ~= nil and tostring(why):find("not a folder", 1, true) ~= nil, why)
    none, why = lib.spec_setup(lib.parse_spec("static:/m/potion:nocap"), {})
    check("static:…:nocap is no setting: refused, named", none == nil and tostring(why):find("nocap", 1, true) ~= nil, why)
    none, why = lib.spec_setup(lib.parse_spec("spike:bert:/m/minilm"), {})
    check("a spike model is no setting: refused, named", none == nil and tostring(why):find("spike", 1, true) ~= nil, why)
end)

section("a runner's whole setup (runner_setup): a refused value exits 2 with the reason", function()
    local function run(args, vars)
        local exited
        local s = H.with(lib, "usage_exit", function(why) exited = why; return nil end, function()
            return H.with(os, "getenv", function(k) return (vars or {})[k] end, lib.runner_setup, { keep = 1 }, args)
        end)
        return s, exited
    end
    local s, exited = run({ embedder = "hash", weights = "0.6", summarizer_model = "qwen" },
        { EMBED_PROMPTS = "none", OLLAMA_SUMMARIZER_URL = "http://h:1/g" })
    check("embedder, prompts, summarizer and blend, the caller's own kept", exited == nil and s and s.embedder_local == "hash"
        and s.embed_prompts == "none" and s.summarizer_adapter == "ollama" and s.summarizer_url == "http://h:1/g"
        and s.summarizer_model == "qwen" and s.hybrid_weights.vector == 0.6 and s.keep == 1)
    s = run({ embedder = "hash" }, { EMBED_PROMPTS = "" })
    check("no --weights, no --summarizer-model, an empty EMBED_PROMPTS: none of them set", s and s.hybrid_weights == nil
        and s.summarizer_model == nil and s.embed_prompts == nil)
    s, exited = run({ embedder = "static" }, { MEMO_STATIC_MODEL = "/nowhere/model" })
    check("a refused --embedder: usage_exit with the reason", s == nil and tostring(exited):find("--embedder static", 1, true) ~= nil,
        exited)
    s, exited = run({ embedder = "hash", weights = "2" })
    check("a refused --weights: usage_exit with the reason", s == nil and tostring(exited):find("from 0 to 1", 1, true) ~= nil,
        exited)
    local out, code = H.sh("MEMO_STATIC_MODEL=/nowhere/model " .. H.lua_bin() .. " eval/clustering_probe.lua --embedder static"
        .. " --db /nowhere/bench.db </dev/null")
    check("clustering_probe: a refused --embedder static exits 2 with the reason (not the corpus' embedder)", code == 2
        and out:find("--embedder static", 1, true) ~= nil, out)
end)

T.finish()
