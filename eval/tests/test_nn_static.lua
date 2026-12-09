-- eval/tests/test_nn_static.lua — luamemo.embedders.static (plan Phase 5.3): a Model2Vec static embedder in pure Lua.
-- The model is written here, at test time — an 8-token vocabulary whose rows are known — so every expected vector is
-- worked out by hand: the mean of the tokens' rows, the first max_tokens tokens only, [UNK] dropped after that cut,
-- L2-normalised when config.json says so; a text with no known token is the zero vector, never a NaN; the same text
-- gives the same vector; a folder luamemo can't use gives a reason. (Against the reference Model2Vec on real potion
-- models: eval/nn/static_check.lua, a development check.) As luamemo's embedder (plan Phase 5.4): through
-- luamemo.embed, the truncated flag, the MEMO_EMBED_DIM and missing-model messages, a model named later replacing the
-- loaded one; the setting's value and implied default, the model's name in the embedding-space signature, no task
-- prompts, the measured same-memory value.
--
-- Run: luajit eval/tests/run.lua --only nn_static   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn static")
local check, section = T.check, T.section
local util = require("luamemo.util")
local static = require("luamemo.embedders.static")

local base = H.tmp_path("nn_static_" .. (os.time() % 100000))
assert(os.execute("mkdir -p " .. util.shell_quote(base)))

-- The model (H.static_model): VOCAB's ids 0..7, row i = { i, 2i, -i, 1 } — distinct, easy to average by hand.
local VOCAB, DIM, row = H.STATIC.VOCAB, H.STATIC.DIM, H.STATIC.row
local function write_model(name, opts) return H.static_model(base .. "/" .. name, opts) end

local function mean_of(ids)
    local s = { 0, 0, 0, 0 }
    for _, id in ipairs(ids) do local r = row(id); for j = 1, DIM do s[j] = s[j] + r[j] end end
    for j = 1, DIM do s[j] = s[j] / #ids end
    return s
end
local function unit(v)
    local ss = 0
    for _, x in ipairs(v) do ss = ss + x * x end
    local out = {}
    for i, x in ipairs(v) do out[i] = x / math.sqrt(ss) end
    return out
end
local function close_to(a, b)
    if #a ~= #b then return false end
    for i = 1, #a do if math.abs(a[i] - b[i]) > 1e-6 then return false end end
    return true
end
local function show(v) local t = {} for i, x in ipairs(v) do t[i] = ("%.4f"):format(x) end return table.concat(t, " ") end

section("the vector is the mean of the tokens' rows, normalised", function()
    local m = assert(static.load(write_model("plain")))
    check("its size is the table's", m.dim == DIM and m.vocab_size == #VOCAB, m.dim)
    local v = m:embed("the memory")                                   -- ids 4, 5
    check("two tokens: the unit mean of rows 4 and 5", close_to(v, unit(mean_of({ 4, 5 }))), show(v))
    v = m:embed("The STORES")                                         -- the, store, ##s → 4, 6, 7
    check("lowercased, and a word split into pieces counts each piece", close_to(v, unit(mean_of({ 4, 6, 7 }))), show(v))
    local ss = 0
    for _, x in ipairs(v) do ss = ss + x * x end
    check("unit length", math.abs(ss - 1) < 1e-9, ss)
    check("the same text, the same vector", close_to(m:embed("the memory store"), m:embed("the memory store")))
    m:close()
end)

section("unknown tokens and empty text", function()
    local m = assert(static.load(write_model("unk")))
    local v = m:embed("the zebra memory")                             -- zebra → [UNK], dropped
    check("[UNK] is dropped from the mean", close_to(v, unit(mean_of({ 4, 5 }))), show(v))
    for _, text in ipairs({ "", "zebra quokka", "🙂" }) do
        local z = m:embed(text)
        local all_zero, nan = true, false
        for _, x in ipairs(z) do if x ~= 0 then all_zero = false end; if x ~= x then nan = true end end
        check(("no known token (%q): the zero vector, no NaN"):format(text), #z == DIM and all_zero and not nan, show(z))
    end
    m:close()
end)

section("only the first max_tokens tokens count, and [UNK] is dropped after that cut", function()
    local dir = write_model("cap")
    local m3 = assert(static.load(dir, { max_tokens = 3 }))
    local v = m3:embed("the memory store memory memory")              -- 4 5 6 | 5 5
    check("max_tokens 3: the first three tokens", close_to(v, unit(mean_of({ 4, 5, 6 }))), show(v))
    v = m3:embed("zebra zebra the store")                             -- [UNK] [UNK] 4 | 6: cut, then drop → { 4 }
    check("cut first, then drop [UNK] (as Model2Vec does): only 'the'", close_to(v, unit(mean_of({ 4 }))), show(v))
    m3:close()
    local all = assert(static.load(dir, { max_tokens = 0 }))
    v = all:embed("the memory store memory memory")
    check("max_tokens 0: every token", close_to(v, unit(mean_of({ 4, 5, 6, 5, 5 }))), show(v))
    all:close()
    local default = assert(static.load(dir))
    check("by default the cut is MAX_TOKENS (512, Model2Vec's)", default.max_tokens == static.MAX_TOKENS and static.MAX_TOKENS == 512)
    default:close()
    for _, bad in ipairs({ -1, 1.5, "x" }) do
        local t, err = static.load(dir, { max_tokens = bad })
        check(("max_tokens %s: refused, said"):format(tostring(bad)), t == nil and tostring(err):find("max_tokens", 1, true) ~= nil, err)
    end
end)

section("normalisation follows config.json", function()
    local m = assert(static.load(write_model("raw", { config = { normalize = false } })))
    local v = m:embed("the memory")
    check("normalize false: the plain mean", close_to(v, mean_of({ 4, 5 })), show(v))
    m:close()
    m = assert(static.load(write_model("nocfg", { config = false })))
    v = m:embed("the memory")
    check("no config.json: the plain mean (Model2Vec's default)", close_to(v, mean_of({ 4, 5 })), show(v))
    m:close()
end)

section("a folder luamemo can't use gives a reason", function()
    local t, err = static.load(base .. "/nowhere")
    check("no such folder: nil, said", t == nil and tostring(err):find("static", 1, true) ~= nil, err)
    local dir = write_model("weighted", { tensors = { embeddings = { dtype = "F32", rows = #VOCAB, dim = DIM },
        weights = { dtype = "F32", rows = #VOCAB, dim = 1, shape = { #VOCAB } } } })
    t, err = static.load(dir)
    check("a per-token \"weights\" tensor: refused (not implemented, not guessed)", t == nil
        and tostring(err):find("weights", 1, true) ~= nil, err)
    dir = write_model("f16", { tensors = { embeddings = { dtype = "F16", rows = #VOCAB, dim = DIM } } })
    t, err = static.load(dir)
    check("an embeddings table that is not F32: refused", t == nil and tostring(err):find("F16", 1, true) ~= nil, err)
    dir = write_model("short", { tensors = { embeddings = { dtype = "F32", rows = 5, dim = DIM } } })
    t, err = static.load(dir)
    check("a vocabulary with ids past the table's rows: refused (no read past it)", t == nil
        and tostring(err):find("rows", 1, true) ~= nil, err)
    dir = write_model("flat", { tensors = { embeddings = { dtype = "F32", rows = #VOCAB, dim = DIM, shape = { #VOCAB * DIM } } } })
    t, err = static.load(dir)
    check("an embeddings tensor that is not 2-D: refused", t == nil and tostring(err):find("rows", 1, true) ~= nil, err)
    dir = write_model("nowidth", { tensors = { embeddings = { dtype = "F32", rows = #VOCAB, dim = 0 } } })
    t, err = static.load(dir)
    check("rows of no width (shape Nx0, which safetensors allows): refused as that, not as a vocabulary problem",
        t == nil and tostring(err):find("rows of no width", 1, true) ~= nil, err)
end)

section("found and loaded once per setting; a reason whenever it can't be", function()
    local dir = write_model("cached")
    local cfg = { static_model = dir }
    static.reset()
    local loads, finds = 0, 0
    local real_load, real_locate = static.load, static.locate
    H.with(static, "locate", function(...) finds = finds + 1; return real_locate(...) end, H.with, static, "load",
        function(...) loads = loads + 1; return real_load(...) end, function()
            for _ = 1, 5 do static.embed("the memory", cfg) end
            static.dim(cfg)
        end)
    check("five embeds and a dim with one setting: the folder found once, loaded once (no lookup per embed)",
        finds == 1 and loads == 1, ("found %d, loaded %d"):format(finds, loads))
    local d, why = static.dim({ static_model = base .. "/nowhere/x" })
    check("dim of a model that isn't there: nil and the reason", d == nil and tostring(why):find("is not a folder", 1, true) ~= nil, why)
    local where, lwhy, spec = static.locate({ static_model = "potion-base-8M" })
    check("locate: a listed model not installed — nil, the install command, the setting's value", where == nil
        and tostring(lwhy):find("memo model install potion-base-8M", 1, true) ~= nil and spec == "potion-base-8M", lwhy)
    where, lwhy, spec = static.locate(cfg)
    check("locate: a folder — that folder", where == dir and spec == dir, lwhy)
    static.reset()
    -- calibrate's probe: a model that is there but doesn't answer is "selftest failed", with the reason
    local probe = require("luamemo.cli.probe")
    local real_getenv = os.getenv
    local env = function(k) if k == "MEMO_STATIC_MODEL" then return dir end return real_getenv(k) end
    local st = H.with(os, "getenv", env, H.with, static, "selftest", function() return false, "boom" end, probe.static_ready)
    check("static_ready: a model that doesn't answer — not ready, \"selftest failed\" and its reason", not st.ready
        and tostring(st.reason) == "selftest failed: boom", tostring(st.reason))
    static.reset()
end)

section("setup() refuses an in-process embedder of another size, and says where to look", function()
    local luamemo = require("luamemo")
    local dir = write_model("setup")
    local ok, err = pcall(luamemo.setup, { db = H.db_path("static_setup"), embedder_local = "static", static_model = dir,
        embed_dim = 384, embed_prompts = "none" })
    err = tostring(err)
    check("MEMO_EMBED_DIM 384, the model gives 4: setup fails naming the setting to change", not ok
        and err:find("the embedder gives 4, MEMO_EMBED_DIM is 384", 1, true) ~= nil
        and err:find("memo config set MEMO_EMBED_DIM 4", 1, true) ~= nil, err)
    check("… and the in-process embedder's hint (memo doctor, memo model status), not the HTTP one",
        err:find("memo model status", 1, true) ~= nil and not err:find("MEMO_EMBEDDER_URL", 1, true), err)
    -- (as config_from_env gives it when a URL is set: no in-process embedder — false, since setup merges)
    ok, err = pcall(luamemo.setup, { db = H.db_path("static_setup"), embedder_local = false,
        embedder_url = "http://127.0.0.1:9/embed", embedder_adapter = "ollama", embed_dim = 4, embed_timeout_ms = 500 })
    err = tostring(err)
    check("(control) an HTTP embedder that doesn't answer: the HTTP hint", not ok
        and err:find("MEMO_EMBEDDER_URL", 1, true) ~= nil, err)
    ok, err = pcall(luamemo.setup, { db = H.db_path("static_setup"), embedder_local = "static", static_model = dir,
        embed_dim = DIM, embed_prompts = "none" })
    check("(control) the right size: set up", ok, tostring(err))
    static.reset()
    require("luamemo.db").reset()
end)

section("calibrate: static is not checked when a better embedder is ready", function()
    local probe, C = require("luamemo.cli.probe"), require("luamemo.cli.calibrate")
    local root = base .. "/calroot"
    os.execute("mkdir -p " .. require("luamemo.util").shell_quote(root))
    local stubs = {
        gpu = function() return { ok = false, err = "none" } end,
        docker = function() return { ok = false, err = "none" } end,
        ollama = function() return { ok = true, value = "http://127.0.0.1:11434" } end,
        ram_mb = function() return { ok = true, value = 4096 } end,
        gguf = function() return { ok = false, missing = { "a C toolchain" } } end,
        ollama_ready = function(url) return { ready = true, url = url, model = "nomic-embed-text", dim = 768 } end,
        static_ready = function() error("static_ready must not run when a better embedder is ready") end,
    }
    local saved = {}
    for k, f in pairs(stubs) do saved[k] = probe[k]; probe[k] = f end
    local out = {}
    local ok, err = pcall(H.with, io, "write", function(...)
        for _, s in ipairs({ ... }) do out[#out + 1] = tostring(s) end
    end, C.run, { "--root", root })
    for k, f in pairs(saved) do probe[k] = f end
    local text = table.concat(out)
    check("the Static line: not checked (a better embedder is ready); its probe never ran", ok
        and text:find("Static: not checked (a better embedder is ready)", 1, true) ~= nil, ok and text:sub(1, 1500) or err)
end)

section("as luamemo's embedder (MEMO_EMBEDDER=static, plan Phase 5.4)", function()
    local embed = require("luamemo.embed")
    local dir = write_model("embedder")
    local cfg = { embedder_local = "static", static_model = dir, embed_dim = DIM, embed_prompts = "none" }
    embed.configure(cfg)
    local v, err, truncated = embed.embed("the memory")
    check("through luamemo.embed: the model's own vector, not truncated", v and close_to(v, unit(mean_of({ 4, 5 })))
        and truncated == false, tostring(err))
    local long = ("the "):rep(static.MAX_TOKENS + 1)
    v, err, truncated = embed.embed(long)
    check("more tokens than the model reads: embedded from the first 512, flagged truncated (the row records it)",
        v and close_to(v, unit(mean_of({ 4 }))) and truncated == true, tostring(err))
    check("static.dim: the configured model's size", static.dim(cfg) == DIM)
    embed.configure({ embedder_local = "static", static_model = dir, embed_dim = 384 })
    v, err = embed.embed("the memory")
    check("MEMO_EMBED_DIM of another size: refused, with the setting to change", v == nil
        and tostring(err):find("memo config set MEMO_EMBED_DIM " .. DIM, 1, true) ~= nil, err)
    embed.configure({ embedder_local = "static", static_model = base .. "/nowhere/x", embed_dim = DIM })
    v, err = embed.embed("the memory")
    check("a model folder that isn't there: refused, named", v == nil and tostring(err):find("is not a folder", 1, true) ~= nil, err)
    embed.configure({ embedder_local = "static", static_model = "potion-base-8M", embed_dim = 256 })
    v, err = embed.embed("the memory")
    check("a listed model not installed: refused, with the install command", v == nil
        and tostring(err):find("memo model install potion-base-8M", 1, true) ~= nil, err)
    -- another folder named later: that model is loaded instead (one model per process, replaced)
    local raw = write_model("embedder_raw", { config = { normalize = false } })
    embed.configure({ embedder_local = "static", static_model = raw, embed_dim = DIM })
    v = embed.embed("the memory")
    check("MEMO_STATIC_MODEL changed: the new model answers", v and close_to(v, mean_of({ 4, 5 })), v and show(v))
    embed.configure(cfg)
    v = embed.embed("the memory")
    check("… and back", v and close_to(v, unit(mean_of({ 4, 5 }))), v and show(v))
    static.reset()
end)

section("its settings, its embedding space, its prompts, its same-memory value", function()
    local settings = require("luamemo.settings")
    local embed, common = require("luamemo.embed"), require("luamemo.federation.common")
    local cfg, problems, fatal = settings.from_env(function(k)
        return ({ MEMO_EMBEDDER = "static", MEMO_EMBED_DIM = "256" })[k] end)
    check("MEMO_EMBEDDER=static is a value luamemo knows (the setting is strict)", cfg.embedder_local == "static"
        and #fatal == 0 and #problems == 0, table.concat(fatal, "; "))
    check("MEMO_STATIC_MODEL unset: the listed default, shown as implied (never put in the config)",
        settings.implied(settings.get("MEMO_STATIC_MODEL"), cfg) == "potion-base-8M" and cfg.static_model == nil
        and settings.static_model(cfg) == "potion-base-8M")
    local named = { embedder_local = "static", static_model = "potion-base-8M", embed_dim = 256 }
    local by_path = { embedder_local = "static", static_model = "/models/potion-base-8M/", embed_dim = 256 }
    local other = { embedder_local = "static", static_model = "/models/potion-base-32M", embed_dim = 256 }
    check("the model's name is the listed name, or the folder's name", embed.model_name(named) == "potion-base-8M"
        and embed.model_name(by_path) == "potion-base-8M" and embed.model_name(other) == "potion-base-32M")
    check("the embedding-space signature names the model: another model, or hash, is another space (a replica "
        .. "never takes the central's vectors across them)", common.embedder_sig(named) == "static|potion-base-8M|256"
        and common.embedder_sig(by_path) == common.embedder_sig(named) and common.embedder_sig(other) ~= common.embedder_sig(named)
        and common.embedder_sig({ embedder_local = "hash", embed_dim = 256 }) ~= common.embedder_sig(named),
        common.embedder_sig(named))
    -- a leftover MEMO_EMBEDDER_MODEL of an HTTP embedder must not give an in-process model its prompts
    local leftover = { embed_prompts = "auto", embedder_model = "nomic-embed-text" }
    check("prompts auto: none for static or hash, even with a leftover nomic-embed-text model setting",
        embed.prompts({ embedder_local = "static", static_model = "potion-base-8M", embed_prompts = "auto",
            embedder_model = "nomic-embed-text" }) == nil
        and embed.prompts({ embedder_local = "hash", embed_prompts = "auto", embedder_model = "nomic-embed-text" }) == nil
        and embed.prompts(leftover) ~= nil)
    local value, entry = settings.measured_same_memory(named)
    check("same memory: measured for potion-base-8M (0.95), by name or by path; another model is unmeasured",
        value == 0.95 and entry and entry.name:find("potion-base-8M", 1, true)
        and settings.measured_same_memory(by_path) == 0.95 and settings.measured_same_memory(other) == nil)
end)

os.execute("rm -rf " .. util.shell_quote(base))
T.finish()
