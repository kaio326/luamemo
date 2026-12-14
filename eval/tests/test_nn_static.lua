-- eval/tests/test_nn_static.lua — luamemo.embedders.static (plan Phase 5.3): a Model2Vec static embedder in pure Lua.
-- The model is written here, at test time — an 8-token vocabulary whose rows are known — so every expected vector is
-- worked out by hand: the mean of the tokens' rows, the first max_tokens tokens only, [UNK] dropped after that cut,
-- L2-normalised when config.json says so; a text with no known token is the zero vector, never a NaN; the same text
-- gives the same vector; a folder luamemo can't use gives a reason; an F16 table gives the F32 model's vectors and its
-- rows are checked as halves; an I8 table is each row times its scale, the scale checked as bits; tokenizer.wordpiece
-- is read first (plan 6.9). (Against the reference Model2Vec on real potion models: eval/nn/static_check.lua, a
-- development check.) As luamemo's embedder (plan Phase 5.4): through luamemo.embed, the truncated flag, the
-- MEMO_EMBED_DIM and missing-model messages, a model named later replacing the loaded one; calibrate's pick by free
-- memory; the setting's value and no default (refused unset), the model's name in the embedding-space signature, no
-- task prompts, the measured same-memory values.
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
    dir = write_model("bf16", { tensors = { embeddings = { dtype = "BF16", rows = #VOCAB, dim = DIM } } })
    t, err = static.load(dir)
    check("an embeddings table that is not F32, F16 or I8 (BF16): refused, named", t == nil
        and tostring(err):find("BF16", 1, true) ~= nil and tostring(err):find("F32, F16 or I8", 1, true) ~= nil, err)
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

-- LuaJIT reads a float NaN whose payload reaches its type tags as a value of another type, and arithmetic on some of
-- them (a table, a string) crashes the process (luamemo.native.floats): a row holding one must fail the embed with a
-- reason, and leave the other rows usable.
section("a row holding a NaN of any payload, or an infinity: that embed fails with a reason", function()
    -- (0xffd00001: read as a table; 0xffec0001: a string; 0xffffffff: nil; 0x7fc00000: a plain NaN; 0xff800000: -inf)
    for _, b in ipairs({ 0xffd00001, 0xffec0001, 0xffffffff, 0x7fc00000, 0xff800000 }) do
        local name = ("bits_%08x"):format(b)
        local dir = write_model(name, { tensors = { embeddings = { dtype = "F32", rows = #VOCAB, dim = DIM,
            bits = { [5] = b } } } })
        local m = assert(static.load(dir))
        local v, why = m:embed("the memory store")                      -- ids 4, 5, 6: row 5 is the bad one
        check(("%08x: a text using the row — nil and the reason, naming the token"):format(b), v == nil
            and tostring(why):find("row for token 5", 1, true) ~= nil and tostring(why):find("not a finite number", 1, true) ~= nil,
            v and "a vector" or why)
        local ok, w = pcall(m.embed, m, "the store")                     -- ids 4, 6
        check(("%08x: a text that does not use it — its vector, as before"):format(b), ok and type(w) == "table"
            and close_to(w, unit(mean_of({ 4, 6 }))), ok and (w and show(w)) or tostring(w))
        local v2, why2 = m:embed("memory")
        check(("%08x: asked again — still refused (a checked row is not remembered as good)"):format(b), v2 == nil
            and why2 ~= nil)
        m:close()
        if b == 0xffd00001 then
            static.reset()
            local sv, serr, cut = static.embed("the memory", { static_model = dir })
            check("as luamemo's embedder: nil, the reason, nothing else", sv == nil and cut == nil
                and tostring(serr):find("not a finite number", 1, true) ~= nil, serr)
            static.reset()
        end
    end
end)

-- An F16 table (plan 6.9): read as halves through luamemo's own table of their values, never as floats from the file.
section("an F16 table: the same vectors as F32, its rows checked as halves", function()
    local m32 = assert(static.load(write_model("f32_twin")))
    local m16 = assert(static.load(write_model("f16", { tensors = { embeddings = { dtype = "F16", rows = #VOCAB, dim = DIM } } })))
    check("it loads, says F16, same size", m16.dtype == "F16" and m32.dtype == "F32" and m16.dim == DIM
        and m16.vocab_size == #VOCAB, m16.dtype)
    local same = true
    for _, text in ipairs({ "the memory", "The STORES", "the zebra memory", "", "memory memory store" }) do
        local a, b = m32:embed(text), m16:embed(text)
        for j = 1, DIM do if a[j] ~= b[j] then same = false end end   -- (the rows are exact as halves: equal, not close)
    end
    check("five texts: every value equal to the F32 model's (the rows are exact in half precision)", same)
    check("by hand too: the unit mean of rows 4 and 5", close_to(m16:embed("the memory"), unit(mean_of({ 4, 5 }))))
    m32:close(); m16:close()
    -- (0x7c00 +inf, 0xfc00 -inf, 0x7e00 a quiet NaN, 0xfe01 a NaN with payload and sign)
    for _, b in ipairs({ 0x7c00, 0xfc00, 0x7e00, 0xfe01 }) do
        local m = assert(static.load(write_model(("f16_%04x"):format(b),
            { tensors = { embeddings = { dtype = "F16", rows = #VOCAB, dim = DIM, bits = { [5] = b } } } })))
        local v, why = m:embed("the memory store")
        local ok, w = pcall(m.embed, m, "the store")
        check(("F16 %04x in row 5: a text using it fails, naming the token; one that doesn't is unchanged"):format(b),
            v == nil and tostring(why):find("row for token 5", 1, true) ~= nil and ok and type(w) == "table"
            and close_to(w, unit(mean_of({ 4, 6 }))), v and "a vector" or why)
        m:close()
    end
end)

-- An I8 table's tensors (plan 6.9, potion-base-8M-q8's form): each row's whole numbers times that row's F32 scale,
-- scale(r, c) giving row r's scale.
local function q8_tensors(scale, extra)
    local t = { embeddings = { dtype = "I8", rows = #VOCAB, dim = DIM },
        scales = { dtype = "F32", rows = #VOCAB, dim = 1, shape = { #VOCAB }, value = scale } }
    for k, v in pairs(extra or {}) do t[k] = v end
    return t
end

-- One bad value anywhere in a row is seen (not only a row bad all through), and a row rewritten in the file after an
-- embed read it is seen too: the table is a mapping of the file, and every value's bits are read each time it is used.
section("one bad value in a row, and a row rewritten in the file after it was read: each refused", function()
    for _, case in ipairs({ { "F32", 0xffd00001 }, { "F16", 0xfe01 } }) do
        for _, col in ipairs({ 0, 1, DIM - 1 }) do
            local m = assert(static.load(write_model(("one_%s_%d"):format(case[1], col), { tensors = { embeddings = {
                dtype = case[1], rows = #VOCAB, dim = DIM, bits_at = { { 5, col, case[2] } } } } })))
            local v, why = m:embed("the memory store")
            check(("%s: only value %d of row 5 bad — the embed fails, naming the token"):format(case[1], col), v == nil
                and tostring(why):find("row for token 5", 1, true) ~= nil, v and "a vector" or why)
            m:close()
        end
    end
    -- rewritten in place: the first embed reads a good row 5, then the file's bytes of it change. Whether a private
    -- mapping shows a write made to the file after its page was read is the system's choice (POSIX leaves it open:
    -- Linux shows it, macOS doesn't); where it doesn't, the next embed reads the good row it read before.
    local probe = base .. "/map_probe"
    H.write_file(probe, "AAAAAAAA")
    local pm = assert(require("luamemo.nn.mapfile").open(probe))
    local before = pm.ptr[0]
    local pf = assert(io.open(probe, "r+b")); pf:write("B"); pf:close()
    local shows = before == 65 and pm.ptr[0] == 66
    pm:close()
    if jit.os == "Linux" then check("(Linux: a private mapping shows the later write — the refusal is what is checked)", shows) end
    local function same_vector(a, b)
        if type(a) ~= "table" or type(b) ~= "table" or #a ~= #b then return false end
        for i = 1, #a do if a[i] ~= b[i] then return false end end
        return true
    end
    local function rewrite(dir, tname, offset, bytes)
        local f = assert(io.open(dir .. "/model.safetensors", "r+b"))
        local n = f:read(8)
        local hl = 0
        for i = 8, 1, -1 do hl = hl * 256 + n:byte(i) end
        local header = require("luamemo.json").decode(f:read(hl))
        f:seek("set", 8 + hl + header[tname].data_offsets[1] + offset)
        f:write(bytes)
        f:close()
    end
    for _, case in ipairs({
        { "F32", "embeddings", 5 * DIM * 4, ("\1\0\208\255"):rep(DIM) },      -- 0xffd00001 in each value of row 5
        { "F16", "embeddings", 5 * DIM * 2, ("\1\254"):rep(DIM) },            -- 0xfe01 in each value of row 5
        { "I8", "scales", 5 * 4, "\1\0\208\255" },                            -- 0xffd00001 as row 5's scale
    }) do
        local tensors = case[1] == "I8" and q8_tensors(function() return 1 end)
            or { embeddings = { dtype = case[1], rows = #VOCAB, dim = DIM } }
        local dir = write_model("rewrite_" .. case[1], { tensors = tensors })
        local m = assert(static.load(dir))
        local first = m:embed("memory")
        rewrite(dir, case[2], case[3], case[4])
        local v, why = m:embed("memory")
        if shows then
            check(("%s: read once good, then rewritten in the file — the next embed is refused, not read"):format(case[1]),
                type(first) == "table" and v == nil and tostring(why):find("row for token 5", 1, true) ~= nil,
                v and "a vector" or why)
        else
            check(("%s: read once good, then rewritten in the file this mapping doesn't show — the next embed is the "
                .. "same good vector"):format(case[1]), same_vector(first, v), v and "another vector" or why)
        end
        m:close()
    end
end)

-- An I8 table (plan 6.9, potion-base-8M-q8's form): the scale is checked by its bits before it is read.
section("an I8 table with its scales: each row times its scale, the scale checked as bits", function()
    -- (scale 0.25 for even rows, 3 for odd ones: the mean is no longer the F32 model's direction, so a scale that is
    -- ignored, or taken from the wrong row, gives another vector)
    local function sc(r) return r % 2 == 0 and 0.25 or 3 end
    local m = assert(static.load(write_model("q8", { tensors = q8_tensors(sc) })))
    check("it loads, says I8, same size", m.dtype == "I8" and m.dim == DIM and m.vocab_size == #VOCAB, m.dtype)
    local function scaled(id) local r = row(id); for j = 1, DIM do r[j] = r[j] * sc(id) end; return r end
    local function mean_scaled(ids)
        local s = { 0, 0, 0, 0 }
        for _, id in ipairs(ids) do local r = scaled(id); for j = 1, DIM do s[j] = s[j] + r[j] end end
        return s
    end
    check("by hand: the unit mean of row 4 × 0.25 and row 5 × 3", close_to(m:embed("the memory"), unit(mean_scaled({ 4, 5 }))),
        show(m:embed("the memory")))
    check("by hand: [UNK] dropped, ##s is row 7 × 3", close_to(m:embed("the zebra stores"), unit(mean_scaled({ 4, 6, 7 }))),
        show(m:embed("the zebra stores")))
    m:close()
    -- (a scale NaN of a payload LuaJIT reads as a table, a plain NaN, an infinity: the bits are checked first)
    for _, b in ipairs({ 0xffd00001, 0x7fc00000, 0x7f800000 }) do
        local t = q8_tensors(sc)
        t.scales.bits = { [5] = b }
        local mb = assert(static.load(write_model(("q8_scale_%08x"):format(b), { tensors = t })))
        local v, why = mb:embed("the memory store")
        local ok, w = pcall(mb.embed, mb, "the store")
        check(("scale %08x for row 5: a text using it fails, naming the token; one that doesn't is unchanged"):format(b),
            v == nil and tostring(why):find("token 5", 1, true) ~= nil and ok and type(w) == "table"
            and close_to(w, unit(mean_scaled({ 4, 6 }))), v and "a vector" or why)
        mb:close()
    end
    local refusals = {
        { "no scales", { embeddings = { dtype = "I8", rows = #VOCAB, dim = DIM } }, "needs its \"scales\"" },
        { "scales of the wrong length", q8_tensors(sc, { scales = { dtype = "F32", rows = 5, dim = 1, shape = { 5 } } }),
          "one F32 per row" },
        { "scales that are F16", q8_tensors(sc, { scales = { dtype = "F16", rows = #VOCAB, dim = 1, shape = { #VOCAB } } }),
          "one F32 per row" },
        { "scales that are 2-D", q8_tensors(sc, { scales = { dtype = "F32", rows = #VOCAB, dim = 1 } }), "one F32 per row" },
        { "scales beside an F32 table", { embeddings = { dtype = "F32", rows = #VOCAB, dim = DIM },
            scales = { dtype = "F32", rows = #VOCAB, dim = 1, shape = { #VOCAB } } }, "goes with an I8" },
        { "scales beside an F16 table", { embeddings = { dtype = "F16", rows = #VOCAB, dim = DIM },
            scales = { dtype = "F32", rows = #VOCAB, dim = 1, shape = { #VOCAB } } }, "goes with an I8" },
    }
    for i, case in ipairs(refusals) do
        local t, err = static.load(write_model("q8_bad" .. i, { tensors = case[2] }))
        check(case[1] .. ": refused, with the reason", t == nil and tostring(err):find(case[3], 1, true) ~= nil, err)
    end
end)

section("tokenizer.wordpiece is read first when the folder has it (plan 6.9)", function()
    local plain = assert(static.load(write_model("vocab_json")))
    local both = assert(static.load(write_model("vocab_both", { wordpiece = true })))
    local only = assert(static.load(write_model("vocab_only", { wordpiece = "only" })))
    local same = true
    for _, text in ipairs({ "the memory", "The STORES", "the zebra [SEP] memory", "" }) do
        local a, b, c = plain:embed(text), both:embed(text), only:embed(text)
        for j = 1, DIM do if a[j] ~= b[j] or a[j] ~= c[j] then same = false end end
    end
    check("JSON only, both, compact only: the same vectors", same)
    plain:close(); both:close(); only:close()
    -- the compact file wins: a broken one is not silently passed over for the JSON beside it
    local dir = write_model("vocab_broken", { wordpiece = true })
    H.write_file(dir .. "/tokenizer.wordpiece", "not it\n")
    local t, err = static.load(dir)
    check("a damaged tokenizer.wordpiece beside a good tokenizer.json: refused with the reason (not skipped)",
        t == nil and tostring(err):find("tokenizer.wordpiece", 1, true) ~= nil, err)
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

-- No default model (owner, 2026-12-12): calibrate's probe picks the listed one by the machine's free memory, keeps an
-- installed listed one that answers, and keeps what MEMO_STATIC_MODEL names.
section("calibrate's static model: picked by free memory, an installed one kept, a set one kept", function()
    local models, probe = require("luamemo.models"), require("luamemo.cli.probe")
    check("the pick: q8 under 1 GiB available, f16 at 1 GiB and above, f16 when unknown",
        models.pick_static(512) == "potion-base-8M-q8" and models.pick_static(1023) == "potion-base-8M-q8"
        and models.pick_static(1024) == "potion-base-8M-f16" and models.pick_static(16000) == "potion-base-8M-f16"
        and models.pick_static(nil) == "potion-base-8M-f16" and models.get(models.pick_static(0)) ~= nil
        and models.get(models.pick_static(nil)) ~= nil)
    local real_getenv = os.getenv
    local unset = function(k) if k == "MEMO_STATIC_MODEL" then return nil end return real_getenv(k) end
    -- "installed": the listed names in `have` (models.installed and static.locate answer for them), each answering
    local function probe_with(have, ram, set)
        local function locate(cfg)
            local spec = require("luamemo.settings").static_model(cfg)
            if have[spec] then return "/models/" .. spec, models.get(spec), spec end
            return nil, "not installed — memo model install " .. tostring(spec), spec
        end
        local env = set and function(k) if k == "MEMO_STATIC_MODEL" then return set end return real_getenv(k) end or unset
        return H.with(os, "getenv", env, H.with, static, "locate", locate, H.with, static, "selftest",
            function() return true end, H.with, static, "dim", function() return 256 end, probe.static_ready, ram)
    end
    local st = probe_with({}, { ok = true, value = 700 })
    check("nothing installed, 700 MiB available: not ready, potion-base-8M-q8 offered with its size",
        not st.ready and st.name == "potion-base-8M-q8" and st.size == models.size(models.get("potion-base-8M-q8")), st.name)
    st = probe_with({}, { ok = true, value = 8000 })
    check("nothing installed, 8000 MiB: potion-base-8M-f16 offered", not st.ready and st.name == "potion-base-8M-f16"
        and st.size == models.size(models.get("potion-base-8M-f16")), st.name)
    st = probe_with({}, { ok = false, err = "MemAvailable not found" })
    check("nothing installed, memory unknown (macOS): potion-base-8M-f16 offered", not st.ready
        and st.name == "potion-base-8M-f16", st.name)
    st = probe_with({ ["potion-base-8M"] = true }, { ok = true, value = 700 })
    check("700 MiB, the full-precision model already installed and answering: kept (no second download)",
        st.ready and st.name == "potion-base-8M" and st.dim == 256, st.name)
    st = probe_with({ ["potion-base-8M"] = true, ["potion-base-8M-q8"] = true }, { ok = true, value = 700 })
    check("700 MiB, both installed: the pick first", st.ready and st.name == "potion-base-8M-q8", st.name)
    st = probe_with({ ["potion-base-8M-q8"] = true }, { ok = true, value = 8000 })
    check("8000 MiB, only q8 installed: q8 kept", st.ready and st.name == "potion-base-8M-q8", st.name)
    st = probe_with({ ["potion-base-8M-q8"] = true }, { ok = true, value = 8000 }, "potion-base-8M")
    check("MEMO_STATIC_MODEL set: that model, nothing else tried (not installed: offered)", not st.ready
        and st.name == "potion-base-8M" and st.size == models.size(models.get("potion-base-8M")), st.name)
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

-- calibrate run in-process, its host probes stubbed: no GPU, no Docker, no GGUF runtime; `stubs` adds or replaces
-- probes. → how it ended ("returned", "exit N" or the error), what it printed
local function calibrate_with(name, stubs)
    local probe, C = require("luamemo.cli.probe"), require("luamemo.cli.calibrate")
    local root = base .. "/" .. name
    os.execute("mkdir -p " .. require("luamemo.util").shell_quote(root))
    local all = {
        gpu = function() return { ok = false, err = "none" } end,
        docker = function() return { ok = false, err = "none" } end,
        gguf = function() return { ok = false, missing = { "a C toolchain" } } end,
    }
    for k, f in pairs(stubs) do all[k] = f end
    local saved = {}
    for k, f in pairs(all) do saved[k] = probe[k]; probe[k] = f end
    local out = {}
    local ok, err = pcall(H.with, io, "write", function(...)
        for _, s in ipairs({ ... }) do out[#out + 1] = tostring(s) end
    end, H.with, io, "stderr", { write = function() end },
    H.with, os, "exit", function(c) error("exit " .. tostring(c), 0) end, C.run, { "--root", root })
    for k, f in pairs(saved) do probe[k] = f end
    return ok and "returned" or tostring(err), table.concat(out)
end

section("calibrate: static is not checked when a better embedder is ready", function()
    local ended, text = calibrate_with("calroot", {
        ollama = function() return { ok = true, value = "http://127.0.0.1:11434" } end,
        ram_mb = function() return { ok = true, value = 4096 } end,
        ollama_ready = function(url) return { ready = true, url = url, model = "nomic-embed-text", dim = 768 } end,
        static_ready = function() error("static_ready must not run when a better embedder is ready") end,
    })
    check("the Static line: not checked (a better embedder is ready); its probe never ran", ended == "returned"
        and text:find("Static: not checked (a better embedder is ready)", 1, true) ~= nil, ended .. "\n" .. text:sub(1, 1500))
end)

section("calibrate: the machine's free memory reaches the static pick (owner, 2026-12-12)", function()
    local probe = require("luamemo.cli.probe")
    local real = probe.static_ready
    for _, case in ipairs({ { 500, "potion-base-8M-q8" }, { 8000, "potion-base-8M-f16" } }) do
        local seen
        -- (nothing installed in the test's HOME, no embedder ready: calibrate offers the model, then exits 1)
        local ended, text = calibrate_with("calram" .. case[1], {
            ollama = function() return { ok = false, err = "none" } end,
            ram_mb = function() return { ok = true, value = case[1] } end,
            static_ready = function(ram) seen = ram; return real(ram) end,
        })
        check(("%d MiB available: calibrate hands that reading to the static probe and offers %s"):format(case[1],
            case[2]), seen and seen.value == case[1]
            and text:find("Static: not set up — " .. case[2] .. ": not installed", 1, true) ~= nil
            and text:find("memo model install " .. case[2], 1, true) ~= nil, ended .. "\n" .. text:sub(1, 1500))
    end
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
    check("MEMO_STATIC_MODEL unset: no default model, none implied (memo calibrate picks one for the machine)",
        settings.implied(settings.get("MEMO_STATIC_MODEL"), cfg) == nil and cfg.static_model == nil
        and settings.static_model(cfg) == nil and embed.model_name(cfg) == "")
    local where, why = static.locate(cfg)
    local v, verr = static.embed("the memory", cfg)
    check("… so the static embedder refuses to start, and says what to run (memo calibrate) and what is listed",
        where == nil and tostring(why):find("MEMO_STATIC_MODEL is not set", 1, true) ~= nil
        and tostring(why):find("memo calibrate", 1, true) ~= nil and tostring(why):find("potion-base-8M-q8", 1, true) ~= nil
        and v == nil and tostring(verr):find("MEMO_STATIC_MODEL is not set", 1, true) ~= nil, tostring(why))
    local real_getenv = os.getenv
    local f, e, own = H.with(os, "getenv", function(k)
        if k == "MEMO_STATIC_MODEL" then return "potion-base-8M-q8" end return real_getenv(k) end,
        function() return settings.static_model({ static_model = false }), settings.static_model({ static_model = "" }),
            settings.static_model({ static_model = "./mine" }) end)
    check("static_model false or \"\" in a config: unset there, so MEMO_STATIC_MODEL from the environment; a set one wins",
        f == "potion-base-8M-q8" and e == "potion-base-8M-q8" and own == "./mine",
        tostring(f) .. " " .. tostring(e) .. " " .. tostring(own))
    -- (static_model false: unset in the config setup merges into — an earlier section set one)
    local sok, serr = pcall(require("luamemo").setup, { db = H.db_path("static_unset"), embedder_local = "static",
        static_model = false, embed_dim = 256 })
    check("… and so does a database set up with it", not sok and tostring(serr):find("MEMO_STATIC_MODEL is not set", 1, true)
        ~= nil, tostring(serr))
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
    local half = { embedder_local = "static", static_model = "potion-base-8M-f16", embed_dim = 256 }
    local hv, hentry = settings.measured_same_memory(half)
    check("… and for potion-base-8M-f16, its own entry (measured the same); its own embedding space", hv == 0.95
        and hentry and hentry ~= entry and hentry.name:find("potion-base-8M-f16", 1, true)
        and common.embedder_sig(half) == "static|potion-base-8M-f16|256" and common.embedder_sig(half) ~= common.embedder_sig(named))
end)

os.execute("rm -rf " .. util.shell_quote(base))
T.finish()
