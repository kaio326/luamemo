-- eval/tests/test_nn_gguf.lua — luamemo.nn.gguf (plan Phase 6.3, gate G-SAFE): a model file is data from wherever the
-- user got it, so a broken or hostile one gives nil and a reason — never a crash, never a read outside the file. The
-- files are written here (H.gguf): valid ones, read back byte for byte; each kind of hostile header; and a seeded fuzz
-- of random byte flips in a valid header (NN_FUZZ_ROUNDS, 300 by default; 2,000 or more locally). That the reader
-- agrees with llama.cpp's own on real files was checked on 27 files in 6.3 (plan.md), not here: CI has none.
--
--   luajit eval/tests/run.lua --only nn_gguf          NN_FUZZ_ROUNDS=5000 luajit eval/tests/run.lua --only nn_gguf

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn gguf")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local util = require("luamemo.util")
local gguf = require("luamemo.nn.gguf")
local q = util.shell_quote

local base = H.tmp_path("nn_gguf_" .. (os.time() % 100000))
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))
local n_files = 0
local function write_raw(name, bytes)
    n_files = n_files + 1
    local p = ("%s/%03d_%s.gguf"):format(base, n_files, name)
    local f = assert(io.open(p, "wb")); f:write(bytes); f:close()
    return p
end
local function write(name, spec) return write_raw(name, H.gguf(spec)) end

-- Known bytes for each tensor: a pattern, so what is read back can be compared.
local function pattern(n, seed)
    local b = {}
    for i = 1, n do b[i] = string.char((i * 37 + seed * 11) % 256) end
    return table.concat(b)
end
local F32 = ffi.string(ffi.new("float[6]", { 1.5, -2, 3.25, 0, 1e-3, 65504 }), 24)
local TENSORS = {
    { name = "a.f32",  dims = { 3, 2 },  type = 0,  data = F32 },
    { name = "b.f16",  dims = { 4 },     type = 1,  data = "\0\60\0\64\0\66\0\192" },
    { name = "c.bf16", dims = { 2, 2 },  type = 30, data = "\128\63\0\64\64\64\128\192" },
    { name = "d.q8_0", dims = { 32, 2 }, type = 8,  data = pattern(68, 1) },
    { name = "e.q4_k", dims = { 256 },   type = 12, data = pattern(144, 2) },
    { name = "f.q5_0", dims = { 64 },    type = 6,  data = pattern(44, 3) },
    { name = "g.none", dims = { 0, 4 },  type = 0,  data = "" },
}
-- (offsets in the data section: each tensor padded to 32)
local OFFSETS = { ["a.f32"] = 0, ["b.f16"] = 32, ["c.bf16"] = 64, ["d.q8_0"] = 96, ["e.q4_k"] = 192, ["f.q5_0"] = 352, ["g.none"] = 416 }
local TYPES = { ["a.f32"] = "F32", ["b.f16"] = "F16", ["c.bf16"] = "BF16", ["d.q8_0"] = "Q8_0", ["e.q4_k"] = "Q4_K", ["f.q5_0"] = "Q5_0", ["g.none"] = "F32" }
local function KV()
    return {
        { "general.architecture", "string", "llama" },
        { "t.u8", "u8", 200 }, { "t.i8", "i8", -5 }, { "t.u16", "u16", 60000 }, { "t.i16", "i16", -300 },
        { "t.u32", "u32", 4000000000 }, { "t.i32", "i32", -2000000000 }, { "t.f32", "f32", 0.5 }, { "t.bool", "bool", true },
        { "t.u64", "u64", 2 ^ 40 }, { "t.i64", "i64", -2 ^ 40 }, { "t.f64", "f64", 1e-5 },
        { "t.astr", "array", "string", { "a", "", "ünï" } }, { "t.ai32", "array", "i32", { 1, -2, 3 } },
        { "t.af32", "array", "f32", { 0.25, -1 } }, { "t.abool", "array", "bool", { true, false } },
        { "t.aempty", "array", "u32", {} },
    }
end
local function valid(over)
    local s = { kv = KV(), tensors = TENSORS }
    for k, v in pairs(over or {}) do s[k] = v end
    return s
end

-- ---------------------------------------------------------------------------------------------------------------
section("a valid file is read byte for byte", function()
    local g, err = gguf.open(write("valid", valid()))
    check("it opens", g ~= nil, err)
    if not g then return end
    check("version 3, alignment 32, data at a multiple of 32", g.version == 3 and g.alignment == 32 and g.data_offset % 32 == 0)
    check("its keys, sorted", #g:keys() == 17 and g:keys()[1] == "general.architecture", table.concat(g:keys(), ","))
    local want = { ["general.architecture"] = "llama", ["t.u8"] = 200, ["t.i8"] = -5, ["t.u16"] = 60000, ["t.i16"] = -300,
        ["t.u32"] = 4000000000, ["t.i32"] = -2000000000, ["t.f32"] = 0.5, ["t.bool"] = true, ["t.u64"] = 2 ^ 40,
        ["t.i64"] = -2 ^ 40 }
    for k, v in pairs(want) do check(k .. " = " .. tostring(v), g:get(k) == v, tostring(g:get(k))) end
    check("t.f64 = 1e-5", math.abs(g:get("t.f64") - 1e-5) < 1e-20)
    check("kinds", g:kind("t.u32") == "u32" and g:kind("general.architecture") == "string"
        and g:kind("t.astr") == "array of string" and g:kind("t.abool") == "array of bool" and g:kind("nope") == nil)
    local s, sty = g:array("t.astr")
    check("an array of strings, an empty one and UTF-8 among them", sty == "string" and #s == 3 and s[1] == "a" and s[2] == "" and s[3] == "ünï")
    local i32 = g:array("t.ai32")
    check("an array of i32, negatives too", #i32 == 3 and i32[2] == -2)
    local f32a = g:array("t.af32")
    check("an array of f32", f32a[1] == 0.25 and f32a[2] == -1)
    local b = g:array("t.abool")
    check("an array of bool", b[1] == true and b[2] == false)
    check("an empty array", #g:array("t.aempty") == 0)
    check("an array is decoded once and kept", g:array("t.astr") == s)
    check("get on an array: nil; array on a scalar: nil and why", g:get("t.astr") == nil and g:array("t.u8") == nil
        and select(2, g:array("t.u8")):find("no array", 1, true) ~= nil)
    check("tensor names in file order", table.concat(g:names(), ",") == "a.f32,b.f16,c.bf16,d.q8_0,e.q4_k,f.q5_0,g.none")
    for _, t in ipairs(TENSORS) do
        local got, terr = g:tensor(t.name)
        check(t.name .. ": the bytes written, read back", got and ffi.string(got.ptr, got.bytes) == t.data, terr)
        check(t.name .. ": type, offset, dims", got and got.type == TYPES[t.name] and got.offset == OFFSETS[t.name]
            and #got.dims == #t.dims and got.dims[1] == t.dims[1], got and (got.type .. " " .. got.offset))
    end
    local a = g:tensor("a.f32")
    check("a.f32's floats and numel", a.numel == 6 and ffi.cast("const float *", a.ptr)[2] == 3.25)
    check("Q8_0 [32, 2]: 64 values, 68 bytes; Q4_K [256]: 144", g:tensor("d.q8_0").numel == 64 and g:tensor("d.q8_0").bytes == 68
        and g:tensor("e.q4_k").bytes == 144)
    check("an empty tensor: numel 0, 0 bytes", g:tensor("g.none").numel == 0 and g:tensor("g.none").bytes == 0)
    a.dims[1] = 99
    check("the dims handed out are a copy", g:tensor("a.f32").dims[1] == 3)
    local none, nerr = g:tensor("nope")
    check("a name that is not there: nil and why", none == nil and nerr:find("no tensor nope", 1, true) ~= nil, nerr)
    g:close()
    local after, aerr = g:tensor("a.f32")
    check("after close: nil and why, not a dangling pointer", after == nil and tostring(aerr):find("closed", 1, true) ~= nil, aerr)
    g:close()
    check("close twice is harmless", true)
    local g2 = assert(gguf.open(write("closed_array", valid())))
    g2:close()
    local arr, arerr = g2:array("t.ai32")
    check("an array not decoded before close: nil and why", arr == nil and tostring(arerr):find("closed", 1, true) ~= nil, arerr)

    local kv64 = KV()
    table.insert(kv64, 1, { "general.alignment", "u32", 64 })
    local g64 = gguf.open(write("align64", valid({ kv = kv64 })))
    check("general.alignment 64: the data and every tensor on a multiple of 64", g64 and g64.alignment == 64
        and g64.data_offset % 64 == 0 and g64:tensor("b.f16").offset == 64 and g64:tensor("f.q5_0").offset == 512)
    check("… read back", g64 and ffi.string(g64:tensor("e.q4_k").ptr, 144) == TENSORS[5].data)
    local g0 = gguf.open(write("nothing", { kv = {}, tensors = {} }))
    check("no keys and no tensors: opens, with none", g0 and #g0:keys() == 0 and #g0:names() == 0)
end)

-- ---------------------------------------------------------------------------------------------------------------
section("a hostile or broken file: nil and a reason, never a crash", function()
    local function refused(label, p, want)
        local ok, g, err = pcall(gguf.open, p)
        check(label .. ": refused" .. (want and (" (" .. want .. ")") or ""), ok and g == nil and type(err) == "string"
            and (not want or err:find(want, 1, true) ~= nil), ok and tostring(err) or ("raised: " .. tostring(g)))
    end
    local good = H.gguf(valid())
    local function kv_with(...) local kv = KV(); for _, e in ipairs({ ... }) do kv[#kv + 1] = e end; return kv end
    local function tensor(over)
        local t = { name = "x", dims = { 32 }, type = 0, data = ("\0"):rep(128) }
        for k, v in pairs(over) do t[k] = v end
        return t
    end
    local u32 = function(n) return ffi.string(ffi.new("uint32_t[1]", n), 4) end

    refused("an empty file", write_raw("empty", ""), "is empty")
    refused("3 bytes", write_raw("three", "GGU"), "truncated")
    refused("a wrong magic", write_raw("magic", "GGUX" .. good:sub(5)), "not a GGUF file")
    refused("version 2", write("v2", valid({ version = 2 })), "version 2")
    refused("version 4", write("v4", valid({ version = 4 })), "version 4")
    refused("a header cut after the counts", write_raw("cut", good:sub(1, 24)), "17 keys cannot fit")
    refused("a header cut inside the keys", write_raw("cut_keys", good:sub(1, 300)), "truncated")
    refused("a key count that cannot fit", write("many_kv", valid({ n_kv = 1e9 })), "cannot fit")
    refused("a tensor count that cannot fit", write("many_t", valid({ n_tensors = 1e9 })), "cannot fit")
    refused("a count of 2^63", write_raw("count63", good:sub(1, 16) .. H.u64(ffi.cast("uint64_t", 2) ^ 63) .. good:sub(25)), "too large")
    refused("a key's length past the end", write_raw("keylen", good:sub(1, 24) .. H.u64(1e6) .. good:sub(33)), "truncated")
    refused("a key's length past MAX_STRING", write_raw("keylong", good:sub(1, 24) .. H.u64(1e9) .. good:sub(33)), "more than")
    refused("a key's length of 2^64 - 1", write_raw("keymax", good:sub(1, 24) .. ("\255"):rep(8) .. good:sub(33)), "too large")
    refused("an empty key", write("key_empty", valid({ kv = kv_with({ "", "u8", 1 }) })), "is empty")
    refused("a key twice", write("key_twice", valid({ kv = kv_with({ "t.u8", "u8", 1 }) })), "appears twice")
    refused("value type 13", write("vt13", valid({ kv = kv_with({ "t.x", 13, "" }) })), "value type 13")
    refused("an array of arrays", write("nested", valid({ kv = kv_with({ "t.x", 9, u32(9) .. H.u64(0) }) })), "array of arrays")
    refused("an array of value type 77", write("arr77", valid({ kv = kv_with({ "t.x", 9, u32(77) .. H.u64(0) }) })), "value type 77")
    refused("an array of u32 past the end", write("arr_past", valid({ kv = kv_with({ "t.x", 9, u32(4) .. H.u64(1e9) }) })), "pass the end")
    refused("2^40 strings in an array", write("arr_strs", valid({ kv = kv_with({ "t.x", 9, u32(8) .. H.u64(2 ^ 40) }) })), "cannot fit")
    refused("a string in an array past the end", write("arr_str_past", valid({ kv = kv_with({ "t.x", 9, u32(8) .. H.u64(1) .. H.u64(1e6) }) })), "truncated")
    refused("a bool of 2", write("bool2", valid({ kv = kv_with({ "t.x", 7, "\2" }) })), "bool of value 2")
    refused("a u64 of 2^60", write("u64big", valid({ kv = kv_with({ "t.x", "u64", 2 ^ 60 }) })), "exactly")
    refused("an i64 of -2^60", write("i64big", valid({ kv = kv_with({ "t.x", "i64", -2 ^ 60 }) })), "exactly")
    refused("general.alignment as a u64", write("align_u64", valid({ kv = kv_with({ "general.alignment", "u64", 32 }) })), "not a u32")
    refused("general.alignment 0", write("align0", valid({ kv = kv_with({ "general.alignment", "u32", 0 }) })), "not a power of 2")
    refused("general.alignment 48", write("align48", valid({ kv = kv_with({ "general.alignment", "u32", 48 }) })), "not a power of 2")
    local old = gguf.MAX_STRING
    gguf.MAX_STRING = 21
    refused("a string longer than MAX_STRING", write("long_str", valid({ kv = kv_with({ "t.long", "string", ("x"):rep(22) }) })), "more than 21")
    refused("… in an array too", write("long_arr", valid({ kv = kv_with({ "t.long", "array", "string", { ("x"):rep(22) } }) })), "more than 21")
    local okp = write("max_str", valid({ kv = kv_with({ "t.long", "string", ("x"):rep(21) }) }))
    check("… one of exactly MAX_STRING opens", gguf.open(okp) ~= nil)
    gguf.MAX_STRING = old

    local function t1(over) return valid({ kv = KV(), tensors = { tensor(over) } }) end
    refused("an empty tensor name", write("name_empty", t1({ name = "" })), "not 1..63")
    refused("a 64-byte tensor name", write("name64", t1({ name = ("n"):rep(64) })), "not 1..63")
    check("… a 63-byte one opens", gguf.open(write("name63", t1({ name = ("n"):rep(63) }))) ~= nil)
    refused("a tensor twice", write("t_twice", valid({ tensors = { tensor({}), tensor({}) } })), "appears twice")
    refused("0 dimensions", write("dims0", t1({ dims = {} })), "0 dimensions")
    refused("5 dimensions", write("dims5", t1({ dims = { 32, 1, 1, 1, 1 } })), "5 dimensions")
    refused("dimensions whose product passes 2^53", write("dims_big", t1({ dims = { 2 ^ 30, 2 ^ 30 } })), "past 2^53")
    refused("a dimension of 2^63", write("dim63", t1({ dims = { ffi.cast("uint64_t", 2) ^ 63 } })), "too large")
    refused("a removed type, by name", write("t_removed", t1({ type = 31 })), "Q4_0_4_4")
    refused("an unknown type", write("t_99", t1({ type = 99 })), "type 99")
    refused("a Q8_0 row of 33", write("row33", t1({ dims = { 33 }, type = 8 })), "does not divide Q8_0's block of 32")
    refused("a Q4_K row of 128", write("row128", t1({ dims = { 128 }, type = 12, data = ("\0"):rep(144) })), "block of 256")
    refused("a gap before a tensor", write("gap", t1({ offset = 32 })), "starts at 32")
    refused("two tensors at the same place", write("overlap", valid({ tensors = { tensor({}), tensor({ name = "y", offset = 0 }) } })), "starts at 0")
    refused("a tensor's data past the end", write_raw("data_cut", good:sub(1, #good - 8)), "passes the end of the file")
    refused("a path that does not exist", base .. "/nope.gguf", "can't open")
    refused("a directory", base, "can't read")
end)

-- ---------------------------------------------------------------------------------------------------------------
-- LuaJIT reads a NaN whose payload reaches its type tags as a value of another type (a nil, a boolean, a string, a
-- table): a file's f32 or f64 NaN must come back as a number that is NaN, whatever its bits.
section("a float NaN in the file is read as a NaN number, whatever its payload", function()
    local function u32s(...) return ffi.string(ffi.new("uint32_t[?]", select("#", ...), ...), 4 * select("#", ...)) end
    -- (f64s: each value as its low and high 32-bit words, little-endian)
    local NAN32 = { 0xffffffff, 0xfff80001, 0xffc00001, 0x7fc00001, 0x7f800001, 0xff800001 }
    local NAN64 = { { 0, 0xfffa0000 }, { 0xffffffff, 0xffffffff }, { 1, 0x7ff00000 }, { 0, 0x7ff00001 }, { 1, 0xfff80000 } }
    local kv = {}
    for i, u in ipairs(NAN32) do kv[#kv + 1] = { "n.f32." .. i, 6, u32s(u) } end
    for i, w in ipairs(NAN64) do kv[#kv + 1] = { "n.f64." .. i, 12, u32s(w[1], w[2]) } end
    kv[#kv + 1] = { "n.f32.inf", 6, u32s(0xff800000) }
    kv[#kv + 1] = { "n.f64.inf", 12, u32s(0, 0x7ff00000) }
    kv[#kv + 1] = { "n.f64.max", 12, u32s(0xffffffff, 0x7fefffff) }
    kv[#kv + 1] = { "n.af32", 9, u32s(6) .. H.u64(#NAN32) .. u32s(unpack(NAN32)) }
    local a64 = {}
    for _, w in ipairs(NAN64) do a64[#a64 + 1] = w[1]; a64[#a64 + 1] = w[2] end
    kv[#kv + 1] = { "n.af64", 9, u32s(12) .. H.u64(#NAN64) .. u32s(unpack(a64)) }
    local g, err = gguf.open(write("nan_payloads", { kv = kv, tensors = {} }))
    check("the file opens", g ~= nil, err)
    if not g then return end
    local function nan(v) return type(v) == "number" and v ~= v end
    local missed = {}
    for i, u in ipairs(NAN32) do
        if not nan(g:get("n.f32." .. i)) then missed[#missed + 1] = ("f32 %08x"):format(u) end
    end
    for i, w in ipairs(NAN64) do
        if not nan(g:get("n.f64." .. i)) then missed[#missed + 1] = ("f64 %08x%08x"):format(w[2], w[1]) end
    end
    check("every f32 and f64 NaN reads as a NaN number (" .. (#NAN32 + #NAN64) .. " payloads)", #missed == 0,
        table.concat(missed, ", "))
    check("an infinity stays one", g:get("n.f32.inf") == -math.huge and g:get("n.f64.inf") == math.huge)
    check("the largest finite f64 stays itself", g:get("n.f64.max") == 1.7976931348623157e308)
    local af32, af64 = g:array("n.af32"), g:array("n.af64")
    local all = af32 ~= nil and af64 ~= nil and #af32 == #NAN32 and #af64 == #NAN64
    for i = 1, all and #af32 or 0 do all = all and nan(af32[i]) end
    for i = 1, all and #af64 or 0 do all = all and nan(af64[i]) end
    check("… and in an array of f32 or f64", all)
end)

-- ---------------------------------------------------------------------------------------------------------------
-- A seeded fuzz: random bytes of a valid file's header replaced; whatever opens must keep every tensor inside it, and
-- every array must decode or fail with a reason.
section("fuzz: random byte flips in a valid header", function()
    local rounds = tonumber(os.getenv("NN_FUZZ_ROUNDS") or "") or 300
    local rng = require("eval.lib").rng(20261210)
    local good = H.gguf(valid())
    local head = assert(gguf.open(write_raw("fuzz_base", good))).data_offset
    local raised, escaped, opened, bad_arrays = 0, 0, 0, 0
    local first_raise, first_escape
    local p = base .. "/fuzz.gguf"
    for _ = 1, rounds do
        local bytes = { good:byte(1, -1) }
        for _ = 1, rng(4) do bytes[rng(head)] = rng(256) - 1 end
        local chunks = {}
        for i = 1, #bytes, 4096 do chunks[#chunks + 1] = string.char(unpack(bytes, i, math.min(i + 4095, #bytes))) end
        local f = assert(io.open(p, "wb")); f:write(table.concat(chunks)); f:close()
        local ok, g = pcall(gguf.open, p)
        if not ok then
            raised = raised + 1; first_raise = first_raise or tostring(g)
        elseif g then
            opened = opened + 1
            local lo, hi = g._map.ptr, g._map.ptr + g._map.size
            for _, name in ipairs(g:names()) do
                local t = g:tensor(name)
                if not t or t.ptr < lo or t.ptr + t.bytes > hi then escaped = escaped + 1; first_escape = first_escape or name end
            end
            for _, k in ipairs(g:keys()) do
                if (g:kind(k) or ""):find("^array") then
                    local aok, list, why = pcall(g.array, g, k)
                    if not aok or (list == nil and type(why) ~= "string") then bad_arrays = bad_arrays + 1 end
                end
            end
            g:close()
        end
    end
    check(("%d mutated files: none raised"):format(rounds), raised == 0, first_raise)
    check(("… every tensor of the %d that still opened lies inside its file"):format(opened), escaped == 0, first_escape)
    check("… every array decodes or fails with a reason", bad_arrays == 0, bad_arrays)
end)

os.execute("rm -rf " .. q(base))
T.finish()
