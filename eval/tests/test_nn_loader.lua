-- eval/tests/test_nn_loader.lua — luamemo.nn.mapfile and luamemo.nn.safetensors (plan Phase 5.1, gate G-SAFE): a weights
-- file is data from wherever the user got it, so a broken or hostile one gives nil and a reason — never a crash, never
-- a read outside the file. The files are written here, at test time: valid ones (read back byte for byte), each kind
-- of hostile header, and a seeded fuzz of random byte flips in a valid header (NN_FUZZ_ROUNDS, 300 by default; 2,000
-- or more locally). Mapping costs almost no memory until a tensor is touched (Linux: VmRSS).
--
--   luajit eval/tests/run.lua --only nn_loader          NN_FUZZ_ROUNDS=5000 luajit eval/tests/run.lua --only nn_loader

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn loader")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local util = require("luamemo.util")
local mapfile = require("luamemo.nn.mapfile")
local st = require("luamemo.nn.safetensors")
local q = util.shell_quote

local base = H.project("nn_loader")
local n_files = 0
local function path_of(name) n_files = n_files + 1; return ("%s/%03d_%s.safetensors"):format(base, n_files, name) end

local u64 = H.u64
local function write_raw(name, bytes)
    local p = path_of(name)
    local f = assert(io.open(p, "wb")); f:write(bytes); f:close()
    return p
end
-- A file from a header (a table, encoded; or a string, written as is) and the data after it.
local function write_st(name, header, data) return write_raw(name, H.safetensors(header, data)) end

-- ---------------------------------------------------------------------------------------------------------------
-- A valid file: four dtypes, an empty tensor, metadata — the bytes are known, so what is read back can be compared.
local F32 = ffi.new("float[6]", { 1.5, -2, 3.25, 0, 1e-3, 65504 })
local f32_bytes = ffi.string(ffi.cast("const char *", F32), 24)
local f16_bytes = "\0\60\0\64\0\66\0\192"            -- 1, 2, 3, -2 as IEEE half
local bf16_bytes = "\128\63\0\64\64\64\128\192"      -- 1, 2, 3, -4 as bfloat16
local u8_bytes = ""
local function valid_header(over)
    local h = {
        ["__metadata__"] = { format = "pt", note = "luamemo test" },
        ["w.f32"]  = { dtype = "F32",  shape = { 2, 3 }, data_offsets = { 0, 24 } },
        ["w.f16"]  = { dtype = "F16",  shape = { 4 },    data_offsets = { 24, 32 } },
        ["w.bf16"] = { dtype = "BF16", shape = { 2, 2 }, data_offsets = { 32, 40 } },
        ["w.none"] = { dtype = "U8",   shape = { 0, 5 }, data_offsets = { 40, 40 } },
    }
    for k, v in pairs(over or {}) do h[k] = v end
    return h
end
local DATA = f32_bytes .. f16_bytes .. bf16_bytes .. u8_bytes

section("a valid file is read byte for byte", function()
    local p = write_st("valid", valid_header(), DATA)
    local w, err = st.open(p)
    check("it opens", w ~= nil, err)
    if not w then return end
    check("its names, sorted (no __metadata__)", table.concat(w:names(), ",") == "w.bf16,w.f16,w.f32,w.none", table.concat(w:names(), ","))
    check("its metadata", w.metadata.format == "pt" and w.metadata.note == "luamemo test")
    for name, want in pairs({ ["w.f32"] = f32_bytes, ["w.f16"] = f16_bytes, ["w.bf16"] = bf16_bytes, ["w.none"] = u8_bytes }) do
        local t, terr = w:tensor(name)
        check(name .. ": the bytes written, read back", t and ffi.string(t.ptr, t.bytes) == want, terr)
    end
    local t = w:tensor("w.f32")
    check("w.f32: dtype, shape, numel, bytes", t.dtype == "F32" and t.shape[1] == 2 and t.shape[2] == 3 and t.numel == 6 and t.bytes == 24)
    check("… and its floats", ffi.cast("const float *", t.ptr)[2] == 3.25 and ffi.cast("const float *", t.ptr)[5] == 65504)
    check("an empty tensor: numel 0, 0 bytes", w:tensor("w.none").numel == 0 and w:tensor("w.none").bytes == 0)
    local none, nerr = w:tensor("nope")
    check("a name that is not there: nil and why", none == nil and nerr:find("no tensor nope", 1, true) ~= nil, nerr)
    w:close()
    local after, aerr = w:tensor("w.f32")
    check("after close: nil and why, not a dangling pointer", after == nil and tostring(aerr):find("closed", 1, true) ~= nil, aerr)
    w:close()
    check("close twice is harmless", true)
    local p2 = write_st("valid_padded", json.encode(valid_header()) .. "        ", DATA)
    check("a header padded with spaces (as the reference writer pads it) opens", st.open(p2) ~= nil)
    local p3 = write_st("only_metadata", { ["__metadata__"] = { a = "b" } }, "")
    local w3 = st.open(p3)
    check("a file with no tensors opens, with none", w3 and #w3:names() == 0)
end)

-- ---------------------------------------------------------------------------------------------------------------
section("a hostile or broken file: nil and a reason, never a crash", function()
    local function refused(label, p, want)
        local ok, w, err = pcall(st.open, p)
        check(label .. ": refused" .. (want and (" (" .. want .. ")") or ""), ok and w == nil and type(err) == "string"
            and (not want or err:find(want, 1, true) ~= nil), ok and tostring(err) or ("raised: " .. tostring(w)))
    end
    local function t(over) return valid_header(over) end
    refused("an empty file", write_raw("empty", ""), "is empty")
    refused("7 bytes", write_raw("seven", "\1\0\0\0\0\0\0"), "too short")
    refused("a header length past the end", write_raw("len_past", u64(100) .. "{}"), "passes the end of the file")
    refused("a header length of 2^63", write_raw("len_huge", u64(ffi.cast("uint64_t", 2) ^ 63) .. "{}"), "passes the end of the file")
    refused("a header length of 2^64 - 1", write_raw("len_max", ("\255"):rep(8) .. "{}"), "passes the end of the file")
    refused("a header that is not JSON", write_st("not_json", "{\"a\": [1, 2", ""), "not a JSON object")
    refused("a header that is a JSON array", write_st("array", "[1, 2, 3]", ""), "not a JSON object")
    refused("a header that is a string", write_st("string", "\"hello\"", ""), "not a JSON object")
    refused("a tensor that is not an object", write_st("not_obj", t({ ["w.x"] = 5 }), DATA), "not an object")
    refused("an unknown dtype", write_st("dtype", t({ ["w.x"] = { dtype = "F128", shape = { 1 }, data_offsets = { 0, 16 } } }), DATA), "unknown dtype")
    refused("a dtype that is not a string", write_st("dtype_num", t({ ["w.x"] = { dtype = 4, shape = { 1 }, data_offsets = { 0, 4 } } }), DATA), "unknown dtype")
    refused("offsets past the end", write_st("offs_past", t({ ["w.x"] = { dtype = "U8", shape = { 41 }, data_offsets = { 0, 41 } } }), DATA), "not inside the data")
    refused("offsets far past the end", write_st("offs_far", t({ ["w.x"] = { dtype = "U8", shape = { 8 }, data_offsets = { 2 ^ 52, 2 ^ 52 + 8 } } }), DATA), "not inside the data")
    refused("a > b", write_st("a_gt_b", t({ ["w.x"] = { dtype = "U8", shape = { 0 }, data_offsets = { 8, 4 } } }), DATA), "not inside the data")
    refused("bytes that don't match shape × width", write_st("mismatch", t({ ["w.x"] = { dtype = "F32", shape = { 3 }, data_offsets = { 0, 8 } } }), DATA), "data_offsets give 8 bytes")
    refused("a shape whose product overflows", write_st("overflow", t({ ["w.x"] = { dtype = "F32", shape = { 2 ^ 40, 2 ^ 40 }, data_offsets = { 0, 4 } } }), DATA), "too large")
    refused("a product × width past 2^53", write_st("overflow_w", t({ ["w.x"] = { dtype = "F64", shape = { 2 ^ 51 }, data_offsets = { 0, 8 } } }), DATA), "far more")
    refused("a negative dimension", write_st("neg", t({ ["w.x"] = { dtype = "U8", shape = { -1 }, data_offsets = { 0, 0 } } }), DATA), "not a whole number")
    refused("a fractional dimension", write_st("frac", t({ ["w.x"] = { dtype = "U8", shape = { 1.5 }, data_offsets = { 0, 1 } } }), DATA), "not a whole number")
    refused("a fractional offset", write_st("frac_off", t({ ["w.x"] = { dtype = "U8", shape = { 1 }, data_offsets = { 0.5, 1.5 } } }), DATA), "not whole numbers")
    refused("a negative offset", write_st("neg_off", t({ ["w.x"] = { dtype = "U8", shape = { 1 }, data_offsets = { -1, 0 } } }), DATA), "not whole numbers")
    refused("NaN in the JSON", write_st("nan", '{"w.x": {"dtype": "U8", "shape": [1], "data_offsets": [NaN, 1]}}', DATA), "not a JSON object")
    refused("Infinity in the JSON", write_st("inf", '{"w.x": {"dtype": "U8", "shape": [Infinity], "data_offsets": [0, 1]}}', DATA), "not a JSON object")
    -- … and the number check itself, should a decoder hand over NaN / ±Infinity (as lua-cjson did)
    local json_mod = require("luamemo.json")
    local valid = write_st("decoded", valid_header(), DATA)
    for label, tensor in pairs({
        ["a NaN offset"] = { { dtype = "U8", shape = { 1 }, data_offsets = { 0 / 0, 1 } }, "not whole numbers" },
        ["an infinite offset"] = { { dtype = "U8", shape = { 1 }, data_offsets = { 0, math.huge } }, "not whole numbers" },
        ["a NaN dimension"] = { { dtype = "U8", shape = { 0 / 0 }, data_offsets = { 0, 1 } }, "not a whole number" },
        ["an infinite dimension"] = { { dtype = "U8", shape = { math.huge }, data_offsets = { 0, 1 } }, "not a whole number" },
        ["a -Infinity dimension"] = { { dtype = "U8", shape = { -math.huge }, data_offsets = { 0, 1 } }, "not a whole number" },
    }) do
        H.with(json_mod, "decode", function() return { ["w.x"] = tensor[1] } end, refused,
            label .. " as the decoder gives it", valid, tensor[2])
    end
    refused("null in a shape", write_st("null", '{"w.x": {"dtype": "U8", "shape": [null], "data_offsets": [0, 1]}}', DATA), "not a whole number")
    refused("a number past 2^53 (rounded by the decoder)", write_st("big", '{"w.x": {"dtype": "U8", "shape": [0], "data_offsets": [9007199254740993, 9007199254740993]}}', DATA), "not whole numbers")
    refused("a shape that is not a list", write_st("shape_obj", t({ ["w.x"] = { dtype = "U8", shape = { a = 1 }, data_offsets = { 0, 1 } } }), DATA), "shape is not a list")
    refused("a rank above " .. st.MAX_RANK, write_st("rank", t({ ["w.x"] = { dtype = "U8", shape = { 1, 1, 1, 1, 1, 1, 1, 1, 1 }, data_offsets = { 0, 1 } } }), DATA), "shape is not a list")
    refused("three offsets", write_st("three", t({ ["w.x"] = { dtype = "U8", shape = { 1 }, data_offsets = { 0, 1, 2 } } }), DATA), "two numbers")
    refused("no offsets", write_st("no_offs", t({ ["w.x"] = { dtype = "U8", shape = { 1 } } }), DATA), "two numbers")
    refused("metadata that is not an object", write_st("meta_list", t({ ["__metadata__"] = { "a", "b" } }), DATA), "__metadata__ is not an object")
    refused("metadata holding a number", write_st("meta_num", t({ ["__metadata__"] = { a = 1 } }), DATA), "not a string")
    refused("a tensor cut short (the file truncated)", write_st("truncated", valid_header(), DATA:sub(1, 30)), "not inside the data")
    local old = st.MAX_HEADER
    st.MAX_HEADER = 16
    refused("a header longer than MAX_HEADER", write_st("long_header", valid_header(), DATA), "longer than 16 bytes")
    st.MAX_HEADER = old
    refused("a path that does not exist", base .. "/nope.safetensors", "can't open")
    refused("a directory", base, "can't read")
    local fifo = base .. "/a_fifo"
    if os.execute("mkfifo " .. q(fifo) .. " 2>/dev/null") then
        refused("a FIFO (no writer: opening it must not block)", fifo, "can't read")
    end
end)

-- ---------------------------------------------------------------------------------------------------------------
section("mapfile: every read is inside the file", function()
    local p = write_raw("ranges", "0123456789")
    local m, err = mapfile.open(p)
    check("a 10-byte file maps", m and m.size == 10, err)
    if not m then return end
    check("the whole file", m:range(0, 10) ~= nil and ffi.string(m:range(0, 10), 10) == "0123456789")
    check("an empty range at the end", m:range(10, 0) ~= nil)
    for label, a in pairs({ ["past the end"] = { 5, 6 }, ["negative offset"] = { -1, 2 }, ["negative length"] = { 2, -1 },
                            ["fractional"] = { 0.5, 1 }, ["NaN"] = { 0 / 0, 1 }, ["infinite"] = { 0, math.huge },
                            ["not a number"] = { "0", 1 } }) do
        local r, rerr = m:range(a[1], a[2])
        check("refused: " .. label, r == nil and type(rerr) == "string", tostring(rerr))
    end
    m:close()
    check("closed: refused", m:range(0, 1) == nil)
    check("no path: refused", mapfile.open(nil) == nil and mapfile.open("") == nil)
end)

section("random: the system is told not to read ahead, from the first page that begins in the range to its last", function()
    ffi.cdef("int getpagesize(void);")
    local page = ffi.C.getpagesize()
    local p = write_st("random", {
        a = { dtype = "U8", shape = { 3 * page }, data_offsets = { 0, 3 * page } },
        t = { dtype = "U8", shape = { 4 * page }, data_offsets = { 3 * page, 7 * page } },
    }, ("x"):rep(7 * page))
    local w = assert(st.open(p))
    -- how many bytes of the file's mapping carry the advice ("rr" in Linux's /proc/self/smaps)
    local function advised()
        local text, sum = H.slurp("/proc/self/smaps"), 0
        if not text or not text:find("VmFlags:", 1, true) then return nil end
        local size
        for line in text:gmatch("[^\n]+") do
            local from, to, path = line:match("^(%x+)%-(%x+) %S+ %S+ %S+ %d+%s*(.*)$")
            if from then size = path:sub(-#"random.safetensors") == "random.safetensors" and tonumber(to, 16) - tonumber(from, 16) end
            if size and line:find("^VmFlags:.* rr") then sum = sum + size end
        end
        return sum
    end
    local before = advised()
    check("a tensor of the file", w:random("t") == true)
    if before then
        -- (t starts inside a page, after the header: its first page may hold what comes before it)
        check("before: none; after: t's pages but the first", before == 0 and advised() == 4 * page, tostring(advised()))
    end
    check("one it does not have", select(2, w:random("u")):find("no tensor u", 1, true) ~= nil)
    check("the bytes are what they were", ffi.string(w:tensor("t").ptr, 4 * page) == ("x"):rep(4 * page))
    w:close()
    check("closed: refused", w:random("t") == nil)
end)

-- ---------------------------------------------------------------------------------------------------------------
-- A seeded fuzz: random bytes of a valid file's header replaced; whatever opens must keep every tensor inside it.
section("fuzz: random byte flips in a valid header", function()
    local rounds = tonumber(os.getenv("NN_FUZZ_ROUNDS") or "") or 300
    local lib = require("eval.lib")
    local rng = lib.rng(20261202)
    local h = json.encode(valid_header())
    local good = u64(#h) .. h .. DATA
    local raised, escaped, opened = 0, 0, 0
    local first_raise, first_escape
    local p = base .. "/fuzz.safetensors"
    for _ = 1, rounds do
        local bytes = { good:byte(1, -1) }
        for _ = 1, rng(4) do
            local at = rng(8 + #h)   -- (the length and the JSON: the data is not parsed)
            bytes[at] = rng(256) - 1
        end
        local chunks = {}
        for i = 1, #bytes, 4096 do chunks[#chunks + 1] = string.char(unpack(bytes, i, math.min(i + 4095, #bytes))) end
        local f = assert(io.open(p, "wb")); f:write(table.concat(chunks)); f:close()
        local ok, w = pcall(st.open, p)
        if not ok then
            raised = raised + 1; first_raise = first_raise or tostring(w)
        elseif w then
            opened = opened + 1
            local lo, hi = w._map.ptr, w._map.ptr + w._map.size
            for _, name in ipairs(w:names()) do
                local t = w:tensor(name)
                if not t or t.ptr < lo or t.ptr + t.bytes > hi then escaped = escaped + 1; first_escape = first_escape or name end
            end
            w:close()
        end
    end
    check(("%d mutated files: none raised"):format(rounds), raised == 0, first_raise)
    check(("… every tensor of the %d that still opened lies inside its file"):format(opened), escaped == 0, first_escape)
end)

-- ---------------------------------------------------------------------------------------------------------------
-- Mapped, not read: opening a 64 MB file costs almost nothing until a tensor's pages are touched.
local function rss_mb()
    local f = io.open("/proc/self/status", "r")
    if not f then return nil end
    local s = f:read("*a"); f:close()
    local kb = s:match("VmRSS:%s+(%d+) kB")
    return kb and tonumber(kb) / 1024
end
section("mapped, not read (Linux)", function()
    if not rss_mb() then io.write("[SKIP] no /proc/self/status (not Linux): the RSS check\n") return end
    local mb = 64
    local h = json.encode({ big = { dtype = "U8", shape = { mb * 1024 * 1024 }, data_offsets = { 0, mb * 1024 * 1024 } } })
    local p = path_of("big")
    local f = assert(io.open(p, "wb"))
    f:write(u64(#h), h)
    local chunk = ("\7"):rep(1024 * 1024)
    for _ = 1, mb do f:write(chunk) end
    f:close()
    collectgarbage(); collectgarbage()
    local before = rss_mb()
    local w = assert(st.open(p))
    local t = assert(w:tensor("big"))
    local opened = rss_mb()
    local sum = 0
    for i = 0, t.bytes - 1, 4096 do sum = sum + t.ptr[i] end   -- (one byte per page: every page read)
    local touched = rss_mb()
    check(("open: RSS grew %.1f MB for a %d MB file"):format(opened - before, mb), opened - before < 4, opened - before)
    check(("touched: RSS grew %.0f MB, the pages read"):format(touched - opened), touched - opened > mb / 2 and sum == 7 * (t.bytes / 4096))
    w:close()
    os.remove(p)
end)

os.execute("rm -rf " .. q(base))
T.finish()
