-- luamemo.nn.gguf — a GGUF file (llama.cpp's model format) read through a read-only mapping, with every length, count
-- and offset the file gives checked against the mapped size before it is used (plan Phase 6.3, gate G-SAFE). A model
-- file is data from wherever the user got it: a hostile or broken one gives nil and a reason, never a crash and never a
-- read outside the file.
--
-- The format (version 3, little-endian): "GGUF", u32 version, u64 tensor count, u64 key count; the keys, each a string
-- (u64 length + bytes), a u32 value type and the value (an array is a u32 element type, a u64 count and the elements);
-- the tensor infos, each a name, a u32 dimension count, that many u64 dimensions (the row first: ggml's ne0), a u32
-- ggml type and a u64 offset; then, at the next multiple of general.alignment (32 when unset), the data section.
--
--   local g, err = gguf.open(path)  → file | nil, why
--   g:get(key)                      → a scalar's or a string's value (numbers, booleans, strings); nil for an array or
--                                     a missing key
--   g:array(key)                    → the array's elements as a list, and their type name | nil, why (decoded on the
--                                     first call, then kept: a 49,152-token vocabulary is not read until asked for).
--                                     The list is the file's own, handed to every caller: read it, never change it
--   g:vocabulary()                  → tokens, types | nil, why: tokenizer.ggml.tokens (strings, one or more) and
--                                     tokenizer.ggml.token_type (one i32 per token; nil when the file has none) —
--                                     the file's own lists, as g:array's
--   g:token_id(key, n)              → the id key holds, checked to be a token of a vocabulary of n | nil (no such
--                                     key) | false, why (not a token id)
--   g:kind(key)                     → "u32", "string", "array of string", ... | nil
--   g:keys()                        → the keys, sorted
--   g:names()                       → the tensor names, in file order
--   g:tensor(name)                  → { name, type, dims, numel, bytes, offset, ptr } | nil, why  (type: "Q8_0",
--                                     "F32", ...; dims: GGUF order, the row first; offset: in the data section;
--                                     ptr: const uint8_t*)
--   g.version, g.alignment, g.data_offset, g.size
--   g:close()                       → unmaps; a tensor's ptr must not be used after it
--
-- Checked, as llama.cpp's own reader does (ggml/src/gguf.cpp) or more strictly: the magic; version 3 only; tensor and
-- key counts no larger than the bytes left could hold; every string's length inside the file and at most MAX_STRING;
-- keys non-empty and unique; value types known, arrays not nested, an array's elements inside the file; a bool is 0 or
-- 1; a 64-bit integer a Lua number holds exactly; general.alignment a u32 power of two; tensor names 1..MAX_NAME
-- bytes and unique; 1..MAX_DIMS dimensions, each a whole number, their product below 2^53; a ggml type that exists
-- (removed and unknown ids are refused by name or number); the row a multiple of the type's block; each tensor's offset
-- exactly the end of the one before it, padded to the alignment (llama.cpp's rule: no gaps, no overlap); and every
-- tensor's data inside the file. Which formats an ENGINE computes with is not this module's question: the model loader
-- refuses the others by name.

local ffi = require("luamemo.native.loader").ffi
local bit = require("bit")
local floats = require("luamemo.native.floats")
local mapfile = require("luamemo.nn.mapfile")

local M = {}

M.VERSION = 3
M.MAX_DIMS = 4
M.MAX_NAME = 63                    -- bytes; ggml's GGML_MAX_NAME is 64 with the terminator
M.MAX_STRING = 64 * 1024 * 1024    -- one string's bytes (a chat template is a few KB)
M.DEFAULT_ALIGNMENT = 32

-- ggml's types: id → name, values in a block, bytes in a block (ggml_blck_size / ggml_type_size, llama.cpp b11829).
-- Every id is written out: in a Lua constructor, entries without a key are numbered by their own count, so mixing
-- them with [6] = ... would put the next ones at 4, 5, 6.
M.TYPES = {}
for _, e in ipairs({
    { 0, "F32", 1, 4 }, { 1, "F16", 1, 2 }, { 2, "Q4_0", 32, 18 }, { 3, "Q4_1", 32, 20 },
    { 6, "Q5_0", 32, 22 }, { 7, "Q5_1", 32, 24 }, { 8, "Q8_0", 32, 34 }, { 9, "Q8_1", 32, 36 },
    { 10, "Q2_K", 256, 84 }, { 11, "Q3_K", 256, 110 }, { 12, "Q4_K", 256, 144 }, { 13, "Q5_K", 256, 176 },
    { 14, "Q6_K", 256, 210 }, { 15, "Q8_K", 256, 292 }, { 16, "IQ2_XXS", 256, 66 }, { 17, "IQ2_XS", 256, 74 },
    { 18, "IQ3_XXS", 256, 98 }, { 19, "IQ1_S", 256, 50 }, { 20, "IQ4_NL", 32, 18 }, { 21, "IQ3_S", 256, 110 },
    { 22, "IQ2_S", 256, 82 }, { 23, "IQ4_XS", 256, 136 }, { 24, "I8", 1, 1 }, { 25, "I16", 1, 2 },
    { 26, "I32", 1, 4 }, { 27, "I64", 1, 8 }, { 28, "F64", 1, 8 }, { 29, "IQ1_M", 256, 56 }, { 30, "BF16", 1, 2 },
    { 34, "TQ1_0", 256, 54 }, { 35, "TQ2_0", 256, 66 }, { 39, "MXFP4", 32, 17 }, { 40, "NVFP4", 64, 36 },
    { 41, "Q1_0", 128, 18 }, { 42, "Q2_0", 64, 18 },
}) do M.TYPES[e[1]] = { name = e[2], block = e[3], bytes = e[4] } end
-- Ids ggml no longer reads from a file: the name says what to use instead.
local REMOVED = { [4] = "Q4_2", [5] = "Q4_3", [31] = "Q4_0_4_4", [32] = "Q4_0_4_8", [33] = "Q4_0_8_8",
                  [36] = "IQ4_NL_4_4", [37] = "IQ4_NL_4_8", [38] = "IQ4_NL_8_8" }

-- Value types: id → name, width in bytes (strings and arrays have none).
local VALUE = { [0] = { "u8", 1 }, { "i8", 1 }, { "u16", 2 }, { "i16", 2 }, { "u32", 4 }, { "i32", 4 }, { "f32", 4 },
                { "bool", 1 }, { "string" }, { "array" }, { "u64", 8 }, { "i64", 8 }, { "f64", 8 } }
local U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = 4, 5, 6, 7, 8, 9, 10, 11, 12
-- (the integer types' views; F32 and F64 are read as bits, never through a float view)
local CTYPE = { [0] = "const uint8_t *", [1] = "const int8_t *", [2] = "const uint16_t *", [3] = "const int16_t *",
                [U32] = "const uint32_t *", [I32] = "const int32_t *", [BOOL] = "const uint8_t *",
                [U64] = "const uint64_t *", [I64] = "const int64_t *" }

local EXACT = 2 ^ 53

-- A format error is a table with this metatable, so a bug in this module is never mistaken for a bad file.
local BAD = {}
local function bad(fmt, ...) error(setmetatable({ msg = fmt:format(...) }, BAD), 0) end

-- The name of a value in an error (vname): `what`, or what[idx], then `suffix`. Built only when there is an error: a
-- vocabulary is ~100k strings, and naming each one up front was most of the time spent opening a file.
local function vname(what, idx, suffix)
    return (idx and (what .. "[" .. idx .. "]") or what) .. (suffix or "")
end

-- A reader over the mapping: every read asks map:range first.
local function reader(map)
    local r = { pos = 0 }
    local function at(n)
        local p, why = map:range(r.pos, n)
        if not p then bad("truncated at byte %d (%s)", r.pos, why) end
        r.pos = r.pos + n
        return p
    end
    r.at = at
    function r.u32() return tonumber(ffi.cast("const uint32_t *", at(4))[0]) end
    -- (what, idx, suffix: the value's name, see name())
    function r.u64(what, idx, suffix)
        local v = ffi.cast("const uint64_t *", at(8))[0]
        if v >= EXACT then bad("%s is %s, too large", vname(what, idx, suffix), tostring(v):gsub("ULL$", "")) end
        return tonumber(v)
    end
    function r.str(what, idx)
        local n = r.u64(what, idx, "'s length")
        if n > M.MAX_STRING then bad("%s is %d bytes, more than %d", vname(what, idx), n, M.MAX_STRING) end
        return ffi.string(at(n), n)
    end
    -- One scalar of value type `vt` (not a string or an array).
    function r.scalar(vt, what, idx)
        local width = VALUE[vt][2]
        local p = at(width)
        -- A float is read as bits, once, and the number made from those bits (any NaN is floats.NAN): the file is
        -- mapped, so a second read could see other bits (luamemo.native.floats says why).
        if vt == F32 then
            return floats.from_bits(ffi.cast("const uint32_t *", p)[0])
        elseif vt == F64 then
            local w = ffi.cast("const uint32_t *", p) -- (little-endian, as every other read here: the low word first)
            return floats.from_bits64(w[0], w[1])
        end
        local v = ffi.cast(CTYPE[vt], p)[0]
        if vt == BOOL then
            if v > 1 then bad("%s is a bool of value %d", vname(what, idx), v) end
            return v == 1
        elseif vt == U64 then
            -- (a uint64_t compared with a negative number would compare against that number made unsigned: huge)
            if v >= EXACT then bad("%s does not fit a Lua number exactly", vname(what, idx)) end
        elseif vt == I64 then
            if v >= EXACT or v <= -EXACT then bad("%s does not fit a Lua number exactly", vname(what, idx)) end
        end
        return tonumber(v)
    end
    return r
end

local File = {}
File.__index = File

function File:get(key)
    local e = self._kv[key]
    if e and e.vt ~= ARRAY then return e.value end
    return nil
end

function File:kind(key)
    local e = self._kv[key]
    if not e then return nil end
    if e.vt == ARRAY then return "array of " .. VALUE[e.et][1] end
    return VALUE[e.vt][1]
end

function File:keys()
    local out = {}
    for k in pairs(self._kv) do out[#out + 1] = k end
    table.sort(out)
    return out
end

function File:array(key)
    local e = self._kv[key]
    if not e or e.vt ~= ARRAY then return nil, "gguf: no array " .. tostring(key) end
    if not e.list then
        if not self._map.ptr then return nil, "gguf: closed" end
        local r = reader(self._map)
        r.pos = e.offset
        local list = {}
        local ok, err = pcall(function()
            if e.et == STRING then
                for i = 1, e.count do list[i] = r.str(key, i) end
            else
                for i = 1, e.count do list[i] = r.scalar(e.et, key, i) end
            end
        end)
        if not ok then
            if getmetatable(err) == BAD then return nil, "gguf: " .. err.msg end
            error(err, 0)
        end
        e.list = list
    end
    return e.list, VALUE[e.et][1]
end

function File:vocabulary()
    local tokens, kind = self:array("tokenizer.ggml.tokens")
    if not tokens then return nil, kind end
    if kind ~= VALUE[STRING][1] then return nil, "tokenizer.ggml.tokens is not an array of strings" end
    if #tokens == 0 then return nil, "the vocabulary is empty" end
    if not self._kv["tokenizer.ggml.token_type"] then return tokens, nil end
    local types, tk = self:array("tokenizer.ggml.token_type")
    if not types then return nil, tk end
    if tk ~= VALUE[I32][1] then return nil, "tokenizer.ggml.token_type is not an array of i32" end
    if #types ~= #tokens then return nil, ("%d token types for %d tokens"):format(#types, #tokens) end
    return tokens, types
end

function File:token_id(key, n)
    local v = self:get(key)
    if v == nil then return nil end
    if type(v) ~= "number" or v ~= math.floor(v) or v < 0 or v >= n then
        return false, ("%s is %s, not a token id (vocabulary of %d)"):format(key, tostring(v), n)
    end
    return v
end

function File:names()
    local out = {}
    for i, tt in ipairs(self._order) do out[i] = tt.name end
    return out
end

function File:tensor(name)
    local t = self._tensors[name]
    if not t then return nil, "gguf: no tensor " .. tostring(name) end
    local ptr, err = self._map:range(self.data_offset + t.offset, t.bytes)
    if not ptr then return nil, err end
    local dims = {}
    for i, d in ipairs(t.dims) do dims[i] = d end
    return { name = t.name, type = t.type, dims = dims, numel = t.numel, bytes = t.bytes, offset = t.offset, ptr = ptr }
end

function File:close() self._map:close() end

-- The body of open: raises BAD for a format error.
local function parse(map)
    local r = reader(map)
    if ffi.string(r.at(4), 4) ~= "GGUF" then bad("not a GGUF file") end
    local version = r.u32()
    if version ~= M.VERSION then bad("GGUF version %d; this reader knows %d", version, M.VERSION) end
    local n_tensors = r.u64("the tensor count")
    local n_kv = r.u64("the key count")
    -- A key takes at least 8 + 1 + 4 + 1 bytes, a tensor info 8 + 1 + 4 + 8 + 4 + 8: counts beyond that are lies.
    if n_kv > (map.size - r.pos) / 14 then bad("%d keys cannot fit in the file", n_kv) end
    if n_tensors > (map.size - r.pos) / 33 then bad("%d tensors cannot fit in the file", n_tensors) end

    local kv = {}
    for i = 1, n_kv do
        local key = r.str("key " .. i)
        if key == "" then bad("key %d is empty", i) end
        if kv[key] then bad("the key %s appears twice", key) end
        local vt = r.u32()
        if not VALUE[vt] then bad("%s has value type %d, not a GGUF type", key, vt) end
        local e = { vt = vt }
        if vt == STRING then
            e.value = r.str(key)
        elseif vt == ARRAY then
            local et = r.u32()
            if et == ARRAY then bad("%s is an array of arrays", key) end
            if not VALUE[et] then bad("%s is an array of value type %d, not a GGUF type", key, et) end
            local count = r.u64(key .. "'s element count")
            e.et, e.count, e.offset = et, count, r.pos
            if et == STRING then
                -- each element is at least its 8-byte length: check the count first, then walk the lengths
                if count > (map.size - r.pos) / 8 then bad("%s has %d strings; they cannot fit in the file", key, count) end
                for j = 1, count do
                    local n = r.u64(key, j, "'s length")
                    if n > M.MAX_STRING then bad("%s[%d] is %d bytes, more than %d", key, j, n, M.MAX_STRING) end
                    r.at(n)
                end
            else
                local width = VALUE[et][2]
                if count > (map.size - r.pos) / width then bad("%s has %d elements; they pass the end of the file", key, count) end
                r.at(count * width)
            end
        else
            e.value = r.scalar(vt, key)
        end
        kv[key] = e
    end

    local alignment = M.DEFAULT_ALIGNMENT
    local ae = kv["general.alignment"]
    if ae then
        if ae.vt ~= U32 then bad("general.alignment is a %s, not a u32", VALUE[ae.vt][1]) end
        alignment = ae.value
        if alignment == 0 or bit.band(alignment, alignment - 1) ~= 0 then bad("general.alignment %d is not a power of 2", alignment) end
    end

    local tensors, order = {}, {}
    local expected = 0   -- where the next tensor must start in the data section
    for i = 1, n_tensors do
        local name = r.str("tensor " .. i .. "'s name")
        if name == "" or #name > M.MAX_NAME then bad("tensor %d's name is %d bytes, not 1..%d", i, #name, M.MAX_NAME) end
        if tensors[name] then bad("the tensor %s appears twice", name) end
        local nd = r.u32()
        if nd < 1 or nd > M.MAX_DIMS then bad("%s has %d dimensions, not 1..%d", name, nd, M.MAX_DIMS) end
        local dims, numel = {}, 1
        for d = 1, nd do
            local v = r.u64(name .. "'s dimension " .. d)
            if v > 0 and numel > (EXACT - 1) / v then bad("%s's dimensions multiply past 2^53", name) end
            dims[d], numel = v, numel * v
        end
        local id = r.u32()
        local ty = M.TYPES[id]
        if not ty then
            if REMOVED[id] then bad("%s is %s (type %d), which GGUF files no longer hold", name, REMOVED[id], id) end
            bad("%s has ggml type %d, not one this reader knows", name, id)
        end
        if dims[1] % ty.block ~= 0 then
            bad("%s: its row of %d values does not divide %s's block of %d", name, dims[1], ty.name, ty.block)
        end
        local bytes = numel / ty.block * ty.bytes
        local offset = r.u64(name .. "'s offset")
        if offset ~= expected then bad("%s starts at %d of the data; the tensor before it ends at %d", name, offset, expected) end
        expected = offset + math.ceil(bytes / alignment) * alignment
        local tt = { name = name, type = ty.name, dims = dims, numel = numel, bytes = bytes, offset = offset }
        tensors[name], order[i] = tt, tt
    end

    local data_offset = math.ceil(r.pos / alignment) * alignment
    for _, tt in ipairs(order) do
        if data_offset + tt.offset + tt.bytes > map.size then
            bad("%s's data (%d bytes at %d) passes the end of the file (%d bytes)", tt.name, tt.bytes, data_offset + tt.offset, map.size)
        end
    end
    return { version = version, alignment = alignment, data_offset = data_offset, size = map.size,
             _kv = kv, _tensors = tensors, _order = order }
end

--- Open a GGUF file → file | nil, why. The header is read and checked; a tensor's pages are read when it is first
--- touched, and an array's elements when g:array asks for them.
function M.open(path)
    local map, err = mapfile.open(path)
    if not map then return nil, err end
    local ok, res = pcall(parse, map)
    if not ok then
        map:close()
        if getmetatable(res) == BAD then return nil, "gguf: " .. path .. ": " .. res.msg end
        error(res, 0)
    end
    res._map = map
    return setmetatable(res, File)
end

return M
