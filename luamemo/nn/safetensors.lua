-- luamemo.nn.safetensors — a .safetensors file (Hugging Face's weight format) read through a read-only mapping, with
-- every value the file gives checked before it becomes a pointer (plan Phase 5.1, gate G-SAFE). A weights file is
-- data from wherever the user got it: a hostile or broken one gives nil and a reason, never a crash and never a read
-- outside the file.
--
-- The format: 8 bytes (little-endian u64) = n, then n bytes of JSON — { name: { dtype, shape, data_offsets: [a, b] },
-- "__metadata__": { string: string } } — then the data; a tensor's bytes are [8 + n + a, 8 + n + b).
--
--   local w, err = safetensors.open(path)  → weights | nil, why
--   w:names()                              → the tensor names, sorted
--   w:tensor(name)                         → { dtype, shape, numel, bytes, ptr } | nil, why  (ptr: const uint8_t*)
--   w:random(name)                         → advice: this tensor is read a row here and a row there (mapfile's random)
--   w.metadata                             → the file's __metadata__ table ({} when it has none)
--   w:close()                              → unmaps; a tensor's ptr must not be used after it
--
-- Checked: the header length fits the file (and MAX_HEADER); the header is a JSON object; each tensor's dtype is a
-- known one; its shape is a list of at most MAX_RANK whole numbers ≥ 0 whose product cannot pass 2^53; its offsets
-- are two whole numbers with 0 ≤ a ≤ b ≤ the data's size and b − a = product × the dtype's width. NaN, infinities,
-- fractions, negative numbers and JSON null all fail those. Overlapping tensors are not refused: reading them is
-- safe, and the reference implementation's extra rules (contiguous, in order) say nothing about safety.
-- Tensors are not aligned by the format: LuaJIT reads unaligned values on x86-64 and arm64 alike.

local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local mapfile = require("luamemo.nn.mapfile")

local M = {}

M.MAX_HEADER = 100 * 1024 * 1024   -- bytes of JSON (the reference implementation's limit)
M.MAX_RANK = 8
-- The dtypes and their widths in bytes (safetensors' names).
M.WIDTH = { F64 = 8, F32 = 4, F16 = 2, BF16 = 2, I64 = 8, I32 = 4, I16 = 2, I8 = 1, U8 = 1, BOOL = 1,
            U16 = 2, U32 = 4, U64 = 8, F8_E4M3 = 1, F8_E5M2 = 1 }

local EXACT = 2 ^ 53

-- (NaN fails v >= 0, an infinity v < EXACT)
local function whole(v) return type(v) == "number" and v >= 0 and v < EXACT and v == math.floor(v) end

-- A JSON array as the decoder gives it: a table whose keys are exactly 1..#t.
local function is_list(t)
    if type(t) ~= "table" then return false end
    local n = 0
    for _ in pairs(t) do n = n + 1 end
    return n == #t
end

-- One tensor's entry → { dtype, shape, numel, bytes, a } | nil, why. data_size: the bytes after the header.
local function check(name, t, data_size)
    if type(t) ~= "table" then return nil, "not an object" end
    local width = type(t.dtype) == "string" and M.WIDTH[t.dtype]
    if not width then return nil, "unknown dtype " .. tostring(t.dtype) end
    local shape = t.shape
    if not is_list(shape) or #shape > M.MAX_RANK then return nil, "shape is not a list of at most " .. M.MAX_RANK .. " numbers" end
    local numel = 1
    for i = 1, #shape do
        local d = shape[i]
        if not whole(d) then return nil, "shape holds " .. tostring(d) .. ", not a whole number" end
        if d > 0 and numel > (EXACT - 1) / d then return nil, "shape's product is too large" end
        numel = numel * d
    end
    local offs = t.data_offsets
    if not is_list(offs) or #offs ~= 2 then return nil, "data_offsets is not two numbers" end
    local a, b = offs[1], offs[2]
    if not (whole(a) and whole(b)) then return nil, "data_offsets are not whole numbers" end
    if a > b or b > data_size then return nil, ("data_offsets %d..%d are not inside the data (%d bytes)"):format(a, b, data_size) end
    if numel > (EXACT - 1) / width or b - a ~= numel * width then
        return nil, ("data_offsets give %d bytes, the shape and dtype %s"):format(b - a,
            numel > (EXACT - 1) / width and "far more" or tostring(numel * width))
    end
    return { name = name, dtype = t.dtype, shape = shape, numel = numel, bytes = b - a, a = a }
end

local Weights = {}
Weights.__index = Weights

function Weights:names()
    local out = {}
    for name in pairs(self._tensors) do out[#out + 1] = name end
    table.sort(out)
    return out
end

function Weights:tensor(name)
    local t = self._tensors[name]
    if not t then return nil, "safetensors: no tensor " .. tostring(name) end
    local ptr, err = self._map:range(self._data + t.a, t.bytes)
    if not ptr then return nil, err end
    return { dtype = t.dtype, shape = t.shape, numel = t.numel, bytes = t.bytes, ptr = ptr }
end

function Weights:random(name)
    local t = self._tensors[name]
    if not t then return nil, "safetensors: no tensor " .. tostring(name) end
    return self._map:random(self._data + t.a, t.bytes)
end

function Weights:close() self._map:close() end

--- Open a .safetensors file → weights | nil, why. Nothing but the header is read; a tensor's pages are read when
--- it is first touched.
function M.open(path)
    local map, err = mapfile.open(path)
    if not map then return nil, err end
    local function fail(why) map:close(); return nil, "safetensors: " .. path .. ": " .. why end
    if map.size < 8 then return fail("too short for a header") end
    local n64 = ffi.cast("const uint64_t *", map.ptr)[0]
    if n64 > ffi.cast("uint64_t", map.size - 8) then return fail("the header's length passes the end of the file") end
    if n64 > ffi.cast("uint64_t", M.MAX_HEADER) then return fail("the header is longer than " .. M.MAX_HEADER .. " bytes") end
    local n = tonumber(n64)
    local hptr = assert(map:range(8, n))
    local header = json.decode(ffi.string(hptr, n))
    if type(header) ~= "table" then return fail("the header is not a JSON object") end
    local data_size = map.size - 8 - n
    local tensors, metadata = {}, {}
    for name, t in pairs(header) do
        -- (a JSON array decodes to a table too: its keys are numbers)
        if type(name) ~= "string" then return fail("the header is not a JSON object") end
        if name == "__metadata__" then
            if type(t) ~= "table" then return fail("__metadata__ is not an object") end
            for k, v in pairs(t) do
                if type(k) ~= "string" then return fail("__metadata__ is not an object") end
                if type(v) ~= "string" then return fail("__metadata__ holds a value that is not a string") end
                metadata[k] = v
            end
        else
            local entry, why = check(name, t, data_size)
            if not entry then return fail("tensor " .. name .. ": " .. why) end
            tensors[name] = entry
        end
    end
    return setmetatable({ _map = map, _data = 8 + n, _tensors = tensors, metadata = metadata, size = map.size }, Weights)
end

return M
