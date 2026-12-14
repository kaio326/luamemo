-- luamemo.native.floats — floats read from memory luamemo did not write: a model file, a vector stored in a database,
-- a C library's output.
--
-- LuaJIT keeps the type of each of its values in the spare bits of a NaN. A float or double NaN read from memory whose
-- payload reaches those bits is not a number to Lua: it becomes nil, a boolean, a string, or a table made from the
-- file's bits, and arithmetic on the last kinds crashes the process. Measured 2026-12-11 on LuaJIT 2.1 (GC64), each
-- with a segfault: a crafted Model2Vec folder, one crafted vector in a database (every search), a GGUF model whose
-- weights are such NaNs (llama.cpp carries the payload to its output). So memory like that is looked at as bits
-- before a float in it becomes a Lua number. Numbers from SQLite are safe (it gives NULL for a stored NaN REAL), and
-- so are JSON's (JSON has no NaN).
--
--   floats.NAN                       the one NaN luamemo hands out: positive and quiet (stored as a float, 0x7fc00000)
--   floats.nan32(u)                  → whether the float32 with bits u (0 … 2^32-1) is a NaN
--   floats.nonfinite32(u)            → whether it is a NaN or an infinity
--   floats.nan64(lo, hi)             → whether the double with 32-bit words lo, hi is a NaN
--   floats.from_bits(u)              → the float32 with bits u, as a number; any NaN → NAN
--   floats.from_bits64(lo, hi)       → the double with 32-bit words lo, hi (little-endian: lo first), as a number;
--                                      any NaN → NAN
--   floats.get(b, i)                 → the float32 at index i of b (a const uint32_t * view of the floats): its bits
--                                      read once and made the number (never checked, then read again — memory another
--                                      process can write, a mapped file, could change between); any NaN → NAN
--   floats.f32(v)                    → v (a Lua number) rounded to a float32, as C rounds each float step: the
--                                      engine's, its twin's and their tests' one rounding rule (luamemo's own memory)
--   floats.first_nonfinite(b, i, n)  → the first index of b[i] … b[i + n - 1] whose float is a NaN or an infinity |
--                                      nil
--   floats.from_f16(h)               → the half-precision float with bits h (0 … 65535), exact; any NaN → NAN
--   floats.nonfinite16(h)            → whether that half is a NaN or an infinity
--   floats.f16_table()               → a float[65536]: entry h is from_f16(h) (built once; luamemo's own memory, so
--                                      reading it as floats is safe — a NaN half's entry is NAN)

local ffi = require("luamemo.native.loader").ffi
local band = require("bit").band

local M = {}

local D = ffi.new("union { double d; uint64_t u; }")
D.u = 0x7ff80000 * 2 ^ 32                    -- (exact in a double)
M.NAN = D.d
local NAN = M.NAN

local U = ffi.new("union { float f; uint32_t u; }")
local F = ffi.new("float[1]")

-- (safe: luamemo writes the float it reads back)
function M.f32(v) F[0] = v; return F[0] end

function M.nan32(u) return band(u, 0x7fffffff) > 0x7f800000 end

function M.nonfinite32(u) return band(u, 0x7f800000) == 0x7f800000 end

function M.nan64(lo, hi) return band(hi, 0x7ff00000) == 0x7ff00000 and (band(hi, 0xfffff) ~= 0 or lo ~= 0) end

local function from_bits(u)
    if band(u, 0x7fffffff) > 0x7f800000 then return NAN end
    U.u = u
    return U.f
end
M.from_bits = from_bits

local W = ffi.new("union { double d; uint32_t w[2]; }")
function M.from_bits64(lo, hi)
    if M.nan64(lo, hi) then return NAN end
    W.w[0], W.w[1] = lo, hi
    return W.d
end

-- (the bits read once and the float made from those same bits: memory another process can write — a mapped file —
-- could change between a check and a second read)
function M.get(b, i) return from_bits(b[i]) end

function M.first_nonfinite(b, i, n)
    for k = i, i + n - 1 do
        if band(b[k], 0x7f800000) == 0x7f800000 then return k end
    end
    return nil
end

-- (−0 made from its bits, never as −1 · 0: LuaJIT on arm64 counts in integers where it can — dual-number mode — and
-- there an integer −1 · 0 is 0, the sign lost)
local NEG_ZERO = from_bits(0x80000000)

function M.from_f16(h)
    local sign = h >= 0x8000 and -1 or 1
    local e, m = math.floor(h / 0x400) % 32, h % 0x400
    if e == 0 then
        if m == 0 then return sign < 0 and NEG_ZERO or 0 end
        return sign * m * 2 ^ -24
    end
    if e == 31 then return m == 0 and sign * math.huge or NAN end
    return sign * (0x400 + m) * 2 ^ (e - 25)
end

function M.nonfinite16(h) return band(h, 0x7c00) == 0x7c00 end

-- (built exponent by exponent — from_f16's rule without its per-value branches: 0.15 ms instead of 2–3 ms, which a
-- fresh process pays before its first embed; test_native checks every entry against from_f16)
local F16_TABLE
function M.f16_table()
    if not F16_TABLE then
        local t = ffi.new("float[65536]")
        for s = 0, 1 do
            local sign, base = s == 0 and 1 or -1, s * 0x8000
            t[base] = s == 0 and 0 or NEG_ZERO
            for m = 1, 0x3ff do t[base + m] = sign * m * 2 ^ -24 end
            for e = 1, 30 do
                local p, o = sign * 2 ^ (e - 25), base + e * 0x400
                for m = 0, 0x3ff do t[o + m] = (0x400 + m) * p end
            end
            t[base + 0x7c00] = sign * math.huge
            for m = 1, 0x3ff do t[base + 0x7c00 + m] = NAN end
        end
        F16_TABLE = t
    end
    return F16_TABLE
end

return M
