-- luamemo.nn.kernels_pure — the pure-Lua twin of nnkern/nnkern.c (plan Phases 6.6, 6.7): every kernel, same
-- arguments (FFI pointers and counts), same results, for where no native library is built. luamemo.nn.kernels picks
-- one.
--
-- Same results means bit for bit: every float operation of the C library is done here in the same order and rounded
-- the same way — float32 rounding emulated (a sum or product of two floats is exact in a double, or its double
-- rounding is still the float's, so storing it to a float rounds as C does; a quotient or square root rounded twice,
-- double then float, is still the float one), a fused multiply-add and the libm functions (expf, cosf, sinf, powf,
-- tanhf)
-- called through the FFI: the same libm the C library calls. nnkern.c's header has the semantics (ggml's, D17), the
-- lanes of each dot and the block layouts.
--
-- No float is read from a buffer as it is (luamemo.native.floats says why: a buffer can hold a file's bytes). Floats
-- are read as their bits (rdf: once, the number made from those bits), any NaN becomes floats.NAN — the NaN the C
-- library writes, 0x7fc00000 — and conversions work on the bits. The one exception: a float a kernel stored itself
-- earlier in the same call is read back through the view it was stored through, never through a view of another
-- type (under the JIT, pointers of different types never alias: such a read can return the old bits).

local ffi = require("luamemo.native.loader").ffi
local bit = require("bit")
local floats = require("luamemo.native.floats")

local band, bor, rshift, lshift = bit.band, bit.bor, bit.rshift, bit.lshift
local floor, huge = math.floor, math.huge

local M = {}

local QK8_0, QK_K = 32, 256
local Q8_0_BYTES, Q5_0_BYTES, Q4_K_BYTES, Q6_K_BYTES, Q8_K_BYTES = 34, 22, 144, 210, 292

local u8p, i8p, fp, u32p = ffi.typeof("uint8_t *"), ffi.typeof("int8_t *"), ffi.typeof("float *"),
    ffi.typeof("const uint32_t *")
local U = ffi.new("union { float f; uint32_t u; }")
local POS_NAN, from_bits, rdf, f32 = floats.NAN, floats.from_bits, floats.get, floats.f32

local function bits(v) U.f = v; return tonumber(U.u) end   -- (v a Lua number: safe to store and read back)

-- libm, as the C library calls it (one declaration at a time: one another module made already stops only itself)
for _, decl in ipairs({ "float fmaf(float, float, float);", "float expf(float);", "float cosf(float);",
                        "float sinf(float);", "float powf(float, float);", "float tanhf(float);" }) do
    pcall(ffi.cdef, decl)
end
local fmaf, expf, cosf, sinf, powf, tanhf = ffi.C.fmaf, ffi.C.expf, ffi.C.cosf, ffi.C.sinf, ffi.C.powf, ffi.C.tanhf

-- The one NaN the kernels give, as the C library's canon: stored as a float it is 0x7fc00000.
local function canon(v) if v ~= v then return POS_NAN end return v end

local function finite(v) return v == v and v ~= huge and v ~= -huge end

--- fp32 → fp16 bits, round to nearest even; a NaN becomes 0x7e00 with its sign (nn_f32_to_f16).
function M.f32_to_f16(v) return M.bits_to_f16(bits(v)) end

--- The same from the float's bits (0 … 2^32-1).
function M.bits_to_f16(x)
    local sign = x >= 0x80000000 and 0x8000 or 0
    if sign ~= 0 then x = x - 0x80000000 end
    if x > 0x7f800000 then return sign + 0x7e00 end
    if x >= 0x477ff000 then return sign + 0x7c00 end
    if x < 0x38800000 then
        if x <= 0x33000000 then return sign end
        local m = x % 0x800000 + 0x800000
        local shift = 126 - floor(x / 0x800000)
        local p = 2 ^ shift
        local r = floor(m / p)
        local rem, half = m - r * p, p / 2
        if rem > half or (rem == half and r % 2 == 1) then r = r + 1 end
        return sign + r
    end
    local r = floor((x - 0x38000000) / 0x2000)
    local rem = x % 0x2000
    if rem > 0x1000 or (rem == 0x1000 and r % 2 == 1) then r = r + 1 end
    return sign + r
end

--- fp16 bits → the float (exact; luamemo.native.floats holds the one rule).
M.f16_to_f32 = floats.from_f16
local f16_to_f32 = M.f16_to_f32

--- fp32 → bf16 bits, round to nearest even; a NaN is made quiet (nn_f32_to_bf16).
function M.f32_to_bf16(v) return M.bits_to_bf16(bits(v)) end

--- The same from the float's bits.
function M.bits_to_bf16(x)
    if x % 0x80000000 > 0x7f800000 then return bor(floor(x / 0x10000), 64) end
    return floor((x + 0x7fff + floor(x / 0x10000) % 2) / 0x10000) % 0x10000
end
local function bf16_to_f32(h) return from_bits(h * 0x10000) end

-- ggml's nearest_int on a float: (v + 1.5·2^23) rounded to a float, minus it (ties to even)
local function nearest_int(v) return f32(v + 12582912) - 12582912 end

local function rd16(p, o) return p[o] + p[o + 1] * 256 end
local function wr16(p, o, v) p[o] = v % 256; p[o + 1] = floor(v / 256) % 256 end
local function rdi16(p, o) local v = rd16(p, o); return v >= 0x8000 and v - 0x10000 or v end
local function rdf32(p, o) return from_bits(p[o] + p[o + 1] * 0x100 + p[o + 2] * 0x10000 + p[o + 3] * 0x1000000) end
local function wrf32(p, o, v) U.f = v; local u = tonumber(U.u); for k = 0, 3 do p[o + k] = u % 256; u = floor(u / 256) end end
local function rdi8(p, o) local v = p[o]; return v >= 128 and v - 256 or v end

-- ── input conversions ────────────────────────────────────────────────────────────────────────────────────────────
function M.nn_quant_f16(x, rows, n, out)
    local xb, o = ffi.cast(u32p, x), ffi.cast("uint16_t *", out)
    for i = 0, rows * n - 1 do o[i] = M.bits_to_f16(xb[i]) end
end

function M.nn_quant_bf16(x, rows, n, out)
    local xb, o = ffi.cast(u32p, x), ffi.cast("uint16_t *", out)
    for i = 0, rows * n - 1 do o[i] = M.bits_to_bf16(xb[i]) end
end

function M.nn_quant_q8_0(x, rows, n, out)
    local xb = ffi.cast(u32p, x)
    out = ffi.cast(u8p, out)
    for b = 0, rows * (n / QK8_0) - 1 do
        local xo, o = b * QK8_0, b * Q8_0_BYTES
        local amax, ok = 0, true
        for j = 0, QK8_0 - 1 do
            local a = rdf(xb, xo + j)
            if a < 0 then a = -a end
            if not finite(a) then ok = false end
            if a > amax then amax = a end
        end
        if not ok then
            wr16(out, o, 0x7e00)
            for j = 0, QK8_0 - 1 do out[o + 2 + j] = 0 end
        else
            wr16(out, o, M.f32_to_f16(f32(amax / 127)))
            local id = amax ~= 0 and f32(127 / amax) or 0
            for j = 0, QK8_0 - 1 do out[o + 2 + j] = nearest_int(f32(rdf(xb, xo + j) * id)) % 256 end   -- (all finite)
        end
    end
end

function M.nn_quant_q8_k(x, rows, n, out)
    local xb = ffi.cast(u32p, x)
    out = ffi.cast(u8p, out)
    for b = 0, rows * (n / QK_K) - 1 do
        local xo, o = b * QK_K, b * Q8_K_BYTES
        local max, amax, ok = 0, 0, true
        for j = 0, QK_K - 1 do
            local v = rdf(xb, xo + j)
            local a = v < 0 and -v or v
            if not finite(a) then ok = false end
            if a > amax then amax, max = a, v end
        end
        local d
        if not ok or amax == 0 then
            d = ok and 0 or POS_NAN
            for j = 4, Q8_K_BYTES - 1 do out[o + j] = 0 end
        else
            local iscale = f32(-127 / max)
            for g = 0, QK_K / 16 - 1 do
                local s = 0
                for j = 16 * g, 16 * g + 15 do
                    local q = nearest_int(f32(iscale * rdf(xb, xo + j)))   -- (all finite)
                    if q > 127 then q = 127 end
                    out[o + 4 + j] = q % 256
                    s = s + q
                end
                wr16(out, o + 4 + QK_K + 2 * g, s % 0x10000)
            end
            d = f32(1 / iscale)
        end
        wrf32(out, o, d)
    end
end

-- ── the float order of ggml's x86 build (nnkern.c's section of that name: the same lanes, the same additions) ────
-- Lane arrays are float arrays, so storing a value rounds it to a float; fmaf is libm's (one rounding).
local LANES, T16, ACC, ACCM = ffi.new("float[64]"), ffi.new("float[16]"), ffi.new("float[8]"), ffi.new("float[4]")
local C1, C2 = ffi.new("float[16]"), ffi.new("float[16]")
local LANE = ffi.new("int32_t[8]")

-- _mm512_reduce_add_ps as GCC expands it, of v[0..15]
local function reduce16(v)
    local h0, h1, h2, h3 = f32(v[8] + v[0]), f32(v[9] + v[1]), f32(v[10] + v[2]), f32(v[11] + v[3])
    local h4, h5, h6, h7 = f32(v[12] + v[4]), f32(v[13] + v[5]), f32(v[14] + v[6]), f32(v[15] + v[7])
    local q0, q1, q2, q3 = f32(h4 + h0), f32(h5 + h1), f32(h6 + h2), f32(h7 + h3)
    return f32(f32(q0 + q2) + f32(q1 + q3))
end

local function hsum8(a)
    return f32(f32(f32(a[4] + a[0]) + f32(a[6] + a[2])) + f32(f32(a[5] + a[1]) + f32(a[7] + a[3])))
end

local function reduce64(s)
    for l = 0, 15 do T16[l] = f32(f32(s[l] + s[l + 32]) + f32(s[l + 16] + s[l + 48])) end
    return reduce16(T16)
end

-- ggml_vec_dot_f32 over npad ≥ n values (nnkern.c's dot_f32_pad); xb, wb: x and w as their bits (rdf reads them)
local function dot_f32_pad(xb, wb, n, npad)
    local np = npad - npad % 64
    local acc = 0
    if np > 0 then
        for j = 0, 63 do LANES[j] = 0 end
        local lim = math.min(np, n)
        for i = 0, lim - 1, 64 do
            for j = 0, math.min(64, lim - i) - 1 do
                LANES[j] = fmaf(rdf(xb, i + j), rdf(wb, i + j), LANES[j])
            end
        end
        acc = reduce64(LANES)
    end
    local fused = npad - (npad - np) % 4
    for i = np, math.min(n, fused) - 1 do acc = f32(acc + f32(rdf(xb, i) * rdf(wb, i))) end
    for i = fused, n - 1 do acc = fmaf(rdf(xb, i), rdf(wb, i), acc) end
    return acc
end

-- ggml_vec_dot_f16 over npad ≥ n values (nnkern.c's dot_f16_pad): halves at byte offsets xo of x, wo of w
local function dot_f16_pad(x, xo, w, wo, n, npad)
    local np = npad - npad % 64
    local acc = 0
    if np > 0 then
        for j = 0, 63 do LANES[j] = 0 end
        local lim = math.min(np, n)
        for i = 0, lim - 1, 64 do
            for j = 0, math.min(64, lim - i) - 1 do
                local e = i + j
                LANES[j] = fmaf(f16_to_f32(rd16(x, xo + 2 * e)), f16_to_f32(rd16(w, wo + 2 * e)), LANES[j])
            end
        end
        acc = reduce64(LANES)
    end
    for i = np, n - 1 do acc = acc + f32(f16_to_f32(rd16(x, xo + 2 * i)) * f16_to_f32(rd16(w, wo + 2 * i))) end
    return acc   -- (a double, as ggml's sum; the caller stores it to a float)
end

-- ── dots, one input row (at byte xo of x) with one weight row (at byte wo of w), n values ───────────────────────
local function dot_f32(x, xo, w, wo, n)
    return dot_f32_pad(ffi.cast(u32p, x + xo), ffi.cast(u32p, w + wo), n, n)
end

local function dot_f16(x, xo, w, wo, n) return dot_f16_pad(x, xo, w, wo, n, n) end

local function dot_bf16(x, xo, w, wo, n)
    for l = 0, 15 do C1[l] = 0; C2[l] = 0 end
    local i = 0
    while i + 32 <= n do
        for l = 0, 15 do
            C1[l] = fmaf(bf16_to_f32(rd16(x, xo + 2 * (i + l))), bf16_to_f32(rd16(w, wo + 2 * (i + l))), C1[l])
            C2[l] = fmaf(bf16_to_f32(rd16(x, xo + 2 * (i + 16 + l))), bf16_to_f32(rd16(w, wo + 2 * (i + 16 + l))), C2[l])
        end
        i = i + 32
    end
    local acc = reduce16(C1)
    acc = acc + reduce16(C2)
    for e = i, n - 1 do acc = acc + f32(bf16_to_f32(rd16(x, xo + 2 * e)) * bf16_to_f32(rd16(w, wo + 2 * e))) end
    return acc
end

local function dot_q8_0(x, xo, w, wo, n)
    local xi, wi = ffi.cast(i8p, x), ffi.cast(i8p, w)
    for l = 0, 7 do ACC[l] = 0 end
    for _ = 1, n / QK8_0 do
        local d = f32(f16_to_f32(rd16(w, wo)) * f16_to_f32(rd16(x, xo)))
        for l = 0, 7 do
            local o = 2 + 4 * l
            local q = wi[wo + o] * xi[xo + o] + wi[wo + o + 1] * xi[xo + o + 1] + wi[wo + o + 2] * xi[xo + o + 2]
                    + wi[wo + o + 3] * xi[xo + o + 3]
            ACC[l] = fmaf(d, q, ACC[l])
        end
        xo, wo = xo + Q8_0_BYTES, wo + Q8_0_BYTES
    end
    return hsum8(ACC)
end

local Q5V = ffi.new("int32_t[32]")
local function dot_q5_0(x, xo, w, wo, n)
    local xi = ffi.cast(i8p, x)
    for l = 0, 7 do ACC[l] = 0 end
    for _ = 1, n / QK8_0 do
        local qh = w[wo + 2] + w[wo + 3] * 0x100 + w[wo + 4] * 0x10000 + w[wo + 5] * 0x1000000
        for j = 0, QK8_0 / 2 - 1 do
            local q = w[wo + 6 + j]
            Q5V[j] = bor(band(q, 0x0f), lshift(band(rshift(qh, j), 1), 4)) - 16
            Q5V[j + 16] = bor(rshift(q, 4), lshift(band(rshift(qh, j + 16), 1), 4)) - 16
        end
        local d = f32(f16_to_f32(rd16(w, wo)) * f16_to_f32(rd16(x, xo)))
        for l = 0, 7 do
            local o = 4 * l
            local q = Q5V[o] * xi[xo + 2 + o] + Q5V[o + 1] * xi[xo + 3 + o] + Q5V[o + 2] * xi[xo + 4 + o]
                    + Q5V[o + 3] * xi[xo + 5 + o]
            ACC[l] = fmaf(d, q, ACC[l])
        end
        xo, wo = xo + Q8_0_BYTES, wo + Q5_0_BYTES
    end
    return hsum8(ACC)
end

-- Q4_K's 6-bit scale and min of group j (0..7) from its 12 bytes at p[o]
local function scale_min_k4(j, p, o)
    if j < 4 then return band(p[o + j], 63), band(p[o + j + 4], 63) end
    return bor(band(p[o + j + 4], 0x0f), lshift(rshift(p[o + j - 4], 6), 4)),
           bor(rshift(p[o + j + 4], 4), lshift(rshift(p[o + j], 6), 4))
end

-- Q4_K's value e (0..255) of the block whose quants start at byte q of w
local function q4k_value(w, q, e)
    local b = w[q + 32 * floor(e / 64) + e % 32]
    return e % 64 < 32 and band(b, 0x0f) or rshift(b, 4)
end

local function q8k_bsum(x, xo, j) return rdi16(x, xo + 4 + QK_K + 2 * j) end

local SC, MN = ffi.new("int32_t[8]"), ffi.new("int32_t[8]")
local function dot_q4_k(x, xo, w, wo, n)
    local xi = ffi.cast(i8p, x)
    for l = 0, 7 do ACC[l] = 0 end
    for m = 0, 3 do ACCM[m] = 0 end
    for _ = 1, n / QK_K do
        local dy = rdf32(x, xo)
        local d, dmin = f32(dy * f16_to_f32(rd16(w, wo))), f32(-dy * f16_to_f32(rd16(w, wo + 2)))
        for g = 0, 7 do SC[g], MN[g] = scale_min_k4(g, w, wo + 4) end
        for m = 0, 3 do
            local prod = MN[2 * m] * (q8k_bsum(x, xo, 4 * m) + q8k_bsum(x, xo, 4 * m + 1))
                       + MN[2 * m + 1] * (q8k_bsum(x, xo, 4 * m + 2) + q8k_bsum(x, xo, 4 * m + 3))
            ACCM[m] = fmaf(dmin, prod, ACCM[m])
        end
        for l = 0, 7 do LANE[l] = 0 end
        for g = 0, 7 do
            for l = 0, 7 do
                local s = 0
                for k = 0, 3 do
                    local e = 32 * g + 4 * l + k
                    s = s + q4k_value(w, wo + 16, e) * xi[xo + 4 + e]
                end
                LANE[l] = LANE[l] + SC[g] * s
            end
        end
        for l = 0, 7 do ACC[l] = fmaf(d, LANE[l], ACC[l]) end
        xo, wo = xo + Q8_K_BYTES, wo + Q4_K_BYTES
    end
    return f32(hsum8(ACC) + f32(f32(ACCM[0] + ACCM[2]) + f32(ACCM[1] + ACCM[3])))
end

-- Q4_K repacked (nnkern.c's q4_kx8_dot): `per` groups of 32 to one FMA — 8 for ggml's gemv, 2 for its gemm
local function q4_kx8_dot(x, xo, w, wo, n, per)
    local xi = ffi.cast(i8p, x)
    local acc, accm = 0, 0
    for _ = 1, n / QK_K do
        local dy = rdf32(x, xo)
        local dd, dm = f32(f16_to_f32(rd16(w, wo)) * dy), f32(f16_to_f32(rd16(w, wo + 2)) * dy)
        for g0 = 0, 7, per do
            local isum, imin = 0, 0
            for g = g0, g0 + per - 1 do
                local sc, m = scale_min_k4(g, w, wo + 4)
                local dot = 0
                for e = 32 * g, 32 * g + 31 do dot = dot + q4k_value(w, wo + 16, e) * xi[xo + 4 + e] end
                isum = isum + sc * dot
                imin = imin + m * (q8k_bsum(x, xo, 2 * g) + q8k_bsum(x, xo, 2 * g + 1))
            end
            acc = fmaf(isum, dd, acc)
            accm = fmaf(imin, dm, accm)
        end
        xo, wo = xo + Q8_K_BYTES, wo + Q4_K_BYTES
    end
    return f32(acc - accm)
end
local function dot_q4_kx8(x, xo, w, wo, n) return q4_kx8_dot(x, xo, w, wo, n, 8) end
local function dot_q4_kx8_gemm(x, xo, w, wo, n) return q4_kx8_dot(x, xo, w, wo, n, 2) end

-- Q6_K's value e (0..255, 0..63) of the block at byte wo of w
local function q6k_value(w, wo, e)
    local h, k, l = floor(e / 128), floor(e % 128 / 32), e % 32
    local b = w[wo + 64 * h + l + 32 * (k % 2)]
    local lo = k < 2 and band(b, 0x0f) or rshift(b, 4)
    return bor(lo, lshift(band(rshift(w[wo + 128 + 32 * h + l], 2 * k), 3), 4))
end

local function dot_q6_k(x, xo, w, wo, n)
    local xi = ffi.cast(i8p, x)
    for l = 0, 7 do ACC[l] = 0 end
    for _ = 1, n / QK_K do
        local d = f32(rdf32(x, xo) * f16_to_f32(rd16(w, wo + 208)))
        for l = 0, 7 do LANE[l] = 0 end
        for r = 0, 7 do
            for l = 0, 7 do
                local s = 0
                for k = 0, 3 do
                    local e = 32 * r + 4 * l + k
                    s = s + q6k_value(w, wo, e) * xi[xo + 4 + e]
                end
                LANE[l] = LANE[l] + rdi8(w, wo + 192 + 2 * r + (l >= 4 and 1 or 0)) * s
            end
        end
        for l = 0, 7 do
            local sub = rdi8(w, wo + 192 + 2 * l) * q8k_bsum(x, xo, 2 * l)
                      + rdi8(w, wo + 193 + 2 * l) * q8k_bsum(x, xo, 2 * l + 1)
            ACC[l] = fmaf(d, LANE[l] - 32 * sub, ACC[l])
        end
        xo, wo = xo + Q8_K_BYTES, wo + Q6_K_BYTES
    end
    return hsum8(ACC)
end

-- a batch of 8 rows or more of Q4_K / Q6_K: ggml's tiled matmul (nnkern.c's dot_q4_kt / dot_q6_kt); (float)s1 rounds
-- the integer first, as C's conversion does
local function dot_q4_kt(x, xo, w, wo, n)
    local xi = ffi.cast(i8p, x)
    local acc = 0
    for _ = 1, n / QK_K do
        local s1, s2 = 0, 0
        for g = 0, 7 do
            local sc, m = scale_min_k4(g, w, wo + 4)
            local dot = 0
            for e = 32 * g, 32 * g + 31 do dot = dot + q4k_value(w, wo + 16, e) * xi[xo + 4 + e] end
            s1 = s1 + sc * dot
            s2 = s2 + m * (q8k_bsum(x, xo, 2 * g) + q8k_bsum(x, xo, 2 * g + 1))
        end
        local r = f32(f32(s1) * f16_to_f32(rd16(w, wo)))
        r = fmaf(-f16_to_f32(rd16(w, wo + 2)), s2, r)
        acc = fmaf(r, rdf32(x, xo), acc)
        xo, wo = xo + Q8_K_BYTES, wo + Q4_K_BYTES
    end
    return acc
end

local function dot_q6_kt(x, xo, w, wo, n)
    local xi = ffi.cast(i8p, x)
    local acc = 0
    for _ = 1, n / QK_K do
        local s1 = 0
        for s = 0, 15 do
            local dot = 0
            for e = 16 * s, 16 * s + 15 do dot = dot + q6k_value(w, wo, e) * xi[xo + 4 + e] end
            s1 = s1 + rdi8(w, wo + 192 + s) * (dot - 32 * q8k_bsum(x, xo, s))
        end
        local r = f32(f32(s1) * f16_to_f32(rd16(w, wo + 208)))
        acc = fmaf(r, rdf32(x, xo), acc)
        xo, wo = xo + Q8_K_BYTES, wo + Q6_K_BYTES
    end
    return acc
end

-- a batch's F32 / F16 / BF16 dot as llamafile's tinyBLAS takes it (nnkern.c's dot16_*): value i fma'd into lane
-- i mod 16, in order, then reduce16; get(p, o, i) reads value i of the row at byte o
local C16 = ffi.new("float[16]")
local function dot16(get, x, xo, w, wo, n)
    for l = 0, 15 do C16[l] = 0 end
    for i = 0, n - 1 do C16[i % 16] = fmaf(get(w, wo, i), get(x, xo, i), C16[i % 16]) end
    return reduce16(C16)
end
local function get_f16(p, o, i) return f16_to_f32(rd16(p, o + 2 * i)) end
local function get_bf16(p, o, i) return bf16_to_f32(rd16(p, o + 2 * i)) end
local function dot16_f32(x, xo, w, wo, n)
    local xb, wb = ffi.cast(u32p, x + xo), ffi.cast(u32p, w + wo)
    for l = 0, 15 do C16[l] = 0 end
    for i = 0, n - 1 do C16[i % 16] = fmaf(rdf(wb, i), rdf(xb, i), C16[i % 16]) end
    return reduce16(C16)
end
local function dot16_f16(x, xo, w, wo, n) return dot16(get_f16, x, xo, w, wo, n) end
local function dot16_bf16(x, xo, w, wo, n) return dot16(get_bf16, x, xo, w, wo, n) end

-- input-row and weight-row bytes for n values, and the dot, per weight type; a fourth entry is the dot of the input
-- rows a batch computes four at a time (the first rows − rows % 4; nnkern.c's nn_linear_q4_kx8)
local LINEAR = {
    f32x16  = { function(n) return 4 * n end, function(n) return 4 * n end, dot16_f32 },
    f16x16  = { function(n) return 2 * n end, function(n) return 2 * n end, dot16_f16 },
    bf16x16 = { function(n) return 2 * n end, function(n) return 2 * n end, dot16_bf16 },
    f32  = { function(n) return 4 * n end, function(n) return 4 * n end, dot_f32 },
    f16  = { function(n) return 2 * n end, function(n) return 2 * n end, dot_f16 },
    bf16 = { function(n) return 2 * n end, function(n) return 2 * n end, dot_bf16 },
    q8_0 = { function(n) return n / QK8_0 * Q8_0_BYTES end, function(n) return n / QK8_0 * Q8_0_BYTES end, dot_q8_0 },
    q5_0 = { function(n) return n / QK8_0 * Q8_0_BYTES end, function(n) return n / QK8_0 * Q5_0_BYTES end, dot_q5_0 },
    q4_k = { function(n) return n / QK_K * Q8_K_BYTES end, function(n) return n / QK_K * Q4_K_BYTES end, dot_q4_k },
    q4_kx8 = { function(n) return n / QK_K * Q8_K_BYTES end, function(n) return n / QK_K * Q4_K_BYTES end, dot_q4_kx8,
               dot_q4_kx8_gemm },
    q6_k = { function(n) return n / QK_K * Q8_K_BYTES end, function(n) return n / QK_K * Q6_K_BYTES end, dot_q6_k },
    q4_kt = { function(n) return n / QK_K * Q8_K_BYTES end, function(n) return n / QK_K * Q4_K_BYTES end, dot_q4_kt },
    q6_kt = { function(n) return n / QK_K * Q8_K_BYTES end, function(n) return n / QK_K * Q6_K_BYTES end, dot_q6_kt },
}

for name, t in pairs(LINEAR) do
    local xbytes, wbytes, dot1, dot4 = t[1], t[2], t[3], t[4]
    M["nn_linear_" .. name] = function(xq, rows, d_in, W, d_out, bias, out)
        local x, w, y = ffi.cast(u8p, xq), ffi.cast(u8p, W), ffi.cast(fp, out)
        local bb = bias ~= nil and ffi.cast(u32p, bias) or nil
        local xs, ws = xbytes(d_in), wbytes(d_in)
        local fours = dot4 and rows - rows % 4 or 0
        for r = 0, rows - 1 do
            local dot = r < fours and dot4 or dot1
            for j = 0, d_out - 1 do
                local s = f32(dot(x, r * xs, w, j * ws, d_in))
                if bb then s = s + rdf(bb, j) end
                y[r * d_out + j] = canon(s)
            end
        end
    end
end

-- ── dequantisation (ggml's order of float operations, so the floats are the C library's) ────────────────────────
function M.nn_dequant_f16(src, n, out)
    local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
    for i = 0, n - 1 do y[i] = f16_to_f32(rd16(p, 2 * i)) end
end

function M.nn_dequant_bf16(src, n, out)
    local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
    for i = 0, n - 1 do y[i] = bf16_to_f32(rd16(p, 2 * i)) end
end

function M.nn_dequant_q8_0(src, n, out)
    local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
    for b = 0, n / QK8_0 - 1 do
        local o, d = b * Q8_0_BYTES, f16_to_f32(rd16(p, b * Q8_0_BYTES))
        for j = 0, QK8_0 - 1 do y[b * QK8_0 + j] = canon(rdi8(p, o + 2 + j) * d) end
    end
end

function M.nn_dequant_q5_0(src, n, out)
    local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
    for b = 0, n / QK8_0 - 1 do
        local o, yo = b * Q5_0_BYTES, b * QK8_0
        local d = f16_to_f32(rd16(p, o))
        local qh = p[o + 2] + p[o + 3] * 0x100 + p[o + 4] * 0x10000 + p[o + 5] * 0x1000000
        for j = 0, 15 do
            local q = p[o + 6 + j]
            y[yo + j] = canon((bor(band(q, 0x0f), lshift(band(rshift(qh, j), 1), 4)) - 16) * d)
            y[yo + j + 16] = canon((bor(rshift(q, 4), lshift(band(rshift(qh, j + 16), 1), 4)) - 16) * d)
        end
    end
end

function M.nn_dequant_q4_k(src, n, out)
    local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
    local yo = 0
    for b = 0, n / QK_K - 1 do
        local o = b * Q4_K_BYTES
        local d, min = f16_to_f32(rd16(p, o)), f16_to_f32(rd16(p, o + 2))
        for g = 0, 7, 2 do
            local q = o + 16 + 16 * g
            local sc, m = scale_min_k4(g, p, o + 4)
            local d1, m1 = f32(d * sc), f32(min * m)
            sc, m = scale_min_k4(g + 1, p, o + 4)
            local d2, m2 = f32(d * sc), f32(min * m)
            for l = 0, 31 do y[yo + l] = canon(f32(d1 * band(p[q + l], 0x0f)) - m1) end
            for l = 0, 31 do y[yo + 32 + l] = canon(f32(d2 * rshift(p[q + l], 4)) - m2) end
            yo = yo + 64
        end
    end
end

function M.nn_dequant_q6_k(src, n, out)
    local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
    local yo = 0
    for b = 0, n / QK_K - 1 do
        local o = b * Q6_K_BYTES
        local d = f16_to_f32(rd16(p, o + 208))
        for h = 0, 1 do
            local ql, qh, sc = o + 64 * h, o + 128 + 32 * h, o + 192 + 8 * h
            for l = 0, 31 do
                local is = floor(l / 16)
                local a, c, e = p[ql + l], p[ql + l + 32], p[qh + l]
                y[yo + l]      = canon(f32(d * rdi8(p, sc + is))     * (bor(band(a, 0x0f), lshift(band(e, 3), 4)) - 32))
                y[yo + l + 32] = canon(f32(d * rdi8(p, sc + is + 2)) * (bor(band(c, 0x0f), lshift(band(rshift(e, 2), 3), 4)) - 32))
                y[yo + l + 64] = canon(f32(d * rdi8(p, sc + is + 4)) * (bor(rshift(a, 4), lshift(band(rshift(e, 4), 3), 4)) - 32))
                y[yo + l + 96] = canon(f32(d * rdi8(p, sc + is + 6)) * (bor(rshift(c, 4), lshift(band(rshift(e, 6), 3), 4)) - 32))
            end
            yo = yo + 128
        end
    end
end

-- ── the graph's other operations (nnkern.c's section of that name) ──────────────────────────────────────────────
function M.nn_rms_norm(x, n, eps, w, out)
    local xb, wb, y = ffi.cast(u32p, x), ffi.cast(u32p, w), ffi.cast(fp, out)
    local sum = 0
    for i = 0, n - 1 do local v = rdf(xb, i); sum = sum + f32(v * v) end
    local scale = f32(1 / f32(math.sqrt(f32(f32(sum / n) + f32(eps)))))
    for i = 0, n - 1 do y[i] = canon(f32(f32(rdf(xb, i) * scale) * rdf(wb, i))) end
end

function M.nn_rope_cache(pos, freq_base, n_dims, cache)
    local c = ffi.cast(fp, cache)
    local theta_scale = powf(freq_base, f32(-2 / n_dims))
    local theta = f32(pos)
    for i = 0, n_dims / 2 - 1 do
        c[2 * i], c[2 * i + 1] = canon(cosf(theta)), canon(sinf(theta))
        theta = f32(theta * theta_scale)
    end
end

function M.nn_rope_norm(x, heads, hd, cache)
    local xf, xb, cb = ffi.cast(fp, x), ffi.cast(u32p, x), ffi.cast(u32p, cache)
    for h = 0, heads - 1 do
        local o = h * hd
        for i = 0, hd / 2 - 1 do
            local x0, x1 = rdf(xb, o + 2 * i), rdf(xb, o + 2 * i + 1)
            local cs, sn = rdf(cb, 2 * i), rdf(cb, 2 * i + 1)
            xf[o + 2 * i] = canon(fmaf(x0, cs, -f32(x1 * sn)))
            xf[o + 2 * i + 1] = canon(fmaf(x0, sn, f32(x1 * cs)))
        end
    end
end

-- ggml_v_expf (AVX-512), one lane (nnkern.c's v_expf)
local function v_expf(x)
    local r = 0x1.8p23
    local z = fmaf(x, 0x1.715476p+0, r)
    local n = f32(z - r)
    local b = fmaf(-n, 0x1.7f7d1cp-20, fmaf(-n, 0x1.62e4p-1, x))
    local u = f32(b * b)
    local j = fmaf(fmaf(fmaf(0x1.0e4020p-7, b, 0x1.573e2ep-5), u, fmaf(0x1.555e66p-3, b, 0x1.fffdb6p-2)), u,
        fmaf(0x1.ffffecp-1, b, 1))
    if n ~= n then return n end   -- (a NaN input: NaN, as nnkern.c)
    if (n < 0 and -n or n) > 192 then return n <= 0 and 0 or huge end
    return f32(j * 2 ^ n)   -- (exact in a double, |n| ≤ 192: rounded once, as _mm512_scalef_ps)
end

local function v_silu(x) return f32(x / f32(1 + v_expf(f32(0 - x)))) end

function M.nn_swiglu(g, u, n, out)
    local gb, ub, y = ffi.cast(u32p, g), ffi.cast(u32p, u), ffi.cast(fp, out)
    local nv = n - n % 16
    for i = 0, nv - 1 do y[i] = canon(f32(v_silu(rdf(gb, i)) * rdf(ub, i))) end
    for i = nv, n - 1 do
        local gv = rdf(gb, i)
        y[i] = canon(f32(f32(gv / f32(1 + expf(-gv))) * rdf(ub, i)))
    end
end

function M.nn_softmax(s, n, npad, scale)
    local sf, sb = ffi.cast(fp, s), ffi.cast(u32p, s)
    local max = -huge
    scale = f32(scale)   -- (a float parameter in C)
    for i = 0, n - 1 do
        local v = f32(rdf(sb, i) * scale)
        sf[i] = v
        if v > max then max = v end
    end
    local sum, i = 0, 0
    while i + 15 < npad and i < n do
        for l = 0, 15 do T16[l] = i + l < n and v_expf(f32(sf[i + l] - max)) or 0 end
        for l = 0, math.min(15, n - 1 - i) do sf[i + l] = T16[l] end
        sum = sum + reduce16(T16)
        i = i + 16
    end
    for e = i, n - 1 do
        local v = expf(f32(sf[e] - max))
        sf[e] = v
        sum = sum + v
    end
    local inv = f32(1 / sum)
    for e = 0, n - 1 do sf[e] = canon(f32(sf[e] * inv)) end
end

function M.nn_dots_f32(x, n, npad, W, stride, nrows, out)
    local xb, y = ffi.cast(u32p, x), ffi.cast(fp, out)
    for j = 0, nrows - 1 do
        y[j] = canon(dot_f32_pad(xb, ffi.cast(u32p, W) + j * stride, n, npad))
    end
end

function M.nn_dots_f16(x, n, npad, W, stride, nrows, out)
    local xp, wp, y = ffi.cast(u8p, x), ffi.cast(u8p, W), ffi.cast(fp, out)
    for j = 0, nrows - 1 do y[j] = canon(f32(dot_f16_pad(xp, 0, wp, 2 * j * stride, n, npad))) end
end

local SQ = ffi.new("float[16]")
function M.nn_layer_norm(x, n, eps, w, b, out)
    local xb, wb = ffi.cast(u32p, x), ffi.cast(u32p, w)
    local yf = ffi.cast(fp, out)   -- (read back through this same view: luamemo stored those floats itself)
    local bb = b ~= nil and ffi.cast(u32p, b) or nil
    local s = 0
    for i = 0, n - 1 do s = s + rdf(xb, i) end
    local mean = f32(f32(s) / n)
    local v, i = 0, 0
    while i + 15 < n do
        for l = 0, 15 do
            local d = f32(rdf(xb, i + l) - mean)
            yf[i + l] = d
            SQ[l] = d * d   -- (stored as a float: rounded)
        end
        v = v + reduce16(SQ)
        i = i + 16
    end
    for j = i, n - 1 do
        local d = f32(rdf(xb, j) - mean)
        yf[j] = d
        v = v + f32(d * d)
    end
    local scale = f32(1 / f32(math.sqrt(f32(f32(v / n) + f32(eps)))))
    for j = 0, n - 1 do
        local y = f32(f32(yf[j] * scale) * rdf(wb, j))
        if bb then y = f32(y + rdf(bb, j)) end
        yf[j] = canon(y)
    end
end

local SQRT_2_OVER_PI, GELU_COEF_A = f32(0.79788456080286535587989211986876), f32(0.044715)
local function gelu_f32(f)
    return f32(f32(0.5 * f) * f32(1 + tanhf(f32(f32(SQRT_2_OVER_PI * f) * fmaf(f32(GELU_COEF_A * f), f, 1)))))
end
function M.nn_gelu(x, n, out)
    local xb, y = ffi.cast(u32p, x), ffi.cast(fp, out)
    for i = 0, n - 1 do
        local v = rdf(xb, i)
        if v <= -10 then y[i] = 0
        elseif v >= 10 then y[i] = v
        else y[i] = canon(f16_to_f32(M.f32_to_f16(gelu_f32(f16_to_f32(M.f32_to_f16(v)))))) end
    end
end

return M
