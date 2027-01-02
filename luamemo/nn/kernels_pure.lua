-- luamemo.nn.kernels_pure — the pure-Lua twin of nnkern/nnkern.c (plan Phases 6.6, 6.7): every kernel, same
-- arguments (FFI pointers and counts), same results, for where no native library is built. luamemo.nn.kernels picks
-- one.
--
-- Same results means bit for bit (on arm64: the C library's with nn_exact(1), not its fast path's; plan 7.14): every
-- float operation of the C library is done here in the same order and rounded the same way — float32 rounding emulated
-- (a sum or product of two floats is exact in a double, or its double rounding is still the float's, so storing it to
-- a float rounds as C does; a quotient or square root rounded twice, double then float, is still the float one), a
-- fused multiply-add and the libm functions (expf, logf, cosf, sinf, powf, tanhf)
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
local kernels = require("luamemo.nn.kernels")   -- (its constants; it requires this module only when asked to load it)

local band, bor, rshift, lshift = bit.band, bit.bor, bit.rshift, bit.lshift
local floor, huge = math.floor, math.huge

local M = {}

local QK8_0, QK_K = 32, 256
local Q8_0_BYTES, Q5_0_BYTES, Q4_K_BYTES, Q6_K_BYTES, Q8_K_BYTES = 34, 22, 144, 210, 292
local Q5_K_BYTES, Q3_K_BYTES, Q2_K_BYTES, IQ4_XS_BYTES, IQ4_NL_BYTES, Q4_0_BYTES = 176, 110, 84, 136, 18, 18

local u8p, i8p, fp, u32p = ffi.typeof("uint8_t *"), ffi.typeof("int8_t *"), ffi.typeof("float *"),
    ffi.typeof("const uint32_t *")
local U = ffi.new("union { float f; uint32_t u; }")
local POS_NAN, from_bits, rdf, f32 = floats.NAN, floats.from_bits, floats.get, floats.f32

local function bits(v) U.f = v; return tonumber(U.u) end   -- (v a Lua number: safe to store and read back)

-- libm, as the C library calls it (one declaration at a time: one another module made already stops only itself)
for _, decl in ipairs({ "float fmaf(float, float, float);", "float expf(float);", "float logf(float);",
                        "float cosf(float);", "float sinf(float);", "float powf(float, float);", "float tanhf(float);" }) do
    pcall(ffi.cdef, decl)
end
local fmaf, expf, logf, cosf, sinf, powf, tanhf = ffi.C.fmaf, ffi.C.expf, ffi.C.logf, ffi.C.cosf, ffi.C.sinf, ffi.C.powf,
    ffi.C.tanhf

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

-- F16 / BF16 values kept as floats (a batch of F16 / BF16 weights reads its input so: nnkern.c's quant_f16f / bf16f)
function M.nn_quant_f16f(x, rows, n, out)
    local xb, o = ffi.cast(u32p, x), ffi.cast(fp, out)
    for i = 0, rows * n - 1 do o[i] = canon(f16_to_f32(M.bits_to_f16(xb[i]))) end
end

function M.nn_quant_bf16f(x, rows, n, out)
    local xb, o = ffi.cast(u32p, x), ffi.cast(fp, out)
    for i = 0, rows * n - 1 do o[i] = canon(bf16_to_f32(M.bits_to_bf16(xb[i]))) end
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

-- ── dots, one input row (at byte xo of x) with one weight row (at byte wo of w), n values ───────────────────────
-- ggml_vec_dot_f32 (nnkern.c's dot_f32f): 64 lanes over the first n − n % 64 values, reduce64, then the rest in a
-- float, products rounded and added, the last (rest mod 4) fused; get(p, i) value i of either
local function dot64(get, x, w, n)
    local np = n - n % 64
    local acc = 0
    if np > 0 then
        for j = 0, 63 do LANES[j] = 0 end
        for i = 0, np - 1 do LANES[i % 64] = fmaf(get(x, i), get(w, i), LANES[i % 64]) end
        acc = reduce64(LANES)
    end
    local fused = n - (n - np) % 4
    for i = np, fused - 1 do acc = f32(acc + f32(get(x, i) * get(w, i))) end
    for i = fused, n - 1 do acc = fmaf(get(x, i), get(w, i), acc) end
    return acc
end
local function dot_f32(x, xo, w, wo, n) return dot64(rdf, ffi.cast(u32p, x + xo), ffi.cast(u32p, w + wo), n) end

-- ggml_vec_dot_f16 (nnkern.c's dot_f16h): halves; the rest, float products, added in a double
local function dot_f16(x, xo, w, wo, n)
    local np = n - n % 64
    local acc = 0
    if np > 0 then
        for j = 0, 63 do LANES[j] = 0 end
        for i = 0, np - 1 do
            LANES[i % 64] = fmaf(f16_to_f32(rd16(x, xo + 2 * i)), f16_to_f32(rd16(w, wo + 2 * i)), LANES[i % 64])
        end
        acc = reduce64(LANES)
    end
    for i = np, n - 1 do acc = acc + f32(f16_to_f32(rd16(x, xo + 2 * i)) * f16_to_f32(rd16(w, wo + 2 * i))) end
    return acc   -- (a double, as ggml's sum; the caller stores it to a float)
end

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

-- tinyBLAS_Q0_AVX's arithmetic (nnkern.c's Q8_TILE / Q8_ROW) for the blocks of 32 a fill(w, wo) unpacks into
-- Q0V[0 … 31] (wbytes a block, its fp16 d first): per block d = dw·dx; 8 lanes, lane l += d · (values 4l … 4l+3
-- times the input's) by FMA; hsum8
local Q0V = ffi.new("int32_t[32]")
local function q0_dot(fill, wbytes)
    return function(x, xo, w, wo, n)
        local xi = ffi.cast(i8p, x)
        for l = 0, 7 do ACC[l] = 0 end
        for _ = 1, n / QK8_0 do
            fill(w, wo)
            local d = f32(f16_to_f32(rd16(w, wo)) * f16_to_f32(rd16(x, xo)))
            for l = 0, 7 do
                local o = 4 * l
                local q = Q0V[o] * xi[xo + 2 + o] + Q0V[o + 1] * xi[xo + 3 + o] + Q0V[o + 2] * xi[xo + 4 + o]
                        + Q0V[o + 3] * xi[xo + 5 + o]
                ACC[l] = fmaf(d, q, ACC[l])
            end
            xo, wo = xo + Q8_0_BYTES, wo + wbytes
        end
        return hsum8(ACC)
    end
end
-- the repacked types of 32-value blocks (nnkern.c's Q0X8_GEMV / Q0X8_BODY): per block acc = FMA(the integer sum of
-- its 32 products, dw·dx, acc)
local function q0x8_dot(fill, wbytes)
    return function(x, xo, w, wo, n)
        local xi = ffi.cast(i8p, x)
        local acc = 0
        for _ = 1, n / QK8_0 do
            fill(w, wo)
            local s = 0
            for e = 0, QK8_0 - 1 do s = s + Q0V[e] * xi[xo + 2 + e] end
            acc = fmaf(s, f32(f16_to_f32(rd16(w, wo)) * f16_to_f32(rd16(x, xo))), acc)
            xo, wo = xo + Q8_0_BYTES, wo + wbytes
        end
        return acc
    end
end
-- Q5_0's values: j < 16 qs[j]'s low nibble, else qs[j − 16]'s high one, the 5th bit qh's bit j, minus 16
local function q5_0_fill(w, wo)
    local qh = w[wo + 2] + w[wo + 3] * 0x100 + w[wo + 4] * 0x10000 + w[wo + 5] * 0x1000000
    for j = 0, QK8_0 / 2 - 1 do
        local q = w[wo + 6 + j]
        Q0V[j] = bor(band(q, 0x0f), lshift(band(rshift(qh, j), 1), 4)) - 16
        Q0V[j + 16] = bor(rshift(q, 4), lshift(band(rshift(qh, j + 16), 1), 4)) - 16
    end
end
local dot_q5_0 = q0_dot(q5_0_fill, Q5_0_BYTES)
-- Q4_0's values: j < 16 qs[j]'s low nibble, else qs[j − 16]'s high one, minus 8; one row and a batch the same form
-- (its vec_dot is Q8_0's), repacked (q4_0x8) the per-block form
local function q4_0_fill(w, wo)
    for j = 0, QK8_0 / 2 - 1 do
        local q = w[wo + 2 + j]
        Q0V[j], Q0V[j + 16] = band(q, 15) - 8, rshift(q, 4) - 8
    end
end
local dot_q4_0 = q0_dot(q4_0_fill, Q4_0_BYTES)
local dot_q4_0x8 = q0x8_dot(q4_0_fill, Q4_0_BYTES)

-- Q4_K's 6-bit scale and min of group j (0..7) from its 12 bytes at p[o]
local function scale_min_k4(j, p, o)
    if j < 4 then return band(p[o + j], 63), band(p[o + j + 4], 63) end
    return bor(band(p[o + j + 4], 0x0f), lshift(rshift(p[o + j - 4], 6), 4)),
           bor(rshift(p[o + j + 4], 4), lshift(rshift(p[o + j], 6), 4))
end

-- Q4_K's value e (0..255) of the block whose quants start at byte q of w
local function q4k_nibble(w, q, e)
    local b = w[q + 32 * floor(e / 64) + e % 32]
    return e % 64 < 32 and band(b, 0x0f) or rshift(b, 4)
end

local function q8k_bsum(x, xo, j) return rdi16(x, xo + 4 + QK_K + 2 * j) end

-- The types of 256-value blocks, each entry beside its dot below: fill(w, wo) unpacks the block at byte wo of w into
-- QV (its 256 values, each less `bias` the number it stands for) and, per group of QK_K / groups values, SC (scales)
-- and, for the types with mins, MN; the fp16 d is at byte doff, with mins dmin after it; bytes a block. The loops all
-- types share read those arrays and call nothing of the type: LuaJIT compiles a shared loop for one callee only.
local KQ = {}
local QV, SC, MN = ffi.new("int32_t[256]"), ffi.new("int32_t[16]"), ffi.new("int32_t[16]")

-- The unpacked block's exact integers in 8 lanes (LANE): lane l sums scale · (value − bias) · input over the values
-- 4l … 4l+3 of each run of 32
local function kq_lanes(groups, bias, x, xo)
    local xi, quads = ffi.cast(i8p, x), QK_K / groups / 4   -- (runs of 4 values a group)
    for l = 0, 7 do LANE[l] = 0 end
    for q = 0, QK_K / 4 - 1 do
        local o = xo + 4 + 4 * q
        local s = (QV[4 * q] - bias) * xi[o] + (QV[4 * q + 1] - bias) * xi[o + 1]
                + (QV[4 * q + 2] - bias) * xi[o + 2] + (QV[4 * q + 3] - bias) * xi[o + 3]
        LANE[q % 8] = LANE[q % 8] + SC[floor(q / quads)] * s
    end
end
-- … and of its group g of size values: Σ value·input, and the input's sum over the group (Q8_K's sums are of 16)
local function kq_group(size, x, xo, g)
    local xi = ffi.cast(i8p, x)
    local dot, sum = 0, 0
    for e = size * g, size * g + size - 1 do dot = dot + QV[e] * xi[xo + 4 + e] end
    for j = size / 16 * g, size / 16 * (g + 1) - 1 do sum = sum + q8k_bsum(x, xo, j) end
    return dot, sum
end

local function k4_scales(w, wo) for g = 0, 7 do SC[g], MN[g] = scale_min_k4(g, w, wo + 4) end end
KQ.q4_k = { bias = 0, mins = true, groups = 8, doff = 0, bytes = Q4_K_BYTES, fill = function(w, wo)
    for e = 0, QK_K - 1 do QV[e] = q4k_nibble(w, wo + 16, e) end
    k4_scales(w, wo)
end }
local function dot_q4_k(x, xo, w, wo, n)
    for l = 0, 7 do ACC[l] = 0 end
    for m = 0, 3 do ACCM[m] = 0 end
    for _ = 1, n / QK_K do
        local dy = rdf32(x, xo)
        local d, dmin = f32(dy * f16_to_f32(rd16(w, wo))), f32(-dy * f16_to_f32(rd16(w, wo + 2)))
        KQ.q4_k.fill(w, wo)
        for m = 0, 3 do
            local prod = MN[2 * m] * (q8k_bsum(x, xo, 4 * m) + q8k_bsum(x, xo, 4 * m + 1))
                       + MN[2 * m + 1] * (q8k_bsum(x, xo, 4 * m + 2) + q8k_bsum(x, xo, 4 * m + 3))
            ACCM[m] = fmaf(dmin, prod, ACCM[m])
        end
        kq_lanes(8, 0, x, xo)
        for l = 0, 7 do ACC[l] = fmaf(d, LANE[l], ACC[l]) end
        xo, wo = xo + Q8_K_BYTES, wo + Q4_K_BYTES
    end
    return f32(hsum8(ACC) + f32(f32(ACCM[0] + ACCM[2]) + f32(ACCM[1] + ACCM[3])))
end

-- Q5_K's value e (0..31): Q4_K's nibble (its quants at wo + 48) plus 16 where qh[e % 32]'s bit floor(e / 32) is set
KQ.q5_k = { bias = 0, mins = true, groups = 8, doff = 0, bytes = Q5_K_BYTES, fill = function(w, wo)
    for e = 0, QK_K - 1 do
        QV[e] = q4k_nibble(w, wo + 48, e) + band(rshift(w[wo + 16 + e % 32], floor(e / 32)), 1) * 16
    end
    k4_scales(w, wo)
end }

-- nnkern.c's dot_q5_k: 8 integer lanes as Q4_K's; the mins as one float, summs = FMA(dmin, imin, summs)
local function dot_q5_k(x, xo, w, wo, n)
    for l = 0, 7 do ACC[l] = 0 end
    local summs = 0
    for _ = 1, n / QK_K do
        local dy = rdf32(x, xo)
        local d, dmin = f32(dy * f16_to_f32(rd16(w, wo))), f32(-dy * f16_to_f32(rd16(w, wo + 2)))
        KQ.q5_k.fill(w, wo)
        local imin = 0
        for g = 0, 7 do imin = imin + MN[g] * (q8k_bsum(x, xo, 2 * g) + q8k_bsum(x, xo, 2 * g + 1)) end
        summs = fmaf(dmin, imin, summs)
        kq_lanes(8, 0, x, xo)
        for l = 0, 7 do ACC[l] = fmaf(d, LANE[l], ACC[l]) end
        xo, wo = xo + Q8_K_BYTES, wo + Q5_K_BYTES
    end
    return f32(hsum8(ACC) + summs)
end

-- Q6_K's values (0..63): 4 low bits, and 2 high ones of the 32 bytes after a half's 64
KQ.q6_k = { bias = 32, groups = 16, doff = 208, bytes = Q6_K_BYTES, fill = function(w, wo)
    for e = 0, QK_K - 1 do
        local h, k, l = floor(e / 128), floor(e % 128 / 32), e % 32
        local b = w[wo + 64 * h + l + 32 * (k % 2)]
        local lo = k < 2 and band(b, 0x0f) or rshift(b, 4)
        QV[e] = bor(lo, lshift(band(rshift(w[wo + 128 + 32 * h + l], 2 * k), 3), 4))
    end
    for g = 0, 15 do SC[g] = rdi8(w, wo + 192 + g) end
end }

-- nnkern.c's dot_q6_k: the lanes of the values as stored, 0..63; the bias from the input's sums, lane l those of the
-- groups 2l and 2l+1
local function dot_q6_k(x, xo, w, wo, n)
    for l = 0, 7 do ACC[l] = 0 end
    for _ = 1, n / QK_K do
        local d = f32(rdf32(x, xo) * f16_to_f32(rd16(w, wo + 208)))
        KQ.q6_k.fill(w, wo)
        kq_lanes(16, 0, x, xo)
        for l = 0, 7 do
            local sub = SC[2 * l] * q8k_bsum(x, xo, 2 * l) + SC[2 * l + 1] * q8k_bsum(x, xo, 2 * l + 1)
            ACC[l] = fmaf(d, LANE[l] - 32 * sub, ACC[l])
        end
        xo, wo = xo + Q8_K_BYTES, wo + Q6_K_BYTES
    end
    return hsum8(ACC)
end

-- Q2_K's values (0..3; its quants at wo + 16), its scales and mins the low and high nibbles before them
KQ.q2_k = { bias = 0, mins = true, groups = 16, doff = 80, bytes = Q2_K_BYTES, fill = function(w, wo)
    for e = 0, QK_K - 1 do
        QV[e] = band(rshift(w[wo + 16 + 32 * floor(e / 128) + e % 32], 2 * floor(e % 128 / 32)), 3)
    end
    for g = 0, 15 do SC[g], MN[g] = band(w[wo + g], 15), rshift(w[wo + g], 4) end
end }

-- nnkern.c's dot_q2_k: per block the lanes take the mins first — FMA(−dy·dmin, min(2l)·sum(2l) +
-- min(2l+1)·sum(2l+1)) — then FMA(dy·d, the lane's integers, as Q3_K's with the values 0..3 and the low nibbles as
-- scales); hsum8
local function dot_q2_k(x, xo, w, wo, n)
    for l = 0, 7 do ACC[l] = 0 end
    for _ = 1, n / QK_K do
        local dy = rdf32(x, xo)
        local d, dmin = f32(dy * f16_to_f32(rd16(w, wo + 80))), f32(-dy * f16_to_f32(rd16(w, wo + 82)))
        KQ.q2_k.fill(w, wo)
        for l = 0, 7 do
            local prod = MN[2 * l] * q8k_bsum(x, xo, 2 * l) + MN[2 * l + 1] * q8k_bsum(x, xo, 2 * l + 1)
            ACC[l] = fmaf(dmin, prod, ACC[l])
        end
        kq_lanes(16, 0, x, xo)
        for l = 0, 7 do ACC[l] = fmaf(d, LANE[l], ACC[l]) end
        xo, wo = xo + Q8_K_BYTES, wo + Q2_K_BYTES
    end
    return hsum8(ACC)
end

-- a batch of 8 rows or more of Q2_K / Q4_K / Q5_K: ggml's tiled matmul, one kernel (nnkern.c's KT_SCMIN_BODY);
-- (float)s1 rounds the integer first, as C's conversion does
local function kt_scmin(t, x, xo, w, wo, n)
    local acc = 0
    for _ = 1, n / QK_K do
        t.fill(w, wo)
        local s1, s2 = 0, 0
        for g = 0, t.groups - 1 do
            local dot, sum = kq_group(QK_K / t.groups, x, xo, g)
            s1, s2 = s1 + SC[g] * dot, s2 + MN[g] * sum
        end
        local r = f32(f32(s1) * f16_to_f32(rd16(w, wo + t.doff)))
        r = fmaf(-f16_to_f32(rd16(w, wo + t.doff + 2)), s2, r)
        acc = fmaf(r, rdf32(x, xo), acc)
        xo, wo = xo + Q8_K_BYTES, wo + t.bytes
    end
    return acc
end
-- … and of Q3_K / Q6_K / IQ4_XS, the types without mins (nnkern.c's KT_BIAS_BODY): the bias from the input's sums
local function kt_bias(t, x, xo, w, wo, n)
    local acc = 0
    for _ = 1, n / QK_K do
        t.fill(w, wo)
        local s1 = 0
        for g = 0, t.groups - 1 do
            local dot, sum = kq_group(QK_K / t.groups, x, xo, g)
            s1 = s1 + SC[g] * (dot - t.bias * sum)
        end
        local r = f32(f32(s1) * f16_to_f32(rd16(w, wo + t.doff)))
        acc = fmaf(r, rdf32(x, xo), acc)
        xo, wo = xo + Q8_K_BYTES, wo + t.bytes
    end
    return acc
end
local function dot_q2_kt(x, xo, w, wo, n) return kt_scmin(KQ.q2_k, x, xo, w, wo, n) end
local function dot_q3_kt(x, xo, w, wo, n) return kt_bias(KQ.q3_k, x, xo, w, wo, n) end
local function dot_q4_kt(x, xo, w, wo, n) return kt_scmin(KQ.q4_k, x, xo, w, wo, n) end
local function dot_q5_kt(x, xo, w, wo, n) return kt_scmin(KQ.q5_k, x, xo, w, wo, n) end
local function dot_q6_kt(x, xo, w, wo, n) return kt_bias(KQ.q6_k, x, xo, w, wo, n) end
local function dot_iq4_xst(x, xo, w, wo, n) return kt_bias(KQ.iq4_xs, x, xo, w, wo, n) end

-- Q2_K / Q4_K repacked (nnkern.c's GEMV8_FN and KX8_BODY): `per` groups to one FMA pair, acc = FMA(isum, d·dy, acc),
-- accm = FMA(imin, dmin·dy, accm), the value acc − accm — ggml's gemv a whole block (Q4_K 8 groups of 32, Q2_K 16 of
-- 16), its gemm Q4_K 2 groups, Q2_K 8
local function kx8_dot(t, per, x, xo, w, wo, n)
    local acc, accm = 0, 0
    for _ = 1, n / QK_K do
        local dy = rdf32(x, xo)
        local dd, dm = f32(f16_to_f32(rd16(w, wo + t.doff)) * dy), f32(f16_to_f32(rd16(w, wo + t.doff + 2)) * dy)
        t.fill(w, wo)
        for g0 = 0, t.groups - 1, per do
            local isum, imin = 0, 0
            for g = g0, g0 + per - 1 do
                local dot, sum = kq_group(QK_K / t.groups, x, xo, g)
                isum, imin = isum + SC[g] * dot, imin + MN[g] * sum
            end
            acc = fmaf(isum, dd, acc)
            accm = fmaf(imin, dm, accm)
        end
        xo, wo = xo + Q8_K_BYTES, wo + t.bytes
    end
    return f32(acc - accm)
end
local function dot_q2_kx8(x, xo, w, wo, n) return kx8_dot(KQ.q2_k, 16, x, xo, w, wo, n) end
local function dot_q2_kx8_gemm(x, xo, w, wo, n) return kx8_dot(KQ.q2_k, 8, x, xo, w, wo, n) end
local function dot_q4_kx8(x, xo, w, wo, n) return kx8_dot(KQ.q4_k, 8, x, xo, w, wo, n) end
local function dot_q4_kx8_gemm(x, xo, w, wo, n) return kx8_dot(KQ.q4_k, 2, x, xo, w, wo, n) end

-- Q3_K's values as stored, 0..7: the 2 bits, and 4 where hmask's bit e / 32 is set. Its scale g (0..15): 6 bits (low 4
-- byte g % 8's nibble g / 8, high 2 byte 8 + g % 4's bits 2·(g / 4)) − 32.
KQ.q3_k = { bias = 4, groups = 16, doff = 108, bytes = Q3_K_BYTES, fill = function(w, wo)
    for e = 0, QK_K - 1 do
        local h, k, l = floor(e / 128), floor(e % 128 / 32), e % 32
        QV[e] = band(rshift(w[wo + 32 + 32 * h + l], 2 * k), 3) + band(rshift(w[wo + l], floor(e / 32)), 1) * 4
    end
    for g = 0, 15 do
        local lo = band(rshift(w[wo + 96 + g % 8], 4 * floor(g / 8)), 15)
        local hi = band(rshift(w[wo + 104 + g % 4], 2 * floor(g / 4)), 3)
        SC[g] = bor(lo, lshift(hi, 4)) - 32
    end
end }

-- IQ4_NL's and IQ4_XS's 16 levels (ggml's kvalues_iq4nl)
local KVALUES_IQ4 = { [0] = -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 }
-- IQ4_XS's value e: group e / 32's byte (e % 16), its low nibble's level for e % 32 < 16, else its high one's. Its
-- scale g (0..7): ls − 32 (ls: scales_l[g / 2]'s nibble g % 2, the high 2 bits scales_h's bits 2g).
KQ.iq4_xs = { bias = 0, groups = 8, doff = 0, bytes = IQ4_XS_BYTES, fill = function(w, wo)
    for e = 0, QK_K - 1 do
        local b = w[wo + 8 + 16 * floor(e / 32) + e % 16]
        QV[e] = KVALUES_IQ4[e % 32 < 16 and band(b, 15) or rshift(b, 4)]
    end
    for g = 0, 7 do
        local lo = band(rshift(w[wo + 4 + floor(g / 2)], 4 * (g % 2)), 15)
        local hi = band(rshift(rd16(w, wo + 2), 2 * g), 3)
        SC[g] = bor(lo, lshift(hi, 4)) - 32
    end
end }

-- nnkern.c's dot_q3_k and dot_iq4_xs (ggml's AVX2 vec_dots): the lanes of the numbers the values stand for (Q3_K's
-- −4 … 3, each its own −4), FMA by d·dy per block, hsum8
local function kq_lanes_dot(t, x, xo, w, wo, n)
    for l = 0, 7 do ACC[l] = 0 end
    for _ = 1, n / QK_K do
        local d = f32(rdf32(x, xo) * f16_to_f32(rd16(w, wo + t.doff)))
        t.fill(w, wo)
        kq_lanes(t.groups, t.bias, x, xo)
        for l = 0, 7 do ACC[l] = fmaf(d, LANE[l], ACC[l]) end
        xo, wo = xo + Q8_K_BYTES, wo + t.bytes
    end
    return hsum8(ACC)
end
local function dot_q3_k(x, xo, w, wo, n) return kq_lanes_dot(KQ.q3_k, x, xo, w, wo, n) end
local function dot_iq4_xs(x, xo, w, wo, n) return kq_lanes_dot(KQ.iq4_xs, x, xo, w, wo, n) end

-- IQ4_NL's values: qs[j]'s low nibble's level for j < 16, qs[j − 16]'s high one's after. Not repacked (the head, a
-- row count that is no multiple of 8): a batch through tinyBLAS (q0_dot), one row its vec_dot (dot_iq4_nl_row); the
-- repacked gemv / gemm (iq4_nlx8: q0x8_dot)
local function iq4_nl_fill(w, wo)
    for j = 0, QK8_0 / 2 - 1 do
        local q = w[wo + 2 + j]
        Q0V[j], Q0V[j + 16] = KVALUES_IQ4[band(q, 15)], KVALUES_IQ4[rshift(q, 4)]
    end
end
local dot_iq4_nl = q0_dot(iq4_nl_fill, IQ4_NL_BYTES)
local dot_iq4_nlx8 = q0x8_dot(iq4_nl_fill, IQ4_NL_BYTES)
-- one input row (nnkern.c's dot_iq4_nl: ggml_vec_dot_iq4_nl_q8_0, as llamafile's tinyBLAS declines one row): blocks
-- in pairs, the even ones' 8 lanes in ACC, the odd ones' in ACC2 (lane l += d · values 4l … 4l+3 times the input's,
-- by FMA), hsum8 of their lane sums; an odd last block after them, sum = FMA(its integer, d, sum)
local ACC2 = ffi.new("float[8]")
local function dot_iq4_nl_row(x, xo, w, wo, n)
    local xi = ffi.cast(i8p, x)
    local nb = n / QK8_0
    for l = 0, 7 do ACC[l], ACC2[l] = 0, 0 end
    local b = 0
    while b < nb do
        iq4_nl_fill(w, wo)
        local d = f32(f16_to_f32(rd16(w, wo)) * f16_to_f32(rd16(x, xo)))
        if b + 1 < nb or b % 2 == 1 then
            local A = b % 2 == 0 and ACC or ACC2
            for l = 0, 7 do
                local o = 4 * l
                local q = Q0V[o] * xi[xo + 2 + o] + Q0V[o + 1] * xi[xo + 3 + o] + Q0V[o + 2] * xi[xo + 4 + o]
                        + Q0V[o + 3] * xi[xo + 5 + o]
                A[l] = fmaf(d, q, A[l])
            end
        else
            local s = 0
            for e = 0, QK8_0 - 1 do s = s + Q0V[e] * xi[xo + 2 + e] end
            for l = 0, 7 do ACC[l] = ACC[l] + ACC2[l] end
            return fmaf(s, d, hsum8(ACC))
        end
        b, xo, wo = b + 1, xo + Q8_0_BYTES, wo + IQ4_NL_BYTES
    end
    for l = 0, 7 do ACC[l] = ACC[l] + ACC2[l] end
    return hsum8(ACC)
end

-- a batch's F32 / F16 / BF16 dot as llamafile's tinyBLAS takes it (nnkern.c's x16 tiles): value i fma'd into lane
-- i mod 16, in order — the last n mod 16 a partial load, whose lanes up to the next 16 add 0·0 — then reduce16; the
-- input floats (F16 / BF16 values as k.quant "f16f" / "bf16f" keeps them), get(p, o, i) value i of the weight row at
-- byte o
local C16 = ffi.new("float[16]")
-- lanes n … (n rounded up to 16) − 1 of 16 (or 64) get 0·0 = +0 added: a partial load's zeros (a −0 lane becomes +0)
local function partial_zeros(L, n, lanes)
    for j = n, n + (16 - n % 16) % 16 - 1 do L[j % lanes] = L[j % lanes] + 0 end
end
local function dot16(get, x, xo, w, wo, n)
    local xb = ffi.cast(u32p, x + xo)
    for l = 0, 15 do C16[l] = 0 end
    for i = 0, n - 1 do C16[i % 16] = fmaf(get(w, wo, i), rdf(xb, i), C16[i % 16]) end
    partial_zeros(C16, n, 16)
    return reduce16(C16)
end
local function get_f32(p, o, i) return rdf32(p, o + 4 * i) end
local function get_f16(p, o, i) return f16_to_f32(rd16(p, o + 2 * i)) end
local function get_bf16(p, o, i) return bf16_to_f32(rd16(p, o + 2 * i)) end
local function dot16_f32(x, xo, w, wo, n) return dot16(get_f32, x, xo, w, wo, n) end
local function dot16_f16(x, xo, w, wo, n) return dot16(get_f16, x, xo, w, wo, n) end
local function dot16_bf16(x, xo, w, wo, n) return dot16(get_bf16, x, xo, w, wo, n) end

-- The dot per weight type (its input's type: kernels.VEC); `four`, that of the input rows a batch computes four at a
-- time (the first rows − rows % 4; nnkern.c's nn_linear_q2_kx8 / nn_linear_q4_kx8); `one`, that of a batch of one row
-- where llama.cpp computes that otherwise (IQ4_NL's vec_dot)
local LINEAR = {
    f32 = { dot_f32 }, f16 = { dot_f16 }, bf16 = { dot_bf16 },
    f32x16 = { dot16_f32 }, f16x16 = { dot16_f16 }, bf16x16 = { dot16_bf16 },
    q8_0 = { dot_q8_0 }, q5_0 = { dot_q5_0 },
    q4_0 = { dot_q4_0 }, q4_0x8 = { dot_q4_0x8 },
    iq4_nl = { dot_iq4_nl, one = dot_iq4_nl_row }, iq4_nlx8 = { dot_iq4_nlx8 },
    q2_k = { dot_q2_k }, q2_kt = { dot_q2_kt }, q2_kx8 = { dot_q2_kx8, four = dot_q2_kx8_gemm },
    q3_k = { dot_q3_k }, q3_kt = { dot_q3_kt },
    q4_k = { dot_q4_k }, q4_kt = { dot_q4_kt }, q4_kx8 = { dot_q4_kx8, four = dot_q4_kx8_gemm },
    q5_k = { dot_q5_k }, q5_kt = { dot_q5_kt },
    q6_k = { dot_q6_k }, q6_kt = { dot_q6_kt },
    iq4_xs = { dot_iq4_xs }, iq4_xst = { dot_iq4_xst },
}

for name, t in pairs(LINEAR) do
    local dot1, dot4, one = t[1], t.four, t.one
    M["nn_linear_" .. name] = function(xq, rows, d_in, W, d_out, bias, out)
        local x, w, y = ffi.cast(u8p, xq), ffi.cast(u8p, W), ffi.cast(fp, out)
        local bb = bias ~= nil and ffi.cast(u32p, bias) or nil
        local xs, ws = kernels.row_bytes(kernels.VEC[name] or "f32", d_in), kernels.row_bytes(name, d_in)
        local fours = dot4 and rows - rows % 4 or 0
        for r = 0, rows - 1 do
            local dot = rows == 1 and one or r < fours and dot4 or dot1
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

-- the types of 32-value blocks: value · d, the values as the type's fill unpacks them into Q0V
local function q8_0_fill(w, wo) for j = 0, QK8_0 - 1 do Q0V[j] = rdi8(w, wo + 2 + j) end end
for name, fill in pairs({ q8_0 = q8_0_fill, q5_0 = q5_0_fill, q4_0 = q4_0_fill, iq4_nl = iq4_nl_fill }) do
    local bytes = kernels.row_bytes(name, QK8_0)
    M["nn_dequant_" .. name] = function(src, n, out)
        local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
        for b = 0, n / QK8_0 - 1 do
            local d = f16_to_f32(rd16(p, b * bytes))
            fill(p, b * bytes)
            for j = 0, QK8_0 - 1 do y[b * QK8_0 + j] = canon(Q0V[j] * d) end
        end
    end
end
-- the types of 256-value blocks: per group dl = d·scale and, with mins, ml = dmin·min, then dl·(value − bias) − ml
for name, t in pairs(KQ) do
    local size = QK_K / t.groups
    M["nn_dequant_" .. name] = function(src, n, out)
        local p, y = ffi.cast(u8p, src), ffi.cast(fp, out)
        for b = 0, n / QK_K - 1 do
            local o, yo = b * t.bytes, b * QK_K
            local d, dmin = f16_to_f32(rd16(p, o + t.doff)), t.mins and f16_to_f32(rd16(p, o + t.doff + 2))
            t.fill(p, o)
            for g = 0, t.groups - 1 do
                local dl, ml = f32(d * SC[g]), dmin and f32(dmin * MN[g]) or 0
                for e = size * g, size * g + size - 1 do y[yo + e] = canon(f32(dl * (QV[e] - t.bias)) - ml) end
            end
        end
    end
end

-- ── the graph's other operations (nnkern.c's section of that name), rows each computed as one ──────────────────────
local function rms_scale(xb, o, n, eps)   -- (n values from value o on)
    local sum = 0
    for i = o, o + n - 1 do local v = rdf(xb, i); sum = sum + f32(v * v) end
    return f32(1 / f32(math.sqrt(f32(f32(sum / n) + f32(eps)))))
end

function M.nn_rms_norm(x, rows, n, eps, w, out)
    local xb, wb, y = ffi.cast(u32p, x), ffi.cast(u32p, w), ffi.cast(fp, out)
    for r = 0, rows - 1 do
        local o = r * n
        local scale = rms_scale(xb, o, n, eps)
        for i = 0, n - 1 do y[o + i] = canon(f32(f32(rdf(xb, o + i) * scale) * rdf(wb, i))) end
    end
end

function M.nn_rope_cache(pos, rows, freq_base, n_dims, cache)
    local c = ffi.cast(fp, cache)
    local theta_scale = powf(freq_base, f32(-2 / n_dims))
    for r = 0, rows - 1 do
        local o = r * n_dims
        local theta = f32(pos + r)
        for i = 0, n_dims / 2 - 1 do
            c[o + 2 * i], c[o + 2 * i + 1] = canon(cosf(theta)), canon(sinf(theta))
            theta = f32(theta * theta_scale)
        end
    end
end

function M.nn_rope(x, rows, heads, hd, n_dims, halves, cache)
    local xf, xb, cb = ffi.cast(fp, x), ffi.cast(u32p, x), ffi.cast(u32p, cache)
    local np = n_dims / 2
    local step, apart = 2, 1           -- (pair i: values step·i and step·i + apart)
    if halves ~= 0 then step, apart = 1, np end
    for r = 0, rows - 1 do
        local co = r * n_dims
        for h = 0, heads - 1 do
            local o = (r * heads + h) * hd
            for i = 0, np - 1 do
                local i0 = o + step * i
                local x0, x1 = rdf(xb, i0), rdf(xb, i0 + apart)
                local cs, sn = rdf(cb, co + 2 * i), rdf(cb, co + 2 * i + 1)
                xf[i0] = canon(fmaf(x0, cs, -f32(x1 * sn)))
                xf[i0 + apart] = canon(fmaf(x0, sn, f32(x1 * cs)))
            end
        end
    end
end

function M.nn_fwht(x, rows, width, n)
    local xf, xb = ffi.cast(fp, x), ffi.cast(u32p, x)
    local scale = f32(1 / f32(math.sqrt(n)))
    local v = {}
    for o = 0, rows * width - 1, n do
        for i = 0, n - 1 do v[i] = f32(rdf(xb, o + i) * scale) end
        local len = 1
        while len < n do
            for i = 0, n - 1, 2 * len do
                for j = i, i + len - 1 do
                    local a, b = v[j], v[j + len]
                    v[j], v[j + len] = f32(a + b), f32(a - b)
                end
            end
            len = 2 * len
        end
        for i = 0, n - 1 do xf[o + i] = canon(v[i]) end
    end
end

function M.nn_add(x, y, n)
    local xf, xb, yb = ffi.cast(fp, x), ffi.cast(u32p, x), ffi.cast(u32p, y)
    for i = 0, n - 1 do xf[i] = canon(f32(rdf(xb, i) + rdf(yb, i))) end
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

local function sigmoid(v) return f32(1 / f32(1 + expf(-v))) end

-- (value i of a row of n: the vector form up to the last whole sixteen, libm's expf after it)
local function silu_at(gb, r, n, i)
    local gv = rdf(gb, r * n + i)
    if i < n - n % 16 then return v_silu(gv) end
    return f32(gv / f32(1 + expf(-gv)))
end

function M.nn_swiglu(g, u, rows, n, out)
    local gb, ub, y = ffi.cast(u32p, g), ffi.cast(u32p, u), ffi.cast(fp, out)
    for r = 0, rows - 1 do
        for i = 0, n - 1 do y[r * n + i] = canon(f32(silu_at(gb, r, n, i) * rdf(ub, r * n + i))) end
    end
end

function M.nn_silu(x, rows, n, out)
    local xb, y = ffi.cast(u32p, x), ffi.cast(fp, out)
    for r = 0, rows - 1 do
        for i = 0, n - 1 do y[r * n + i] = canon(silu_at(xb, r, n, i)) end
    end
end

function M.nn_gate(x, g, n)
    local xf, xb, gb = ffi.cast(fp, x), ffi.cast(u32p, x), ffi.cast(u32p, g)
    for i = 0, n - 1 do xf[i] = canon(f32(rdf(xb, i) * sigmoid(rdf(gb, i)))) end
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

-- Attention's V·p for one row (nnkern.c's vt_f32 / vt_f16): per output d, ggml's dot over npad positions with those
-- past n masked — 64 lanes over the positions below lim = min(np, n), np = npad − npad % 64 (position j → lane j mod
-- 64; the last lim mod 16 a partial load), reduce64, then the positions np … n − 1 as dot_f32 (in a float, the last
-- (npad − np) mod 4 fused) / dot_f16 (in a double) add their rest. p(j), v(d, j): the floats (V transposed).
local function vp(f16, p, n, npad, v, hd, y)
    local np = npad - npad % 64
    local lim, fused = math.min(np, n), npad - (npad - np) % 4
    for d = 0, hd - 1 do
        for l = 0, 63 do LANES[l] = 0 end
        for j = 0, lim - 1 do LANES[j % 64] = fmaf(p(j), v(d, j), LANES[j % 64]) end
        partial_zeros(LANES, lim, 64)
        local acc = reduce64(LANES)
        if f16 then
            for j = np, n - 1 do acc = acc + f32(p(j) * v(d, j)) end
            y[d] = canon(f32(acc))
        else
            for j = np, math.min(n, fused) - 1 do acc = f32(acc + f32(p(j) * v(d, j))) end
            for j = fused, n - 1 do acc = fmaf(p(j), v(d, j), acc) end
            y[d] = canon(acc)
        end
    end
end

-- Attention's V·p for a batch row (nnkern.c's x16 tiles over V transposed): per output d, 16 lanes over the lim
-- positions its block's last row sees (position j → lane j mod 16; p 0 past the row's own vis; the last lim mod 16 a
-- partial load), reduce16
local L16 = ffi.new("float[16]")
local function vp16(p, vis, lim, v, hd, y)
    for d = 0, hd - 1 do
        for l = 0, 15 do L16[l] = 0 end
        for j = 0, lim - 1 do L16[j % 16] = fmaf(j < vis and p(j) or 0, v(d, j), L16[j % 16]) end
        partial_zeros(L16, lim, 16)
        y[d] = canon(reduce16(L16))
    end
end

-- One layer's attention for n rows, every head (nnkern.c's nn_attention): row after row, head after head, each output
-- the C library's operations in the same order. The cache, of kind kv (kernels.KV's ids): K position by position,
-- llama.cpp's [ctx][nh / group][hd]; V transposed in blocks of kernels.KV_BLOCK positions (v_index). The rows are the
-- last n of npos positions, row t seeing npos − n + t + 1 (causal ≠ 0) or all npos (causal = 0: BERT's); a batch row's
-- V·p runs over the positions the last row of its block of kernels.ATTN_BLOCK sees. The twin is one thread: scratch
-- slot 0 of S (the scores). q is converted to K's type (F16: halves, nnkern.c's quant_f16f floats, the same numbers;
-- Q8_0: one dot whatever the rows, as tinyBLAS and vec_dot give the same).
local function dot16_hh(x, xo, w, wo, n)
    for l = 0, 15 do C16[l] = 0 end
    for i = 0, n - 1 do C16[i % 16] = fmaf(get_f16(w, wo, i), get_f16(x, xo, i), C16[i % 16]) end
    partial_zeros(C16, n, 16)
    return reduce16(C16)
end
-- the element of channel c, position j in a V of width channels (nnkern.h: blocks of kernels.KV_BLOCK positions)
local KV, KV_BLOCK = kernels.KV, kernels.KV_BLOCK
local function v_index(width, c, j)
    return (floor(j / KV_BLOCK) * width + c) * KV_BLOCK + j % KV_BLOCK
end
function M.nn_attention(args)   -- (nnkern.h's struct nn_attn)
    local kv, causal, n, nh, group, hd = args.kv, args.causal, args.n, args.nh, args.group, args.hd
    local npos, npad, scale, S, kq, kp = args.npos, args.npad, args.scale, args.S, args.kq, args.kp
    local window = args.window
    local block = kernels.ATTN_BLOCK
    local q, a = ffi.cast(fp, args.Q), ffi.cast(fp, args.A)
    local kb, vb = ffi.cast(u8p, args.Kc), ffi.cast(u8p, args.Vc)
    local f16 = kv ~= KV.f32.id   -- (V as halves)
    local v16 = n >= 2 and hd % 4 == 0
    local Si = ffi.cast(fp, S)
    -- K·q: K's type, the conversion of q to it (none: read in place) and the dot of one score
    local kt, conv, dot = KV.f32.k, nil, dot_f32
    if kv == KV.f16.id then
        kt, conv, dot = KV.f16.k, M.nn_quant_f16, (n >= 2 and npad % 4 == 0) and dot16_hh or dot_f16
    elseif kv == KV.q8_0.id then
        kt, conv, dot = KV.q8_0.k, M.nn_quant_q8_0, dot_q8_0
    end
    local kh = kernels.row_bytes(kt, hd)            -- (K's bytes of one head at one position)
    local ks, rstride = nh / group * kh, nh / group * hd
    local qx = conv and ffi.new("uint16_t[?]", hd)   -- (never more than 2 bytes a value)
    for c = 0, n * nh - 1 do
        local t, i = floor(c / nh), c % nh
        local kvh, vis, lim = floor(i / group), npos, npos
        if causal ~= 0 then
            vis = npos - n + t + 1
            lim = npos - n + math.min(n, (floor(t / block) + 1) * block)   -- (the block's last row's vis)
        end
        -- (a window: the whole blocks of V before that of the block's first row left out, the positions counted from
        -- there — nnkern.c's attn_item_window)
        local skip, pad = 0, npad
        if window > 0 then
            local first = npos - n + floor(t / block) * block + 1
            skip = math.max(0, floor((first - window) / KV_BLOCK)) * KV_BLOCK
            vis, lim, pad = vis - skip, lim - skip, npad - skip
        end
        local K = kb + kvh * kh + skip * ks
        local Ai = a + c * hd
        local qb = ffi.cast(u8p, q + c * hd)
        if conv then conv(q + c * hd, 1, hd, qx); qb = ffi.cast(u8p, qx) end
        for j = 0, vis - 1 do Si[j] = canon(f32(dot(qb, 0, K, j * ks, hd))) end
        if window > 0 then for j = 0, vis - window - 1 do Si[j] = -huge end end
        if kq ~= nil then ffi.copy(ffi.cast(fp, kq) + c * npad, Si, 4 * vis) end
        M.nn_softmax(Si, vis, pad, scale)
        if kp ~= nil then ffi.copy(ffi.cast(fp, kp) + c * npad, Si, 4 * vis) end
        -- p: the floats the softmax stored (read as floats, as they were stored; canon's NaN), for a V of halves made
        -- F16 values in place (nnkern.c's quant_f16f): once a row, not once an output
        if f16 then for j = 0, vis - 1 do Si[j] = canon(f16_to_f32(M.f32_to_f16(Si[j]))) end end
        local pj = function(j) return Si[j] end
        local ve
        if f16 then
            ve = function(d, j) return f16_to_f32(rd16(vb, 2 * v_index(rstride, kvh * hd + d, skip + j))) end
        else
            local vbits = ffi.cast(u32p, vb)
            ve = function(d, j) return rdf(vbits, v_index(rstride, kvh * hd + d, skip + j)) end
        end
        if v16 then vp16(pj, vis, lim, ve, hd, Ai) else vp(f16, pj, vis, pad, ve, hd, Ai) end
    end
end

-- rows of width floats into V as positions pos … (nnkern.c's nn_store_v): value c of row r as channel c of position
-- pos + r (v_index), halves or, in a cache of kind "f32", the floats' bits
function M.nn_store_v(kv, x, rows, width, Vc, pos)
    local f16 = kv ~= KV.f32.id
    local xb = ffi.cast(u32p, x)
    local o = ffi.cast(f16 and "uint16_t *" or "uint32_t *", Vc)
    for r = 0, rows - 1 do
        for c = 0, width - 1 do
            local b = xb[r * width + c]
            o[v_index(width, c, pos + r)] = f16 and M.bits_to_f16(b) or b
        end
    end
end

-- ── a gated delta net (nnkern/delta.h, plan 20.2) ─────────────────────────────────────────────────────────────────
function M.nn_conv(x, rows, width, w, taps, out)
    local xb, wb, y = ffi.cast(u32p, x), ffi.cast(u32p, w), ffi.cast(fp, out)
    local fused = taps - taps % 4
    for r = 0, rows - 1 do
        for c = 0, width - 1 do
            local acc = 0
            for j = 0, fused - 1 do acc = f32(acc + f32(rdf(xb, (r + j) * width + c) * rdf(wb, j * width + c))) end
            for j = fused, taps - 1 do acc = fmaf(rdf(xb, (r + j) * width + c), rdf(wb, j * width + c), acc) end
            y[r * width + c] = canon(acc)
        end
    end
end

function M.nn_delta_gates(g, b, rows, heads, dt, a)
    local gf, gb, bf, bb = ffi.cast(fp, g), ffi.cast(u32p, g), ffi.cast(fp, b), ffi.cast(u32p, b)
    local db, ab = ffi.cast(u32p, dt), ffi.cast(u32p, a)
    for i = 0, rows * heads - 1 do
        local h = i % heads
        local v = f32(rdf(gb, i) + rdf(db, h))
        if not (v > 20) then v = logf(f32(1 + expf(v))) end
        gf[i] = canon(expf(f32(v * rdf(ab, h))))
        bf[i] = canon(sigmoid(rdf(bb, i)))
    end
end

local function value_of(t, i) return t[i] end
function M.nn_delta(d)  -- (nnkern.h's struct nn_delta)
    local heads, kheads, n = d.heads, d.kheads, d.n
    local width = (2 * kheads + heads) * n
    local Sf, Sb, xf, xb = ffi.cast(fp, d.S), ffi.cast(u32p, d.S), ffi.cast(fp, d.x), ffi.cast(u32p, d.x)
    local gb, bb = ffi.cast(u32p, d.g), ffi.cast(u32p, d.b)
    local root = f32(1 / f32(math.sqrt(n)))
    -- every token's q and k at length 1, in x and here: QK[token][head], the k after the q
    local QK, eps = {}, f32(d.eps / n)
    for t = 0, d.rows - 1 do
        QK[t] = {}
        for h = 0, 2 * kheads - 1 do
            local o, v = t * width + h * n, {}
            local s = rms_scale(xb, o, n, eps)
            for i = 0, n - 1 do v[i] = canon(f32(f32(rdf(xb, o + i) * s) * root)) end
            for i = 0, n - 1 do xf[o + i] = v[i] end
            QK[t][h] = v
        end
    end
    local m = {}   -- (a row of S, every token's four steps on it)
    for h = 0, heads - 1 do
        for j = 0, n - 1 do
            local so = (h * n + j) * n
            for i = 0, n - 1 do m[i] = rdf(Sb, so + i) end
            for t = 0, d.rows - 1 do
                local q, k = QK[t][h % kheads], QK[t][kheads + h % kheads]
                local g, b = rdf(gb, t * heads + h), rdf(bb, t * heads + h)
                for i = 0, n - 1 do m[i] = f32(m[i] * g) end
                local v = rdf(xb, t * width + (2 * kheads + h) * n + j)
                local c = 0 + f32(f32(v - dot64(value_of, m, k, n)) * b)   -- (a −0 is +0, as in C)
                for i = 0, n - 1 do m[i] = fmaf(k[i], c, m[i]) end
                d.out[(t * heads + h) * n + j] = canon(f32(dot64(value_of, m, q, n) * root))
            end
            for i = 0, n - 1 do Sf[so + i] = canon(m[i]) end
        end
    end
end

-- ── matmuls on whole numbers (nnkern/codes.h, plan 8.7b) ──────────────────────────────────────────────────────────
-- v (rounded to a float) → its code: rounded half to even, clipped to −128 … 127 (a NaN: 127); and whether v is a NaN
local function code_of(v)
    if v ~= v then return 127, true end
    return nearest_int(v < 127 and (v > -128 and v or -128) or 127), false
end
-- rows of n codes at q, their sums at sum, of value(i) → how many values were NaN
local function code_rows(value, rows, n, q, sum)
    local o, s, bad = ffi.cast(i8p, q), ffi.cast("int32_t *", sum), 0
    for r = 0, rows - 1 do
        local t = 0
        for i = r * n, r * n + n - 1 do
            local c, nan = code_of(value(i))
            if nan then bad = bad + 1 end
            o[i] = c
            t = t + c
        end
        s[r] = t
    end
    return bad
end
function M.nn_codes(x, rows, n, inv, q, sum)
    local xb = ffi.cast(u32p, x)
    inv = f32(inv)
    return code_rows(function(i) return f32(rdf(xb, i) * inv) end, rows, n, q, sum)
end
function M.nn_codes_gate(g, u, T, rows, n, q, sum)
    local gb, ub, tb = ffi.cast(i8p, g), ffi.cast(i8p, u), ffi.cast(u32p, T)
    return code_rows(function(i) return f32(rdf(tb, gb[i] + 128) * ub[i]) end, rows, n, q, sum)
end
function M.nn_codes_gatef(g, y, T, rows, n, q, sum)
    local gb, yb, tb = ffi.cast(i8p, g), ffi.cast(u32p, y), ffi.cast(u32p, T)
    return code_rows(function(i) return f32(rdf(tb, gb[i] + 128) * rdf(yb, i)) end, rows, n, q, sum)
end

function M.nn_codes16(x, n, q, sum)
    local xb, o, s = ffi.cast(u32p, x), ffi.cast(i8p, q), ffi.cast("int32_t *", sum)
    local top = 0
    for i = 0, n - 1 do top = math.max(top, xb[i] % 0x80000000) end
    s[0], s[1] = 0, 0
    local step = top < 0x7f800000 and f32(from_bits(top) / 32000) or 0
    if step < 2 ^ -126 then
        for i = 0, 2 * n - 1 do o[i] = 0 end
        return top >= 0x7f800000 and POS_NAN or 1
    end
    local hi, lo = 0, 0
    for i = 0, n - 1 do
        local v = nearest_int(f32(rdf(xb, i) / step))
        local h = floor((v + 128) / 256)
        o[i], o[n + i] = h, v - 256 * h
        hi, lo = hi + h, lo + v - 256 * h
    end
    s[0], s[1] = hi, lo
    return step
end

-- the weight code of input i, given the byte offset of a row's first group and the bytes from one group to the next
-- (codes.h's layout: S = 8 / bits planes of 4 inputs a group)
local function weight_code(W, at, stride, bits, i)
    local S = 8 / bits
    local group, plane = floor(i / (4 * S)), floor(i / 4) % S
    return rshift(W[at + group * stride + i % 4], bits * plane) % 2 ^ bits - 2 ^ (bits - 1)
end
function M.nn_codes_linear(a)   -- (nnkern.h's struct nn_codes_linear)
    local bits, rows, d_in, d_out = a.bits, a.rows, a.d_in, a.d_out
    local x, W, m = ffi.cast(i8p, a.x), ffi.cast(u8p, a.W), ffi.cast(u32p, a.m)
    local q, out = ffi.cast(i8p, a.q), ffi.cast(fp, a.out)
    local round, wide, f = a.round ~= 0, a.wide ~= 0, a.f
    local w = {}
    for j = 0, d_out - 1 do
        local at = floor(j / 16) * d_in * 2 * bits + 4 * (j % 16)
        for i = 0, d_in - 1 do w[i] = weight_code(W, at, 64, bits, i) end
        for r = 0, (wide and 1 or rows) - 1 do
            local s = 0
            for i = 0, d_in - 1 do
                s = s + w[i] * (wide and 256 * x[i] + x[d_in + i] or x[r * d_in + i])
            end
            local y = f32(f32(s) * rdf(m, j))
            if round then
                y = code_of(y)
                if q ~= nil then q[r * d_out + j] = y end
            end
            if out ~= nil then out[r * d_out + j] = canon(f32(y * f)) end
        end
    end
end

function M.nn_codes_row(W, stride, bits, n, scale, add, out)
    local w, y, yb = ffi.cast(u8p, W), ffi.cast(fp, out), ffi.cast(u32p, out)
    scale = f32(scale)
    for i = 0, n - 1 do
        local v = f32(weight_code(w, 0, stride, bits, i) * scale)
        y[i] = canon(add ~= 0 and f32(rdf(yb, i) + v) or v)
    end
end

function M.nn_scale(x, n, s)
    local xf, xb = ffi.cast(fp, x), ffi.cast(u32p, x)
    s = f32(s)
    for i = 0, n - 1 do xf[i] = canon(f32(rdf(xb, i) * s)) end
end

-- The thread pool's interface (nnkern.c, plan 7.3): the twin computes on the caller's thread, with no workers.
function M.nn_threads(_) return 1 end
function M.nn_threads_state(running, sleeping) running[0], sleeping[0] = 0, 0 end

-- Which arithmetic is in force (nnkern.h's nn_exact, plan 7.14): the twin has the exact one only.
function M.nn_exact(_) return 1 end

return M
