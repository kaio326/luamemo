-- eval/tests/test_nn_kernels.lua — luamemo.nn.kernels, nnkern/nnkern.c and its pure-Lua twin (plan Phases 6.6, 6.7).
--
-- The C library is built here (nnkern/build.sh, with the temp data dir) when a compiler is there, and the twin is
-- checked against it on random data, bit for bit: the input conversions, the dequantisations, the dots — every float
-- length 0–70 (the 64-wide lanes and every length of the rest), every quantised length up to a few blocks, rows and
-- outputs 1–5 (8 for q4_kx8), byte offsets 0–31 (block data; float data is 4-byte aligned, the caller's duty) — and
-- the graph's other operations (RMS norm, RoPE, softmax with its padded length, SwiGLU, attention's V dots); NaN and
-- infinity, values near zero. Small cases worked out by hand pin the layouts and the operations without either side.
-- What both compute is ggml's arithmetic: eval/nn/kern_check.sh compares the C library with ggml itself (a dev check:
-- CI has no llama.cpp; results in plan.md).
--
--   luajit eval/tests/run.lua --only nn_kernels

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn kernels")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local pure = require("luamemo.nn.kernels_pure")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.tmp_path("nn_kernels")
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))

-- the library, built as a user builds it (into <data dir>/native)
local NT = require("eval.nn.nn_test")
local NAT = NT.native(base)
local lib_path, have_cc, built_out, built, K, N = NAT.path, NAT.have_cc, NAT.out, NAT.built, NAT.K, NAT.N

-- seeded: the same numbers every run
local rnd, normal, irand = NT.random(20261211)
local function rnd32() return irand(65536) * 65536 + irand(65536) end   -- any 32 bits

local f32 = require("luamemo.native.floats").f32
local U = ffi.new("union { float f; uint32_t u; }")
local function from_bits(u) U.u = u; return U.f end

-- A float buffer of n values (+ 8 spare) and a byte buffer of n bytes (+ 64 spare), each at an offset. The arrays
-- are kept alive here: a pointer into an FFI array does not keep the array from being collected.
local anchors = {}
local function floats(n, off) local b = ffi.new("float[?]", n + 8); anchors[#anchors + 1] = b; return b + (off or 0) end
local function bytes(n, off) local b = ffi.new("uint8_t[?]", n + 64); anchors[#anchors + 1] = b; return b + (off or 0) end

local function same_bytes(a, b, n)
    for i = 0, n - 1 do if a[i] ~= b[i] then return false, i end end
    return true
end
-- bit for bit (the sign of a zero and the one NaN included), compared as integers
local function same_floats(a, b, n)
    local ua, ub = ffi.cast("uint32_t *", a), ffi.cast("uint32_t *", b)
    for i = 0, n - 1 do if ua[i] ~= ub[i] then return false, i end end
    return true
end

-- values of one of several shapes
local SHAPES = { "normal", "large", "tiny", "zero", "ties", "integers", "signed zeros" }
local function value(shape)
    if shape == "normal" then return normal()
    elseif shape == "large" then return (rnd() * 2 - 1) * 1000
    elseif shape == "tiny" then return normal() * 1e-30
    elseif shape == "zero" then return 0
    elseif shape == "ties" then return math.floor((rnd() * 2 - 1) * 127) + 0.5
    elseif shape == "integers" then return math.floor((rnd() * 2 - 1) * 300)
    else return rnd() < 0.5 and normal() or -0.0 end
end
local function fill(p, n, shape) for i = 0, n - 1 do p[i] = value(shape) end end

-- random weight bytes for `n` values of a type, finite scales (the scale fields set from a normal)
local function random_weights(wt, n, p)
    local rb = kernels.row_bytes(wt, n)
    for i = 0, rb - 1 do p[i] = irand(256) end
    local function scale(o) local h = pure.f32_to_f16(math.abs(normal()) * 0.01 + 1e-6); p[o] = h % 256; p[o + 1] = math.floor(h / 256) end
    if wt == "f32" then local f = ffi.cast("float *", p); for i = 0, n - 1 do f[i] = normal() end
    elseif wt == "f16" then for i = 0, n - 1 do scale(2 * i) end
    elseif wt == "bf16" then for i = 0, n - 1 do local h = pure.f32_to_bf16(normal()); p[2 * i] = h % 256; p[2 * i + 1] = math.floor(h / 256) end
    else NT.each_scale(wt, n, scale) end
end

local WEIGHTS = { "f32", "f16", "bf16", "q8_0", "q5_0", "q4_k", "q6_k" }

-- ── the library ───────────────────────────────────────────────────────────────────────────────────────────────────
section("the native library: built by nnkern/build.sh, loaded, nothing linked it does not need", function()
    if not have_cc then io.write("[SKIP] no C compiler: the native library is not built (the twin is checked alone)\n") return end
    check("nnkern/build.sh builds it into <data dir>/native", built and util.exists(lib_path), built_out)
    check("--where names that place", (H.sh(("XDG_DATA_HOME=%s bash nnkern/build.sh --where"):format(q(base .. "/data"))))
        == lib_path)
    check("kernels.load gives it", N and N.name == "native" and N.path == lib_path)
    if (H.sh("command -v nm")) ~= "" and jit.os == "Linux" then
        local out = H.sh("nm -D --undefined-only " .. q(lib_path))
        local extra = {}
        -- (no sincosf: build.sh keeps cosf and sinf two calls, as the twin makes them; __stack_chk_fail where the
        -- compiler protects the stack by default, as Ubuntu's does)
        local allowed = { memset = true, memcpy = true, memmove = true, __cxa_finalize = true, __gmon_start__ = true,
                          __stack_chk_fail = true, expf = true, cosf = true, sinf = true, powf = true, tanhf = true,
                          fmaf = true }
        for name in out:gmatch("U%s+([%w_]+)") do
            if not (allowed[name] or name:match("^_ITM_")) then extra[#extra + 1] = name end
        end
        check("its only library symbols are libm's expf / cosf / sinf / powf / tanhf (fmaf) and memset / memcpy / "
            .. "memmove (and the C runtime's own)", #extra == 0, table.concat(extra, " "))
    end
end)

section("load: modes, a missing library, a stale one, a file that is no library", function()
    local k = assert(kernels.load({ kernels = "auto", path = base .. "/none.so" }))
    check("auto without a library: the twin", k.name == "pure")
    local n, why = kernels.load({ kernels = "native", path = base .. "/none.so" })
    check("native without a library: an error naming it and nnkern/build.sh",
        n == nil and why:find("none.so", 1, true) and why:find("nnkern/build.sh", 1, true), why)
    local b, bwhy = kernels.load({ kernels = "fast" })
    check("an unknown mode is refused", b == nil and bwhy:find("auto, native or pure", 1, true), bwhy)
    H.write_file(base .. "/junk.so", "not a library")
    local j, jwhy = kernels.load({ path = base .. "/junk.so" })
    check("a file that is no library: an error naming it, also in auto (never a silent fall back)",
        j == nil and jwhy:find("junk.so", 1, true) and jwhy:find("can't be loaded", 1, true), jwhy)
    if have_cc then
        H.write_file(base .. "/old.c", "int nn_abi(void) { return 0; }\n")
        H.sh(("cc -shared -fPIC %s -o %s"):format(q(base .. "/old.c"), q(base .. "/old.so")))
        local o, owhy = kernels.load({ path = base .. "/old.so" })
        check("a library of another ABI: named, with the ABI it has and the one needed",
            o == nil and owhy:find("old.so", 1, true) and owhy:find("ABI 0", 1, true)
                and owhy:find("needs " .. kernels.ABI, 1, true), owhy)
        -- this luamemo's ABI and every function but one dequantisation: refused at load, naming it
        local src = { ("int nn_abi(void) { return %d; }"):format(kernels.ABI) }
        for _, fn in ipairs(kernels.symbols()) do
            if fn ~= "nn_abi" and fn ~= "nn_dequant_q6_k" then src[#src + 1] = ("void %s(void) {}"):format(fn) end
        end
        H.write_file(base .. "/part.c", table.concat(src, "\n") .. "\n")
        H.sh(("cc -shared -fPIC %s -o %s"):format(q(base .. "/part.c"), q(base .. "/part.so")))
        local p, pwhy = kernels.load({ path = base .. "/part.so" })
        check("a library of this ABI missing a kernel: refused at load, naming the kernel and nnkern/build.sh",
            p == nil and (pwhy or ""):find("has no nn_dequant_q6_k", 1, true) and pwhy:find("nnkern/build.sh", 1, true), pwhy)
    end
end)

section("kernels.symbols: every declared function and every kernel the type list promises; the twin has them all", function()
    local set, missing = {}, {}
    for _, fn in ipairs(kernels.symbols()) do
        set[fn] = true
        if fn ~= "nn_abi" and type(pure[fn]) ~= "function" then missing[#missing + 1] = fn end
    end
    check("the list holds the conversions and dequantisations too (not only the matmuls and ops)",
        set.nn_quant_q8_k and set.nn_dequant_q6_k and set.nn_linear_q6_kt and set.nn_gelu and set.nn_abi)
    check("the twin has every one but nn_abi (a library's own)", #missing == 0 and pure.nn_abi == nil,
        table.concat(missing, " "))
end)

section("a data directory relative to the working directory: never loaded from", function()
    -- (HOME unset and XDG_DATA_HOME relative: <data dir> is ./data/luamemo; a library planted there)
    local rel = base .. "/relative-cwd"
    assert(os.execute(("mkdir -p %s"):format(q(rel .. "/data/luamemo/native"))))
    local planted, was_loaded = H.planted_library(rel .. "/data/luamemo/native/nnkern.so", "int nn_abi(void) { return 0; }\n")
    if not planted then io.write("[SKIP] no C compiler: no constructor library to plant\n") return end
    local repo = H.sh("pwd -P")
    H.write_file(base .. "/relative.lua", ('package.path = %q .. package.path\nlocal kernels = require("luamemo.nn.kernels")\n'
        .. 'local a, awhy = kernels.load()\nlocal n, nwhy = kernels.load({ kernels = "native" })\n'
        .. 'io.write(a and a.name or tostring(awhy), "|", tostring(n), "|", tostring(nwhy))\n')
        :format(repo .. "/?.lua;" .. repo .. "/?/init.lua;"))
    local out = H.sh(("cd %s && env -u HOME XDG_DATA_HOME=data %s %s"):format(q(rel), q(H.lua_bin()), q(base .. "/relative.lua")))
    local auto, n, nwhy = out:match("^(.-)|(.-)|(.*)$")
    check("auto: the twin", auto == "pure", out)
    check("native: refused, saying why", n == "nil" and (nwhy or ""):find("HOME is not set", 1, true) ~= nil, out)
    check("… and the planted library never ran", not was_loaded(rel))
end)

section("argument checks: what no pointer carries", function()
    local x, w, out = floats(64), bytes(68), floats(4)
    local function err(f, ...) local ok, e = pcall(f, ...); return not ok and tostring(e) or "" end
    check("a quantised row not a multiple of its block", err(K.linear, "q8_0", w, 1, 33, w, 1, nil, out)
        :find("multiple of 32", 1, true) ~= nil)
    check("a K-quant row not a multiple of 256", err(K.quant, "q8_k", x, 1, 32, w):find("multiple of 256", 1, true) ~= nil)
    check("an unknown weight type", err(K.linear, "q4_0", w, 1, 32, w, 1, nil, out):find("q4_0", 1, true) ~= nil)
    for _, k in ipairs({ K, N }) do
        check(k.name .. ": q8_k is an input, not a weight type, and the error says so",
            err(k.linear, "q8_k", w, 1, 256, w, 1, nil, out):find("no kernel for weights of type q8_k", 1, true) ~= nil)
    end
    check("no conversion to a weight-only type", err(K.quant, "q4_k", x, 1, 256, w):find("q4_k", 1, true) ~= nil)
    check("a negative or fractional count", err(K.linear, "f32", x, -1, 4, x, 1, nil, out) ~= ""
        and err(K.linear, "f32", x, 1, 4, x, 1.5, nil, out) ~= "")
    check("a nil pointer", err(K.dequant, "q8_0", nil, 32, out) ~= "" and err(K.linear, "f32", x, 1, 4, nil, 1, nil, out) ~= "")
    check("row_bytes", kernels.row_bytes("q4_k", 512) == 288 and kernels.row_bytes("q8_k", 256) == 292
        and kernels.row_bytes("q5_0", 64) == 44 and kernels.row_bytes("bf16", 7) == 14 and kernels.row_bytes("q6_k", 100) == nil)
    check("the input type of each weight type",
        kernels.VEC.q5_0 == "q8_0" and kernels.VEC.q4_k == "q8_k" and kernels.VEC.q4_kx8 == "q8_k"
            and kernels.VEC.q6_k == "q8_k" and kernels.VEC.q4_kt == "q8_k" and kernels.VEC.q6_kt == "q8_k"
            and kernels.VEC.f32 == nil)
    check("q4_kx8 needs a multiple of 8 weight rows", err(K.linear, "q4_kx8", w, 1, 256, w, 4, nil, out)
        :find("multiple of 8", 1, true) ~= nil)
    check("rms_norm: no count, a negative or infinite epsilon", err(K.rms_norm, x, 0, 1e-5, x, out) ~= ""
        and err(K.rms_norm, x, 4, -1, x, out) ~= "" and err(K.rms_norm, x, 4, math.huge, x, out) ~= "")
    check("rope_cache: an odd or zero dimension count, a base ≤ 0, a negative position",
        err(K.rope_cache, 0, 10000, 3, out) ~= "" and err(K.rope_cache, 0, 10000, 0, out) ~= ""
            and err(K.rope_cache, 0, 0, 4, out) ~= "" and err(K.rope_cache, -1, 10000, 4, out) ~= "")
    check("rope_norm: an odd head size", err(K.rope_norm, x, 1, 3, out) ~= "")
    check("softmax: no scores, a padded length below the count, a NaN scale", err(K.softmax, x, 0, 4, 1) ~= ""
        and err(K.softmax, x, 5, 4, 1) ~= "" and err(K.softmax, x, 2, 4, 0 / 0) ~= "")
    check("dots: a type other than f32 / f16, a stride or padded length below the count",
        err(K.dots, "q8_0", x, 2, 2, x, 2, 1, out):find("q8_0", 1, true) ~= nil
            and err(K.dots, "f32", x, 4, 4, x, 3, 1, out) ~= "" and err(K.dots, "f32", x, 4, 3, x, 4, 1, out) ~= "")
    check("swiglu: a nil pointer", err(K.swiglu, x, nil, 4, out) ~= "")
    check("layer_norm: no count, a negative or NaN epsilon, no weight (a bias may be nil)",
        err(K.layer_norm, x, 0, 1e-5, x, nil, out) ~= "" and err(K.layer_norm, x, 4, -1, x, nil, out) ~= ""
            and err(K.layer_norm, x, 4, 0 / 0, x, nil, out) ~= "" and err(K.layer_norm, x, 4, 1e-5, nil, nil, out) ~= ""
            and err(K.layer_norm, x, 4, 1e-5, x, nil, out) == "")
    check("gelu: a negative count, a nil pointer", err(K.gelu, x, -1, out) ~= "" and err(K.gelu, nil, 4, out) ~= "")
end)

-- ── conversions ───────────────────────────────────────────────────────────────────────────────────────────────────
section("fp16 and bf16 conversions: rounding, boundaries, specials", function()
    local cases = {
        { 1.0, 0x3c00 }, { -2.0, 0xc000 }, { 65504, 0x7bff }, { 65519.99, 0x7bff }, { 65520, 0x7c00 },
        { 2 ^ -14, 0x0400 }, { 2 ^ -24, 0x0001 }, { 2 ^ -25, 0x0000 }, { from_bits(0x33000001), 0x0001 },
        { 3 * 2 ^ -25, 0x0002 }, { 1 + 2 ^ -11, 0x3c00 }, { 1 + 3 * 2 ^ -11, 0x3c02 }, { -0.0, 0x8000 },
        { math.huge, 0x7c00 }, { -math.huge, 0xfc00 }, { 0 / 0, 0x7e00 }, { 2 ^ -14 - 2 ^ -25, 0x0400 },
    }
    local bad = {}
    for _, c in ipairs(cases) do
        local got = pure.f32_to_f16(f32(c[1]))
        if got ~= c[2] and not (c[1] ~= c[1] and got % 0x8000 == 0x7e00) then bad[#bad + 1] = ("%.9g→%04x"):format(c[1], got) end
    end
    check("fp32 → fp16: " .. #cases .. " cases worked out by hand (ties to even, overflow, subnormals)", #bad == 0,
        table.concat(bad, " "))
    check("fp16 → fp32: max, min subnormal, -0, inf, NaN", pure.f16_to_f32(0x7bff) == 65504
        and pure.f16_to_f32(0x0001) == 2 ^ -24 and 1 / pure.f16_to_f32(0x8000) == -math.huge
        and pure.f16_to_f32(0x7c00) == math.huge and pure.f16_to_f32(0x7e00) ~= pure.f16_to_f32(0x7e00))
    check("fp32 → bf16: ties to even, NaN made quiet", pure.f32_to_bf16(from_bits(0x3f808000)) == 0x3f80
        and pure.f32_to_bf16(from_bits(0x3f818000)) == 0x3f82 and pure.f32_to_bf16(from_bits(0x3f808001)) == 0x3f81
        and pure.f32_to_bf16(from_bits(0x7f800001)) == 0x7fc0)
    local n = 0
    for h = 0, 0xffff do
        local v = pure.f16_to_f32(h)
        if v == v and pure.f32_to_f16(v) ~= h then n = n + 1 end
    end
    check("every one of the 2^16 halves (not NaN) goes to fp32 and back to itself", n == 0, n)
    if not N then return end
    -- the twin against the library on random bit patterns of every kind (written as bits: a NaN with payload bits
    -- must never be read as a float into Lua — see the section on payloads below)
    local M = 200000
    local x = floats(M)
    local xb = ffi.cast("uint32_t *", x)
    for i = 0, M - 1 do xb[i] = rnd32() end
    for i = 0, #cases - 1 do x[i] = f32(cases[i + 1][1]) end
    for _, vt in ipairs({ "f16", "bf16" }) do
        local a, b = bytes(2 * M), bytes(2 * M)
        K.quant(vt, x, 1, M, a); N.quant(vt, x, 1, M, b)
        local ok, at = same_bytes(a, b, 2 * M)
        check(("%s: %d random floats, the twin's bytes are the library's"):format(vt, M), ok, at)
    end
end)

section("input conversions to Q8_0 and Q8_K: blocks worked out by hand", function()
    local x, out = floats(32), bytes(34)
    for i = 0, 31 do x[i] = i - 16 end                      -- amax 16: d = 16/127, q = round(x·127/16)
    K.quant("q8_0", x, 1, 32, out)
    local d = pure.f16_to_f32(out[0] + out[1] * 256)
    check("Q8_0: the scale is amax/127 as fp16", d == pure.f16_to_f32(pure.f32_to_f16(f32(16 / 127))), d)
    local qs = {}
    for i = 0, 31 do qs[i + 1] = ffi.cast("int8_t *", out)[2 + i] end
    check("Q8_0: -16 → -127, 0 → 0, 15 → 119 (15·127/16 = 119.06)", qs[1] == -127 and qs[17] == 0 and qs[32] == 119,
        table.concat(qs, " "))
    for i = 0, 31 do x[i] = 0 end
    x[0], x[1] = 127, 0.5                                   -- id = 1: 0.5 ties to the even 0
    x[2], x[3] = 1.5, -2.5
    K.quant("q8_0", x, 1, 32, out)
    local c = ffi.cast("int8_t *", out)
    check("Q8_0: ties go to even (0.5 → 0, 1.5 → 2, -2.5 → -2)", c[3] == 0 and c[4] == 2 and c[5] == -2, c[3] .. c[4] .. c[5])
    local x2, o2 = floats(256), bytes(292)
    for i = 0, 255 do x2[i] = (i % 9) - 4 end
    x2[200] = -10                                           -- the signed largest: iscale = -127/-10 = 12.7
    K.quant("q8_k", x2, 1, 256, o2)
    U.u = o2[0] + o2[1] * 256 + o2[2] * 65536 + o2[3] * 16777216
    local q8 = ffi.cast("int8_t *", o2 + 4)
    local bs = ffi.cast("int16_t *", o2 + 260)
    local sum0 = 0
    for i = 0, 15 do sum0 = sum0 + q8[i] end
    check("Q8_K: d = 1/iscale as a float, the largest at -127·sign, sums of 16",
        U.f == f32(1 / f32(12.7)) and q8[200] == -127 and q8[0] == -51 and bs[0] == sum0, ("%g %d %d %d"):format(U.f, q8[200], q8[0], bs[0]))
    x2[7] = 0 / 0
    K.quant("q8_k", x2, 1, 256, o2)
    U.u = o2[0] + o2[1] * 256 + o2[2] * 65536 + o2[3] * 16777216
    check("Q8_K: a NaN in the block gives a NaN scale and zeros", U.f ~= U.f and q8[200] == 0 and bs[3] == 0)
    for i = 0, 31 do x[i] = 0 end
    x[5] = math.huge
    K.quant("q8_0", x, 1, 32, out)
    check("Q8_0: an infinity in the block gives a NaN scale and zeros", out[0] + out[1] * 256 == 0x7e00 and out[7] == 0)
end)

section("input conversions: the twin's bytes are the library's", function()
    if not N then io.write("[SKIP] no native library to compare with\n") return end
    for _, vt in ipairs({ "q8_0", "q8_k" }) do
        local bl = vt == "q8_0" and 32 or 256
        local blocks, bad = 0, 0
        for _, shape in ipairs(SHAPES) do
            for rows = 1, 3 do
                for nb = 1, (vt == "q8_0" and 5 or 2) do
                    local n = nb * bl
                    local x = floats(rows * n)
                    fill(x, rows * n, shape)
                    if shape == "tiny" then x[irand(rows * n)] = 0 / 0 end
                    if shape == "large" then x[irand(rows * n)] = -math.huge end
                    local rb = kernels.row_bytes(vt, n) * rows
                    local a, b = bytes(rb, irand(32)), bytes(rb, irand(32))
                    K.quant(vt, x, rows, n, a); N.quant(vt, x, rows, n, b)
                    blocks = blocks + rows * nb
                    if not same_bytes(a, b, rb) then bad = bad + 1 end
                end
            end
        end
        check(("%s: %d blocks of %d shapes (NaN and infinity among them), byte offsets 0–31"):format(vt, blocks, #SHAPES),
            bad == 0, bad)
    end
end)

-- ── dequantisation ────────────────────────────────────────────────────────────────────────────────────────────────
section("dequantisation: blocks worked out by hand", function()
    local p, y = bytes(256), floats(256)
    -- Q8_0: d = 0.5 (0x3800), q = -3 … 28
    p[0], p[1] = 0x00, 0x38
    for j = 0, 31 do p[2 + j] = (j - 3) % 256 end
    K.dequant("q8_0", p, 32, y)
    check("Q8_0: d · q", y[0] == -1.5 and y[31] == 14)
    -- Q5_0: d = 1, element 0 = low nibble 15 + bit 0 of qh (16) → 31 - 16 = 15; element 16 = high nibble 2, bit 16 off → -14
    for i = 0, 21 do p[i] = 0 end
    p[0], p[1] = 0x00, 0x3c
    p[2] = 0x01                                            -- qh bit 0
    p[6] = 0x2f                                            -- qs[0]: low 15, high 2
    K.dequant("q5_0", p, 32, y)
    check("Q5_0: the 5th bits from qh, then -16", y[0] == 15 and y[16] == -14 and y[1] == -16, ("%g %g %g"):format(y[0], y[16], y[1]))
    -- Q4_K: d = 1, dmin = 0.5; group 0: scale 2, min 3 (scales[0] = 2, scales[4] = 3); group 5: scale 1 + 16·1,
    -- min 4 + 16·2 from the high bits of scales[1] (sc) and scales[5] (m): scales[9] = 0x41 (sc low 1, m low 4)
    for i = 0, 143 do p[i] = 0 end
    p[0], p[1], p[2], p[3] = 0x00, 0x3c, 0x00, 0x38
    p[4], p[8] = 2, 3
    p[5] = 0x40                                            -- scales[1] bit 6: group 5's scale high bits = 1
    p[9] = 0x80                                            -- scales[5] bits 6-7: group 5's min high bits = 2
    p[4 + 9] = 0x41
    p[16] = 0x07                                           -- element 0: low nibble 7
    p[16 + 64 + 0] = 0x90                                  -- element 160 (group 5): high nibble 9 of byte 64
    K.dequant("q4_k", p, 256, y)
    check("Q4_K: group 0 = 2·7 − 0.5·3; group 5 = 17·9 − 0.5·36", y[0] == 12.5 and y[160] == 135 and y[1] == -1.5,
        ("%g %g %g"):format(y[0], y[160], y[1]))
    -- Q6_K: d = 0.5; element 0 = ql low 5 | qh bits 0-1 (2) → 37 - 32 = 5, scale[0] = 3 → 7.5;
    -- element 64 = ql[0] high 1 | qh[0] bits 4-5 (1) → 17 - 32 = -15, scale[4] = -2 → 15
    for i = 0, 209 do p[i] = 0 end
    p[208], p[209] = 0x00, 0x38
    p[0] = 0x15
    p[128] = 0x12
    p[192], p[196] = 3, (-2) % 256
    K.dequant("q6_k", p, 256, y)
    check("Q6_K: 6-bit values from ql and qh, -32, a signed scale per 16", y[0] == 7.5 and y[64] == 15,
        ("%g %g"):format(y[0], y[64]))
end)

section("dequantisation: the twin's floats are the library's, bit for bit", function()
    if not N then io.write("[SKIP] no native library to compare with\n") return end
    for _, wt in ipairs({ "f16", "bf16", "q8_0", "q5_0", "q4_k", "q6_k" }) do
        local bl, bad = math.max((kernels.block(wt)), 32), 0
        for it = 1, 40 do
            local n = bl * (1 + it % 4)
            local p = bytes(kernels.row_bytes(wt, n), irand(32))
            random_weights(wt, n, p)
            local a, b = floats(n), floats(n)
            K.dequant(wt, p, n, a); N.dequant(wt, p, n, b)
            if not same_floats(a, b, n) then bad = bad + 1 end
        end
        check(wt .. ": 40 random rows", bad == 0, bad)
    end
end)

-- ── linear ────────────────────────────────────────────────────────────────────────────────────────────────────────
-- The dot's own scale: sum |w_i x_i| over the decoded weights and the converted inputs.
local function dot_scale(wt, W, X, d_in, j, r)
    local vt = kernels.VEC[wt]
    local w, x = floats(d_in), floats(d_in)
    local wrow = ffi.cast("uint8_t *", W) + j * kernels.row_bytes(wt, d_in)
    local xrow = ffi.cast("uint8_t *", X) + r * kernels.row_bytes(vt or "f32", d_in)
    if wt == "f32" then ffi.copy(w, wrow, 4 * d_in) else K.dequant(wt, wrow, d_in, w) end
    if vt == nil then ffi.copy(x, xrow, 4 * d_in)
    elseif vt == "q8_k" then
        for b = 0, d_in / 256 - 1 do
            U.u = xrow[292 * b] + xrow[292 * b + 1] * 256 + xrow[292 * b + 2] * 65536 + xrow[292 * b + 3] * 16777216
            local qq = ffi.cast("int8_t *", xrow + 292 * b + 4)
            for i = 0, 255 do x[256 * b + i] = U.f * qq[i] end
        end
    else K.dequant(vt, xrow, d_in, x) end
    local s = 0
    for i = 0, d_in - 1 do s = s + math.abs(w[i] * x[i]) end
    return s
end

-- one linear on random data with the twin and the library → the outputs that differ in any bit, the NaN outputs
local function compare(wt, rows, d_in, d_out, off, shape, with_bias)
    -- (a batch type's weights are its base type's: f32x16 → f32, q6_kt → q6_k)
    local vt, wbase = kernels.VEC[wt], (wt:gsub("x16$", ""):gsub("^(q%d_k)t$", "%1"))
    local foff = wbase == "f32" and off / 4 or 0            -- (float data: 4-byte aligned, the caller's duty)
    local x = floats(rows * d_in, foff)
    fill(x, rows * d_in, shape)
    local X = vt and bytes(kernels.row_bytes(vt, d_in) * rows, off) or x
    if vt then K.quant(vt, x, rows, d_in, X) end
    local W
    if wbase == "f32" then
        W = ffi.cast("uint8_t *", floats(d_in * d_out, foff))
        random_weights("f32", d_in * d_out, W)
    else
        W = bytes(kernels.row_bytes(wt, d_in) * d_out, off)
        for j = 0, d_out - 1 do random_weights(wbase, d_in, W + j * kernels.row_bytes(wt, d_in)) end
    end
    local bias
    if with_bias then bias = floats(d_out); fill(bias, d_out, "normal") end
    local a, b = floats(rows * d_out), floats(rows * d_out)
    K.linear(wt, X, rows, d_in, W, d_out, bias, a)
    N.linear(wt, X, rows, d_in, W, d_out, bias, b)
    local differ, nan = 0, 0
    local ua, ub = ffi.cast("uint32_t *", a), ffi.cast("uint32_t *", b)
    for i = 0, rows * d_out - 1 do
        if ua[i] ~= ub[i] then differ = differ + 1 end
        if a[i] ~= a[i] then nan = nan + 1 end
    end
    return differ, nan, rows * d_out
end

section("linear: the twin and the library agree bit for bit, every length, shape, offset", function()
    if not N then io.write("[SKIP] no native library to compare with\n") return end
    for _, wt in ipairs({ "f32", "f16", "bf16", "f32x16", "f16x16", "bf16x16", "q8_0", "q5_0", "q4_k", "q4_kx8", "q6_k",
                          "q4_kt", "q6_kt" }) do
        local bl = kernels.block(wt)
        local lengths = {}
        if bl == 1 then for n = 0, 70 do lengths[#lengths + 1] = n end; lengths[#lengths + 1] = 200
        else for nb = 0, (bl == 32 and 6 or 2) do lengths[#lengths + 1] = nb * bl end end
        -- (a float type: one shape per length, 72 lengths; a quantised type: every shape at every length)
        local differ, runs, values = 0, 0, 0
        for i, n in ipairs(lengths) do
            local shapes = bl == 1 and { SHAPES[1 + i % #SHAPES] } or SHAPES
            for si, shape in ipairs(shapes) do
                local c = i + si
                -- (q4_kx8: rows 1–9, so a batch's groups of four take the gemm and the rest the gemv)
                local rows, d_out = wt == "q4_kx8" and 1 + c % 9 or 1 + c % 5, wt == "q4_kx8" and 8 or 1 + (c * 3) % 5
                local off = wt == "f32" and 4 * (c % 8) or (7 * c) % 32
                local d, _, v = compare(wt, rows, n, d_out, off, shape, c % 2 == 0)
                differ, runs, values = differ + d, runs + 1, values + v
            end
        end
        check(("%s: %d runs (%d values), lengths %s, every shape, rows %s, outputs %s, offsets 0–31"):format(wt, runs,
            values, bl == 1 and "0–70 and 200" or ("0–" .. lengths[#lengths]), wt == "q4_kx8" and "1–9" or "1–5",
            wt == "q4_kx8" and "8" or "1–5"),
            differ == 0, differ)
    end
end)

-- The library's dots against sums worked out in Lua the way nnkern.c's header says ggml adds them: a mutation of the
-- lane order in both twins would pass the twin-against-library check, not this one.
section("linear: the float order is ggml's lanes (worked out independently)", function()
    for _, k in ipairs({ K, N }) do
        -- f32 of 70 values: 64 in four vectors of 16 lanes (FMA), reduced; 6 left: 4 products rounded and added, 2 fused
        local n = 70
        local x, w, out = floats(n), floats(n), floats(1)
        for i = 0, n - 1 do x[i] = f32(normal()); w[i] = f32(normal()) end
        local fma = ffi.C.fmaf
        local s = {}
        for j = 0, 63 do s[j] = fma(x[j], w[j], 0) end
        local t = {}
        for l = 0, 15 do t[l] = f32(f32(s[l] + s[l + 32]) + f32(s[l + 16] + s[l + 48])) end
        local h, q4 = {}, {}
        for i = 0, 7 do h[i] = f32(t[i + 8] + t[i]) end
        for i = 0, 3 do q4[i] = f32(h[i + 4] + h[i]) end
        local acc = f32(f32(q4[0] + q4[2]) + f32(q4[1] + q4[3]))
        for i = 64, 67 do acc = f32(acc + f32(x[i] * w[i])) end
        for i = 68, 69 do acc = fma(x[i], w[i], acc) end
        k.linear("f32", x, 1, n, w, 1, nil, out)
        check(k.name .. ": f32 of 70 values is 64 lanes reduced, then 4 products added, then 2 fused", out[0] == f32(acc),
            ("%.9g %.9g"):format(out[0], acc))
        -- f32x16 (a batch, tinyBLAS) of the same 70 values: value i fused into lane i mod 16, then the 16 reduced
        local c16 = {}
        for l = 0, 15 do c16[l] = 0 end
        for i = 0, n - 1 do c16[i % 16] = fma(w[i], x[i], c16[i % 16]) end
        local h16, q16 = {}, {}
        for i = 0, 7 do h16[i] = f32(c16[i + 8] + c16[i]) end
        for i = 0, 3 do q16[i] = f32(h16[i + 4] + h16[i]) end
        local acc16 = f32(f32(q16[0] + q16[2]) + f32(q16[1] + q16[3]))
        k.linear("f32x16", x, 1, n, w, 1, nil, out)
        check(k.name .. ": f32x16 of 70 values is 16 lanes of fma (value i in lane i mod 16), reduced", out[0] == acc16,
            ("%.9g %.9g"):format(out[0], acc16))
        check("kernels.batch_type: a batch of f32/f16/bf16 with outputs % 4 == 0 is x16, else as it is",
            kernels.batch_type("f32", 2, 8) == "f32x16" and kernels.batch_type("f16", 5, 4) == "f16x16"
                and kernels.batch_type("bf16", 2, 12) == "bf16x16" and kernels.batch_type("f32", 1, 8) == "f32"
                and kernels.batch_type("f32", 3, 6) == "f32" and kernels.batch_type("q8_0", 9, 8) == "q8_0")
        check("kernels.batch_type: 8 rows or more of Q4_K / Q6_K are tiled (…t); fewer, or repacked Q4_K, are not",
            kernels.batch_type("q4_k", 8, 12) == "q4_kt" and kernels.batch_type("q6_k", 27, 384) == "q6_kt"
                and kernels.batch_type("q6_k", 7, 384) == "q6_k" and kernels.batch_type("q4_k", 1, 12) == "q4_k"
                and kernels.batch_type("q4_kx8", 27, 384) == "q4_kx8")
        check("kernels.matmul_type: Q4_K with outputs % 8 == 0 is repacked (q4_kx8), nothing else is",
            kernels.matmul_type("q4_k", 8) == "q4_kx8" and kernels.matmul_type("q4_k", 384) == "q4_kx8"
                and kernels.matmul_type("q4_k", 12) == "q4_k" and kernels.matmul_type("q6_k", 8) == "q6_k"
                and kernels.matmul_type("q8_0", 8) == "q8_0" and kernels.matmul_type("f32", 16) == "f32")
        -- Q8_0, two blocks: d = dw·dx per block; lane l = sum of values 4l..4l+3; FMA; hsum_float_8
        local W, X = bytes(68), bytes(68)
        for b = 0, 1 do
            local dw, dx = pure.f32_to_f16(0.01 + b * 0.003), pure.f32_to_f16(0.02 - b * 0.004)
            W[34 * b], W[34 * b + 1], X[34 * b], X[34 * b + 1] = dw % 256, math.floor(dw / 256), dx % 256, math.floor(dx / 256)
            for j = 0, 31 do W[34 * b + 2 + j] = irand(256); X[34 * b + 2 + j] = irand(256) end
        end
        local wi, xi = ffi.cast("int8_t *", W), ffi.cast("int8_t *", X)
        local acc8 = { [0] = 0, 0, 0, 0, 0, 0, 0, 0 }
        for b = 0, 1 do
            local d = f32(pure.f16_to_f32(W[34 * b] + 256 * W[34 * b + 1]) * pure.f16_to_f32(X[34 * b] + 256 * X[34 * b + 1]))
            for l = 0, 7 do
                local qs = 0
                for e = 4 * l, 4 * l + 3 do qs = qs + wi[34 * b + 2 + e] * xi[34 * b + 2 + e] end
                acc8[l] = fma(d, qs, acc8[l])
            end
        end
        local hs = f32(f32(f32(acc8[4] + acc8[0]) + f32(acc8[6] + acc8[2])) + f32(f32(acc8[5] + acc8[1]) + f32(acc8[7] + acc8[3])))
        k.linear("q8_0", X, 1, 64, W, 1, nil, out)
        check(k.name .. ": Q8_0 is 8 lanes of 4 values, FMA by the block's dw·dx, hsum_float_8", out[0] == hs,
            ("%.9g %.9g"):format(out[0], hs))
        -- Q4_K repacked, a batch of 5 rows: rows 0–3 are ggml's gemm (one FMA per pair of groups of 32), row 4 its
        -- gemv (one FMA per block). One block, every scale 1 and every min 0 (dmin 0): group g's integer is
        -- 32·q4_g·q8_g; d = fp16 0x2E66, the input's d = 0.3.
        local q4v, q8v = { 15, 13, 11, 9, 7, 5, 3, 1 }, { 127, -113, 101, -97, 89, -83, 79, -71 }
        local W4, X4 = bytes(144 * 8), bytes(292 * 5)
        for j = 0, 7 do
            local o = 144 * j
            W4[o], W4[o + 1] = 0x66, 0x2E                          -- d; dmin (bytes 2–3) stays 0
            for i = 0, 3 do W4[o + 4 + i] = 1 end                  -- groups 0–3: scale 1, min 0
            for i = 8, 11 do W4[o + 4 + i] = 0x01 end              -- groups 4–7: scale low bits 1, min 0
            for p = 0, 3 do                                        -- groups 2p (low nibbles) and 2p+1 (high)
                for i = 0, 31 do W4[o + 16 + 32 * p + i] = q4v[2 * p + 1] + 16 * q4v[2 * p + 2] end
            end
        end
        local x8 = ffi.cast("int8_t *", X4)
        for r = 0, 4 do
            ffi.cast("float *", X4 + 292 * r)[0] = 0.3
            for e = 0, 255 do x8[292 * r + 4 + e] = q8v[math.floor(e / 32) + 1] end
            for b16 = 0, 15 do ffi.cast("int16_t *", X4 + 292 * r + 260)[b16] = 16 * q8v[math.floor(b16 / 2) + 1] end
        end
        local dd = f32(pure.f16_to_f32(0x2E66) * f32(0.3))
        local pairs_acc, total = 0, 0
        for p = 0, 3 do
            local ip = 32 * (q4v[2 * p + 1] * q8v[2 * p + 1] + q4v[2 * p + 2] * q8v[2 * p + 2])
            pairs_acc, total = fma(ip, dd, pairs_acc), total + ip
        end
        local block_acc = fma(total, dd, 0)
        local o5 = floats(5 * 8)
        k.linear("q4_kx8", X4, 5, 256, W4, 8, nil, o5)
        check(k.name .. ": q4_kx8, 5 rows: rows 0–3 one FMA per pair of groups (the gemm), row 4 one per block (the gemv)",
            pairs_acc ~= block_acc and o5[0] == pairs_acc and o5[3 * 8 + 7] == pairs_acc and o5[4 * 8] == block_acc
                and o5[4 * 8 + 7] == block_acc,
            ("%.9g %.9g | %.9g %.9g"):format(o5[0], pairs_acc, o5[4 * 8], block_acc))
        k.linear("q4_kx8", X4, 3, 256, W4, 8, nil, o5)
        check(k.name .. ": q4_kx8, 3 rows: all the gemv", o5[0] == block_acc and o5[2 * 8 + 7] == block_acc)
        -- The tiled dots (a batch of 8+ rows of Q4_K / Q6_K), two blocks: every code at its largest (Q4_K 15, Q6_K 63),
        -- so a group's integer is the code times the input's sum; r = (float)s1·d, Q4_K's r = FMA(−dmin, s2, r), then
        -- acc = FMA(r, dy, acc). The numbers are chosen so that the unfused forms give other floats.
        local Xt = bytes(2 * 292)
        local xt8, dyt = ffi.cast("int8_t *", Xt), { f32(0.0283), f32(0.37592) }
        local gsum = {}
        for b = 0, 1 do
            ffi.cast("float *", Xt + 292 * b)[0] = dyt[b + 1]
            for e = 0, 255 do xt8[292 * b + 4 + e] = (e * 53 + b * 29) % 101 + 20 end
            for s16 = 0, 15 do
                local sm = 0
                for e = 16 * s16, 16 * s16 + 15 do sm = sm + xt8[292 * b + 4 + e] end
                ffi.cast("int16_t *", Xt + 292 * b + 260)[s16] = sm
                gsum[16 * b + s16] = sm
            end
        end
        local W6 = bytes(2 * 210)
        local acc6, acc6u = 0, 0
        for b = 0, 1 do
            local o = 210 * b
            for i = 0, 191 do W6[o + i] = 0xFF end                  -- ql, qh: every code 63
            local s1 = 0
            for s16 = 0, 15 do
                local sc = b == 0 and s16 + 1 or 17 - s16
                W6[o + 192 + s16] = sc
                s1 = s1 + sc * (63 - 32) * gsum[16 * b + s16]
            end
            W6[o + 208], W6[o + 209] = 0x66, 0x2E
            local r = f32(f32(s1) * pure.f16_to_f32(0x2E66))
            acc6, acc6u = fma(r, dyt[b + 1], acc6), f32(acc6u + f32(r * dyt[b + 1]))
        end
        local W4t = bytes(2 * 144)
        local acc4, acc4u, acc4n = 0, 0, 0
        local dmin = pure.f16_to_f32(0x2407)
        for b = 0, 1 do
            local o = 144 * b
            W4t[o], W4t[o + 1], W4t[o + 2], W4t[o + 3] = 0x66, 0x2E, 0x07, 0x24
            local sc, mn = {}, {}
            for g = 0, 7 do sc[g], mn[g] = g + 3, 63 - 4 * g end
            for j = 0, 3 do                                         -- get_scale_min_k4's packing
                W4t[o + 4 + j] = sc[j] + 64 * math.floor(sc[j + 4] / 16)
                W4t[o + 8 + j] = mn[j] + 64 * math.floor(mn[j + 4] / 16)
                W4t[o + 12 + j] = sc[j + 4] % 16 + 16 * (mn[j + 4] % 16)
            end
            for i = 16, 143 do W4t[o + i] = 0xFF end                -- every code 15
            local s1, s2 = 0, 0
            for g = 0, 7 do
                local g32 = gsum[16 * b + 2 * g] + gsum[16 * b + 2 * g + 1]
                s1, s2 = s1 + sc[g] * 15 * g32, s2 + mn[g] * g32
            end
            local r = f32(f32(s1) * pure.f16_to_f32(0x2E66))
            local rf, ru = fma(-dmin, s2, r), f32(r - f32(dmin * f32(s2)))
            acc4, acc4u, acc4n = fma(rf, dyt[b + 1], acc4), f32(acc4u + f32(rf * dyt[b + 1])), fma(ru, dyt[b + 1], acc4n)
        end
        local ot = floats(2)
        k.linear("q6_kt", Xt, 1, 512, W6, 1, nil, ot)
        k.linear("q4_kt", Xt, 1, 512, W4t, 1, nil, ot + 1)
        check(k.name .. ": q6_kt is (float)s1·d per block, then FMA(r, dy, acc)",
            acc6 ~= acc6u and ot[0] == acc6, ("%.9g %.9g %.9g"):format(ot[0], acc6, acc6u))
        check(k.name .. ": q4_kt is (float)s1·d, FMA(−dmin, s2, ·) per block, then FMA(r, dy, acc)",
            acc4 ~= acc4u and acc4 ~= acc4n and ot[1] == acc4, ("%.9g %.9g %.9g %.9g"):format(ot[1], acc4, acc4u, acc4n))
        -- (float)s1 rounds an integer past 2^24 first, as ggml's cvtepi32_ps: Q6_K at its extremes, s1 = 125061874
        local Xb, Wb = bytes(292), bytes(210)
        local xb8 = ffi.cast("int8_t *", Xb)
        ffi.cast("float *", Xb)[0] = 1
        for e = 0, 255 do xb8[4 + e] = 127 - (e * 7) % 5 end
        local sb1 = 0
        for s16 = 0, 15 do
            local sm = 0
            for e = 16 * s16, 16 * s16 + 15 do sm = sm + xb8[4 + e] end
            ffi.cast("int16_t *", Xb + 260)[s16] = sm
            Wb[192 + s16] = 127 - s16 % 3
            sb1 = sb1 + (127 - s16 % 3) * 31 * sm
        end
        for i = 0, 191 do Wb[i] = 0xFF end
        Wb[208], Wb[209] = 0x01, 0x20
        local db = pure.f16_to_f32(0x2001)
        k.linear("q6_kt", Xb, 1, 256, Wb, 1, nil, ot)
        check(k.name .. ": q6_kt rounds s1 to a float before the scale (s1 = 125061874 → 125061872)",
            sb1 == 125061874 and f32(f32(sb1) * db) ~= f32(sb1 * db) and ot[0] == f32(f32(sb1) * db),
            ("%.9g %.9g"):format(ot[0], f32(f32(sb1) * db)))
        if not N then break end
    end
end)

section("linear: NaN and infinity pass through, and a bias is added", function()
    for _, k in ipairs({ K, N }) do
        local who = k.name
        for _, wt in ipairs(WEIGHTS) do
            local vt, n = kernels.VEC[wt], kernels.block(wt) == 256 and 256 or 32
            local x = floats(n)
            fill(x, n, "normal")
            x[3] = 0 / 0
            local X = vt and bytes(kernels.row_bytes(vt, n)) or x
            if vt then k.quant(vt, x, 1, n, X) end
            local W = bytes(kernels.row_bytes(wt, n))
            random_weights(wt, n, W)
            local out = floats(1)
            k.linear(wt, X, 1, n, W, 1, nil, out)
            local nan_ok = out[0] ~= out[0]
            x[3] = math.huge
            if vt then k.quant(vt, x, 1, n, X) end
            k.linear(wt, X, 1, n, W, 1, nil, out)
            local inf_ok = out[0] ~= out[0] or out[0] == math.huge or out[0] == -math.huge
            check(("%s %s: a NaN input gives NaN, an infinite one no finite number"):format(who, wt), nan_ok and inf_ok)
        end
        if not N then break end
    end
    for _, k in ipairs({ K, N }) do
        -- an infinite scale times a zero quant: the NaN arithmetic makes (negative on x86) is written as 0x7fc00000
        local qb, y = bytes(34), floats(32)
        qb[0], qb[1] = 0x00, 0x7c
        for i = 2, 33 do qb[i] = i % 2 end
        k.dequant("q8_0", qb, 32, y)
        local yb = ffi.cast("uint32_t *", y)
        check(k.name .. ": inf · 0 is the one NaN 0x7fc00000, inf · 1 is inf", yb[0] == 0x7fc00000 and y[1] == math.huge,
            ("%08x"):format(yb[0]))
        if not N then break end
    end
    local x, W, b, out = floats(4), floats(8), floats(2), floats(2)
    for i = 0, 3 do x[i] = i + 1 end
    for i = 0, 7 do W[i] = (i % 4 == 0) and 1 or 0 end
    b[0], b[1] = 0.5, -2
    K.linear("f32", x, 1, 4, W, 2, b, out)
    check("f32 by hand: row 0 picks x[0], plus 0.5; row 1 too, minus 2", out[0] == 1.5 and out[1] == -1, ("%g %g"):format(out[0], out[1]))
end)

-- ── the graph's other operations ──────────────────────────────────────────────────────────────────────────────────
section("operations worked out by hand", function()
    for _, k in ipairs({ K, N }) do
        local who = k.name
        -- RMS norm of (3, 4): sum 25, mean 12.5, scale 1/sqrtf(12.5); times the weight (1, 2)
        local x, w, out = floats(2), floats(2), floats(2)
        x[0], x[1], w[0], w[1] = 3, 4, 1, 2
        k.rms_norm(x, 2, 0, w, out)
        local sc = f32(1 / f32(math.sqrt(12.5)))
        check(who .. ": rms_norm of (3, 4) with weight (1, 2)", out[0] == f32(3 * sc) and out[1] == f32(f32(4 * sc) * 2),
            ("%.9g %.9g"):format(out[0], out[1]))
        -- RoPE: position 0 is the identity angle; position 1 with base 10000 and 4 dims has angles 1 and 0.01f
        local c = floats(4)
        k.rope_cache(0, 10000, 4, c)
        check(who .. ": rope_cache at position 0: cos 1, sin 0", c[0] == 1 and c[1] == 0 and c[2] == 1 and c[3] == 0)
        k.rope_cache(1, 10000, 4, c)
        local cosf, sinf = ffi.C.cosf, ffi.C.sinf
        local t2 = f32(1 * ffi.C.powf(10000, -0.5))
        check(who .. ": rope_cache at position 1: angles 1 and powf(10000, -2/4)",
            c[0] == cosf(1) and c[1] == sinf(1) and c[2] == cosf(t2) and c[3] == sinf(t2))
        -- a quarter turn (cos 0, sin 1) maps each pair (a, b) to (-b, a)
        local v, qt = floats(4), floats(4)
        v[0], v[1], v[2], v[3] = 1.5, -2, 0.25, 8
        qt[0], qt[1], qt[2], qt[3] = 0, 1, 0, 1
        k.rope_norm(v, 1, 4, qt)
        check(who .. ": rope_norm by a quarter turn", v[0] == 2 and v[1] == 1.5 and v[2] == -8 and v[3] == 0.25,
            ("%g %g %g %g"):format(v[0], v[1], v[2], v[3]))
        -- softmax of two equal scores: 1/2 each, by either exp (1 exactly at 0)
        for _, npad in ipairs({ 2, 16, 256 }) do
            local s = floats(2)
            s[0], s[1] = 3, 3
            k.softmax(s, 2, npad, 0.125)
            check(("%s: softmax of equal scores, padded to %d: 1/2 each"):format(who, npad), s[0] == 0.5 and s[1] == 0.5)
        end
        -- the padded length decides which exp runs: libm's for a row shorter than 16, ggml's vector one inside a 16
        local found = false
        for t = 1, 200 do
            local a, b = floats(2), floats(2)
            a[0], a[1] = 0, -t / 37
            b[0], b[1] = a[0], a[1]
            k.softmax(a, 2, 2, 1)
            k.softmax(b, 2, 16, 1)
            if a[1] ~= b[1] then found = true; break end
        end
        check(who .. ": the same two scores padded to 2 and to 16 differ in some bit (two different exps)", found)
        -- SwiGLU: silu(0)·u = 0, silu(100)·u = 100·u, in the runs of 16 and after them
        local g, u, y = floats(17), floats(17), floats(17)
        for i = 0, 16 do g[i] = (i % 2 == 0) and 0 or 100; u[i] = 0.5 end
        k.swiglu(g, u, 17, y)
        local ok = true
        for i = 0, 16 do if y[i] ~= ((i % 2 == 0) and 0 or 50) then ok = false end end
        check(who .. ": swiglu of 0 and 100 (16 by the vector exp, the 17th by libm's)", ok)
        -- V dots: rows at a stride, n of npad
        local xv, W = floats(3), floats(8)
        xv[0], xv[1], xv[2] = 1, 2, 3
        for i = 0, 7 do W[i] = 0 end
        W[0], W[1], W[2], W[5] = 1, 1, 1, 1
        local o2 = floats(2)
        k.dots("f32", xv, 3, 256, W, 4, 2, o2)
        check(who .. ": dots of (1, 2, 3) with rows (1, 1, 1) and (0, 1, 0) at stride 4", o2[0] == 6 and o2[1] == 2)
        -- layer norm of (1, 3): mean 2, deviations (−1, 1), variance 1, scale 1; times (2, 3), plus (0.5, −1)
        local lx, lw, lb, lo = floats(2), floats(2), floats(2), floats(2)
        lx[0], lx[1], lw[0], lw[1], lb[0], lb[1] = 1, 3, 2, 3, 0.5, -1
        k.layer_norm(lx, 2, 0, lw, lb, lo)
        check(who .. ": layer_norm of (1, 3), weight (2, 3), bias (0.5, -1) → (-1.5, 2)", lo[0] == -1.5 and lo[1] == 2,
            ("%g %g"):format(lo[0], lo[1]))
        k.layer_norm(lx, 2, 0, lw, nil, lx)
        check(who .. ": … no bias, in place → (-2, 3)", lx[0] == -2 and lx[1] == 3, ("%g %g"):format(lx[0], lx[1]))
        -- GELU: 0 → 0, ≤ −10 → 0, ≥ 10 → x; 1 and −0.5: the tanh form in double, rounded to a half (no tie near)
        local gx, gy = floats(7), floats(7)
        gx[0], gx[1], gx[2], gx[3], gx[4], gx[5], gx[6] = 0, -10, -1e6, 10, 123.5, 1, -0.5
        k.gelu(gx, 7, gy)
        local function g64(t) return 0.5 * t * (1 + math.tanh(math.sqrt(2 / math.pi) * t * (1 + 0.044715 * t * t))) end
        local function half(t) return pure.f16_to_f32(pure.f32_to_f16(t)) end
        check(who .. ": gelu of 0, -10, -1e6, 10, 123.5 → 0, 0, 0, 10, 123.5",
            gy[0] == 0 and gy[1] == 0 and gy[2] == 0 and gy[3] == 10 and gy[4] == 123.5)
        check(who .. ": gelu of 1 and -0.5: the tanh approximation, rounded to a half",
            gy[5] == half(g64(1)) and gy[6] == half(g64(-0.5)), ("%.9g %.9g"):format(gy[5], gy[6]))
        if not N then break end
    end
end)

section("operations: the twin and the library agree bit for bit", function()
    if not N then io.write("[SKIP] no native library to compare with\n") return end
    -- RMS norm
    local differ, runs = 0, 0
    for it = 1, 60 do
        local n = 1 + irand(1600)
        local x, w, a, b = floats(n), floats(n), floats(n), floats(n)
        fill(x, n, SHAPES[1 + it % 3]); fill(w, n, "normal")
        local eps = it % 2 == 0 and 1e-5 or 1e-6
        K.rms_norm(x, n, eps, w, a); N.rms_norm(x, n, eps, w, b)
        if not same_floats(a, b, n) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("rms_norm: %d rows of 1–1600 values"):format(runs), differ == 0, differ)
    -- RoPE: the cache at many positions, bases and sizes; the rotation of several heads
    differ, runs = 0, 0
    for it = 1, 80 do
        local nd = 2 * (1 + irand(64))
        local pos, fb = irand(9000), ({ 10000, 100000, 500000, 1e6 })[1 + it % 4]
        local ca, cb = floats(nd), floats(nd)
        K.rope_cache(pos, fb, nd, ca); N.rope_cache(pos, fb, nd, cb)
        local heads = 1 + irand(4)
        local va, vb = floats(heads * nd), floats(heads * nd)
        fill(va, heads * nd, "normal")
        ffi.copy(vb, va, 4 * heads * nd)
        K.rope_norm(va, heads, nd, ca); N.rope_norm(vb, heads, nd, ca)
        if not (same_floats(ca, cb, nd) and same_floats(va, vb, heads * nd)) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("rope_cache and rope_norm: %d positions up to 9000, 4 bases, 2–128 dims, 1–4 heads"):format(runs),
        differ == 0, differ)
    -- softmax: counts 1–600, padded to themselves, a little more, or llama.cpp's multiple of 256; a wide range
    differ, runs = 0, 0
    for it = 1, 120 do
        local n = 1 + irand(600)
        local npad = ({ n, n + irand(40), math.ceil(n / 256) * 256 })[1 + it % 3]
        local a, b = floats(n), floats(n)
        for i = 0, n - 1 do a[i] = normal() * (1 + it % 50) end
        if it % 10 == 0 then a[irand(n)] = 1e30 end
        ffi.copy(b, a, 4 * n)
        local scale = it % 2 == 0 and 0.125 or f32(1 / math.sqrt(1 + irand(100)))
        K.softmax(a, n, npad, scale); N.softmax(b, n, npad, scale)
        if not same_floats(a, b, n) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("softmax: %d rows of 1–600 scores, padded three ways"):format(runs), differ == 0, differ)
    -- SwiGLU: lengths around the runs of 16, and the exp's flush to 0 and to infinity
    differ, runs = 0, 0
    for it = 1, 80 do
        local n = it <= 40 and it or 16 * irand(120) + irand(16)
        local g, u, a, b = floats(n), floats(n), floats(n), floats(n)
        for i = 0, n - 1 do g[i] = normal() * (1 + it % 20); u[i] = normal() end
        if n > 0 and it % 7 == 0 then g[irand(n)] = (it % 2 == 0) and 150 or -150 end
        K.swiglu(g, u, n, a); N.swiglu(g, u, n, b)
        if not same_floats(a, b, n) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("swiglu: %d rows, lengths 1–40 and up to 1920"):format(runs), differ == 0, differ)
    -- V dots, f32 and f16: counts 0–700 of a padded length, rows at a stride
    differ, runs = 0, 0
    for it = 1, 80 do
        local n = irand(700)
        local npad = it % 2 == 0 and math.max(256, math.ceil(n / 256) * 256) or n + irand(70)
        local stride, rows = npad + irand(5), 1 + irand(4)
        local x, W = floats(n + 1), floats(stride * rows)
        for i = 0, n do x[i] = math.abs(normal()) / (n + 1) end
        for i = 0, stride * rows - 1 do W[i] = normal() end
        local a, b = floats(rows), floats(rows)
        K.dots("f32", x, n, npad, W, stride, rows, a); N.dots("f32", x, n, npad, W, stride, rows, b)
        local same = same_floats(a, b, rows)
        local xh, Wh = bytes(2 * (n + 1)), bytes(2 * stride * rows)
        K.quant("f16", x, 1, n + 1, xh); K.quant("f16", W, 1, stride * rows, Wh)
        K.dots("f16", xh, n, npad, Wh, stride, rows, a); N.dots("f16", xh, n, npad, Wh, stride, rows, b)
        if not (same and same_floats(a, b, rows)) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("dots f32 and f16: %d runs, counts 0–700 of a padded length, 1–4 rows at a stride"):format(runs),
        differ == 0, differ)
    -- layer norm: rows 1–1600 (around the runs of 16), off-centre values, with and without a bias, in place
    differ, runs = 0, 0
    for it = 1, 60 do
        local n = it <= 20 and it or 1 + irand(1600)
        local x, w, bias, a, b = floats(n), floats(n), floats(n), floats(n), floats(n)
        local off = (it % 5) * normal() * 10
        for i = 0, n - 1 do x[i] = off + normal() * (1 + it % 9); w[i] = normal(); bias[i] = normal() end
        local eps = it % 2 == 0 and 1e-12 or 1e-5
        local bb = it % 3 == 0 and nil or bias
        K.layer_norm(x, n, eps, w, bb, a)
        if it % 4 == 0 then ffi.copy(b, x, 4 * n); N.layer_norm(b, n, eps, w, bb, b) else N.layer_norm(x, n, eps, w, bb, b) end
        if not same_floats(a, b, n) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("layer_norm: %d rows of 1–1600 values, with and without bias, some in place"):format(runs), differ == 0,
        differ)
    -- GELU: every half as a float (the table's whole range, ±10, infinities, NaNs), then random floats
    local nh = 65536
    local gx, ga, gb = floats(nh + 4000), floats(nh + 4000), floats(nh + 4000)
    for i = 0, nh - 1 do gx[i] = pure.f16_to_f32(i) end
    for i = nh, nh + 3999 do gx[i] = normal() * 2 ^ (i % 5) end
    K.gelu(gx, nh + 4000, ga); N.gelu(gx, nh + 4000, gb)
    check("gelu: all 65,536 halves as floats and 4,000 random values", same_floats(ga, gb, nh + 4000))
end)

-- LuaJIT reads a float NaN whose payload bits reach its tag space (a negative NaN with mantissa bits 19–21 set, as a
-- hostile file can hold) as a value of a wrong type: nil, a string, a table. Neither the twin nor the library may
-- let one reach Lua: the twin reads floats through their bits, the library writes only 0x7fc00000 as a NaN.
section("NaN payloads from a file never reach Lua as a wrong type", function()
    local PAYLOADS = { 0xffffffff, 0xfff80001, 0xffbfffff, 0xffc00001, 0x7fffffff }
    for _, k in ipairs({ K, N }) do
        local types = {}
        local function seen(v) local t = type(v); types[t] = (types[t] or 0) + 1; return v end
        for _, p in ipairs(PAYLOADS) do
            -- f32 weights and inputs holding the payload
            local W, x, out = floats(32), floats(32), floats(1)
            local wb, xb = ffi.cast("uint32_t *", W), ffi.cast("uint32_t *", x)
            for i = 0, 31 do W[i] = 1; x[i] = 1 end
            wb[5], xb[9] = p, p
            k.linear("f32", x, 1, 32, W, 1, nil, out)
            seen(out[0])
            -- bf16 and f16 weights holding a NaN with payload, dequantised and multiplied
            local h = bytes(64)
            for i = 0, 63 do h[i] = 0xff end
            local y = floats(32)
            k.dequant("bf16", h, 32, y); seen(y[0]); seen(y[31])
            k.dequant("f16", h, 32, y); seen(y[0])
            local X = bytes(64)
            k.quant("bf16", x, 1, 32, X)
            k.linear("bf16", X, 1, 32, h, 1, nil, out); seen(out[0])
            -- a Q8_0 block whose fp16 scale is such a NaN
            local qb = bytes(34)
            qb[0], qb[1] = 0xff, 0xff
            for i = 2, 33 do qb[i] = 1 end
            k.dequant("q8_0", qb, 32, y); seen(y[0])
            local Xq = bytes(34)
            k.quant("q8_0", x, 1, 32, Xq)
            k.linear("q8_0", Xq, 1, 32, qb, 1, nil, out); seen(out[0])
            -- the operations, given such a value
            local xr, wr, yr = floats(32), floats(32), floats(32)
            for i = 0, 31 do xr[i] = 1; wr[i] = 1 end
            ffi.cast("uint32_t *", xr)[4] = p
            k.rms_norm(xr, 32, 1e-5, wr, yr); seen(yr[0]); seen(yr[4])
            k.swiglu(xr, wr, 32, yr); seen(yr[4]); seen(yr[20])
            k.rope_norm(xr, 1, 32, wr); seen(xr[4]); seen(xr[5])
            ffi.cast("uint32_t *", xr)[4] = p
            k.softmax(xr, 32, 32, 1); seen(xr[0]); seen(xr[4])
            ffi.cast("uint32_t *", xr)[4] = p
            k.layer_norm(xr, 32, 1e-5, wr, wr, yr); seen(yr[0]); seen(yr[4])
            k.gelu(xr, 32, yr); seen(yr[4]); seen(yr[5])
        end
        -- a NaN gate and an infinite score reach the vector exp as NaN (inf − inf in the softmax): NaN out, the one
        -- NaN luamemo writes (nnkern.c tests it before its float-to-int step: never (int)NaN)
        local g, u, y, s = floats(16), floats(16), floats(16), floats(16)
        for i = 0, 15 do g[i] = i; u[i] = 1; s[i] = -i end
        g[3], s[5] = 0 / 0, math.huge
        k.swiglu(g, u, 16, y)
        k.softmax(s, 16, 16, 1)
        local yb, sb = ffi.cast("uint32_t *", y), ffi.cast("uint32_t *", s)
        check(k.name .. ": a NaN gate gives the NaN 0x7fc00000; an infinite score makes the row that NaN",
            yb[3] == 0x7fc00000 and y[2] == y[2] and sb[0] == 0x7fc00000 and sb[5] == 0x7fc00000,
            ("%08x %08x %08x"):format(yb[3], sb[0], sb[5]))
        local list = {}
        for t, c in pairs(types) do list[#list + 1] = t .. "=" .. c end
        table.sort(list)
        check(k.name .. ": every value read back is a number (NaN where the data was NaN)",
            types.number and #list == 1, table.concat(list, " "))
        if not N then break end
    end
    -- and the twin's conversions of such inputs are the library's bytes
    if N then
        local x = floats(64)
        local xb = ffi.cast("uint32_t *", x)
        for i = 0, 63 do xb[i] = PAYLOADS[1 + i % #PAYLOADS] end
        for _, vt in ipairs({ "f16", "bf16", "q8_0" }) do
            local rb = kernels.row_bytes(vt, 64)
            local a, b = bytes(rb), bytes(rb)
            K.quant(vt, x, 1, 64, a); N.quant(vt, x, 1, 64, b)
            check(vt .. ": NaN payloads convert to the library's bytes", (same_bytes(a, b, rb)))
        end
    end
end)

section("linear: values near zero keep their relative precision where the input type can hold them", function()
    for _, k in ipairs({ K, N }) do
        for _, wt in ipairs({ "f16", "q8_0", "q5_0" }) do
            local vt, n = kernels.VEC[wt], 32
            local x = floats(n)
            for i = 0, n - 1 do x[i] = 1e-20 * (1 + i) end
            local X = bytes(kernels.row_bytes(vt, n))
            k.quant(vt, x, 1, n, X)
            local W = bytes(kernels.row_bytes(wt, n))
            random_weights(wt, n, W)
            local out = floats(1)
            k.linear(wt, X, 1, n, W, 1, nil, out)
            check(("%s %s: inputs of 1e-20 are below fp16's range, so the dot is 0 (as in llama.cpp)"):format(k.name, wt),
                out[0] == 0, out[0])
        end
        for _, wt in ipairs({ "f32", "bf16", "q4_k", "q6_k" }) do
            local vt, n = kernels.VEC[wt], kernels.block(wt) == 256 and 256 or 32
            local x = floats(n)
            for i = 0, n - 1 do x[i] = (i % 2 == 0 and 1 or -1) * 1e-20 * (1 + i) end
            local X = vt and bytes(kernels.row_bytes(vt, n)) or x
            if vt then k.quant(vt, x, 1, n, X) end
            local W = wt == "f32" and ffi.cast("uint8_t *", floats(n)) or bytes(kernels.row_bytes(wt, n))
            random_weights(wt, n, W)
            local out = floats(1)
            k.linear(wt, X, 1, n, W, 1, nil, out)
            local s = dot_scale(wt, W, X, n, 0, 0)
            check(("%s %s: inputs of 1e-20 give a dot of their own size, not zero or noise"):format(k.name, wt),
                s > 0 and s < 1e-10 and out[0] == out[0] and math.abs(out[0]) <= s * (1 + 1e-4), ("%g %g"):format(out[0], s))
        end
        if not N then break end
    end
end)

T.finish()
