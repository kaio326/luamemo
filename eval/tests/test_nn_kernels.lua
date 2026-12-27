-- eval/tests/test_nn_kernels.lua — luamemo.nn.kernels, nnkern/nnkern.c and its pure-Lua twin (plan Phases 6.6, 6.7,
-- 7.3, 7.4, 7.5, 7.7, 7.10, 7.11, 7.14). Every weight type, linear kernel and kind of KV cache the modules
-- list is checked (a section fails when one is added to kernels.lua or tensor.lua and not to this file's lists).
--
-- The C library is built here (nnkern/build.sh, with the temp data dir) when a compiler is there, and the twin is
-- checked against it on random data, bit for bit: the input conversions, the dequantisations, the dots — every float
-- length 0–70 (the 64-wide lanes and every length of the rest), every quantised length up to a few blocks, rows and
-- outputs 1–5 (8 for q2_kx8 / q4_kx8), byte offsets 0–31 (block data; float data is 4-byte aligned, the caller's duty) — and
-- the graph's other operations, one row or several (RMS norm, RoPE, the Hadamard rotation, softmax with its padded
-- length, SwiGLU, the residual add, attention over a cache stored position by position for 1–17 rows); NaN and
-- infinity, values near zero. Small cases worked out by hand pin the layouts and the operations without either side.
-- The instruction sets: the library needs only what this CPU offers, one built for a set it lacks is refused at load
-- (never run into SIGILL), what this CPU offers is what the system says (Linux's /proc/cpuinfo, macOS's sysctl), and
-- what runs before that answer is the architecture's baseline (x86-64; arm64 with no dot-product, matrix-product or
-- half-arithmetic instruction). On arm64 (CI's macOS and Linux runners) the same comparisons check its NEON paths
-- against the twin; eval/nn/arch_check.sh compares an arm64 build with x86's under qemu.
-- All of that is the library computing exactly (k.exact(true)). As it ships it is compared as well: on arm64 its fast
-- path, near the twin within a tolerance; elsewhere the twin's bits.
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
local tensor = require("luamemo.nn.tensor")
local q = util.shell_quote

local base = H.tmp_path("nn_kernels")
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))

-- the library, built as a user builds it (into <data dir>/native)
local NT = require("eval.nn.nn_test")
local NAT = NT.native(base)
local lib_path, have_cc, built_out, built, K, N = NAT.path, NAT.have_cc, NAT.out, NAT.built, NAT.K, NAT.N
-- and built --portable (the baseline: on x86-64 the generic vector code a CPU without AVX2 runs, on arm64 NEON without
-- the dot product), compared with the twin too, so this CPU's run checks code it does not run itself
local NP
if built then
    local out, code = H.sh(("XDG_DATA_HOME=%s bash nnkern/build.sh --portable 2>&1"):format(q(base .. "/portable")))
    assert(code == 0, out)
    NP = assert(kernels.load({ kernels = "native", path = base .. "/portable/luamemo/native/nnkern.so" }))
end
-- the libraries the twin is compared with: { label, kernels }
local LIBS = {}
if N then LIBS = { { "", N }, { " (portable build)", NP } } end

-- seeded: the same numbers every run
local rnd, normal, irand = NT.random(20261211)
local function rnd32() return irand(65536) * 65536 + irand(65536) end   -- any 32 bits

local f32 = require("luamemo.native.floats").f32
local U = ffi.new("union { float f; uint32_t u; }")
local function from_bits(u) U.u = u; return U.f end
local NEG_ZERO = from_bits(0x80000000)   -- (never the literal -0.0: arm64's LuaJIT may read it as the integer 0)

-- A float buffer of n values (+ 8 spare) and a byte buffer of n bytes (+ 64 spare), each at an offset, zeroed. Each
-- ends where memory with no access begins (NT.fenced): a kernel — the library or the twin — that reads or writes past
-- a buffer faults at that access, in the section that did it. A section's buffers are unmapped when it ends.
local FENCE = NT.fenced()
local function floats(n, off) return FENCE.alloc((n + 8) * 4, "float *", off) end
local function bytes(n, off) return FENCE.alloc(n + 64, "uint8_t *", off) end
do
    local in_section = section
    section = function(name, fn, after)
        local mark = FENCE.mark()
        in_section(name, fn, after)
        FENCE.release(mark)
    end
end

local function same_bytes(a, b, n)
    for i = 0, n - 1 do if a[i] ~= b[i] then return false, i end end
    return true
end
local same_floats = NT.same_floats
local function is_nan(p, i) return ffi.cast("uint32_t *", p)[i] % 0x80000000 > 0x7f800000 end

-- a KV cache of a kind: K and V from nval values each at vals and vals + nval, into Kh and Vh (an F32 cache is the
-- values themselves) → Kc, Vc
local function store_cache(kv, vals, nval, Kh, Vh)
    if kv == "f32" then return vals, vals + nval end
    K.quant(kernels.KV[kv].k, vals, 1, nval, Kh); K.quant("f16", vals + nval, 1, nval, Vh)
    return Kh, Vh
end
-- where V holds position j of channel c, of `width` channels
local function v_index(j, c, width)
    local B = kernels.KV_BLOCK
    return (math.floor(j / B) * width + c) * B + j % B
end
-- a NaN with a payload (sign set, low bit set) as value `at` of halves or of floats
local function plant_nan(p, at, halves)
    if halves then ffi.cast("uint16_t *", p)[at] = 0xfe01 else ffi.cast("uint32_t *", p)[at] = 0xffc00001 end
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
    else return rnd() < 0.5 and normal() or NEG_ZERO end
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

-- every weight type a file may hold (tensor.TYPES), and every linear kernel kernels.lua lists (its nn_linear_*):
-- a section below checks both lists are exactly those, so a type added without its checks here fails
local WEIGHTS = { "f32", "f16", "bf16", "q8_0", "q5_0", "q4_0", "iq4_nl", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
                  "iq4_xs" }
local LINEARS = { "f32", "f16", "bf16", "f32x16", "f16x16", "bf16x16", "q8_0", "q5_0", "q4_0", "q4_0x8", "iq4_nl",
                  "iq4_nlx8", "q2_k", "q2_kx8", "q3_k", "q4_k", "q4_kx8", "q5_k", "q6_k", "q2_kt", "q3_kt", "q4_kt",
                  "q5_kt", "q6_kt", "iq4_xs", "iq4_xst" }
-- (d_out a multiple of 8; a K-quant batch's groups of four its gemm)
local REPACKED = { q2_kx8 = true, q4_kx8 = true, iq4_nlx8 = true, q4_0x8 = true }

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
        -- compiler protects the stack by default, as Ubuntu's does — on arm64 with __stack_chk_guard, the value it
        -- checks, which x86-64 keeps in the thread's own block; the thread pool's: pthreads, the clock its
        -- workers spin by, signals blocked in them, dladdr / dlopen to pin the library, the fork handler — glibc's
        -- pthread_atfork is __register_atfork)
        local allowed = { memset = true, memcpy = true, memmove = true, __cxa_finalize = true, __gmon_start__ = true,
                          __stack_chk_fail = true, __stack_chk_guard = true,
                          expf = true, cosf = true, sinf = true, powf = true, tanhf = true, fmaf = true,
                          clock_gettime = true, sigfillset = true, dladdr = true, dlopen = true,
                          -- (getauxval: arm64's CPU check, isa.h; __getauxval: libgcc's own, for its atomics there)
                          __register_atfork = true, getauxval = true, __getauxval = true }
        for name in out:gmatch("U%s+([%w_]+)") do
            if not (allowed[name] or name:match("^_ITM_") or name:match("^pthread_")) then extra[#extra + 1] = name end
        end
        check("its only library symbols are libm's expf / cosf / sinf / powf / tanhf (fmaf), memset / memcpy / "
            .. "memmove, the thread pool's (pthreads, clock_gettime, sigfillset, dladdr, dlopen), arm64's getauxval "
            .. "and the C runtime's own", #extra == 0, table.concat(extra, " "))
    end
    -- the same source under each compiler the build names, for this CPU and portable, with build.sh's -Werror: a
    -- helper that only one CPU's path calls, left defined everywhere, is an error in clang's build (macOS builds with
    -- clang; plan 7.4)
    for _, cc in ipairs({ "gcc", "clang" }) do
        if (H.sh("command -v " .. cc)) ~= "" then
            for _, opt in ipairs({ "", "--portable" }) do
                local out, code = H.sh(("CC=%s XDG_DATA_HOME=%s bash nnkern/build.sh %s"):format(cc,
                    q(base .. "/cc-" .. cc .. opt), opt))
                check(("%s builds it%s, warning-free"):format(cc, opt == "" and "" or " " .. opt), code == 0, out)
            end
        end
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
    local OWN = { nn_abi = true, nn_isa_built = true, nn_isa_cpu = true }   -- (a library's own: what it is, what runs it)
    for _, fn in ipairs(kernels.symbols()) do
        set[fn] = true
        if not OWN[fn] and type(pure[fn]) ~= "function" then missing[#missing + 1] = fn end
    end
    check("the list holds the conversions and dequantisations too (not only the matmuls and ops), and the instruction "
        .. "sets' two", set.nn_quant_q8_k and set.nn_dequant_q6_k and set.nn_linear_q6_kt and set.nn_gelu and set.nn_abi
            and set.nn_isa_built and set.nn_isa_cpu)
    check("the twin has every one but nn_abi, nn_isa_built and nn_isa_cpu (a library's own)", #missing == 0
        and pure.nn_abi == nil and pure.nn_isa_built == nil, table.concat(missing, " "))
    -- the header's numbers that kernels.lua copies (ffi.cdef has no preprocessor)
    local hdr = H.slurp("nnkern/nnkern.h") or ""
    local function define(name) return tonumber(hdr:match("#define " .. name .. " (%d+)")) end
    check("kernels.ABI, ATTN_SLOTS, ATTN_BLOCK and KV_BLOCK are nnkern.h's NN_ABI, NN_ATTN_SLOTS, NN_ATTN_BLOCK and "
        .. "NN_KV_BLOCK", define("NN_ABI") == kernels.ABI and define("NN_ATTN_SLOTS") == kernels.ATTN_SLOTS
            and define("NN_ATTN_BLOCK") == kernels.ATTN_BLOCK and define("NN_KV_BLOCK") == kernels.KV_BLOCK,
        ("%s %s %s %s"):format(define("NN_ABI"), define("NN_ATTN_SLOTS"), define("NN_ATTN_BLOCK"),
            define("NN_KV_BLOCK")))
    -- on arm64 every argument in a register: more than eight integers and pointers go on the stack, which is likely
    -- what broke nn_attention on macOS (nnkern.h); floats have eight registers of their own
    local protos, wide = 0, {}
    for fn, args in hdr:gsub("/%*.-%*/", ""):gmatch("(nn_[%w_]+)(%b());") do
        local ints, floats = 0, 0
        for a in args:sub(2, -2):gmatch("[^,]+") do
            if a:find("^%s*float%s+[%w_]+%s*$") then floats = floats + 1
            elseif not a:find("^%s*void%s*$") then ints = ints + 1 end
        end
        protos = protos + 1
        if ints > 8 or floats > 8 then wide[#wide + 1] = ("%s (%d, %d floats)"):format(fn, ints, floats) end
    end
    check("no exported function needs a stack argument on arm64 (at most 8 integers and pointers, 8 floats)",
        protos > 40 and #wide == 0, protos .. " prototypes; " .. table.concat(wide, ", "))
    local function squeeze(s) return (s or ""):gsub("%s+", " "):gsub("^ ", ""):gsub(" $", "") end
    local fields = squeeze(hdr:match("struct nn_attn {(.-)}"))
    check("kernels.ATTN_FIELDS is nnkern.h's struct nn_attn", fields ~= "" and fields == squeeze(kernels.ATTN_FIELDS), fields)
    -- the kinds of KV cache: each of kernels.KV's (and no other) as #define NN_KV_<NAME> <id>
    local kv_ok, n_kv, n_ids = true, 0, 0
    for name, id in hdr:gmatch("#define NN_KV_(%u+%d[%w_]*) (%d+)") do
        n_ids = n_ids + 1
        local t = kernels.KV[name:lower()]
        if not t or t.id ~= tonumber(id) then kv_ok = false end
    end
    for _ in pairs(kernels.KV) do n_kv = n_kv + 1 end
    check("kernels.KV's ids are nnkern.h's NN_KV_*", kv_ok and n_kv == n_ids and n_kv == 3, n_kv .. " " .. n_ids)
    -- NN_ISA_*: each of kernels.ISA's names (and no other) as #define NN_ISA_<NAME> 0x..u, the same bit
    local isa, n_hdr = true, 0
    for name, bits in hdr:gmatch("#define NN_ISA_([%w_]+) 0x(%x+)u") do
        n_hdr = n_hdr + 1
        if kernels.ISA[name:lower()] ~= tonumber(bits, 16) then isa = false end
    end
    local n_lua = 0
    for _ in pairs(kernels.ISA) do n_lua = n_lua + 1 end
    check("kernels.ISA is nnkern.h's NN_ISA_*, name for name and bit for bit, and ISA_ORDER lists each once",
        isa and n_hdr == n_lua and #kernels.ISA_ORDER == n_lua, ("%d in the header, %d in kernels.lua"):format(n_hdr, n_lua))
end)

-- ── the instruction sets (plan 7.5) ──────────────────────────────────────────────────────────────────────────────
-- A library compiled for instruction sets this CPU lacks would die of SIGILL at its first such instruction, and the
-- process with it. nnkern/build.sh builds for explicit sets (never -march=native: GFNI, AVX-512 VBMI … that another
-- CPU of the same level lacks), the library says what it needs (nn_isa_built) and what the CPU offers (nn_isa_cpu,
-- nnkern/isa.h), and kernels.load refuses the first when the second lacks any of it — before anything else is called.
section("instruction sets: a library needs what this CPU has, one for another CPU is refused, never run", function()
    local function set_of(names) local s = {}; for x in names:gmatch("[^,]+") do s[x] = true end; return s end
    local function subset(a, b) local sb = set_of(b); for x in a:gmatch("[^,]+") do if not sb[x] then return false end end; return true end
    check("kernels.isa_names: bits → names in order, an unknown bit by its value, none → \"\"",
        kernels.isa_names(0x07) == "v2,v3,v4" and kernels.isa_names(0x18) == "vnni512,avxvnni"
            and kernels.isa_names(0xe0) == "dotprod,fp16,i8mm" and kernels.isa_names(0x102) == "v3,0x100"
            and kernels.isa_names(0) == "")
    -- the logic, whatever this CPU: libraries of this ABI with every function, saying what they need and what the
    -- CPU has
    if have_cc then
        local function fake(name, built, cpu)
            local src = { ("int nn_abi(void) { return %d; }"):format(kernels.ABI),
                          ("unsigned nn_isa_built(void) { return %du; }"):format(built),
                          ("unsigned nn_isa_cpu(void) { return %du; }"):format(cpu) }
            for _, fn in ipairs(kernels.symbols()) do
                if fn ~= "nn_abi" and fn ~= "nn_isa_built" and fn ~= "nn_isa_cpu" then src[#src + 1] = ("void %s(void) {}"):format(fn) end
            end
            H.write_file(base .. "/" .. name .. ".c", table.concat(src, "\n") .. "\n")
            H.sh(("cc -shared -fPIC %s -o %s"):format(q(base .. "/" .. name .. ".c"), q(base .. "/" .. name .. ".so")))
            return base .. "/" .. name .. ".so"
        end
        for _, mode in ipairs({ "auto", "native" }) do
            local k, why = kernels.load({ kernels = mode, path = fake("isa_v4", 0x07, 0x03) })
            check(("%s: a library for v2,v3,v4 on a CPU with v2,v3: refused, naming v4, the crash it avoids and the "
                .. "rebuild"):format(mode), k == nil and (why or ""):find("does not have (v4)", 1, true)
                    and why:find("crash", 1, true) and why:find("nnkern/build.sh", 1, true), why)
        end
        local k, why = kernels.load({ path = fake("isa_unknown", 0x103, 0x1f) })
        check("a library needing a set no name has: refused, the bit named", k == nil
            and (why or ""):find("(0x100)", 1, true), why)
        local d, dwhy = kernels.load({ path = fake("isa_dotprod", 0x20, 0x00) })
        check("an arm64 library for dotprod on a CPU without it (a Cortex-A72's): refused, naming dotprod", d == nil
            and (dwhy or ""):find("(dotprod)", 1, true), dwhy)
        d, dwhy = kernels.load({ path = fake("isa_i8mm", 0xe0, 0x60) })
        check("an arm64 library for i8mm on a CPU with dotprod and fp16 only (a Neoverse-N1's): refused, naming i8mm",
            d == nil and (dwhy or ""):find("(i8mm)", 1, true), dwhy)
        local ok = kernels.load({ path = fake("isa_fits", 0x0d, 0x1f) })
        check("a library needing less than the CPU has: loaded, both sets reported", ok ~= nil
            and ok.isa_built == "v2,v4,vnni512" and ok.isa_cpu == "v2,v3,v4,vnni512,avxvnni")
    end
    if not built then io.write("[SKIP] no native library: the real builds are not checked\n") return end
    local x86, arm64 = jit.arch == "x64", jit.arch == "arm64"
    check("the native build needs only what this CPU offers (" .. N.isa_built .. " of " .. N.isa_cpu .. ")",
        subset(N.isa_built, N.isa_cpu))
    -- (a set the compiler does not know is left out with a line of build.sh's output naming it)
    local whole = true
    for x in N.isa_cpu:gmatch("[^,]+") do
        whole = whole and (set_of(N.isa_built)[x] or built_out:find("built without " .. x, 1, true) ~= nil)
    end
    check("… and is built for all of it (but what build.sh says the compiler lacks): build.sh's probe and nn_isa_cpu agree",
        whole, N.isa_built .. " / " .. N.isa_cpu .. ": " .. built_out)
    check("on x86-64 this CPU offers v2 at least, on arm64 its own sets only (else on " .. jit.arch .. ": nothing beyond "
        .. "the baseline)", x86 and set_of(N.isa_cpu).v2 or (arm64 and subset(N.isa_cpu, "dotprod,fp16,i8mm"))
            or (not x86 and not arm64 and N.isa_cpu == ""), N.isa_cpu)
    -- nn_isa_cpu against an answer it did not compute: Linux's /proc/cpuinfo flags (the kernel's own cpuid reading;
    -- it drops AVX / AVX-512 when it does not save their registers) — a wrong cpuid bit shows here in either
    -- direction, including the dangerous one, a set claimed that the CPU lacks
    if x86 and jit.os == "Linux" then
        local flags = (H.slurp("/proc/cpuinfo") or ""):match("\nflags%s*:%s*([^\n]*)") or ""
        local f = {}
        for x in flags:gmatch("%S+") do f[x] = true end
        local function all(list) for x in list:gmatch("%S+") do if not f[x] then return false end end return true end
        local want = {}
        want[1] = all("pni ssse3 sse4_1 sse4_2 popcnt cx16 lahf_lm") and "v2" or nil
        want[2] = want[1] and all("avx avx2 bmi1 bmi2 f16c fma abm movbe xsave") and "v3" or nil
        want[3] = want[2] and all("avx512f avx512bw avx512cd avx512dq avx512vl") and "v4" or nil
        want[4] = want[3] and f.avx512_vnni and "vnni512" or nil
        want[5] = want[2] and f.avx_vnni and "avxvnni" or nil
        local list = {}
        for i = 1, 5 do if want[i] then list[#list + 1] = want[i] end end
        check("nn_isa_cpu is what Linux's /proc/cpuinfo flags say (" .. table.concat(list, ",") .. ")",
            flags ~= "" and N.isa_cpu == table.concat(list, ","), N.isa_cpu)
    end
    -- (arm64 Linux: the kernel's Features line — asimddp the dot product, fphp and asimdhp half arithmetic, i8mm the
    -- integer matrix products: the same HWCAP bits, read another way)
    if arm64 and jit.os == "Linux" then
        local feats = (H.slurp("/proc/cpuinfo") or ""):match("\nFeatures%s*:%s*([^\n]*)") or ""
        local function has(x) return (" " .. feats .. " "):find(" " .. x .. " ", 1, true) ~= nil end
        local list = {}
        if has("asimddp") then list[#list + 1] = "dotprod" end
        if has("fphp") and has("asimdhp") then list[#list + 1] = "fp16" end
        if has("i8mm") then list[#list + 1] = "i8mm" end
        check("nn_isa_cpu is what Linux's /proc/cpuinfo Features say (" .. table.concat(list, ",") .. ")",
            feats ~= "" and N.isa_cpu == table.concat(list, ","), N.isa_cpu)
    end
    -- (arm64 macOS: the sysctl command's answers; isa.h guesses for a name the system does not know, so a misspelt one
    -- would say nothing — it must be known here, and be written in isa.h as here)
    if arm64 and jit.os == "OSX" then
        local isa_h, list, unknown = H.slurp("nnkern/isa.h") or "", {}, {}
        for _, x in ipairs({ { "FEAT_DotProd", "dotprod" }, { "FEAT_FP16", "fp16" }, { "FEAT_I8MM", "i8mm" } }) do
            local name = "hw.optional.arm." .. x[1]
            local out, code = H.sh("sysctl -n " .. name .. " 2>&1")
            if code ~= 0 or not out:match("^%s*[01]%s*$") or not isa_h:find('nn_isa_sysctl("' .. name .. '"', 1, true) then
                unknown[#unknown + 1] = name .. ": " .. out
            elseif out:find("1", 1, true) then list[#list + 1] = x[2] end
        end
        check("nn_isa_cpu is what macOS's sysctl says (" .. table.concat(list, ",") .. "), every name known",
            #unknown == 0 and N.isa_cpu == table.concat(list, ","), N.isa_cpu .. "; " .. table.concat(unknown, "; "))
    end
    check("the portable build needs nothing", NP.isa_built == "", NP.isa_built)
    -- a real library for a set this CPU lacks — on CI's AVX2 machines a v4 one (real AVX-512 code loaded there and
    -- refused, the process alive), here (AVX-512 without AVX-VNNI) a v3 + AVX-VNNI one; on an arm64 CPU without the
    -- dot product, half arithmetic or the matrix products one for the first of them it lacks
    if x86 or arm64 then
        local cpu, pick = set_of(N.isa_cpu), nil
        local lists = x86 and { "v2", "v2,v3", "v2,v3,v4", "v2,v3,v4,vnni512", "v2,v3,avxvnni" }
            or { "dotprod", "dotprod,fp16", "dotprod,fp16,i8mm" }
        for _, list in ipairs(lists) do
            local last = list:match("([^,]+)$")
            if not cpu[last] and pick == nil then
                local dir = base .. "/isa-" .. last
                local out, code = H.sh(("XDG_DATA_HOME=%s bash nnkern/build.sh --isa %s 2>&1"):format(q(dir), list))
                if code == 0 then pick = { list = list, last = last, path = dir .. "/luamemo/native/nnkern.so" }
                else io.write(("[INFO] --isa %s not buildable here: %s\n"):format(list, out)) end
            end
        end
        if pick then
            for _, mode in ipairs({ "auto", "native" }) do
                local k, why = kernels.load({ kernels = mode, path = pick.path })
                check(("%s: a real library built for %s, which this CPU lacks: refused, naming %s, the process alive")
                    :format(mode, pick.list, pick.last), k == nil and (why or ""):find("(" .. pick.last, 1, true)
                        and why:find("nnkern/build.sh", 1, true), why)
            end
        else
            io.write("[INFO] this CPU has every set build.sh knows: no real library for another CPU to refuse\n")
        end
    end
    -- build.sh's choices: an explicit list in order, its flags, no -march=native ever
    local function sh(args) return H.sh(("XDG_DATA_HOME=%s bash nnkern/build.sh %s 2>&1"):format(q(base .. "/bs"), args)) end
    local f, fcode = sh("--flags")
    local flags_ok = fcode == 0 and not f:find("-march=native", 1, true)
    if x86 then flags_ok = flags_ok and not f:find("-march", 1, true) and f:find("-mtune=native", 1, true) ~= nil end
    if arm64 then
        -- (--flags' own output: with a compiler that lacks a set, build.sh's line about it comes first)
        flags_ok = flags_ok and f:match("[^\n]*$") == "-march=armv8-a" .. N.isa_built:gsub("[^,]+", "+%0"):gsub(",", "")
    end
    check("build.sh --flags: this CPU's sets as explicit flags, never -march=native (x86-64: no -march at all, "
        .. "-mtune=native; arm64: one -march=armv8-a with +<set> for each the build has)", flags_ok, f)
    local p = sh("--flags --portable")
    check("build.sh --flags --portable: none (arm64: -march=armv8-a, Armv8.0 even where the compiler's default is more, "
        .. "as Apple's)", p == (arm64 and "-march=armv8-a" or ""), p)
    -- --cflags: the one list every compile of nnkern.c takes (the build, kern_check, pool_check, arch_check): -O3, the
    -- target flags, and what makes the bits ggml's and the build clean
    for _, pick in ipairs({ { "", f }, { " --portable", p } }) do
        local cf, cc = sh("--cflags" .. pick[1])
        local cf_ok = cc == 0 and cf:sub(1, 4) == "-O3 " and cf:find(pick[2], 1, true) ~= nil
        for _, need in ipairs({ "-ffp-contract=off", "-fno-builtin-sinf", "-fno-builtin-cosf", "-pthread", "-Werror" }) do
            cf_ok = cf_ok and (" " .. cf .. " "):find(" " .. need .. " ", 1, true) ~= nil
        end
        check("build.sh --cflags" .. pick[1] .. ": -O3, the target flags --flags prints, -ffp-contract=off, sinf and cosf "
            .. "kept apart, -Werror", cf_ok, cf)
    end
    if x86 then
        local v3 = sh("--flags --isa v2,v3")
        check("--isa v2,v3: AVX2, FMA, F16C, no AVX-512", v3:find("-mavx2", 1, true) and v3:find("-mfma", 1, true)
            and v3:find("-mf16c", 1, true) and not v3:find("avx512", 1, true), v3)
        local o, c = sh("--isa v2,v4")
        check("--isa v2,v4: refused, v4 needs v3", c == 2 and o:find("v4 needs v3", 1, true), o)
        o, c = sh("--isa v2,v3,avxvnni,vnni512")
        check("--isa …,vnni512 without v4: refused", c == 2 and o:find("vnni512 needs v4", 1, true), o)
        o, c = sh("--isa dotprod")
        check("--isa dotprod on x86-64: refused (an arm64 set)", c == 2 and o:find("arm64", 1, true), o)
    else
        local o, c = sh("--isa v2")
        check("--isa v2 on " .. jit.arch .. ": refused (an x86-64 set)", c == 2 and o:find("x86-64", 1, true), o)
    end
    if arm64 then
        local d = sh("--flags --isa dotprod,fp16")
        check("--isa dotprod,fp16: -march=armv8-a+dotprod+fp16, one -march", d == "-march=armv8-a+dotprod+fp16", d)
    end
    local o, c = sh("--isa sse9")
    check("--isa with an unknown set: refused", c == 2 and o:find("unknown instruction set sse9", 1, true), o)
    -- what runs before the answer — nn_abi, nn_isa_built, nn_isa_cpu, the pool's destructor — is plain x86-64 in the
    -- native build: no VEX / EVEX instruction, no ymm / zmm / mask register, no BMI / LZCNT / POPCNT / MOVBE / SSSE3 /
    -- SSE4 one (objdump: binutils comes with the compiler on Linux); on arm64, no SDOT / UDOT, no SMMLA
    -- and its kin, no arithmetic on a register of halves (what the sets a build adds bring)
    local BEFORE = { nn_abi = true, nn_isa_built = true, nn_isa_cpu = true, pool_unload = true, pool_stop = true }
    local BEYOND = { andn = 1, bextr = 1, blsi = 1, blsmsk = 1, blsr = 1, bzhi = 1, lzcnt = 1, tzcnt = 1, mulx = 1,
        pdep = 1, pext = 1, rorx = 1, sarx = 1, shlx = 1, shrx = 1, movbe = 1, popcnt = 1, pshufb = 1, ptest = 1,
        pmulld = 1, crc32 = 1 }
    local function is_bad(op, line)
        if arm64 then
            return op:match("^[su]?[su]dot$") or op:match("mmla$") or op:match("^f") and line:find("%.[48]h") ~= nil
                and not op:match("^fcvt[ln]")   -- (fcvtl / fcvtn, halves to floats and back, are Armv8.0's)
        end
        return op:match("^v") or line:find("%%[yz]mm") or line:find("%%k[0-7]") or BEYOND[op]
    end
    local objdump = H.sh("command -v objdump") ~= ""
    if jit.os == "Linux" and (x86 or arm64 and objdump) then
        local dis = objdump and H.sh("objdump -d --no-show-raw-insn " .. q(lib_path)) or ""
        local fns, bad, fn = {}, {}, nil
        for line in (dis .. "\n"):gmatch("([^\n]*)\n") do
            local name = line:match("^%x+ <([%w_.]+)>:$")
            if name then
                fn = name:match("^([%w_]+)")
                if BEFORE[fn] then fns[fn] = true else fn = nil end
            elseif fn then
                local op = line:match("^%s+%x+:%s+(%S+)")
                if op and is_bad(op, line) then bad[#bad + 1] = fn .. ": " .. line:gsub("^%s+", "") end
            end
        end
        check("objdump shows nn_abi, nn_isa_built, nn_isa_cpu and the pool's destructor", fns.nn_abi and fns.nn_isa_built
            and fns.nn_isa_cpu and fns.pool_unload, not objdump and "no objdump" or nil)
        check("… and none of them holds an instruction beyond the architecture's baseline (they run before the check)",
            #bad == 0, table.concat(bad, " | "))
    end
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
    check("an unknown weight type", err(K.linear, "q4_1", w, 1, 32, w, 1, nil, out):find("q4_1", 1, true) ~= nil)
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
    check("q4_kx8 and q2_kx8 need a multiple of 8 weight rows", err(K.linear, "q4_kx8", w, 1, 256, w, 4, nil, out)
        :find("multiple of 8", 1, true) ~= nil and err(K.linear, "q2_kx8", w, 1, 256, w, 12, nil, out)
        :find("q2_kx8 needs a multiple of 8", 1, true) ~= nil)
    check("rms_norm: a negative row count, no values, a negative or infinite epsilon",
        err(K.rms_norm, x, -1, 4, 1e-5, x, out) ~= "" and err(K.rms_norm, x, 1, 0, 1e-5, x, out) ~= ""
            and err(K.rms_norm, x, 1, 4, -1, x, out) ~= "" and err(K.rms_norm, x, 1, 4, math.huge, x, out) ~= ""
            and err(K.rms_norm, x, 0, 4, 1e-5, x, out) == "")
    check("rope_cache: an odd or zero dimension count, a base ≤ 0, a negative position, positions past 2^31",
        err(K.rope_cache, 0, 1, 10000, 3, out) ~= "" and err(K.rope_cache, 0, 1, 10000, 0, out) ~= ""
            and err(K.rope_cache, 0, 1, 0, 4, out) ~= "" and err(K.rope_cache, -1, 1, 10000, 4, out) ~= ""
            and err(K.rope_cache, 2 ^ 31 - 2, 2, 10000, 4, out) ~= "" and err(K.rope_cache, 0, -1, 10000, 4, out) ~= "")
    check("rope_norm: an odd head size, a negative row count", err(K.rope_norm, x, 1, 1, 3, out) ~= ""
        and err(K.rope_norm, x, -1, 1, 4, out) ~= "")
    check("softmax: no scores, a padded length below the count, a NaN scale", err(K.softmax, x, 0, 4, 1) ~= ""
        and err(K.softmax, x, 5, 4, 1) ~= "" and err(K.softmax, x, 2, 4, 0 / 0) ~= "")
    check("swiglu: a nil pointer, a fractional row count", err(K.swiglu, x, nil, 1, 4, out) ~= ""
        and err(K.swiglu, x, x, 1.5, 4, out) ~= "")
    check("add: a nil pointer, a negative count", err(K.add, x, nil, 4) ~= "" and err(K.add, x, x, -1) ~= "")
    check("fwht: a size that is no power of 2, a width it does not divide, a negative row count, a nil pointer",
        err(K.fwht, x, 1, 12, 6) ~= "" and err(K.fwht, x, 1, 12, 8) ~= "" and err(K.fwht, x, 1, 8, 0) ~= ""
            and err(K.fwht, x, -1, 8, 8) ~= "" and err(K.fwht, nil, 1, 8, 8) ~= "" and err(K.fwht, x, 2, 16, 8) == "")
    -- (a cache's sizes, by hand: 300 positions are two blocks of 256, so 512; 2 kv heads of 64 values: 65,536 values)
    local function sizes(...) return table.concat({ kernels.kv_bytes(...) }, " ") end
    check("kv_bytes: K's and V's bytes for 300 positions of 2 heads of 64: f32 4 a value, f16 2, q8_0 K 34 a 32 and "
        .. "V 2", sizes("f32", 300, 2, 64) == "262144 262144" and sizes("f16", 300, 2, 64) == "131072 131072"
            and sizes("q8_0", 300, 2, 64) == "69632 131072", sizes("q8_0", 300, 2, 64))
    local none, nwhy = kernels.kv_bytes("q4_0", 300, 2, 64)
    local odd, owhy = kernels.kv_bytes("q8_0", 300, 2, 48)
    check("kv_bytes: an unknown kind, a head Q8_0's blocks do not fit", none == nil and nwhy:find("q4_0", 1, true)
        and odd == nil and owhy:find("multiple of 32", 1, true) ~= nil, tostring(nwhy) .. " / " .. tostring(owhy))
    -- (llama.cpp's rule, llama-kv-cache.cpp: only a quantised K, heads of a multiple of 64, the largest power of 2)
    check("kv_rot: q8_0's heads of 64, 128, 192, 256, 320 and 384 → 64, 128, 64, 256, 64, 128; 32 and 96 none; f16 "
        .. "and f32 none", kernels.kv_rot("q8_0", 64) == 64 and kernels.kv_rot("q8_0", 128) == 128
            and kernels.kv_rot("q8_0", 192) == 64 and kernels.kv_rot("q8_0", 256) == 256
            and kernels.kv_rot("q8_0", 320) == 64 and kernels.kv_rot("q8_0", 384) == 128
            and kernels.kv_rot("q8_0", 32) == nil and kernels.kv_rot("q8_0", 96) == nil
            and kernels.kv_rot("f16", 64) == nil and kernels.kv_rot("f32", 64) == nil)
    -- (attention: kv, causal, Q, n, nh, group, hd, Kc, Vc, ctx, npos, npad, scale, S, kq, kp, A; a cache of 8
    -- positions, 2 kv heads of 4: x's 64 floats hold K, position by position; V is in whole blocks of KV_BLOCK
    -- positions, its own buffer of kernels.kv_bytes — a call that passes the checks runs, and reads and writes what the
    -- sizes say)
    local S8, A8 = floats(kernels.attn_scratch(8, 4)), floats(8)
    local V8 = floats(kernels.kv_bytes("f32", 8, 2, 4) / 4)
    check("attention: a K of q8_0 with heads of 4 is refused, naming the block", err(K.attention, "q8_0", true, x, 1, 2,
        1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out):find("multiple of 32", 1, true) ~= nil)
    check("attention: an unknown cache type, a causal flag not a boolean, no rows, more rows than positions, heads not "
        .. "a multiple of the group, a padded length past the cache or below the positions, no position, a NaN scale, "
        .. "no scratch; causal and not both run",
        err(K.attention, "q4_0", true, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out):find("q4_0", 1, true) ~= nil
            and err(K.attention, "f32", 1, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out):find("causal", 1, true)
                ~= nil
            and err(K.attention, "f32", nil, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 0, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 3, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 1, 3, 2, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 1, 2, 1, 4, x, V8, 8, 2, 9, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 1, 2, 1, 4, x, V8, 8, 5, 4, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 1, 2, 1, 4, x, V8, 8, 0, 4, 1, S8, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 0 / 0, S8, nil, nil, out) ~= ""
            and err(K.attention, "f16", true, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 1, nil, nil, nil, out) ~= ""
            and err(K.attention, "f32", true, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, A8) == ""
            and err(K.attention, "f32", false, x, 1, 2, 1, 4, x, V8, 8, 2, 4, 1, S8, nil, nil, A8) == "")
    -- (store_v: kv, x, rows, width, Vc, pos, ctx; a V of 8 positions of 4 channels, kernels.kv_bytes)
    local V4 = floats(kernels.kv_bytes("f32", 8, 1, 4) / 4)
    check("store_v: an unknown type, positions past the cache, a negative position, no cache, a nil pointer",
        err(K.store_v, "q4_0", x, 2, 4, V4, 0, 8):find("q4_0", 1, true) ~= nil
            and err(K.store_v, "f32", x, 9, 4, V4, 0, 8) ~= "" and err(K.store_v, "f32", x, 2, 4, V4, 7, 8) ~= ""
            and err(K.store_v, "f32", x, 2, 4, V4, -1, 8) ~= "" and err(K.store_v, "f32", x, 2, 4, V4, 0, 0) ~= ""
            and err(K.store_v, "f16", nil, 2, 4, V4, 0, 8) ~= "" and err(K.store_v, "f32", x, 2, 4, nil, 0, 8) ~= ""
            and err(K.store_v, "f32", x, 2, 4, V4, 6, 8) == "")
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
        { 3 * 2 ^ -25, 0x0002 }, { 1 + 2 ^ -11, 0x3c00 }, { 1 + 3 * 2 ^ -11, 0x3c02 }, { NEG_ZERO, 0x8000 },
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
    -- f16f / bf16f (a batch's input): the half's value as a float, a NaN the one NaN (0x7fc00000)
    local h, o = floats(4), floats(4)
    local ob = ffi.cast("uint32_t *", o)
    h[0], h[1], h[2], h[3] = 1 + 2 ^ -11, 65520, 0 / 0, from_bits(0x3f818000)
    K.quant("f16f", h, 1, 4, o)
    check("f16f: 1 + 2^-11 → 1 (ties to even), 65520 → inf, NaN → 0x7fc00000, as floats",
        o[0] == 1 and o[1] == math.huge and ob[2] == 0x7fc00000 and o[3] == pure.f16_to_f32(pure.f32_to_f16(h[3])))
    K.quant("bf16f", h, 1, 4, o)
    check("bf16f: 0x3f818000 → 0x3f820000 (ties to even), NaN → 0x7fc00000, as floats",
        ob[3] == 0x3f820000 and ob[2] == 0x7fc00000 and o[0] == 1)
    if not N then return end
    -- the twin against the library on random bit patterns of every kind (written as bits: a NaN with payload bits
    -- must never be read as a float into Lua — see the section on payloads below)
    local M = 200000
    local x = floats(M)
    local xb = ffi.cast("uint32_t *", x)
    for i = 0, M - 1 do xb[i] = rnd32() end
    for i = 0, #cases - 1 do x[i] = f32(cases[i + 1][1]) end
    for _, lib in ipairs(LIBS) do
        for _, vt in ipairs({ "f16", "bf16", "f16f", "bf16f" }) do
            local nb = kernels.row_bytes(vt, M)
            local a, b = bytes(nb), bytes(nb)
            K.quant(vt, x, 1, M, a); lib[2].quant(vt, x, 1, M, b)
            local ok, at = same_bytes(a, b, nb)
            check(("%s: %d random floats, the twin's bytes are the library's%s"):format(vt, M, lib[1]), ok, at)
        end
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
    x2[50] = 10                                             -- +10 before -10: the first of the largest gives the sign
    K.quant("q8_k", x2, 1, 256, o2)
    U.u = o2[0] + o2[1] * 256 + o2[2] * 65536 + o2[3] * 16777216
    check("Q8_K: +amax and −amax in one block: the first one's sign (iscale = -127/10)",
        U.f == f32(1 / f32(-12.7)) and q8[50] == -127 and q8[200] == 127, ("%g %d %d"):format(U.f, q8[50], q8[200]))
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
    for _, lib in ipairs(LIBS) do
        local label, L = lib[1], lib[2]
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
                        K.quant(vt, x, rows, n, a); L.quant(vt, x, rows, n, b)
                        blocks = blocks + rows * nb
                        if not same_bytes(a, b, rb) then bad = bad + 1 end
                    end
                end
            end
            check(("%s: %d blocks of %d shapes (NaN and infinity among them), byte offsets 0–31%s"):format(vt, blocks,
                #SHAPES, label), bad == 0, bad)
        end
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
    -- Q5_K: Q4_K's d, dmin, scales and nibbles (at byte 48), plus 16 where qh[i % 32]'s bit floor(e / 32) is set:
    -- element 0 (bit 0 of qh[0]) 7 + 16 = 23 → 2·23 − 0.5·3 = 44.5; element 33 (bit 1 of qh[1]) high nibble 0 + 16
    -- → 2·16 − 0.5·3 = 30.5 (group 1: scale 2, min 3 as group 0's bytes say); element 1: 0 → −1.5
    for i = 0, 175 do p[i] = 0 end
    p[0], p[1], p[2], p[3] = 0x00, 0x3c, 0x00, 0x38
    p[4], p[5], p[8], p[9] = 2, 2, 3, 3
    p[16], p[17] = 0x01, 0x02                              -- qh[0] bit 0, qh[1] bit 1
    p[48] = 0x07                                           -- element 0: low nibble 7
    K.dequant("q5_k", p, 256, y)
    check("Q5_K: Q4_K's values plus the 5th bit from qh", y[0] == 44.5 and y[33] == 30.5 and y[1] == -1.5
        and y[32] == -1.5, ("%g %g %g %g"):format(y[0], y[33], y[1], y[32]))
    -- Q3_K: d = 0.5. Element 0: qs[0] bits 0-1 = 3, hmask[0] bit 0 set → 3; scale 0 = 40 − 32 = 8 → 12. Element 33
    -- (run 1, l 1): qs[1] bits 2-3 = 2, hmask[1] bit 1 clear → −2; scale 2: byte 2's low nibble 5 | byte 10's bits 0-1
    -- (2) << 4 = 37 → 5 → −5. Element 200 (half 1, run 2, l 8): qs[32 + 8] bits 4-5 = 1, hmask[8] bit 6 set → 1;
    -- scale 12: byte 4's high nibble 0xA | byte 8's bits 6-7 (1) << 4 = 26 → −6 → −3. Element 1: 0 − 4 = −4 · 8 · 0.5.
    for i = 0, 109 do p[i] = 0 end
    p[108], p[109] = 0x00, 0x38
    p[0], p[8] = 0x01, 0x40                                -- hmask: element 0's bit 0, element 200's bit 6
    p[32], p[33], p[72] = 0x03, 0x08, 0x10                 -- qs: element 0 = 3, element 33 = 2, element 200 = 1
    p[96], p[96 + 2], p[96 + 4] = 0x08, 0x05, 0xA0         -- scales' low nibbles: 0 → 8, 2 → 5, 12 → 0xA
    p[96 + 8], p[96 + 10] = 0x42, 0x02                     -- high bits: scale 0 → 2 (40), 12 → 1 (26); scale 2 → 2 (37)
    K.dequant("q3_k", p, 256, y)
    check("Q3_K: 2 bits, −4 unless hmask's bit, a scale per 16 of 6 bits − 32", y[0] == 12 and y[33] == -5
        and y[200] == -3 and y[1] == -16, ("%g %g %g %g"):format(y[0], y[33], y[200], y[1]))
    -- Q2_K: d = 0.5, dmin = 0.25; scale byte g: low nibble the scale, high the min. Element 0: qs[0] bits 0-1 = 2,
    -- group 0 (byte 0x23: scale 3, min 2) → 0.5·3·2 − 0.25·2 = 2.5. Element 32 (run 1: qs[0] bits 2-3 = 0), group 2
    -- (0x41: scale 1, min 4) → −1. Element 128 (half 1: qs[32] bits 0-1 = 3), group 8 (0x15) → 0.5·5·3 − 0.25 = 7.25.
    -- Element 1: 0 − 0.25·2.
    for i = 0, 83 do p[i] = 0 end
    p[80], p[81], p[82], p[83] = 0x00, 0x38, 0x00, 0x34
    p[0], p[2], p[8] = 0x23, 0x41, 0x15
    p[16], p[48] = 0x02, 0x03
    K.dequant("q2_k", p, 256, y)
    check("Q2_K: 2 bits, d·scale·q − dmin·min per 16", y[0] == 2.5 and y[32] == -1 and y[128] == 7.25 and y[1] == -0.5,
        ("%g %g %g %g"):format(y[0], y[32], y[128], y[1]))
    -- IQ4_XS: d = 0.5; group g's scale ls − 32, ls = scales_l[g / 2]'s nibble g % 2 | scales_h's bits 2g << 4; the
    -- codes through the 16 levels (−127 … 113). Group 0: 8 | 2 << 4 = 40 → 8; element 0 the low nibble of qs[0] (15
    -- → 113) → 452, element 16 its high nibble (3 → −65) → −260, element 1 qs[1]'s low (0 → −127) → −508. Group 1: 1
    -- | 1 << 4 = 17 → −15; element 32 qs[16]'s low nibble (0 → −127) → 952.5. Group 7: 7 | 3 << 4 = 55 → 23;
    -- element 255 qs[127]'s high nibble (8 → 1) → 11.5.
    for i = 0, 135 do p[i] = 0 end
    p[0], p[1], p[2], p[3] = 0x00, 0x38, 0x06, 0xC0        -- d; scales_h bits 0-1 = 2, 2-3 = 1, 14-15 = 3
    p[4], p[7] = 0x18, 0x70                                 -- scales_l: group 0 → 8, 1 → 1, 7 → 7
    p[8], p[8 + 127] = 0x3F, 0x80                           -- qs[0], qs[127]
    K.dequant("iq4_xs", p, 256, y)
    check("IQ4_XS: the 16 levels, a scale per 32 of 6 bits − 32", y[0] == 452 and y[16] == -260 and y[1] == -508
        and y[32] == 952.5 and y[255] == 11.5, ("%g %g %g %g %g"):format(y[0], y[16], y[1], y[32], y[255]))
    -- IQ4_NL: d = 0.5; value j < 16 qs[j]'s low nibble, value 16 + j its high one. qs[0] = 0x3F: element 0 15 → 113
    -- → 56.5, element 16 3 → −65 → −32.5; qs[15] = 0x80: element 15 0 → −127 → −63.5, element 31 8 → 1 → 0.5.
    for i = 0, 17 do p[i] = 0 end
    p[0], p[1], p[2], p[17] = 0x00, 0x38, 0x3F, 0x80
    K.dequant("iq4_nl", p, 32, y)
    check("IQ4_NL: d times the 16 levels", y[0] == 56.5 and y[16] == -32.5 and y[15] == -63.5 and y[31] == 0.5,
        ("%g %g %g %g"):format(y[0], y[16], y[15], y[31]))
    -- Q4_0: the same bytes, nibble − 8: element 0 15 → 7 → 3.5, element 16 3 → −5 → −2.5, element 15 0 → −8 → −4,
    -- element 31 8 → 0
    K.dequant("q4_0", p, 32, y)
    check("Q4_0: d times (nibble − 8)", y[0] == 3.5 and y[16] == -2.5 and y[15] == -4 and y[31] == 0,
        ("%g %g %g %g"):format(y[0], y[16], y[15], y[31]))
end)

section("dequantisation: the twin's floats are the library's, bit for bit", function()
    if not N then io.write("[SKIP] no native library to compare with\n") return end
    for wi = 2, #WEIGHTS do   -- (WEIGHTS[1] is f32: read as it is, no conversion)
        local wt = WEIGHTS[wi]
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

-- a matmul's input (converted by the twin), weights and bias → X, W, bias
local function linear_case(wt, rows, d_in, d_out, off, shape, with_bias)
    -- (a batch type's weights are its base type's: f32x16 → f32, q6_kt → q6_k)
    local vt, wbase = kernels.VEC[wt], (wt:gsub("x16$", ""):gsub("^(q%d_k)t$", "%1"))
    local foff = wbase == "f32" and off / 4 or 0            -- (float data: 4-byte aligned, the caller's duty)
    local x = floats(rows * d_in, foff)
    fill(x, rows * d_in, shape)
    -- (f16f / bf16f, a batch's input: floats, so 4-byte aligned too)
    local X = vt and bytes(kernels.row_bytes(vt, d_in) * rows, vt:find("f$") and off - off % 4 or off) or x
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
    return X, W, bias
end

-- one linear on random data with the twin and a library L → the outputs that differ in any bit, the NaN outputs
local function compare(L, wt, rows, d_in, d_out, off, shape, with_bias)
    local X, W, bias = linear_case(wt, rows, d_in, d_out, off, shape, with_bias)
    local a, b = floats(rows * d_out), floats(rows * d_out)
    K.linear(wt, X, rows, d_in, W, d_out, bias, a)
    L.linear(wt, X, rows, d_in, W, d_out, bias, b)
    local differ, nan = 0, 0
    local ua, ub = ffi.cast("uint32_t *", a), ffi.cast("uint32_t *", b)
    for i = 0, rows * d_out - 1 do
        if ua[i] ~= ub[i] then differ = differ + 1 end
        if a[i] ~= a[i] then nan = nan + 1 end
    end
    return differ, nan, rows * d_out
end

-- A type added to kernels.lua or tensor.lua without its checks here fails this, not silently untested (plan 7.10).
section("the type lists this file checks are every type kernels.lua and tensor.lua name", function()
    local function sorted(t) local c = {}; for i, v in ipairs(t) do c[i] = v end; table.sort(c); return table.concat(c, " ") end
    local lin, deq = {}, {}
    for _, fn in ipairs(kernels.symbols()) do
        local t = fn:match("^nn_linear_(.+)$")
        if t then lin[#lin + 1] = t end
        t = fn:match("^nn_dequant_(.+)$")
        if t then deq[#deq + 1] = t end
    end
    check("LINEARS = every nn_linear_* kernels.lua lists", sorted(LINEARS) == sorted(lin), sorted(lin))
    -- and the C checks' one table (arch_check.c, pool_check.c), each entry with its own kernel
    local listed, own = {}, true
    for name, fn in (H.slurp("eval/nn/lin_types.h") or ""):gmatch('{ "([%w_]+)", "[%w_]+", "[%w_]+", nn_linear_([%w_]+),') do
        listed[#listed + 1] = name
        own = own and name == fn
    end
    check("eval/nn/lin_types.h lists every nn_linear_*, each name with its own kernel", own and sorted(listed) == sorted(lin),
        sorted(listed))
    local files = {}
    for _, kt in pairs(tensor.TYPES) do files[#files + 1] = kt end
    check("WEIGHTS = every weight type tensor.TYPES reads", sorted(WEIGHTS) == sorted(files), sorted(files))
    local wq = {}
    for _, wt in ipairs(WEIGHTS) do if kernels.VEC[wt] ~= nil and wt ~= "f16" and wt ~= "bf16" then wq[#wq + 1] = wt end end
    local dq = {}
    for _, t in ipairs(deq) do if t ~= "f16" and t ~= "bf16" then dq[#dq + 1] = t end end
    check("every quantised weight type has a dequantisation", sorted(wq) == sorted(dq), sorted(dq))
end)

section("linear: the twin and the library agree bit for bit, every length, shape, offset", function()
    if not N then io.write("[SKIP] no native library to compare with\n") return end
    for _, lib in ipairs(LIBS) do
        local label, L = lib[1], lib[2]
        for _, wt in ipairs(LINEARS) do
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
                    -- (q2_kx8 / q4_kx8: rows 1–9, so a batch's groups of four take the gemm and the rest the gemv)
                    local rows = REPACKED[wt] and 1 + c % 9 or 1 + c % 5
                    local d_out = REPACKED[wt] and 8 or 1 + (c * 3) % 5
                    local off = wt == "f32" and 4 * (c % 8) or (7 * c) % 32
                    local d, _, v = compare(L, wt, rows, n, d_out, off, shape, c % 2 == 0)
                    differ, runs, values = differ + d, runs + 1, values + v
                end
            end
            check(("%s: %d runs (%d values), lengths %s, every shape, rows %s, outputs %s, offsets 0–31%s"):format(wt,
                runs, values, bl == 1 and "0–70 and 200" or ("0–" .. lengths[#lengths]),
                REPACKED[wt] and "1–9" or "1–5", REPACKED[wt] and "8" or "1–5", label),
                differ == 0, differ)
        end
        -- (an input row of more than 8,192 values, or 256 blocks of 32, is not converted once on the stack: each dot
        -- reads it itself — the other path, the same floats; Q8_0 / Q5_0's one-row step takes such a row in the tiles)
        for _, wt in ipairs({ "f16", "bf16", "q8_0", "q5_0" }) do
            local differ = 0
            for si = 1, 2 do differ = differ + (compare(L, wt, si, 8448, 3, 4 * si, SHAPES[si], si == 2)) end
            check(("%s: rows of 8,448 values (past the stack buffer), 1 and 2 rows%s"):format(wt, label), differ == 0, differ)
        end
        -- (the repacked gemv takes 8 weight rows a chunk of 16 blocks at a time: rows of 17 and 33 blocks cross a chunk)
        for _, wt in ipairs({ "q2_kx8", "q4_kx8" }) do
            local differ = 0
            for si, nb in ipairs({ 17, 33 }) do
                differ = differ + (compare(L, wt, si, nb * 256, 16, 4 * si, SHAPES[si], si == 2))
            end
            check(wt .. ": gemv rows of 17 and 33 blocks (past a chunk of 16), 2 shapes" .. label, differ == 0, differ)
        end
        -- (IQ4_NL's and Q4_0's, a chunk of 32 blocks of 32)
        for _, wt in ipairs({ "iq4_nlx8", "q4_0x8" }) do
            local dnl = 0
            for si, nb in ipairs({ 33, 65 }) do
                dnl = dnl + (compare(L, wt, si, nb * 32, 16, 4 * si, SHAPES[si], si == 2))
            end
            check(wt .. ": gemv rows of 33 and 65 blocks (past a chunk of 32), 2 shapes" .. label, dnl == 0, dnl)
        end
        -- (the outer-product tiles — the K-quant batches, the repacked gemms, Q8_0 / Q5_0 from 16 rows — unpack a chunk
        -- of blocks of 16 weight rows at a time, 8 of Q8_K or 32 of Q8_0, and take the input rows in runs of 128: rows
        -- of 9 / 33 blocks cross a chunk, 134 input rows a run, 17 or 24 outputs a full tile and part of one)
        local differ = 0
        for si, wt in ipairs({ "q2_kt", "q3_kt", "q4_kt", "q5_kt", "q6_kt", "iq4_xst", "q2_kx8", "q4_kx8", "q8_0",
                               "q5_0", "iq4_nl", "iq4_nlx8", "q4_0", "q4_0x8" }) do
            local d_in = kernels.block(wt) == 32 and 33 * 32 or 9 * 256
            differ = differ + (compare(L, wt, 134, d_in, REPACKED[wt] and 24 or 17, 4 * si, SHAPES[1 + si % 2], si ~= 2))
        end
        check("outer-product tiles (q2_kt … q6_kt, iq4_xst, q2_kx8, q4_kx8, q8_0, q5_0, iq4_nl, iq4_nlx8, q4_0, q4_0x8):"
            .. " 134 rows past a run of 128, rows past a chunk" .. label, differ == 0, differ)
    end
end)

-- The thread pool (plan 7.3): a matmul big enough to be split gives the same bits with any number of threads
-- (eval/nn/pool_check.sh checks the pool itself: a hang, two callers, fork, sanitizers).
section("threads: the same bits with 1, 2, 3, 4 and 8 threads; workers started on demand, asleep when idle", function()
    check("the twin computes on the caller's thread", K.threads() == 1 and K.threads(4) == 1)
    local errs = select(2, pcall(K.threads, 0))
    check("a count outside 1 … 64 is refused", not pcall(K.threads, 65) and tostring(errs):find("1 … 64", 1, true), errs)
    if not N then return end
    check("the library starts with 1 thread and no workers", N.threads() == 1 and N.threads_state() == 0)
    local differ, jobs = 0, 0
    for i, wt in ipairs(LINEARS) do
        for _, rows in ipairs({ 1, 3, 9, 20 }) do   -- (20: Q8_0 / Q5_0's outer product)
            -- (d_out 8·37: no multiple of any chunk count; the work far above the split threshold)
            local d_out = 296
            local X, W, bias = linear_case(wt, rows, 512, d_out, 0, SHAPES[1 + (i + rows) % 2], rows ~= 3)
            local ref, out = floats(rows * d_out), floats(rows * d_out)
            N.threads(1)
            N.linear(wt, X, rows, 512, W, d_out, bias, ref)
            for _, t in ipairs({ 2, 3, 4, 8 }) do
                N.threads(t)
                ffi.fill(out, 4 * rows * d_out, 0xff)
                N.linear(wt, X, rows, 512, W, d_out, bias, out)
                local uo, ur = ffi.cast("uint32_t *", out), ffi.cast("uint32_t *", ref)
                for v = 0, rows * d_out - 1 do
                    if uo[v] ~= ur[v] then differ = differ + 1 break end
                end
                jobs = jobs + 1
            end
        end
    end
    check(("%d matmuls of the %d linear kernels (rows 1, 3, 9, 20; d_out 296): every one the same bits as with 1 thread")
        :format(jobs, #LINEARS), differ == 0, differ)
    -- swiglu splits one row into runs of 16 (the rest, which libm's expf computes, stays the last chunk's), several
    -- rows by row
    local sdiff = 0
    for _, s in ipairs({ { 1, 1024 }, { 1, 1536 + 5 }, { 1, 4099 }, { 5, 777 }, { 37, 96 }, { 3, 341 } }) do
        local rows, n = s[1], s[2]
        local g, u = floats(rows * n), floats(rows * n)
        fill(g, rows * n, "normal"); fill(u, rows * n, "large")
        local ref, out = floats(rows * n), floats(rows * n)
        N.threads(1); N.swiglu(g, u, rows, n, ref)
        for _, t in ipairs({ 2, 3, 4, 8 }) do
            N.threads(t); N.swiglu(g, u, rows, n, out)
            local uo, ur = ffi.cast("uint32_t *", out), ffi.cast("uint32_t *", ref)
            for v = 0, rows * n - 1 do if uo[v] ~= ur[v] then sdiff = sdiff + 1 break end end
        end
    end
    check("swiglu of 1,024, 1,541 and 4,099 values and of 5, 37 and 3 rows: the same bits with 2, 3, 4 and 8 threads",
        sdiff == 0, sdiff)
    -- the row operations (the conversions, rms_norm, rope_norm, the residual add) run their rows in runs over the
    -- pool from 16,384 values: 37 rows of 768 (28,416 values) are split, every row computed once, the same bits; the
    -- outputs start as 0xff bytes, so a row no run computed shows
    local R, W = 37, 768
    local rdiff = 0
    local function same_after(fn, nbytes)
        local ref, out = bytes(nbytes), bytes(nbytes)
        ffi.fill(ref, nbytes, 0xff); N.threads(1); fn(ref)
        for _, t in ipairs({ 2, 3, 4, 8 }) do
            ffi.fill(out, nbytes, 0xff); N.threads(t); fn(out)
            if not same_bytes(ref, out, nbytes) then rdiff = rdiff + 1 end
        end
    end
    local x = floats(R * W)
    fill(x, R * W, "normal")
    for _, vt in ipairs({ "q8_0", "q8_k", "f16f", "bf16f" }) do
        same_after(function(o) N.quant(vt, x, R, W, o) end, kernels.row_bytes(vt, W) * R)
    end
    local w = floats(W)
    fill(w, W, "normal")
    same_after(function(o) N.rms_norm(x, R, W, 1e-5, w, ffi.cast("float *", o)) end, 4 * R * W)
    local heads, hd = 12, 64                                 -- (heads · hd = 768)
    local cache = floats(R * hd)
    N.rope_cache(100, R, 10000, hd, cache)
    same_after(function(o)
        ffi.copy(o, x, 4 * R * W); N.rope_norm(ffi.cast("float *", o), R, heads, hd, cache)
    end, 4 * R * W)
    for _, n in ipairs({ 64, 256 }) do
        same_after(function(o) ffi.copy(o, x, 4 * R * W); N.fwht(ffi.cast("float *", o), R, W, n) end, 4 * R * W)
    end
    local y = floats(R * W)
    fill(y, R * W, "large")
    same_after(function(o) ffi.copy(o, x, 4 * R * W); N.add(ffi.cast("float *", o), y, R * W) end, 4 * R * W)
    same_after(function(o) N.gelu(x, R * W, ffi.cast("float *", o)) end, 4 * R * W)
    same_after(function(o)
        ffi.copy(o, x, 4 * R * W); N.gelu(ffi.cast("float *", o), R * W, ffi.cast("float *", o))
    end, 4 * R * W)
    check("37 rows of 768: q8_0, q8_k, f16f, bf16f, rms_norm, rope_norm, fwht, add and gelu (also in place) the same bits with "
        .. "2, 3, 4 and 8 threads", rdiff == 0, rdiff)
    N.threads(4)
    check("from 8 threads to 4: the workers stopped, the next ones started by the next job", (N.threads_state()) == 0)
    local X, W = linear_case("q8_0", 1, 512, 296, 0, "normal")
    N.linear("q8_0", X, 1, 512, W, 296, nil, floats(296))
    check("4 threads, after a job: 3 workers running", (N.threads_state()) == 3)
    local slept = false
    for _ = 1, 50 do   -- (the workers spin 2 ms after their last job, then sleep)
        local running, sleeping = N.threads_state()
        if running == 3 and sleeping == 3 then slept = true break end
        H.sh("sleep 0.02")
    end
    check("idle, every worker asleep", slept)
    N.threads(2)
    check("2 threads: the extra workers stopped", (N.threads_state()) <= 1)
    N.threads(1)
    check("1 thread: no workers", (N.threads_state()) == 0)
    -- the pool's own checks, compiled with nnkern.c (what a Lua test can't reach: workers woken after a sleep, a
    -- forked child with none, two OS threads calling at once, 100,000 jobs, the exit with workers alive)
    local out, code = H.sh("bash eval/nn/pool_check.sh")
    check("eval/nn/pool_check.sh: every check held", code == 0 and out:find("pool_check: all held", 1, true) ~= nil,
        out:sub(-600))
end)

-- The library's dots against sums worked out in Lua the way nnkern.c's header says ggml adds them: a mutation of the
-- lane order in both twins would pass the twin-against-library check, not this one. One section a type family, each on
-- both kernel sets; ORDER holds what they share.
local ORDER = { fma = ffi.C.fmaf }

-- ggml's hsum_float_8 of 8 lanes a[0..7]
function ORDER.hsum8(a)
    return f32(f32(f32(a[4] + a[0]) + f32(a[6] + a[2])) + f32(f32(a[5] + a[1]) + f32(a[7] + a[3])))
end

-- Two Q8_K blocks: → the bytes, their values (int8 from byte 0), the two scales, the sums of 16 values (32 of them).
-- The numbers are chosen so that the unfused forms of the dots below give other floats.
function ORDER.two_blocks()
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
    return Xt, xt8, dyt, gsum
end

-- Q4_K's and Q5_K's 12 bytes of scales and mins at p (get_scale_min_k4's packing): group g's scale g + 3, min 63 − 4g
function ORDER.put_k4_scales(p)
    local sc, mn = {}, {}
    for g = 0, 7 do sc[g], mn[g] = g + 3, 63 - 4 * g end
    for j = 0, 3 do
        p[j] = sc[j] + 64 * math.floor(sc[j + 4] / 16)
        p[4 + j] = mn[j] + 64 * math.floor(mn[j + 4] / 16)
        p[8 + j] = sc[j + 4] % 16 + 16 * (mn[j + 4] % 16)
    end
    return sc, mn
end

section("which matmul kernel a weight type takes: repacked, tiled, tinyBLAS's batch", function()
    check("kernels.batch_type: a batch of f32/f16/bf16 with outputs % 4 == 0 is x16, else as it is",
        kernels.batch_type("f32", 2, 8) == "f32x16" and kernels.batch_type("f16", 5, 4) == "f16x16"
            and kernels.batch_type("bf16", 2, 12) == "bf16x16" and kernels.batch_type("f32", 1, 8) == "f32"
            and kernels.batch_type("f32", 3, 6) == "f32" and kernels.batch_type("q8_0", 9, 8) == "q8_0")
    check("kernels.batch_type: 8 rows or more of Q2_K … Q6_K are tiled (…t); fewer, or repacked ones, are not",
        kernels.batch_type("q4_k", 8, 12) == "q4_kt" and kernels.batch_type("q6_k", 27, 384) == "q6_kt"
            and kernels.batch_type("q5_k", 9, 20) == "q5_kt" and kernels.batch_type("q5_k", 7, 20) == "q5_k"
            and kernels.matmul_type("q5_k", 8) == "q5_k"
            and kernels.batch_type("q6_k", 7, 384) == "q6_k" and kernels.batch_type("q4_k", 1, 12) == "q4_k"
            and kernels.batch_type("q4_kx8", 27, 384) == "q4_kx8"
            and kernels.batch_type("q2_k", 8, 20) == "q2_kt" and kernels.batch_type("q2_k", 7, 20) == "q2_k"
            and kernels.batch_type("q2_kx8", 9, 16) == "q2_kx8" and kernels.batch_type("q3_k", 8, 12) == "q3_kt"
            and kernels.batch_type("iq4_xs", 8, 16) == "iq4_xst" and kernels.batch_type("iq4_xs", 7, 16) == "iq4_xs"
            and kernels.batch_type("iq4_nl", 9, 60) == "iq4_nl" and kernels.batch_type("iq4_nlx8", 9, 16) == "iq4_nlx8"
            and kernels.batch_type("q4_0", 9, 60) == "q4_0" and kernels.batch_type("q4_0x8", 9, 16) == "q4_0x8")
    check("kernels.matmul_type: Q2_K / Q4_K / IQ4_NL / Q4_0 with outputs % 8 == 0 are repacked (q2_kx8, q4_kx8,"
        .. " iq4_nlx8, q4_0x8), nothing else is",
        kernels.matmul_type("q2_k", 16) == "q2_kx8" and kernels.matmul_type("q2_k", 60) == "q2_k"
            and kernels.matmul_type("iq4_nl", 16) == "iq4_nlx8" and kernels.matmul_type("iq4_nl", 60) == "iq4_nl"
            and kernels.matmul_type("q4_0", 16) == "q4_0x8" and kernels.matmul_type("q4_0", 60) == "q4_0"
            and kernels.matmul_type("q3_k", 8) == "q3_k" and kernels.matmul_type("iq4_xs", 8) == "iq4_xs"
            and kernels.matmul_type("q4_k", 8) == "q4_kx8" and kernels.matmul_type("q4_k", 384) == "q4_kx8"
            and kernels.matmul_type("q4_k", 12) == "q4_k" and kernels.matmul_type("q6_k", 8) == "q6_k"
            and kernels.matmul_type("q8_0", 8) == "q8_0" and kernels.matmul_type("f32", 16) == "f32")
end)

section("linear, the float order worked out independently: F32, a row and a batch", function()
    local fma = ORDER.fma
    for _, k in ipairs({ K, N }) do
        -- f32 of 70 values: 64 in four vectors of 16 lanes (FMA), reduced; 6 left: 4 products rounded and added, 2 fused
        local n = 70
        local x, w, out = floats(n), floats(n), floats(1)
        for i = 0, n - 1 do x[i] = f32(normal()); w[i] = f32(normal()) end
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
    end
end)

section("linear, the float order worked out independently: blocks of 32 (Q8_0, IQ4_NL, Q4_0)", function()
    local fma, hsum = ORDER.fma, ORDER.hsum8
    for _, k in ipairs({ K, N }) do
        local out = floats(1)
        -- Q8_0, two blocks: d = dw·dx per block; lane l = sum of values 4l..4l+3; FMA; hsum_float_8 (the weights any
        -- byte; the input −127 … 127, as nn_quant_q8_0 writes it: never −128, which ggml's AVX2 dot assumes too)
        local W, X = bytes(68), bytes(68)
        for b = 0, 1 do
            local dw, dx = pure.f32_to_f16(0.01 + b * 0.003), pure.f32_to_f16(0.02 - b * 0.004)
            W[34 * b], W[34 * b + 1], X[34 * b], X[34 * b + 1] = dw % 256, math.floor(dw / 256), dx % 256, math.floor(dx / 256)
            for j = 0, 31 do W[34 * b + 2 + j] = irand(256); X[34 * b + 2 + j] = (irand(255) - 127) % 256 end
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
        local hs = hsum(acc8)
        k.linear("q8_0", X, 1, 64, W, 1, nil, out)
        check(k.name .. ": Q8_0 is 8 lanes of 4 values, FMA by the block's dw·dx, hsum_float_8", out[0] == hs,
            ("%.9g %.9g"):format(out[0], hs))
        -- IQ4_NL against the same input, three forms llama.cpp computes: not repacked, a batch (tinyBLAS) is Q8_0's
        -- lanes over its levels — lane l = FMA(d1, q1, d0·q0) — and one row its vec_dot, which takes the blocks in
        -- pairs into two accumulators — lane l = d0·q0 + d1·q1, each product rounded; repacked (iq4_nlx8: its 8 rows
        -- here the same row) one FMA a block of the block's whole integer, acc = FMA(isum, dw·dx, acc)
        local KV = { [0] = -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 }
        local WN = bytes(36 * 8)
        -- (the codes a fixed pattern: of its offsets c0 the first where the three forms give three floats)
        local hn, hv, accx
        for c0 = 0, 255 do
            for b = 0, 1 do
                local dw = pure.f32_to_f16(0.013 - b * 0.004)
                WN[18 * b], WN[18 * b + 1] = dw % 256, math.floor(dw / 256)
                for j = 0, 15 do WN[18 * b + 2 + j] = (37 * j + 91 * b + c0) % 256 end
            end
            local lan, pair = { [0] = 0, 0, 0, 0, 0, 0, 0, 0 }, { [0] = {}, {} }
            accx = 0
            for b = 0, 1 do
                local d = f32(pure.f16_to_f32(WN[18 * b] + 256 * WN[18 * b + 1])
                              * pure.f16_to_f32(X[34 * b] + 256 * X[34 * b + 1]))
                local isum = 0
                for l = 0, 7 do
                    local qs = 0
                    for e = 4 * l, 4 * l + 3 do
                        local c = WN[18 * b + 2 + e % 16]
                        qs = qs + KV[e < 16 and c % 16 or math.floor(c / 16)] * xi[34 * b + 2 + e]
                    end
                    lan[l], pair[b][l], isum = fma(d, qs, lan[l]), fma(d, qs, 0), isum + qs
                end
                accx = fma(isum, d, accx)
            end
            local vl = {}
            for l = 0, 7 do vl[l] = f32(pair[0][l] + pair[1][l]) end
            hn, hv = hsum(lan), hsum(vl)
            if hn ~= f32(accx) and hv ~= hn and hv ~= f32(accx) then break end
        end
        for r = 1, 7 do ffi.copy(WN + 36 * r, WN, 36) end
        local X2, o2, o8 = bytes(68 * 2), floats(2), floats(8)
        ffi.copy(X2, X, 68); ffi.copy(X2 + 68, X, 68)
        k.linear("iq4_nl", X, 1, 64, WN, 1, nil, out)
        k.linear("iq4_nl", X2, 2, 64, WN, 1, nil, o2)
        k.linear("iq4_nlx8", X, 1, 64, WN, 8, nil, o8)
        check(k.name .. ": IQ4_NL: one row its vec_dot (two accumulators), a batch Q8_0's lanes, repacked (iq4_nlx8) "
            .. "one FMA of a block's integer",
            hn ~= f32(accx) and hv ~= hn and hv ~= f32(accx) and out[0] == hv and o2[0] == hn and o2[1] == hn
                and o8[0] == f32(accx) and o8[7] == f32(accx),
            ("%.9g %.9g | %.9g %.9g %.9g | %.9g %.9g"):format(out[0], hv, o2[0], o2[1], hn, o8[0], f32(accx)))
        -- Q4_0 the same way, its values nibble − 8: one row and a batch both Q8_0's lanes (its vec_dot is Q8_0's),
        -- repacked (q4_0x8) one FMA a block (of the offsets, the first where the two forms differ)
        local hq, accq
        for c0 = 0, 255 do
            for b = 0, 1 do
                for j = 0, 15 do WN[18 * b + 2 + j] = (53 * j + 29 * b + c0) % 256 end
            end
            local lan = { [0] = 0, 0, 0, 0, 0, 0, 0, 0 }
            accq = 0
            for b = 0, 1 do
                local d = f32(pure.f16_to_f32(WN[18 * b] + 256 * WN[18 * b + 1])
                              * pure.f16_to_f32(X[34 * b] + 256 * X[34 * b + 1]))
                local isum = 0
                for l = 0, 7 do
                    local qs = 0
                    for e = 4 * l, 4 * l + 3 do
                        local c = WN[18 * b + 2 + e % 16]
                        qs = qs + ((e < 16 and c % 16 or math.floor(c / 16)) - 8) * xi[34 * b + 2 + e]
                    end
                    lan[l], isum = fma(d, qs, lan[l]), isum + qs
                end
                accq = fma(isum, d, accq)
            end
            hq = hsum(lan)
            if hq ~= f32(accq) then break end
        end
        for r = 1, 7 do ffi.copy(WN + 36 * r, WN, 36) end
        k.linear("q4_0", X, 1, 64, WN, 1, nil, out)
        k.linear("q4_0", X2, 2, 64, WN, 1, nil, o2)
        k.linear("q4_0x8", X, 1, 64, WN, 8, nil, o8)
        check(k.name .. ": Q4_0: one row and a batch Q8_0's lanes, repacked (q4_0x8) one FMA of a block's integer",
            hq ~= f32(accq) and out[0] == hq and o2[0] == hq and o2[1] == hq and o8[0] == f32(accq)
                and o8[7] == f32(accq),
            ("%.9g | %.9g %.9g %.9g | %.9g %.9g"):format(out[0], o2[0], o2[1], hq, o8[0], f32(accq)))
    end
end)

section("linear, the float order worked out independently: Q4_K and Q2_K repacked", function()
    local fma = ORDER.fma
    for _, k in ipairs({ K, N }) do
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
        -- Q2_K repacked, the same input: rows 0–3 ggml's gemm (one FMA per half block, 8 groups of 16), row 4 its gemv
        -- (one per block). Every scale 1, every min 0 (dmin 0); run r (32 values) has code q2v[r], so half j's integer
        -- is Σ 32·q2v[r]·q8v[r] over its 4 runs.
        local q2v = { 3, 2, 0, 0, 1, 0, 0, 0 }   -- (codes where the two groupings round differently)
        local W2x = bytes(84 * 8)
        for j = 0, 7 do
            local o = 84 * j
            for g = 0, 15 do W2x[o + g] = 1 end
            for hf = 0, 1 do
                local v = q2v[4 * hf + 1] + 4 * q2v[4 * hf + 2] + 16 * q2v[4 * hf + 3] + 64 * q2v[4 * hf + 4]
                for i = 0, 31 do W2x[o + 16 + 32 * hf + i] = v end
            end
            W2x[o + 80], W2x[o + 81] = 0x66, 0x2E                    -- d; dmin (bytes 82–83) stays 0
        end
        local halves, half_acc = { 0, 0 }, 0
        for r = 1, 8 do halves[r <= 4 and 1 or 2] = halves[r <= 4 and 1 or 2] + 32 * q2v[r] * q8v[r] end
        half_acc = fma(halves[2], dd, fma(halves[1], dd, 0))
        local block2 = fma(halves[1] + halves[2], dd, 0)
        k.linear("q2_kx8", X4, 5, 256, W2x, 8, nil, o5)
        check(k.name .. ": q2_kx8, 5 rows: rows 0–3 one FMA per half block (the gemm), row 4 one per block (the gemv)",
            half_acc ~= block2 and o5[0] == half_acc and o5[3 * 8 + 7] == half_acc and o5[4 * 8] == block2
                and o5[4 * 8 + 7] == block2,
            ("%.9g %.9g | %.9g %.9g"):format(o5[0], half_acc, o5[4 * 8], block2))
    end
end)

section("linear, the float order worked out independently: Q6_K and Q4_K tiled", function()
    local fma = ORDER.fma
    for _, k in ipairs({ K, N }) do
        -- The tiled dots (a batch of 8+ rows of Q4_K / Q6_K), two blocks: every code at its largest (Q4_K 15, Q6_K 63),
        -- so a group's integer is the code times the input's sum; r = (float)s1·d, Q4_K's r = FMA(−dmin, s2, r), then
        -- acc = FMA(r, dy, acc).
        local Xt, _, dyt, gsum = ORDER.two_blocks()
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
            local sc, mn = ORDER.put_k4_scales(W4t + o + 4)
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
    end
end)

section("linear, the float order worked out independently: Q5_K, a row and tiled", function()
    local fma = ORDER.fma
    for _, k in ipairs({ K, N }) do
        local Xt, xt8, dyt, gsum = ORDER.two_blocks()
        local ot = floats(2)
        -- Q5_K (plan 7.10), Q4_K's scales and mins above with every 5-bit code 31 (qh all set): the tiled dot
        -- is Q4_K's kernel on 0..31; the one-row dot (ggml_vec_dot_q5_K_q8_K) is 8 lanes, acc_l = FMA(d, lane_l,
        -- acc_l), and the mins one float, summs = FMA(−dy·dmin, imin, summs) — fused as GCC compiles ggml's
        -- `summs += dmin * …` — then hsum8 + summs. The unfused forms give other floats (dmin 0x2913: one where the
        -- mins are large enough for summs' last bit to reach the sum).
        local W5 = bytes(2 * 176)
        local acc5t, acc5tu, acc5, summs, summsu = 0, 0, { [0] = 0, 0, 0, 0, 0, 0, 0, 0 }, 0, 0
        local dmin5 = pure.f16_to_f32(0x2913)
        for b = 0, 1 do
            local o = 176 * b
            W5[o], W5[o + 1], W5[o + 2], W5[o + 3] = 0x66, 0x2E, 0x13, 0x29
            local sc, mn = ORDER.put_k4_scales(W5 + o + 4)
            for i = 16, 175 do W5[o + i] = 0xFF end                      -- qh, qs: every code 31
            local s1, s2 = 0, 0
            for g = 0, 7 do
                local g32 = gsum[16 * b + 2 * g] + gsum[16 * b + 2 * g + 1]
                s1, s2 = s1 + sc[g] * 31 * g32, s2 + mn[g] * g32
            end
            local r = fma(-dmin5, s2, f32(f32(s1) * pure.f16_to_f32(0x2E66)))
            acc5t, acc5tu = fma(r, dyt[b + 1], acc5t), f32(acc5tu + f32(r * dyt[b + 1]))
            local d5, dm5 = f32(dyt[b + 1] * pure.f16_to_f32(0x2E66)), f32(-dyt[b + 1] * dmin5)
            summs, summsu = fma(dm5, s2, summs), f32(summsu + f32(dm5 * s2))
            for l = 0, 7 do
                local lane = 0
                for g = 0, 7 do
                    local xs = 0
                    for e = 32 * g + 4 * l, 32 * g + 4 * l + 3 do xs = xs + xt8[292 * b + 4 + e] end
                    lane = lane + sc[g] * 31 * xs
                end
                acc5[l] = fma(d5, lane, acc5[l])
            end
        end
        local hs5 = ORDER.hsum8(acc5)
        k.linear("q5_kt", Xt, 1, 512, W5, 1, nil, ot)
        k.linear("q5_k", Xt, 1, 512, W5, 1, nil, ot + 1)
        check(k.name .. ": q5_kt is Q4_K's tiled kernel on the 5-bit codes",
            acc5t ~= acc5tu and ot[0] == acc5t, ("%.9g %.9g %.9g"):format(ot[0], acc5t, acc5tu))
        check(k.name .. ": q5_k is 8 lanes by FMA, the mins FMA'd into one float, hsum8 + that",
            summs ~= summsu and ot[1] == f32(hs5 + summs) and ot[1] ~= f32(hs5 + summsu),
            ("%.9g %.9g %.9g"):format(ot[1], f32(hs5 + summs), f32(hs5 + summsu)))
    end
end)

section("linear, the float order worked out independently: Q2_K, a row and tiled", function()
    local fma, h8 = ORDER.fma, ORDER.hsum8
    for _, k in ipairs({ K, N }) do
        local Xt, xt8, dyt, gsum = ORDER.two_blocks()
        local ot = floats(2)
        -- Q2_K (plan 7.10), 16 groups of 16: byte g holds scale min(g + 1, 15) and min
        -- 15 − g, every code 3 (qs all set). The tiled dot is Q4_K's kernel over 16 groups (s2 the mins times the
        -- input's sums of 16); the one-row dot (ggml_vec_dot_q2_K_q8_K) takes, per block, each lane's mins first —
        -- FMA(−dy·dmin, min(2l)·sum(2l) + min(2l+1)·sum(2l+1)) — then FMA(dy·d, the lane's integers); hsum8. The
        -- unfused tiled form and the lanes' other order give other floats (dmin 0x2BD1, found by search).
        local W2 = bytes(2 * 84)
        local acc2t, acc2tu, acc2, acc2o = 0, 0, { [0] = 0, 0, 0, 0, 0, 0, 0, 0 }, { [0] = 0, 0, 0, 0, 0, 0, 0, 0 }
        local dmin2 = pure.f16_to_f32(0x2BD1)
        local function sc2(g) return math.min(g + 1, 15) end
        for b = 0, 1 do
            local o = 84 * b
            for g = 0, 15 do W2[o + g] = sc2(g) + 16 * (15 - g) end
            for i = 16, 79 do W2[o + i] = 0xFF end                       -- every code 3
            W2[o + 80], W2[o + 81], W2[o + 82], W2[o + 83] = 0x66, 0x2E, 0xD1, 0x2B
            local s1, s2 = 0, 0
            for g = 0, 15 do s1, s2 = s1 + sc2(g) * 3 * gsum[16 * b + g], s2 + (15 - g) * gsum[16 * b + g] end
            local r = fma(-dmin2, s2, f32(f32(s1) * pure.f16_to_f32(0x2E66)))
            acc2t, acc2tu = fma(r, dyt[b + 1], acc2t), f32(acc2tu + f32(r * dyt[b + 1]))
            local d2, dm2 = f32(dyt[b + 1] * pure.f16_to_f32(0x2E66)), f32(-dyt[b + 1] * dmin2)
            for l = 0, 7 do
                local prod = (15 - 2 * l) * gsum[16 * b + 2 * l] + (14 - 2 * l) * gsum[16 * b + 2 * l + 1]
                local lane = 0
                for r8 = 0, 7 do
                    local xs = 0
                    for e = 32 * r8 + 4 * l, 32 * r8 + 4 * l + 3 do xs = xs + xt8[292 * b + 4 + e] end
                    lane = lane + sc2(2 * r8 + (l >= 4 and 1 or 0)) * 3 * xs
                end
                acc2[l] = fma(d2, lane, fma(dm2, prod, acc2[l]))
                acc2o[l] = fma(dm2, prod, fma(d2, lane, acc2o[l]))
            end
        end
        k.linear("q2_kt", Xt, 1, 512, W2, 1, nil, ot)
        k.linear("q2_k", Xt, 1, 512, W2, 1, nil, ot + 1)
        check(k.name .. ": q2_kt is Q4_K's tiled kernel over 16 groups of 16",
            acc2t ~= acc2tu and ot[0] == acc2t, ("%.9g %.9g %.9g"):format(ot[0], acc2t, acc2tu))
        check(k.name .. ": q2_k is 8 lanes, each block's mins FMA'd first, then its integers; hsum8",
            h8(acc2) ~= h8(acc2o) and ot[1] == h8(acc2), ("%.9g %.9g %.9g"):format(ot[1], h8(acc2), h8(acc2o)))
    end
end)

section("linear, the float order worked out independently: a tiled dot's integer past 2^24 (Q6_K, IQ4_XS)", function()
    for _, k in ipairs({ K, N }) do
        local ot = floats(1)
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
        -- the same for iq4_xst (ggml's tiled IQ4_XS, the same kernel): every level 113, every scale 63 − 32, the input
        -- above: s1 = 31 · 113 · 32002 = 112103006 → 112103008, and a d (0x2006) where the two roundings part
        local Wi = bytes(136)
        for i = 2, 135 do Wi[i] = 0xFF end
        Wi[0], Wi[1] = 0x06, 0x20
        local si, di = 0, pure.f16_to_f32(0x2006)
        for e = 0, 255 do si = si + 31 * 113 * xb8[4 + e] end
        k.linear("iq4_xst", Xb, 1, 256, Wi, 1, nil, ot)
        check(k.name .. ": iq4_xst rounds s1 to a float before the scale (s1 = 112103006 → 112103008)",
            si == 112103006 and f32(f32(si) * di) ~= f32(si * di) and ot[0] == f32(f32(si) * di),
            ("%.9g %.9g"):format(ot[0], f32(f32(si) * di)))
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
        -- a second row (0, −2), weight (1, 2): mean 2, scale 1/sqrtf(2) → (0, −2·scale·2)
        local x, w, out = floats(4), floats(2), floats(4)
        x[0], x[1], x[2], x[3], w[0], w[1] = 3, 4, 0, -2, 1, 2
        k.rms_norm(x, 2, 2, 0, w, out)
        local sc, sc2 = f32(1 / f32(math.sqrt(12.5))), f32(1 / f32(math.sqrt(2)))
        check(who .. ": rms_norm of rows (3, 4) and (0, -2) with weight (1, 2)", out[0] == f32(3 * sc)
            and out[1] == f32(f32(4 * sc) * 2) and out[2] == 0 and out[3] == f32(f32(-2 * sc2) * 2),
            ("%.9g %.9g %.9g %.9g"):format(out[0], out[1], out[2], out[3]))
        -- RoPE: position 0 is the identity angle; position 1 with base 10000 and 4 dims has angles 1 and 0.01f
        local c = floats(8)
        k.rope_cache(0, 1, 10000, 4, c)
        check(who .. ": rope_cache at position 0: cos 1, sin 0", c[0] == 1 and c[1] == 0 and c[2] == 1 and c[3] == 0)
        local cosf, sinf = ffi.C.cosf, ffi.C.sinf
        local t2 = f32(1 * ffi.C.powf(10000, -0.5))
        k.rope_cache(0, 2, 10000, 4, c)
        check(who .. ": rope_cache of 2 rows from position 0: the identity, then angles 1 and powf(10000, -2/4)",
            c[0] == 1 and c[1] == 0 and c[4] == cosf(1) and c[5] == sinf(1) and c[6] == cosf(t2) and c[7] == sinf(t2))
        -- a quarter turn (cos 0, sin 1) maps each pair (a, b) to (-b, a); a second row of 2 heads at angle 0 stays
        local v, qt = floats(12), floats(8)
        v[0], v[1], v[2], v[3] = 1.5, -2, 0.25, 8
        for i = 4, 11 do v[i] = i end
        qt[0], qt[1], qt[2], qt[3] = 0, 1, 0, 1
        qt[4], qt[5], qt[6], qt[7] = 1, 0, 1, 0
        k.rope_norm(v, 1, 1, 4, qt)
        check(who .. ": rope_norm by a quarter turn", v[0] == 2 and v[1] == 1.5 and v[2] == -8 and v[3] == 0.25,
            ("%g %g %g %g"):format(v[0], v[1], v[2], v[3]))
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7] = 1.5, -2, 0.25, 8, 1.5, -2, 0.25, 8
        k.rope_norm(v, 2, 2, 4, qt)   -- (row 0: heads 0 and 1 a quarter turn; row 1: both the identity)
        local same = true
        for i = 8, 11 do same = same and v[i] == i end
        check(who .. ": rope_norm of 2 rows of 2 heads: each row its own angles", v[0] == 2 and v[1] == 1.5
            and v[4] == 2 and v[5] == 1.5 and v[7] == 0.25 and same, ("%g %g %g %g"):format(v[4], v[5], v[8], v[11]))
        -- fwht by hand, n 4 (over √4 = 2): (a+b+c+d, a−b+c−d, a+b−c−d, a−b−c+d) / 2, each run of a row on its own;
        -- n 1 changes nothing
        local fw = floats(16)
        for i = 0, 15 do fw[i] = ({ 1, 2, 3, 4, 8, 0, 0, 0, 0, 6, 0, 0, 2, 2, 2, 2 })[i + 1] end
        k.fwht(fw, 2, 8, 4)
        local got_fw = {}
        for i = 0, 15 do got_fw[i + 1] = fw[i] end
        k.fwht(fw, 2, 8, 1)
        for i = 0, 15 do if fw[i] ~= got_fw[i + 1] then got_fw[1] = "changed by n 1" end end
        check(who .. ": fwht by hand: 2 rows of 2 runs of 4", table.concat(got_fw, " ")
            == "5 -1 -2 0 4 4 4 4 3 -3 3 -3 4 0 0 0", table.concat(got_fw, " "))
        -- add: x + y rounded to a float; 2^24 + 1 rounds to even, 2^24
        local ax, ay = floats(3), floats(3)
        ax[0], ax[1], ax[2], ay[0], ay[1], ay[2] = 1, 2 ^ 24, -0.5, 0.25, 1, 0.5
        k.add(ax, ay, 3)
        check(who .. ": add (1, 2^24, -0.5) + (0.25, 1, 0.5) → (1.25, 2^24, 0)", ax[0] == 1.25 and ax[1] == 2 ^ 24
            and ax[2] == 0, ("%.9g %.9g %g"):format(ax[0], ax[1], ax[2]))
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
        k.swiglu(g, u, 1, 17, y)
        local ok = true
        for i = 0, 16 do if y[i] ~= ((i % 2 == 0) and 0 or 50) then ok = false end end
        check(who .. ": swiglu of 0 and 100 (16 by the vector exp, the 17th by libm's)", ok)
        -- attention, worked by hand: 2 heads on 2 kv heads of hd 2, 2 positions of a 256-position cache; every K row
        -- 0, so each head's probabilities are 1/2 and 1/2 and its output the mean of its two V rows: head 0 (2, 4),
        -- (6, 8) → (4, 6); head 1 (10, 0), (0, 20) → (5, 10). V written by store_v from the rows (a position's
        -- every kv head) into the transposed cache: channel e's positions of block 0 at e·256 — checked value by value. Padded to
        -- 4 (no lanes: the rest of the dot) and to 256 (the 64 lanes); F32 and F16 caches. Then the same two
        -- positions as a batch of 2 rows (the causal mask): row 0 sees position 0 only (probability 1: its V rows,
        -- (2, 4) and (10, 0)), row 1 both (as above) — the batch's own dots (tinyBLAS's K·q for F16).
        local vals = floats(8)
        vals[0], vals[1], vals[2], vals[3] = 2, 4, 10, 0      -- position 0: kv head 0, kv head 1
        vals[4], vals[5], vals[6], vals[7] = 6, 8, 0, 20      -- position 1
        local zeros, q2, A2 = floats(4 * 256), floats(8), floats(8)
        local S2, kp2 = floats(kernels.attn_scratch(256, 2)), floats(4 * 256)
        for i = 0, 4 * 256 - 1 do zeros[i] = 0 end
        q2[0], q2[1], q2[2], q2[3], q2[4], q2[5], q2[6], q2[7] = 1, -2, 3, 0.5, 1, -2, 3, 0.5
        local kh = bytes(2 * 4 * 256)
        k.quant("f16", zeros, 1, 4 * 256, kh)
        for _, kv in ipairs({ "f32", "f16" }) do
            local _, vbytes = kernels.kv_bytes(kv, 256, 2, 2)
            local Vc = bytes(vbytes)
            k.store_v(kv, vals, 2, 4, Vc, 0, 256)
            local got = {}
            for e = 0, 3 do
                for j = 0, 1 do
                    got[#got + 1] = kv == "f32" and ffi.cast("float *", Vc)[e * 256 + j]
                        or pure.f16_to_f32(ffi.cast("uint16_t *", Vc)[e * 256 + j])
                end
            end
            check(("%s: store_v %s: the rows' 4 channels at 0, 256, 512, 768 → 2 6 4 8 10 0 0 20"):format(who, kv),
                table.concat(got, " ") == "2 6 4 8 10 0 0 20", table.concat(got, " "))
            -- the blocks by hand: 3 channels, positions 254 … 258 of a 600-position cache (blocks 0 and 1 of 3):
            -- channel c of position p at ((p // 256)·3 + c)·256 + p % 256 — value 4·(p − 250) + c + 1, exact as a
            -- half — and nothing else written
            do
                local W, nb = 3, kernels.kv_bytes(kv, 600, 1, 3)
                local Vb, rows5 = bytes(nb), floats(5 * W)
                ffi.fill(Vb, nb, 0xa5)
                for r = 0, 4 do for ch = 0, W - 1 do rows5[r * W + ch] = 4 * (254 + r - 250) + ch + 1 end end
                k.store_v(kv, rows5, 5, W, Vb, 254, 600)
                local width, okb, at = kv == "f16" and 2 or 4, true, {}
                for r = 0, 4 do
                    local p = 254 + r
                    for ch = 0, W - 1 do
                        local e = (math.floor(p / 256) * W + ch) * 256 + p % 256
                        at[e] = true
                        local got_v = kv == "f32" and ffi.cast("float *", Vb)[e]
                            or pure.f16_to_f32(ffi.cast("uint16_t *", Vb)[e])
                        if got_v ~= 4 * (p - 250) + ch + 1 then okb = false end
                    end
                end
                for e = 0, nb / width - 1 do
                    if not at[e] then
                        for b = 0, width - 1 do if Vb[e * width + b] ~= 0xa5 then okb = false end end
                    end
                end
                check(("%s: store_v %s: positions 254–258 across the first block boundary, each value at its block's "
                    .. "index and nothing else written (cache of %d bytes: 3 blocks)"):format(who, kv, nb),
                    okb and nb == 3 * 256 * W * width)
            end
            for _, npad in ipairs({ 4, 256 }) do
                local Kc = kv == "f32" and zeros or kh
                k.attention(kv, true, q2, 1, 2, 1, 2, Kc, Vc, 256, 2, npad, 1, S2, nil, kp2, A2)
                check(("%s: attention by hand, %s cache padded to %d: (4, 6) and (5, 10), probabilities 1/2"):format(
                    who, kv, npad), A2[0] == 4 and A2[1] == 6 and A2[2] == 5 and A2[3] == 10 and kp2[0] == 0.5
                    and kp2[1] == 0.5 and kp2[npad] == 0.5 and kp2[npad + 1] == 0.5,
                    ("%g %g %g %g"):format(A2[0], A2[1], A2[2], A2[3]))
                k.attention(kv, true, q2, 2, 2, 1, 2, Kc, Vc, 256, 2, npad, 1, S2, nil, kp2, A2)
                local r1 = 2 * npad   -- (row 1's first probability: item 2)
                check(("%s: attention by hand, 2 rows, %s cache padded to %d: row 0 (2, 4), (10, 0) at probability 1; "
                    .. "row 1 (4, 6), (5, 10)"):format(who, kv, npad), A2[0] == 2 and A2[1] == 4 and A2[2] == 10
                    and A2[3] == 0 and A2[4] == 4 and A2[5] == 6 and A2[6] == 5 and A2[7] == 10 and kp2[0] == 1
                    and kp2[npad] == 1 and kp2[r1] == 0.5 and kp2[r1 + 1] == 0.5,
                    ("%g %g %g %g %g %g %g %g"):format(A2[0], A2[1], A2[2], A2[3], A2[4], A2[5], A2[6], A2[7]))
                -- not causal (BERT's): both rows see both positions — row 0 as row 1
                k.attention(kv, false, q2, 2, 2, 1, 2, Kc, Vc, 256, 2, npad, 1, S2, nil, kp2, A2)
                check(("%s: attention by hand, not causal, 2 rows, %s cache padded to %d: both rows (4, 6), (5, 10), "
                    .. "probabilities 1/2"):format(who, kv, npad), A2[0] == 4 and A2[1] == 6 and A2[2] == 5
                    and A2[3] == 10 and A2[4] == 4 and A2[5] == 6 and A2[6] == 5 and A2[7] == 10 and kp2[0] == 0.5
                    and kp2[1] == 0.5 and kp2[npad] == 0.5 and kp2[r1] == 0.5 and kp2[r1 + 1] == 0.5,
                    ("%g %g %g %g %g %g %g %g"):format(A2[0], A2[1], A2[2], A2[3], A2[4], A2[5], A2[6], A2[7]))
            end
        end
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
        local n, rows = 1 + irand(1600), 1 + it % 4
        local x, w, a, b = floats(rows * n), floats(n), floats(rows * n), floats(rows * n)
        fill(x, rows * n, SHAPES[1 + it % 3]); fill(w, n, "normal")
        local eps = it % 2 == 0 and 1e-5 or 1e-6
        K.rms_norm(x, rows, n, eps, w, a); N.rms_norm(x, rows, n, eps, w, b)
        if not same_floats(a, b, rows * n) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("rms_norm: %d calls of 1–4 rows of 1–1600 values"):format(runs), differ == 0, differ)
    -- RoPE: the cache at many positions, bases and sizes, 1–3 rows; the rotation of several heads
    differ, runs = 0, 0
    for it = 1, 80 do
        local nd, rows = 2 * (1 + irand(64)), 1 + it % 3
        local pos, fb = irand(9000), ({ 10000, 100000, 500000, 1e6 })[1 + it % 4]
        local ca, cb = floats(rows * nd), floats(rows * nd)
        K.rope_cache(pos, rows, fb, nd, ca); N.rope_cache(pos, rows, fb, nd, cb)
        local heads = 1 + irand(4)
        local nv = rows * heads * nd
        local va, vb = floats(nv), floats(nv)
        fill(va, nv, "normal")
        ffi.copy(vb, va, 4 * nv)
        K.rope_norm(va, rows, heads, nd, ca); N.rope_norm(vb, rows, heads, nd, ca)
        if not (same_floats(ca, cb, rows * nd) and same_floats(va, vb, nv)) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("rope_cache and rope_norm: %d positions up to 9000, 1–3 rows, 4 bases, 2–128 dims, 1–4 heads"):format(runs),
        differ == 0, differ)
    -- fwht: every n 1–512, 1–3 rows of 1–3 runs, values of every shape, a NaN with a payload and infinity
    differ, runs = 0, 0
    for it = 0, 119 do
        local n, rows, width = 2 ^ (it % 10), 1 + it % 3, 0
        width = n * (1 + math.floor(it / 3) % 3)
        local a, b = floats(rows * width), floats(rows * width)
        fill(a, rows * width, SHAPES[1 + it % #SHAPES])
        if it % 11 == 0 then ffi.cast("uint32_t *", a)[irand(rows * width)] = 0xffc00001 end
        if it % 13 == 0 then a[irand(rows * width)] = math.huge end
        ffi.copy(b, a, 4 * rows * width)
        K.fwht(a, rows, width, n)
        for _, lib in ipairs(LIBS) do
            local c = floats(rows * width)
            ffi.copy(c, b, 4 * rows * width)
            lib[2].fwht(c, rows, width, n)
            if not same_floats(a, c, rows * width) then differ = differ + 1 end
        end
        runs = runs + 1
    end
    check(("fwht: %d calls, every n 1–512, 1–3 rows of 1–3 runs, every shape; both builds"):format(runs), differ == 0,
        differ)
    -- add: values of every shape, NaN and infinity among them
    differ = 0
    for it = 1, 30 do
        local n = 1 + irand(300)
        local a, b, y = floats(n), floats(n), floats(n)
        fill(a, n, SHAPES[1 + it % #SHAPES]); fill(y, n, SHAPES[1 + (it + 3) % #SHAPES])
        if it % 5 == 0 then ffi.cast("uint32_t *", y)[irand(n)] = 0xffc00001 end
        if it % 7 == 0 then y[irand(n)] = math.huge end
        ffi.copy(b, a, 4 * n)
        K.add(a, y, n); N.add(b, y, n)
        if not same_floats(a, b, n) then differ = differ + 1 end
    end
    check("add: 30 runs of 1–300 values of every shape, a NaN with a payload and infinity", differ == 0, differ)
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
        local n, rows = it <= 40 and it or 16 * irand(120) + irand(16), it % 5 == 0 and 2 + it % 4 or 1
        local m = rows * n
        local g, u, a, b = floats(m), floats(m), floats(m), floats(m)
        for i = 0, m - 1 do g[i] = normal() * (1 + it % 20); u[i] = normal() end
        if m > 0 and it % 7 == 0 then g[irand(m)] = (it % 2 == 0) and 150 or -150 end
        K.swiglu(g, u, rows, n, a); N.swiglu(g, u, rows, n, b)
        if not same_floats(a, b, m) then differ = differ + 1 end
        runs = runs + 1
    end
    check(("swiglu: %d calls, lengths 1–40 and up to 1920, 1–5 rows"):format(runs), differ == 0, differ)
    -- attention, every combination once: F32 and F16 caches; head sizes around the vectors of 16 (8, 18, 16, 64, 72,
    -- 80: 8, 18 and 72 leave outputs to the one-at-a-time lanes; 18 is not a multiple of 4, so a batch's V·p is the
    -- step's); caches of 50, 64, 130 and 302 positions (the padded length not always a multiple of 64: the dot's rest;
    -- 50 and 302 not of 4, so a batch's F16 K·q is the step's, and at 302 the F32 step's last 2 positions, past a
    -- block, are ggml's fused tail); positions 1, 63, 64, 65 and the whole cache (across 64 and
    -- 256); 1, 2, 5, 17 and 37 rows (the last of the positions; at most all of them: one row, a part of a tile, one
    -- block of kernels.ATTN_BLOCK and a row, three blocks, the last a part); 1–3 heads a kv head, 1–2 kv heads; the
    -- library with 1–3 threads; 7 runs of 13 with the causal mask, the rest without (BERT's: every row sees every
    -- position). K position by position, V transposed in blocks of kernels.KV_BLOCK (302 positions: two blocks,
    -- positions 256 … 301 in the second). Every seventh run a NaN with a payload (sign set, low bit set) in V at the
    -- last position, last output: the last row's output must come out NaN, as the same bits (canon) on both sides, and
    -- the first row's must not when it is in an earlier block under the causal mask (it does not read that position),
    -- and must without the mask (it sees it). Compared: every row's and head's scores before the softmax (kq),
    -- probabilities (kp) and outputs. Then 240 runs on a cache of kind q8_0 (K as Q8_0 blocks, V as halves): heads of
    -- 32, 64, 96 and 128 values, every cache × positions twice, the row counts in another order.
    differ, runs = 0, 0
    local planted, nan_out, uncausal = 0, 0, 0
    local MAXV, MAXR, MAXQ = kernels.kv_bytes("f32", 302, 2, 128) / 4, 37 * 6 * 302, 37 * 6 * 128
    local vals, Q, Kh, Vh = floats(2 * MAXV), floats(MAXQ), bytes(2 * MAXV), bytes(2 * MAXV)
    local Sa, Sb = floats(kernels.attn_scratch(302, 128)), floats(kernels.attn_scratch(302, 128))
    local Aa, Ab = floats(MAXQ), floats(MAXQ)
    local qa, qb, pa, pb = floats(MAXR), floats(MAXR), floats(MAXR), floats(MAXR)
    local kinds = { f32 = 0, f16 = 0, q8_0 = 0 }
    for it = 0, 1439 do
        local kv = ({ "f32", "f16", "q8_0" })[1 + math.floor(it / 600)]
        kinds[kv] = kinds[kv] + 1
        local hd = (kv == "q8_0" and { 32, 64, 96, 32, 64, 128 } or { 8, 18, 16, 64, 72, 80 })[1 + it % 6]
        local ctx = ({ 50, 64, 130, 302 })[1 + math.floor(it / 30) % 4]
        local npos = math.min(ctx, ({ 1, 63, 64, 65, ctx })[1 + math.floor(it / 6) % 5])
        local n = math.min(npos, ({ 1, 2, 5, 17, 37 })[1 + (kv == "q8_0" and it + math.floor(it / 5)
            or math.floor(it / 120)) % 5])
        local group, nkv = 1 + math.floor(it / 11) % 3, 1 + math.floor(it / 7) % 2
        local nh = group * nkv
        local npad = math.min(ctx, math.max(256, math.ceil(npos / 256) * 256))
        local nval = kernels.kv_bytes("f32", ctx, nkv, hd) / 4   -- (values of K, and of V: whole blocks)
        for i = 0, 2 * nval - 1 do vals[i] = normal() end
        for i = 0, n * nh * hd - 1 do Q[i] = normal() * (1 + it % 4) end
        local Kc, Vc = store_cache(kv, vals, nval, Kh, Vh)
        local plant = it % 7 == 0
        if plant then   -- (kv head 0, the last output, the last position)
            planted = planted + 1
            plant_nan(Vc, v_index(npos - 1, hd - 1, nkv * hd), kv ~= "f32")
        end
        local scale = f32(1 / math.sqrt(hd))
        local causal = it % 13 >= 6   -- (7 of 13 runs causal; 13 is prime to every other period here)
        if not causal then uncausal = uncausal + 1 end
        K.attention(kv, causal, Q, n, nh, group, hd, Kc, Vc, ctx, npos, npad, scale, Sa, qa, pa, Aa)
        -- (the native build and the portable one: its generic reduce16x16 serves the step's V·p only)
        local same = true
        for _, lib in ipairs(LIBS) do
            local L = lib[2]
            L.threads(1 + math.floor(it / 13) % 3)
            L.attention(kv, causal, Q, n, nh, group, hd, Kc, Vc, ctx, npos, npad, scale, Sb, qb, pb, Ab)
            same = same and same_floats(Aa, Ab, n * nh * hd)
            for c = 0, n * nh - 1 do
                local vis = causal and npos - n + math.floor(c / nh) + 1 or npos
                same = same and same_floats(qa + c * npad, qb + c * npad, vis)
                    and same_floats(pa + c * npad, pb + c * npad, vis)
            end
            -- (causal: the first row, in an earlier block than the last, never reads that position; in the same block
            -- a batch's V·p reads it with p = 0, and 0·NaN is NaN — llama.cpp, reading every masked position, too.
            -- Not causal: every row sees it)
            local first_apart = n > kernels.ATTN_BLOCK
            local first_nan = is_nan(Ab, hd - 1)
            local first_ok = causal and (not first_apart or not first_nan) or (not causal and first_nan)
            if plant and is_nan(Ab, (n - 1) * nh * hd + hd - 1) and first_ok then
                nan_out = nan_out + 1
            end
        end
        if not same then differ = differ + 1 end
        runs = runs + 1
    end
    for _, lib in ipairs(LIBS) do lib[2].threads(1) end
    check(("attention: %d runs (%d not causal), every hd 8–80 (K q8_0: 32–128) × cache 50–302 × positions 1 to all × "
        .. "1–37 rows, 1–3 heads a kv head; the native and the portable build"):format(runs, uncausal),
        differ == 0 and uncausal > 0, differ)
    local untried = {}
    for name in pairs(kernels.KV) do if (kinds[name] or 0) == 0 then untried[#untried + 1] = name end end
    check(("… on every kind of cache kernels.KV lists (f32 %d runs, f16 %d, q8_0 %d)"):format(kinds.f32, kinds.f16,
        kinds.q8_0), #untried == 0, table.concat(untried, " "))
    check(("attention: a NaN with a payload in V comes out NaN in the rows that see it (causal: not in a row of an "
        .. "earlier block; not causal: in every row), the same bits both sides (%d runs, both builds)"):format(planted),
        planted > 0 and nan_out == planted * #LIBS, ("%d of %d"):format(nan_out, planted * #LIBS))
    -- An F32 cache whose V is −2^-149 (the smallest subnormal, negative) and K 0: every probability ≤ 1/2, so every
    -- p·V is −2^-150 or less in size and rounds to −0 — the lanes become −0, and where they stop (a row's own
    -- positions, its block's last row's, a partial load's zeros, which turn a −0 lane into +0) decides the sign of each
    -- output, 0 either way. The twin and the library must stop at the same places: 1 row (the step's 64 lanes, npad
    -- 256 and 300) and 2, 5, 17 and 37 rows (the batch's 16), hd 16 and 18, 2 to 300 positions; with the causal mask
    -- and without (every row stopping at npos).
    local zdiff, zruns, negz = 0, 0, 0
    local nz = kernels.kv_bytes("f32", 300, 1, 18) / 4   -- (the values of K, and of V in whole blocks)
    local Kz, Vz = floats(nz), bytes(4 * nz)
    for i = 0, nz - 1 do Kz[i] = 0; ffi.cast("uint32_t *", Vz)[i] = 0x80000001 end
    for _, causal in ipairs({ true, false }) do
        for _, hd in ipairs({ 16, 18 }) do
            for _, npos in ipairs({ 2, 7, 37, 64, 65, 129, 300 }) do
                for _, n in ipairs({ 1, 2, 5, 17, 37 }) do
                    if n <= npos then
                        local npad = math.min(300, math.max(256, math.ceil(npos / 256) * 256))
                        for i = 0, n * hd - 1 do Q[i] = normal() end
                        K.attention("f32", causal, Q, n, 1, 1, hd, Kz, Vz, 300, npos, npad, 1, Sa, nil, nil, Aa)
                        for i = 0, n * hd - 1 do
                            if ffi.cast("uint32_t *", Aa)[i] == 0x80000000 then negz = negz + 1 end
                        end
                        for _, lib in ipairs(LIBS) do
                            lib[2].attention("f32", causal, Q, n, 1, 1, hd, Kz, Vz, 300, npos, npad, 1, Sb, nil, nil, Ab)
                            if not same_floats(Aa, Ab, n * hd) then zdiff = zdiff + 1 end
                        end
                        zruns = zruns + 1
                    end
                end
            end
        end
    end
    check(("attention, F32 V of −2^-149: %d runs, outputs ±0 from products that underflow (%d of them −0), the same "
        .. "signs both sides"):format(zruns, negz), zdiff == 0 and negz > 0, zdiff)
    -- k.attention reuses one argument struct: a call without kq and kp after one with them writes to neither
    local qk, pk, MARK = floats(256), floats(256), 12345
    local function marked(from)
        for i = from, 255 do if qk[i] ~= MARK or pk[i] ~= MARK then return false end end
        return true
    end
    local function trace_kept(lib)
        local function call(kq, kp)
            lib.attention("f32", true, Q, 1, 1, 1, 16, Kz, Vz, 300, 7, 256, 1, Sa, kq, kp, Aa)
        end
        for i = 0, 255 do qk[i], pk[i] = MARK, MARK end
        call(qk, pk)
        local written = marked(7) and qk[0] ~= MARK and qk[6] ~= MARK and pk[0] ~= MARK and pk[6] ~= MARK
        for i = 0, 6 do qk[i], pk[i] = MARK, MARK end
        call(nil, nil)
        return written and marked(0)
    end
    local kept_bad = trace_kept(K) and {} or { "the twin" }
    for _, lib in ipairs(LIBS) do if not trace_kept(lib[2]) then kept_bad[#kept_bad + 1] = "native" .. lib[1] end end
    check("attention: a call without kq and kp leaves the previous call's buffers alone (the twin, both builds)",
        #kept_bad == 0, table.concat(kept_bad, ", "))
    -- A NaN with a payload (sign set, low bit set) in K: every score of its position is the one NaN luamemo writes
    -- (0x7fc00000: kq reaches Lua, which must never read another as a float), the other positions' scores numbers, the
    -- twin's bits; F32 and F16 caches of 50 positions, heads of 8 to 80 values (the lanes of 16 positions, their part of
    -- 64 values and the dots one at a time), 1, 3, 4 and 17 rows, every row seeing every position
    local kbad, kruns = {}, 0
    for _, kv in ipairs({ "f32", "f16" }) do
        for _, hd in ipairs({ 8, 18, 32, 64, 72, 80 }) do
            for _, n in ipairs({ 1, 3, 4, 17 }) do
                local at = 50 - 1 - (kruns * 7) % 50
                local nval = kernels.kv_bytes("f32", 64, 1, hd) / 4
                for i = 0, 2 * nval - 1 do vals[i] = normal() end
                for i = 0, n * hd - 1 do Q[i] = normal() end
                local Kc, Vc = store_cache(kv, vals, nval, Kh, Vh)
                plant_nan(Kc, at * hd + hd - 1, kv == "f16")
                K.attention(kv, false, Q, n, 1, 1, hd, Kc, Vc, 64, 50, 64, 1, Sa, qa, nil, Aa)
                for _, lib in ipairs(LIBS) do
                    lib[2].attention(kv, false, Q, n, 1, 1, hd, Kc, Vc, 64, 50, 64, 1, Sb, qb, nil, Ab)
                    local ok = true
                    for r = 0, n - 1 do
                        ok = ok and same_floats(qa + r * 64, qb + r * 64, 50)
                        for j = 0, 49 do
                            local u = ffi.cast("uint32_t *", qb)[r * 64 + j]
                            if j == at then ok = ok and u == 0x7fc00000 else ok = ok and not is_nan(qb, r * 64 + j) end
                        end
                    end
                    if not ok then kbad[#kbad + 1] = ("%s hd %d, %d rows%s"):format(kv, hd, n, lib[1]) end
                end
                kruns = kruns + 1
            end
        end
    end
    check(("attention: a NaN with a payload in K gives its position's scores the one NaN 0x7fc00000, the twin's bits "
        .. "(%d runs, both builds)"):format(kruns), kruns == 48 and #kbad == 0, table.concat(kbad, "; "))
    -- store_v: rows of 1–40 positions, 1–200 channels, into a cache of 600 positions (3 blocks) from positions that
    -- cross the blocks' boundaries (240 … 279, 500 … 539 among them), halves and floats, every kind of bit pattern
    -- (NaN payloads, infinities, subnormals, both zeros); both builds
    local sdiff = 0
    for it = 1, 40 do
        local rows, width, pos = it, 1 + (it * 37) % 200, ({ 0, 240, 500, (it * 13) % 560 })[1 + it % 4]
        local x = floats(rows * width)
        for i = 0, rows * width - 1 do ffi.cast("uint32_t *", x)[i] = rnd32() end
        for _, kv in ipairs({ "f16", "f32" }) do   -- (q8_0's V is f16's, by id: the graph tests run it)
            local _, nb = kernels.kv_bytes(kv, 600, 1, width)
            local da, db = bytes(nb), bytes(nb)
            ffi.fill(da, nb, 0xa5)
            K.store_v(kv, x, rows, width, da, pos, 600)
            for _, lib in ipairs(LIBS) do
                ffi.fill(db, nb, 0xa5)
                lib[2].store_v(kv, x, rows, width, db, pos, 600)
                if not same_bytes(da, db, nb) then sdiff = sdiff + 1 end
            end
        end
    end
    check("store_v f16 and f32: 40 shapes of random bits across block boundaries, the twin's bytes are each build's "
        .. "(and nothing else written)", sdiff == 0, sdiff)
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
    ffi.copy(gb, gx, 4 * (nh + 4000)); N.gelu(gb, nh + 4000, gb)
    check("gelu in place: the same bits", same_floats(ga, gb, nh + 4000))
end)

-- ── the library as it ships (plan 7.14) ──────────────────────────────────────────────────────────────────────────
-- An arm64 library built with dotprod and fp16 starts on its fast path: matmuls over Q8_0 input and attention whose
-- sums are made in that CPU's order, so near the twin's results and not their bits. Every section above compares N,
-- which computes exactly; these four compare S, the library as a user runs it. Elsewhere S has the twin's bits, and the
-- same calls check that. (eval/nn/arch_check.sh does the same in C under qemu, over more shapes.)
local S, FAST = NAT.S, NAT.fast
local function no_library()
    if not N then io.write("[SKIP] no native library: " .. (have_cc and built_out or "no C compiler") .. "\n") end
    return not N
end

-- got (n rows of w floats) against want: bits first, a NaN only where want has one and as 0x7fc00000 → the largest
-- |difference| over the row's largest |value|, the values whose bits differ
local function distance(want, got, n, w)
    local uw, ug = ffi.cast("uint32_t *", want), ffi.cast("uint32_t *", got)
    local worst, differ = 0, 0
    for r = 0, n - 1 do
        local top, err = 0, 0
        for i = r * w, r * w + w - 1 do
            if uw[i] ~= ug[i] then
                differ = differ + 1
                if uw[i] == 0x7fc00000 or ug[i] % 0x80000000 >= 0x7f800000 then err = math.huge
                else err = math.max(err, math.abs(want[i] - got[i])) end
            end
            if uw[i] % 0x80000000 < 0x7f800000 then top = math.max(top, math.abs(want[i])) end
        end
        if err > 0 then worst = math.max(worst, top > 0 and err / top or math.huge) end
    end
    return worst, differ
end
-- run(kernels, out) (n rows of w floats) with the twin, then with S on 1, 2, 3 and 8 threads, added to t =
-- { worst, differ = distance's two over every run, agree = the thread counts gave the same bits }
local function tally() return { worst = 0, differ = 0, agree = true } end
local function ship(t, run, n, w)
    local want, got, more = floats(n * w), floats(n * w), floats(n * w)
    run(K, want)
    run(S, got)
    for _, threads in ipairs({ 2, 3, 8 }) do
        N.threads(threads)
        ffi.fill(more, 4 * n * w, 0xff)
        run(S, more)
        t.agree = t.agree and same_floats(got, more, n * w)
    end
    N.threads(1)
    local worst, differ = distance(want, got, n, w)
    t.worst, t.differ = math.max(t.worst, worst), t.differ + differ
end
-- (worst ≤ tol; tol 0: the twin's bits. A fast path that was not taken shows as equal bits)
local function verdict(what, t, tol)
    local near = FAST and tol > 0
    check(("%s: %s; the same bits on 1, 2, 3 and 8 threads"):format(what, near
        and ("within %.0e of the twin (worst %.1e), by other bits"):format(tol, t.worst) or "the twin's bits"),
        t.agree and (near and t.worst <= tol and t.differ > 0 or not near and t.differ == 0), ("%d differ"):format(t.differ))
end
-- caches of 302 positions and queries for them: 2 heads of up to 128 values, a kv head each
local SHIP_CTX = 302
local function ship_cache(kv, hd)
    local nval = kernels.kv_bytes("f32", SHIP_CTX, 2, hd) / 4
    local c = { kv = kv, hd = hd, Q = floats(37 * 2 * hd), scratch = floats(kernels.attn_scratch(SHIP_CTX, hd)) }
    local vals = floats(2 * nval)
    fill(vals, 2 * nval, "normal")
    fill(c.Q, 37 * 2 * hd, "normal")
    c.K, c.V = store_cache(kv, vals, nval, bytes(2 * nval), bytes(2 * nval))
    return c
end
local function attend(c, causal, n, npos)   -- → run(kernels, out): n rows of 2 · hd outputs
    local npad = math.min(SHIP_CTX, math.ceil(npos / 256) * 256)
    return function(k, out)
        k.attention(c.kv, causal, c.Q, n, 2, 1, c.hd, c.K, c.V, SHIP_CTX, npos, npad, 1 / math.sqrt(c.hd), c.scratch,
            nil, nil, out)
    end
end

section("the library as it ships: k.exact", function()
    check("the twin is exact, and nothing changes it", K.exact() and K.exact(true) and K.exact(false) and K.exact())
    for _, bad in ipairs({ 1, 0, "yes", {} }) do
        local ok, err = pcall(K.exact, bad)
        check("k.exact(" .. type(bad) .. "): refused", not ok and tostring(err):find("true, false or nothing", 1, true), err)
    end
    if no_library() then return end
    local isa = "," .. N.isa_built .. ","
    check("a library starts on the fast path when it was built with dotprod and fp16, else exact ("
        .. (FAST and "fast" or "exact") .. ", " .. N.isa_built .. ")",
        FAST == (isa:find(",dotprod,", 1, true) ~= nil and isa:find(",fp16,", 1, true) ~= nil))
    check("the switch: false takes the fast path where there is one, true the exact code, no argument only asks",
        N.exact(false) == not FAST and N.exact() == not FAST and N.exact(true) and N.exact())
    check("the portable build has the exact code only", NP.exact() and NP.exact(false) and NP.exact())
end)

section("the library as it ships: matmuls, fast over Q8_0 input", function()
    if no_library() then return end
    for i, wt in ipairs(LINEARS) do
        local t = tally()
        -- (rows: a step, parts of a tile of 4, more than a run; 296 outputs of 512 values: split among the threads, 24:
        -- one tile and more; 1,056 values: past the 32 blocks a tile is packed in)
        for c, s in ipairs({ { 1, 512, 296 }, { 1, 1056, 24 }, { 2, 512, 296 }, { 5, 1056, 24 }, { 9, 512, 296 }, { 67, 96, 40 } }) do
            local rows, d_in, d_out = s[1], s[2], s[3]
            if kernels.block(wt) == 256 then d_in = math.ceil(d_in / 256) * 256 end
            local X, W, bias = linear_case(wt, rows, d_in, d_out, 4 * (c % 3), "normal", (c + i) % 2 == 0)
            ship(t, function(k, out) k.linear(wt, X, rows, d_in, W, d_out, bias, out) end, rows, d_out)
        end
        verdict("linear " .. wt, t, kernels.VEC[wt] == "q8_0" and 5e-6 or 0)
    end
end)

section("the library as it ships: attention, fast from 4 rows of heads of a multiple of 8 values", function()
    if no_library() then return end
    local TOL = { f32 = 1e-5, f16 = 5e-2, q8_0 = 2e-2 }   -- (an F16 cache: half arithmetic, on random values that cancel)
    for name in pairs(kernels.KV) do check("a tolerance for the cache kind " .. name, TOL[name] ~= nil) end
    for _, kv in ipairs({ "f32", "f16", "q8_0" }) do
        local fast, slow = tally(), tally()
        for _, hd in ipairs(kv == "q8_0" and { 32, 64, 128 } or { 8, 24, 64, 128 }) do
            for i, npos in ipairs({ 37, 130, 256, 299, 302 }) do
                local c = ship_cache(kv, hd)
                local n = ({ 4, 5, 16, 32, 36 })[i]
                ship(fast, attend(c, i % 2 == 0, n, npos), n, 2 * hd)
                ship(slow, attend(c, i % 2 == 1, 1 + i % 3, npos), 1 + i % 3, 2 * hd)
            end
        end
        if kv ~= "q8_0" then ship(slow, attend(ship_cache(kv, 18), true, 16, 130), 16, 36) end
        verdict("attention, " .. kv .. " cache, 4 to 36 rows", fast, TOL[kv])
        verdict("attention, " .. kv .. " cache, 1 to 3 rows" .. (kv ~= "q8_0" and " and heads of 18 values" or ""), slow, 0)
    end
end)

-- a NaN with a payload in a weight's scale, in K and in V: the outputs that are NaN are the twin's, each the one NaN
-- luamemo writes; one past the positions a call sees reaches nothing
section("the library as it ships: NaN payloads", function()
    if no_library() then return end
    local bad = {}
    local function nans(what, run, n, w, want_some)
        local a, b, some = floats(n * w), floats(n * w), false
        run(K, a); run(S, b)
        for i = 0, n * w - 1 do
            local nan = is_nan(b, i)
            some = some or nan
            if is_nan(a, i) ~= nan or nan and ffi.cast("uint32_t *", b)[i] ~= 0x7fc00000 then bad[#bad + 1] = what; return end
        end
        if some ~= want_some then bad[#bad + 1] = what .. (some and ": a NaN" or ": no NaN") end
    end
    for _, wt in ipairs(LINEARS) do
        for _, rows in ipairs(kernels.VEC[wt] == "q8_0" and { 1, 5 } or {}) do
            local X, W = linear_case(wt, rows, 64, 16, 0, "normal")
            plant_nan(W, 0, true)   -- (repacked or not, a weight's first two bytes are a scale)
            nans(("%s, %d rows"):format(wt, rows), function(k, out) k.linear(wt, X, rows, 64, W, 16, nil, out) end, rows, 16, true)
        end
    end
    local hd = 32
    for _, kv in ipairs({ "f32", "f16", "q8_0" }) do
        for _, case in ipairs({ { "V, a position seen", 36, true }, { "V, past the positions", 37, false } }) do
            local c = ship_cache(kv, hd)
            plant_nan(c.V, v_index(case[2], hd + 5, 2 * hd), kv ~= "f32")
            nans(kv .. " cache, " .. case[1], attend(c, true, 8, 37), 8, 2 * hd, case[3])
        end
        if kv ~= "q8_0" then   -- (a Q8_0 K keeps the exact scores)
            for _, case in ipairs({ { "K, a position seen", 3, true }, { "K, past the positions", 37, false } }) do
                local c = ship_cache(kv, hd)
                plant_nan(c.K, case[2] * 2 * hd + 7, kv == "f16")
                nans(kv .. " cache, " .. case[1], attend(c, false, 8, 37), 8, 2 * hd, case[3])
            end
        end
    end
    check("NaN payloads in a scale, K and V: NaN where the twin's outputs are, as 0x7fc00000; past the positions seen: none",
        #bad == 0, table.concat(bad, "; "))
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
            k.rms_norm(xr, 1, 32, 1e-5, wr, yr); seen(yr[0]); seen(yr[4])
            k.swiglu(xr, wr, 1, 32, yr); seen(yr[4]); seen(yr[20])
            k.rope_norm(xr, 1, 1, 32, wr); seen(xr[4]); seen(xr[5])
            ffi.cast("uint32_t *", xr)[4] = p
            ffi.copy(yr, xr, 4 * 32)
            k.add(yr, wr, 32); seen(yr[4]); seen(yr[5])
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
        k.swiglu(g, u, 1, 16, y)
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
