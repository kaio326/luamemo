-- eval/tests/test_nn_codes.lua — the kernels of a model whose matmuls work on whole numbers (plan 8.7b: Gemma 4 E2B
-- "mobile"; nnkern/codes.h and its pure-Lua twin, behind luamemo.nn.kernels): k.codes, k.codes_gate, k.codes_gatef,
-- k.codes16, k.codes_linear, k.codes_row, k.scale, and the window of k.attention.
--
-- Three answers are compared, value by value: what the definition gives, worked out here in doubles from the codes
-- themselves (no kernel, no packed weight: a sum of whole numbers is exact in a double); the twin; the C library, built
-- for this CPU and --portable, at 1 and 3 threads. The library is asked for its exact answers (NT.native's N), which
-- matters to k.attention alone: the others have no fast path, their whole sums are the same bits as they ship. Every buffer ends where memory with no access begins, so a kernel that reads or writes
-- past one faults here.
--
--   luajit eval/tests/run.lua --only nn_codes

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn codes")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local NT = require("eval.nn.nn_test")
local f32 = require("luamemo.native.floats").f32

local base = H.project("nn_codes")
local NAT = NT.native(base)
local K = NAT.K
local LIBS = { { "the twin", K } }
if NAT.built then LIBS[2], LIBS[3] = { "native", NAT.N }, { "portable", NT.portable(base) } end

local rnd, normal, irand = NT.random(20261229)
local FENCE = NT.fenced()
local function floats(n) return FENCE.alloc(4 * n, "float *") end
local function codes(n) return FENCE.alloc(n, "int8_t *") end
local function ints(n) return FENCE.alloc(4 * n, "int32_t *") end
local function bytes_at_fence(b) local p = FENCE.alloc(ffi.sizeof(b), "uint8_t *"); ffi.copy(p, b, ffi.sizeof(b)); return p end
section = FENCE.section(section)
-- fn(kernels, label) for the twin and each build, a build at 1 and at 3 threads
local function every(fn)
    for _, l in ipairs(LIBS) do
        for _, threads in ipairs(l[2] == K and { 1 } or { 1, 3 }) do
            l[2].threads(threads)
            fn(l[2], ("%s, %d thread(s)"):format(l[1], threads))
        end
        l[2].threads(1)
    end
end
local function same_list(p, want)
    for i = 1, #want do if tonumber(p[i - 1]) ~= want[i] then return false, i - 1 end end
    return true
end
-- floats: by their bits, so that a zero's sign and the one NaN count
local function same_values(p, want)
    local w = ffi.new("float[?]", #want)
    for i = 1, #want do w[i - 1] = want[i] end
    return NT.same_floats(p, w, #want)
end

local code_of = NT.code_of   -- (the model's rule, from its definition; v a float held in a double)

if not NAT.built then
    io.write("[SKIP] the native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n")
end

section("the interface: nnkern.h's struct, the layout's sizes, arguments no pointer carries", function()
    check("kernels.CODES_FIELDS is nnkern.h's struct nn_codes_linear", NT.struct_is("nn_codes_linear", kernels.CODES_FIELDS))
    local function sizes(...) return table.concat({ kernels.code_tile(...) }, " ") end
    check("code_tile: 32 rows of 1,536 inputs: 2 bits 12,288 bytes in tiles of 6,144, 4 bits twice, 8 bits four times that",
        sizes(2, 1536, 32) == "12288 6144" and sizes(4, 1536, 32) == "24576 12288" and sizes(8, 1536, 32) == "49152 24576")
    local bad = {}
    for _, c in ipairs({ { 3, 32, 16 }, { 2, 24, 16 }, { 4, 12, 16 }, { 8, 6, 16 }, { 2, 0, 16 }, { 8, 65540, 16 },
                         { 2, 32, 8 }, { 2, 32, 0 }, { 2, "32", 16 }, { 2, 32, nil } }) do
        local n, why = kernels.code_tile(c[1], c[2], c[3])
        if n ~= nil or type(why) ~= "string" then bad[#bad + 1] = tostring(c[1]) .. " " .. tostring(c[2]) end
    end
    check("code_tile refuses other bits, a row that is no whole group, one too long for 32 bits, no whole tile of rows",
        #bad == 0, table.concat(bad, "; "))

    local x, y, s, c, W = floats(64), floats(64), ints(4), codes(128), bytes_at_fence(ffi.new("uint8_t[128]"))
    local w = { ptr = W, m = x, bits = 2, d_in = 16, d_out = 16 }
    local function with(o) local t = {}; for k, v in pairs(w) do t[k] = v end; for k, v in pairs(o) do t[k] = v end; return t end
    local function refused(f, ...) return not (pcall(f, ...)) end
    local wrong = {}
    local function no(what, f, ...) if not refused(f, ...) then wrong[#wrong + 1] = what end end
    every(function(k, label)
        if label:find("3 thread") then return end
        no("codes rows", k.codes, x, -1, 4, 1, c, s); no("codes n", k.codes, x, 1, 0, 1, c, s)
        no("codes inv", k.codes, x, 1, 4, 0 / 0, c, s); no("codes nil", k.codes, x, 1, 4, 1, nil, s)
        no("gate nil", k.codes_gate, c, c, nil, 1, 4, c, s); no("gate n", k.codes_gate, c, c, x, 1, 1.5, c, s)
        no("gatef nil", k.codes_gatef, c, nil, x, 1, 4, c, s); no("gatef rows", k.codes_gatef, c, x, x, -1, 4, c, s)
        no("codes16 n", k.codes16, x, 0, c, s); no("codes16 too long", k.codes16, x, kernels.CODE_MAX_WIDE + 16, c, s)
        no("linear mode", k.codes_linear, w, c, s, 1, "round", 1, nil, y)
        no("linear mode nil", k.codes_linear, w, c, s, 1, nil, 1, nil, y)
        no("linear factor", k.codes_linear, w, c, s, 1, "floats", 1 / 0, nil, y)
        no("linear no output", k.codes_linear, w, c, s, 1, "codes", 1, nil, nil)
        no("linear codes asked of floats", k.codes_linear, w, c, s, 1, "floats", 1, c, nil)
        no("linear d_in", k.codes_linear, with({ d_in = 8 }), c, s, 1, "floats", 1, nil, y)
        no("linear d_out", k.codes_linear, with({ d_out = 8 }), c, s, 1, "floats", 1, nil, y)
        no("linear bits", k.codes_linear, with({ bits = 1 }), c, s, 1, "floats", 1, nil, y)
        no("wide of one row", k.codes_linear, w, c, s, 1, "wide", 1, nil, y)
        no("wide of 4 bits", k.codes_linear, with({ bits = 4 }), c, s, 2, "wide", 1, nil, y)
        no("wide too long", k.codes_linear, with({ d_in = kernels.CODE_MAX_WIDE + 16 }), c, s, 2, "wide", 1, nil, y)
        no("row stride", k.codes_row, W, 0, 2, 16, 1, false, y); no("row n", k.codes_row, W, 4, 4, 12, 1, false, y)
        no("row bits", k.codes_row, W, 4, 5, 16, 1, false, y); no("row nil", k.codes_row, nil, 4, 4, 16, 1, false, y)
        no("scale NaN", k.scale, x, 4, 0 / 0); no("scale nil", k.scale, nil, 4, 1); no("scale n", k.scale, x, -1, 1)
    end)
    check("a wrong count, mode, factor, shape or missing pointer is an error before a kernel runs", #wrong == 0,
        table.concat(wrong, "; "))
end)

section("codes: round(x · inv), half to even, clipped; the row's sum; NaN counted", function()
    -- by hand, inv 2: halves to the even neighbour, the clip's edges, what overflows, zeros
    local given = { 0.25, 0.75, 1.25, -0.25, -0.75, 63.5, 63.75, 64, -64, -64.25, -64.5, 1e30, -1e30, 1 / 0, -1 / 0, 0 }
    local want = { 0, 2, 2, 0, -2, 127, 127, 127, -128, -128, -128, 127, -128, 127, -128, 0 }
    local x = floats(16)
    for i = 1, 16 do x[i - 1] = given[i] end
    every(function(k, label)
        local c, s = codes(16), ints(1)
        local nan = k.codes(x, 1, 16, 2, c, s)
        check(label .. ": 16 values by hand", nan == 0 and same_list(c, want) and s[0] == 127 * 5 - 128 * 5 + 2,
            table.concat(NT.floats_of(ffi.new("float[16]", want), 16), " ") .. " sum " .. s[0])
    end)
    -- random rows, a length for every tail, several rows (past the pool's threshold too)
    local shapes = { { 1, 1 }, { 3, 7 }, { 2, 63 }, { 1, 64 }, { 5, 65 }, { 2, 200 }, { 1, 1536 }, { 40, 1536 } }
    local bad = {}
    for _, sh in ipairs(shapes) do
        local rows, n = sh[1], sh[2]
        local v, inv = floats(rows * n), f32(1 / 0.037)
        local wc, ws = {}, {}
        for r = 0, rows - 1 do
            local t = 0
            for i = r * n, r * n + n - 1 do
                v[i] = normal() * (irand(8) == 0 and 5 or 1.5)
                if irand(9) == 0 then v[i] = (irand(300) - 150 + 0.5) * 0.037 end   -- (near a half)
                wc[i + 1] = code_of(f32(v[i] * inv))
                t = t + wc[i + 1]
            end
            ws[r + 1] = t
        end
        every(function(k, label)
            local c, s = codes(rows * n), ints(rows)
            if k.codes(v, rows, n, inv, c, s) ~= 0 or not same_list(c, wc) or not same_list(s, ws) then
                bad[#bad + 1] = ("%s, %d x %d"):format(label, rows, n)
            end
        end)
    end
    check("random rows of 1 to 1,536 values: the definition's codes and sums", #bad == 0, table.concat(bad, "; "))
    -- NaN: counted wherever it is, over the threads too; the other codes as without it
    local n, rows = 1536, 24
    local v = floats(n * rows)
    for i = 0, n * rows - 1 do v[i] = normal() end
    local u = ffi.cast("uint32_t *", v)
    u[0], u[n - 1], u[7 * n + 65], u[rows * n - 1] = 0x7fc00000, 0xffc00001, 0x7f800001, 0x7fffffff
    every(function(k, label)
        local c, s = codes(rows * n), ints(rows)
        check(label .. ": four NaN of four kinds are counted, nothing else", k.codes(v, rows, n, 20, c, s) == 4
            and c[0] == 127 and c[7 * n + 65] == 127 and c[1] == code_of(f32(v[1] * 20)))
    end)
end)

section("the gates: a table of 256 activations times the other branch", function()
    local bad = {}
    for _, sh in ipairs({ { 1, 1 }, { 2, 63 }, { 3, 130 }, { 1, 6144 }, { 9, 2048 } }) do
        local rows, n = sh[1], sh[2]
        local g, u, y, tab = codes(rows * n), codes(rows * n), floats(rows * n), floats(256)
        for i = 0, 255 do tab[i] = normal() * 0.05 * (i - 100) end
        local a, b, sa, sb = {}, {}, {}, {}
        for r = 0, rows - 1 do
            local ta, tb = 0, 0
            for i = r * n, r * n + n - 1 do
                g[i], u[i], y[i] = irand(256) - 128, irand(256) - 128, normal() * 30
                if i < 2 then g[i] = i == 0 and -128 or 127 end
                a[i + 1], b[i + 1] = code_of(f32(tab[g[i] + 128] * u[i])), code_of(f32(tab[g[i] + 128] * y[i]))
                ta, tb = ta + a[i + 1], tb + b[i + 1]
            end
            sa[r + 1], sb[r + 1] = ta, tb
        end
        every(function(k, label)
            local c, s = codes(rows * n), ints(rows)
            local n1 = k.codes_gate(g, u, tab, rows, n, c, s)
            local ok = n1 == 0 and same_list(c, a) and same_list(s, sa)
            local n2 = k.codes_gatef(g, y, tab, rows, n, c, s)
            if not (ok and n2 == 0 and same_list(c, b) and same_list(s, sb)) then
                bad[#bad + 1] = ("%s, %d x %d"):format(label, rows, n)
            end
        end)
    end
    check("codes_gate and codes_gatef: the definition's codes and sums, 1 to 9 rows", #bad == 0, table.concat(bad, "; "))
    local g, y, tab = codes(4), floats(4), floats(256)
    for i = 0, 255 do tab[i] = 1 end
    ffi.cast("uint32_t *", y)[2] = 0xffc00001
    every(function(k, label)
        local c, s = codes(4), ints(1)
        check(label .. ": a NaN in the floats is counted", k.codes_gatef(g, y, tab, 1, 4, c, s) == 1)
    end)
end)

section("codes16: a row as 256 · high + low", function()
    local bad = {}
    for _, n in ipairs({ 1, 16, 63, 1536 }) do
        for _, size in ipairs({ 1, 1e-20, 1e20 }) do
            local x, top = floats(n), 0
            for i = 0, n - 1 do x[i] = normal() * size; top = math.max(top, math.abs(x[i])) end
            local step = f32(top / 32000)
            local want, hi, lo = {}, 0, 0
            for i = 0, n - 1 do want[i + 1] = NT.half_even(f32(x[i] / step)) end
            every(function(k, label)
                local c, s = codes(2 * n), ints(2)
                local got = k.codes16(x, n, c, s)
                hi, lo = 0, 0
                local ok = got == step
                for i = 0, n - 1 do
                    ok = ok and 256 * c[i] + c[n + i] == want[i + 1]
                    hi, lo = hi + c[i], lo + c[n + i]
                end
                if not (ok and s[0] == hi and s[1] == lo) then bad[#bad + 1] = ("%s, n %d, size %g"):format(label, n, size) end
            end)
        end
    end
    check("the definition's numbers, sums and step, over 40 powers of ten", #bad == 0, table.concat(bad, "; "))
    local x = floats(16)
    every(function(k, label)
        local c, s = codes(32), ints(2)
        local function run(v) for i = 0, 15 do x[i], c[i], c[16 + i] = 1, 9, 9 end; x[5] = v; s[0], s[1] = 9, 9; return k.codes16(x, 16, c, s) end
        local function zeros() for i = 0, 31 do if c[i] ~= 0 then return false end end return s[0] == 0 and s[1] == 0 end
        local a = run(0 / 0); local za = zeros()
        local b = run(1 / 0); local zb = zeros()
        for i = 0, 15 do x[i], c[i], c[16 + i] = 1e-40, 9, 9 end
        local tiny = k.codes16(x, 16, c, s)
        local zt = zeros()
        check(label .. ": a NaN or an infinity gives the step NaN; a row of nothing the step 1; both codes of 0",
            a ~= a and za and b ~= b and zb and tiny == 1 and zt)
    end)
end)

-- a weight of random codes, its scales, and rows of random input codes with their sums. extreme: only the codes and
-- inputs of the largest size (what a sum in too few bits would lose)
local function problem(bits, rows, d_in, d_out, extreme)
    local half = 2 ^ (bits - 1)
    local w, x = {}, codes(rows * d_in)
    for i = 0, d_in * d_out - 1 do w[i] = extreme and (extreme == "low" and -half or half - 1) or irand(2 * half) - half end
    local sum, m = ints(rows), floats(d_out)
    for r = 0, rows - 1 do
        local t = 0
        for i = r * d_in, r * d_in + d_in - 1 do
            x[i] = extreme and (r % 2 == 0 and -128 or 127) or irand(256) - 128
            t = t + x[i]
        end
        sum[r] = t
    end
    local scale = 90 / (half * 128 * (extreme and d_in or math.sqrt(d_in)))   -- (outputs of about 90, some past the clip)
    for j = 0, d_out - 1 do m[j] = scale * (0.5 + 2 * rnd()) end
    local packed = NT.pack_codes(function(j, i) return w[j * d_in + i] end, bits, d_in, d_out)
    return { w = w, x = x, sum = sum, m = m,
             weight = { ptr = bytes_at_fence(packed), m = m, bits = bits, d_in = d_in, d_out = d_out } }
end
local function true_sum(p, r, j, d_in)
    local s = 0
    for i = 0, d_in - 1 do s = s + p.w[j * d_in + i] * p.x[r * d_in + i] end
    return s
end

section("codes_linear: whole sums, then one float: every width, row count and number of tiles", function()
    local bad, runs, clipped, kept = {}, 0, 0, 0
    local function compare(bits, rows, d_in, d_out, extreme)
        local p = problem(bits, rows, d_in, d_out, extreme)
        local f = f32(0.0371)
        local c, o, y = {}, {}, {}
        for r = 0, rows - 1 do
            for j = 0, d_out - 1 do
                local v = f32(f32(true_sum(p, r, j, d_in)) * p.m[j])
                c[#c + 1] = code_of(v)
                o[#o + 1], y[#y + 1] = f32(c[#c] * f), f32(v * f)
                if v > 127 or v < -128 then clipped = clipped + 1 else kept = kept + 1 end
            end
        end
        every(function(k, label)
            local function fail(what)
                bad[#bad + 1] = ("%s: %s, %d bits, %d x %d -> %d%s"):format(label, what, bits, rows, d_in, d_out, extreme or "")
            end
            local qa, qb, oa, ob, fl = codes(rows * d_out), codes(rows * d_out), floats(rows * d_out), floats(rows * d_out),
                floats(rows * d_out)
            k.codes_linear(p.weight, p.x, p.sum, rows, "codes", f, qa, oa)
            if not (same_list(qa, c) and same_values(oa, o)) then fail("codes and floats") end
            k.codes_linear(p.weight, p.x, p.sum, rows, "codes", f, qb, nil)
            k.codes_linear(p.weight, p.x, p.sum, rows, "codes", f, nil, ob)
            if not (same_list(qb, c) and same_values(ob, o)) then fail("codes or floats alone") end
            k.codes_linear(p.weight, p.x, p.sum, rows, "floats", f, nil, fl)
            if not same_values(fl, y) then fail("not rounded") end
            runs = runs + 1
        end)
    end
    for _, bits in ipairs({ 2, 4, 8 }) do
        -- (rows 1 to 7: 4 at a time, 2, 1; tiles 1 to 13: 8, 4 and 1 at a time, groups of 4 over the threads)
        for rows = 1, 7 do compare(bits, rows, 64, 16 * (1 + (rows * 5) % 13)) end
        for _, tiles in ipairs({ 1, 3, 4, 7, 8, 9, 12, 13 }) do compare(bits, 1, 32, 16 * tiles) end
        compare(bits, 1, 32 / bits, 16); compare(bits, 4, 3 * 32 / bits, 32)   -- (the shortest rows)
        compare(bits, 6, 512, 64)
        for _, e in ipairs({ "low", "high" }) do compare(bits, 2, 2048, 16, e); compare(bits, 5, 2048, 16, e) end
    end
    check(("the definition's codes and floats, bit for bit (%d runs)"):format(runs), #bad == 0,
        table.concat(bad, "; ", 1, math.min(#bad, 6)))
    check("the outputs reach the clip and stay inside it often enough to tell", clipped > 100 and kept > 1000,
        clipped .. " clipped, " .. kept .. " kept")
end)

section("codes_linear: the longest row there may be, at the largest sums", function()
    -- (the twin takes seconds for it, and its doubles cannot overflow: the C library against the answer known by hand)
    for i = 2, #LIBS do
        local k, label, bad = LIBS[i][2], LIBS[i][1], {}
        for _, bits in ipairs({ 2, 4, 8 }) do
            local d_in, half = kernels.CODE_MAX_IN, 2 ^ (bits - 1)
            local size = kernels.code_tile(bits, d_in, 16)
            local W, x, s, m, o = FENCE.alloc(size, "uint8_t *"), codes(d_in), ints(1), floats(16), floats(16)
            for j = 0, 15 do m[j] = 1 end
            for _, c in ipairs({ { 0, -half }, { 255, half - 1 } }) do
                for _, v in ipairs({ -128, 127 }) do
                    ffi.fill(W, size, c[1]); ffi.fill(x, d_in, v % 256)
                    s[0] = v * d_in
                    k.codes_linear({ ptr = W, m = m, bits = bits, d_in = d_in, d_out = 16 }, x, s, 1, "floats", 1, nil, o)
                    for j = 0, 15 do if o[j] ~= f32(c[2] * v * d_in) then bad[#bad + 1] = bits .. " bits " .. o[j]; break end end
                end
            end
        end
        check(label .. ": 65,536 inputs of the largest codes: no sum passes 32 bits", #bad == 0, table.concat(bad, "; "))
    end
end)

section("codes_linear, wide: the head's 16-bit input", function()
    local bad = {}
    local function compare(d_in, d_out, extreme)
        local p = problem(2, 2, d_in, d_out, extreme)
        local x = floats(d_in)
        for i = 0, d_in - 1 do x[i] = extreme and (extreme == "low" and -1 or 1) or normal() end
        local c, s = codes(2 * d_in), ints(2)
        local step = K.codes16(x, d_in, c, s)
        local want = {}
        for j = 0, d_out - 1 do
            local t = 0
            for i = 0, d_in - 1 do t = t + p.w[j * d_in + i] * (256 * c[i] + c[d_in + i]) end
            want[j + 1] = f32(f32(f32(t) * p.m[j]) * step)
        end
        every(function(k, label)
            local o = floats(d_out)
            k.codes_linear(p.weight, c, s, 2, "wide", step, nil, o)
            if not same_values(o, want) then bad[#bad + 1] = ("%s, %d -> %d"):format(label, d_in, d_out) end
        end)
    end
    compare(16, 16); compare(64, 80); compare(1536, 208); compare(kernels.CODE_MAX_WIDE, 16, "low")
    compare(kernels.CODE_MAX_WIDE, 16, "high")
    check("256 · high + low as one exact sum, up to the longest row", #bad == 0, table.concat(bad, "; "))
    -- a broken row says so to the end: the step is NaN, so is every output
    local p = problem(2, 2, 16, 16)
    every(function(k, label)
        local x, c, s, o = floats(16), codes(32), ints(2), floats(16)
        x[3] = 0 / 0
        local step = k.codes16(x, 16, c, s)
        check(label .. ": codes16's NaN is refused as the factor", step ~= step
            and not pcall(k.codes_linear, p.weight, c, s, 2, "wide", step, nil, o))
    end)
end)

section("codes_row: a row of a table as floats", function()
    local bad = {}
    for _, bits in ipairs({ 2, 4, 8 }) do
        local S = 8 / bits
        for _, groups in ipairs({ 1, 5, 32 }) do
            local n = 4 * S * groups
            local p = problem(bits, 1, n, 32)
            local line, scale = ffi.new("uint8_t[?]", n * bits / 8), f32(normal())
            local row21 = p.weight.ptr + n * 2 * bits + 4 * 5   -- (the 6th of the second tile, a group every 64 bytes)
            for k = 0, groups - 1 do ffi.copy(line + 4 * k, row21 + 64 * k, 4) end   -- (and on its own: side by side)
            line = bytes_at_fence(line)
            local set, before, added = {}, {}, {}
            for i = 0, n - 1 do
                set[i + 1], before[i + 1] = f32(p.w[21 * n + i] * scale), f32(normal())
                added[i + 1] = f32(before[i + 1] + set[i + 1])
                if set[i + 1] == 0 then set[i + 1] = scale < 0 and -1 / math.huge or 0 end
            end
            every(function(k, label)
                local a, b, c = floats(n), floats(n), floats(n)
                for i = 0, n - 1 do b[i], c[i] = before[i + 1], before[i + 1] end
                k.codes_row(row21, 64, bits, n, scale, false, a)
                k.codes_row(line, 4, bits, n, scale, true, b)
                k.codes_row(line, 4, bits, n, scale, false, c)
                if not (same_values(a, set) and same_values(b, added) and same_values(c, set)) then
                    bad[#bad + 1] = ("%s, %d bits, %d values"):format(label, bits, n)
                end
            end)
        end
    end
    check("row 21 out of its tile, and lying on its own; written and added", #bad == 0, table.concat(bad, "; "))
    every(function(k, label)
        local line, o = bytes_at_fence(ffi.new("uint8_t[4]", { 0, 1, 2, 3 })), floats(4)
        k.codes_row(line, 4, 8, 4, 0 / 0, false, o)
        check(label .. ": a scale that is no number gives the one NaN", ffi.cast("uint32_t *", o)[0] == 0x7fc00000)
    end)
end)

section("scale: x · s in place", function()
    local bad = {}
    for _, n in ipairs({ 0, 1, 17, 1536, 40000 }) do
        local x, s, want = floats(n), f32(0.7312), {}
        for i = 0, n - 1 do x[i] = normal(); want[i + 1] = f32(x[i] * s) end
        every(function(k, label)
            local y = floats(n)
            ffi.copy(y, x, 4 * n)
            k.scale(y, n, s)
            if not same_values(y, want) then bad[#bad + 1] = label .. ", " .. n end
        end)
    end
    check("0 to 40,000 values", #bad == 0, table.concat(bad, "; "))
    every(function(k, label)
        local y = floats(3)
        ffi.cast("uint32_t *", y)[1] = 0xffc00001
        k.scale(y, 3, 2)
        check(label .. ": a NaN with a payload leaves as the one NaN", ffi.cast("uint32_t *", y)[1] == 0x7fc00000)
    end)
end)

section("attention with a window: a row sees its last positions only", function()
    -- against the definition in doubles: softmax over the window, the values' weighted sum; F16 caches rounded as stored
    local function reference(Q, Kv, Vv, n, nh, group, hd, npos, window)
        local nkv, out = nh / group, {}
        for t = 0, n - 1 do
            local last = npos - n + t
            local first = math.max(0, last - window + 1)
            for i = 0, nh - 1 do
                local kvh, s, top = math.floor(i / group), {}, -math.huge
                for j = first, last do
                    local d = 0
                    for e = 0, hd - 1 do d = d + Q[(t * nh + i) * hd + e] * Kv[(j * nkv + kvh) * hd + e] end
                    s[j] = d
                    top = math.max(top, d)
                end
                local total = 0
                for j = first, last do s[j] = math.exp(s[j] - top); total = total + s[j] end
                for e = 0, hd - 1 do
                    local v = 0
                    for j = first, last do v = v + s[j] / total * Vv[(j * nkv + kvh) * hd + e] end
                    out[#out + 1] = v
                end
            end
        end
        return out
    end
    local far, differ, open_differs, runs = {}, {}, {}, 0
    for _, c in ipairs({
        -- kind, rows, heads, group, head size, positions, window
        { "f16", 1, 8, 8, 16, 40, 12 }, { "f16", 5, 8, 8, 16, 40, 12 }, { "f16", 20, 2, 1, 32, 30, 1 },
        { "f16", 1, 2, 2, 32, 600, 100 }, { "f16", 37, 2, 2, 16, 600, 100 }, { "f16", 17, 2, 2, 16, 900, 512 },
        { "f16", 1, 2, 2, 16, 769, 512 }, { "f16", 1, 2, 2, 16, 768, 512 }, { "f16", 16, 2, 2, 16, 783, 512 },
        { "f32", 1, 4, 4, 16, 700, 300 }, { "f32", 19, 4, 4, 32, 700, 300 }, { "f32", 6, 2, 2, 18, 300, 40 },
        { "q8_0", 1, 2, 2, 32, 600, 100 }, { "q8_0", 18, 2, 2, 32, 600, 100 },
    }) do
        local kv, n, nh, group, hd, npos, window = c[1], c[2], c[3], c[4], c[5], c[6], c[7]
        local name = ("%s, %d rows, %d heads of %d, %d positions, window %d"):format(kv, n, nh, hd, npos, window)
        local ctx = math.ceil(npos / 256) * 256
        local width = nh / group * hd
        local Q, Kf, Vf = floats(n * nh * hd), floats(npos * width), floats(npos * width)
        local f16 = kernels.load({ kernels = "pure" })
        for i = 0, n * nh * hd - 1 do Q[i] = normal() * 0.7 end
        for i = 0, npos * width - 1 do Kf[i], Vf[i] = normal() * 0.7, normal() end
        local kb, vb = kernels.kv_bytes(kv, ctx, nh / group, hd)
        local Kc, Vc = FENCE.alloc(kb, "uint8_t *"), FENCE.alloc(vb, "uint8_t *")
        local kt = kernels.KV[kv].k
        if kt == "f32" then ffi.copy(Kc, Kf, 4 * npos * width) else f16.quant(kt, Kf, npos, width, Kc) end
        f16.store_v(kv, Vf, npos, width, Vc, 0, ctx)
        local Qr = Q   -- (q and K as the cache's type rounds them: the definition's own inputs)
        if kt ~= "f32" then
            local qb = FENCE.alloc(kernels.row_bytes(kt, n * nh * hd), "uint8_t *")
            Qr = floats(n * nh * hd)
            f16.quant(kt, Q, n, nh * hd, qb); f16.dequant(kt, qb, n * nh * hd, Qr)
            f16.dequant(kt, Kc, npos * width, Kf)
        end
        local want = reference(Qr, Kf, Vf, n, nh, group, hd, npos, window)
        local first
        every(function(k, label)
            local S, A = floats(kernels.attn_scratch(ctx, hd)), floats(n * nh * hd)
            k.attention(kv, true, Q, n, nh, group, hd, Kc, Vc, ctx, npos, ctx, 1, S, nil, nil, A, window)
            local err, size = 0, 0
            for i = 1, #want do err = math.max(err, math.abs(A[i - 1] - want[i])); size = math.max(size, math.abs(want[i])) end
            if not (err <= 0.002 * size) then far[#far + 1] = ("%s: %s, off by %.4f"):format(label, name, err / size) end
            if not first then first = A
            elseif not NT.same_floats(first, A, #want) then differ[#differ + 1] = label .. ": " .. name end
            -- a window that holds every position is no window
            local B, C = floats(n * nh * hd), floats(n * nh * hd)
            k.attention(kv, true, Q, n, nh, group, hd, Kc, Vc, ctx, npos, ctx, 1, S, nil, nil, B, npos)
            k.attention(kv, true, Q, n, nh, group, hd, Kc, Vc, ctx, npos, ctx, 1, S, nil, nil, C)
            if not NT.same_floats(B, C, #want) or NT.same_floats(A, C, #want) then open_differs[#open_differs + 1] = label .. ": " .. name end
            runs = runs + 1
        end)
    end
    check(("near the definition (%d runs)"):format(runs), #far == 0, table.concat(far, "; ", 1, math.min(4, #far)))
    check("the twin's bits on every build and thread count", #differ == 0, table.concat(differ, "; ", 1, math.min(4, #differ)))
    check("a window over every position gives what none gives, a real one does not", #open_differs == 0,
        table.concat(open_differs, "; ", 1, math.min(4, #open_differs)))

    local Q, Kc, Vc, S, A = floats(16), floats(256 * 16), floats(256 * 16), floats(kernels.attn_scratch(256, 16)), floats(16)
    local kq = floats(256)
    local function run(window, causal, trace) return (pcall(K.attention, "f32", causal, Q, 1, 1, 1, 16, Kc, Vc, 256, 9, 256, 1, S, trace, nil, A, window)) end
    check("refused: a window of 0 or no whole number, without the causal mask, with a trace", run(4, true) and not run(0, true)
        and not run(1.5, true) and not run(4, false) and not run(4, true, kq))
    -- the library as it ships: near its exact answer (arm64's fast attention), a window or not
    if NAT.S then
        for i = 0, 15 do Q[i] = normal() end
        local Q4, A4, B4 = floats(5 * 16), floats(5 * 16), floats(5 * 16)
        for i = 0, 5 * 16 - 1 do Q4[i] = normal() end
        for i = 0, 256 * 16 - 1 do Kc[i], Vc[i] = normal(), normal() end
        NAT.N.attention("f32", true, Q4, 5, 1, 1, 16, Kc, Vc, 256, 200, 256, 1, S, nil, nil, A4, 50)
        NAT.S.attention("f32", true, Q4, 5, 1, 1, 16, Kc, Vc, 256, 200, 256, 1, S, nil, nil, B4, 50)
        check("as shipped: near the exact answer", NT.cosine(B4, NT.floats_of(A4, 80), 80) > 0.99999)
    end
end)

T.finish()
