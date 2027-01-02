-- eval/tests/test_nn_delta.lua — the kernels of a gated delta net (plan 20.2: the layers of Qwen3.5 that are not
-- attention; nnkern/delta.h and its pure-Lua twin, behind luamemo.nn.kernels): k.silu, k.gate, k.conv, k.delta_gates,
-- k.delta.
--
-- Each answer is checked three ways: against values worked out by hand, where the arithmetic is exact; against the
-- definition in doubles, near; and the twin against the C library, built for this CPU and --portable, at 1 and 3
-- threads, bit for bit. (Against ggml's own operations: eval/nn/kern_check.c.) Every buffer ends where memory with no
-- access begins, so a kernel that reads or writes past one faults here.
--
--   luajit eval/tests/run.lua --only nn_delta

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn delta")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")
local NT = require("eval.nn.nn_test")

local base = H.project("nn_delta")
local NAT, _, every = NT.sets(base)
local K = NAT.K

local _, normal, irand = NT.random(20270101)
local FENCE = NT.fenced()
section = FENCE.section(section)
-- n floats at the fence: f(i) for each, or the list's, or zeros
local function floats(n, f)
    local p = FENCE.alloc(4 * n, "float *")
    for i = 0, n - 1 do p[i] = type(f) == "table" and f[i + 1] or type(f) == "function" and f(i) or 0 end
    return p
end
local function copy(p, n) local c = floats(n); ffi.copy(c, p, 4 * n); return c end
local function text(p, n) return table.concat(NT.floats_of(p, n), " ") end
-- what is not the twin's bits, or is further than `tol` from want(i) (a double; nil: not asked)
local function compare(bad, label, got, twin, n, want, tol)
    local same, at = NT.same_floats(got, twin, n)
    if not same then bad[#bad + 1] = ("%s: value %d is not the twin's"):format(label, at) end
    for i = 0, want and n - 1 or -1 do
        if not (math.abs(got[i] - want(i)) <= tol * (1 + math.abs(want(i)))) then
            bad[#bad + 1] = ("%s: value %d is %g, not %g"):format(label, i, got[i], want(i))
            return
        end
    end
end
local function none(name, bad) check(name, #bad == 0, table.concat(bad, "; ", 1, math.min(4, #bad))) end

if not NAT.built then
    io.write("[SKIP] the native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n")
end

section("the interface: nnkern.h's struct, arguments no pointer carries", function()
    check("kernels.DELTA_FIELDS is nnkern.h's struct nn_delta", NT.struct_is("nn_delta", kernels.DELTA_FIELDS))
    local x = floats(64)
    local function refused(f, ...) return not pcall(f, ...) end
    check("silu, gate: a count that is none, a nil pointer", refused(K.silu, x, 1.5, 4, x) and refused(K.silu, x, 1, -1, x)
        and refused(K.silu, nil, 1, 4, x) and refused(K.silu, x, 1, 4, nil) and refused(K.gate, x, x, -1)
        and refused(K.gate, x, nil, 4) and not refused(K.silu, x, 0, 4, x) and not refused(K.gate, x, x, 0))
    check("conv: no taps, a negative count, a nil pointer", refused(K.conv, x, 1, 4, x, 0, x)
        and refused(K.conv, x, -1, 4, x, 4, x) and refused(K.conv, x, 1, 4, nil, 4, x)
        and refused(K.conv, x, 2 ^ 31 - 2, 1, x, 4, x) and not refused(K.conv, x, 0, 4, x, 4, x))
    check("delta_gates: no heads, a nil pointer", refused(K.delta_gates, x, x, 1, 0, x, x)
        and refused(K.delta_gates, x, x, 1, 1, nil, x) and not refused(K.delta_gates, x, x, 0, 1, x, x))
    local function delta(rows, heads, kheads, n, eps, S) return K.delta(S or x, x, x, x, rows, heads, kheads, n, eps, x) end
    check("delta: heads that are no multiple of q's and k's, no size, a negative or NaN epsilon, a row past 2^31 values",
        refused(delta, 1, 3, 2, 4, 1e-6) and refused(delta, 1, 2, 2, 0, 1e-6) and refused(delta, 1, 2, 2, 4, -1)
            and refused(delta, 1, 2, 2, 4, 0 / 0) and refused(delta, 1, 2 ^ 20, 1, 2 ^ 12, 1e-6)
            and refused(delta, 1, 0, 1, 4, 1e-6) and not refused(delta, 0, 2, 2, 4, 1e-6))
    check("delta: a nil state", refused(K.delta, nil, x, x, x, 1, 1, 1, 1, 0, x))
end)

section("by hand", function()
    every(function(k, who)
        -- silu(0) = 0, silu(100) = 100, by the vector exp (16 values) and by libm's (the 17th); sigmoid(0) = 1/2
        local y = floats(17)
        k.silu(floats(17, function(i) return i % 2 == 0 and 0 or 100 end), 1, 17, y)
        local ok = true
        for i = 0, 16 do ok = ok and y[i] == (i % 2 == 0 and 0 or 100) end
        check(who .. ": silu of 0 and 100", ok, text(y, 17))
        local x = floats(3, { 8, -3, 5 })
        k.gate(x, floats(3, { 0, 200, -200 }), 3)
        check(who .. ": gate by 0, 200, -200: a half, all, none", x[0] == 4 and x[1] == -3 and x[2] == 0, text(x, 3))
        -- two channels, 4 taps, 2 rows after the 3 before them: 1·w0 + 2·w1 + 3·w2 + 4·w3, then one row on
        local out = floats(4)
        k.conv(floats(10, { 1, 10, 2, 20, 3, 30, 4, 40, 5, 50 }), 2, 2, floats(8, { 1, 0, 10, 0, 100, 0, 1000, 1 }), 4, out)
        check(who .. ": conv of two rows and two channels", text(out, 4) == "4321 40 5432 50", text(out, 4))
        -- softplus(100) = 100, where 1 + e^100 is past a float (so the rule for values above 20 is what answers), times
        -- -1/64: e^(-1.5625); softplus(0) = log 2, times -1: 1/2. b = sigmoid
        local g, b = floats(4, { 99, 1, 99, 1 }), floats(4, { 0, 200, -200, 0 })
        k.delta_gates(g, b, 2, 2, floats(2, { 1, -1 }), floats(2, { -1 / 64, -1 }))
        check(who .. ": delta_gates of 2 rows of 2 heads", math.abs(g[0] - math.exp(-1.5625)) < 1e-7 and g[2] == g[0]
            and math.abs(g[1] - 0.5) < 1e-7 and g[3] == g[1] and text(b, 4) == "0.5 1 0 0.5", text(g, 4) .. " / " .. text(b, 4))
        -- One head of 4 values. Token 1 writes v = (1, 2, 3, 4) under k = (2, 0, 0, 0) → (1, 0, 0, 0), all of the
        -- correction, and asks for it; token 2 halves the state, writes nothing (b 0) and asks for it with q = (−8, 0, 0,
        -- 0) → (−1, 0, 0, 0); token 3 asks for another key. Each answer over √4.
        local S, a = floats(16), floats(12)
        local X = floats(36, { 2, 0, 0, 0,  2, 0, 0, 0,  1, 2, 3, 4,
                               -8, 0, 0, 0,  0, 4, 0, 0,  9, 9, 9, 9,
                               0, 0, 16, 0,  0, 4, 0, 0,  9, 9, 9, 9 })
        k.delta(S, X, floats(3, { 1, 0.5, 1 }), floats(3, { 1, 0, 0 }), 3, 1, 1, 4, 0, a)
        check(who .. ": delta: written, halved and read back, another key empty",
            text(a, 12) == "0.5 1 1.5 2 -0.25 -0.5 -0.75 -1 0 0 0 0", text(a, 12))
        check(who .. ": delta: the state holds it, transposed; q and k are at length 1 in x, v as it was",
            S[0] == 0.5 and S[4] == 1 and S[8] == 1.5 and S[12] == 2 and S[1] == 0
                and text(X, 12) == "1 0 0 0 1 0 0 0 1 2 3 4" and X[12] == -1 and X[17] == 1, text(X, 18))
        -- an epsilon that counts: q = k = (3, 0, 0, 0) over sqrt(9 + 16) is 0.6, so v comes back as 0.6 · 0.6 · v / √4
        local Xe, ae, ok_e = floats(12, { 3, 0, 0, 0,  3, 0, 0, 0,  1, 2, 3, 4 }), floats(4), true
        k.delta(floats(16), Xe, floats(1, { 1 }), floats(1, { 1 }), 1, 1, 1, 4, 16, ae)
        for i = 0, 3 do ok_e = ok_e and math.abs(ae[i] - 0.18 * (i + 1)) < 1e-6 end
        check(who .. ": delta: an epsilon of 16 under the root, whole", ok_e and math.abs(Xe[0] - 0.6) < 1e-7
            and math.abs(Xe[4] - 0.6) < 1e-7, text(ae, 4) .. " / " .. text(Xe, 8))
    end)
end)

section("silu, gate, conv, delta_gates: near the definition, the twin's bits everywhere", function()
    local function sigmoid(v) return 1 / (1 + math.exp(-v)) end
    local bad, runs = {}, 0
    for it = 1, 24 do
        local rows, n = 1 + it % 4, it <= 12 and it + 8 or 300 + irand(900)
        local m = rows * n
        local x, g = floats(m, function() return normal() * it end), floats(m, function() return normal() * it end)
        local twin, gated = floats(m), copy(x, m)
        K.silu(x, rows, n, twin); K.gate(gated, g, m)
        every(function(k, who)
            local y, z = copy(x, m), copy(x, m)
            k.silu(y, rows, n, y)   -- (in place)
            k.gate(z, g, m)
            compare(bad, who .. " silu", y, twin, m, function(i) return x[i] * sigmoid(x[i]) end, 1e-5)
            compare(bad, who .. " gate", z, gated, m, function(i) return x[i] * sigmoid(g[i]) end, 1e-5)
            runs = runs + 1
        end)
    end
    none(("silu and gate (%d runs of 1–4 rows of 9–1,200 values)"):format(runs), bad)

    bad, runs = {}, 0
    for it = 1, 24 do
        local taps, width, rows = it % 2 == 0 and 4 or 1 + it % 9, 1 + irand(it % 6 == 0 and 900 or 60), 1 + irand(30)
        local x = floats((rows + taps - 1) * width, function() return normal() end)
        local w = floats(taps * width, function() return normal() end)
        local twin = floats(rows * width)
        K.conv(x, rows, width, w, taps, twin)
        local function want(i)
            local s = 0
            for j = 0, taps - 1 do s = s + x[i + j * width] * w[i % width + j * width] end
            return s
        end
        every(function(k, who)
            local y = floats(rows * width)
            k.conv(x, rows, width, w, taps, y)
            compare(bad, who, y, twin, rows * width, want, 1e-5)
            runs = runs + 1
        end)
    end
    none(("conv (%d runs of 1–9 taps)"):format(runs), bad)

    bad, runs = {}, 0
    for it = 1, 12 do
        local heads, rows = 1 + irand(20), it % 3 == 0 and 100 or 1 + irand(9)
        local m = heads * rows
        local g, b = floats(m, function() return normal() * 15 end), floats(m, function() return normal() * 4 end)
        local dt, a = floats(heads, function() return normal() end), floats(heads, function() return -math.abs(normal()) / 9 end)
        local tg, tb = copy(g, m), copy(b, m)
        K.delta_gates(tg, tb, rows, heads, dt, a)
        every(function(k, who)
            local yg, yb = copy(g, m), copy(b, m)
            k.delta_gates(yg, yb, rows, heads, dt, a)
            compare(bad, who .. " g", yg, tg, m, function(i)
                return math.exp(math.log(1 + math.exp(g[i] + dt[i % heads])) * a[i % heads])
            end, 1e-5)
            compare(bad, who .. " b", yb, tb, m, function(i) return sigmoid(b[i]) end, 1e-6)
            runs = runs + 1
        end)
    end
    none(("delta_gates (%d runs)"):format(runs), bad)
end)

-- a layer's rows, and what the definition (NT.delta_step) makes of them in doubles: the answers and the state
local function case(rows, heads, kheads, n, eps, zero)
    local width = (2 * kheads + heads) * n
    local c = { rows = rows, heads = heads, kheads = kheads, n = n, eps = eps, width = width }
    c.x = floats(rows * width, function() return normal() end)
    c.g = floats(rows * heads, function() return 0.5 + irand(1000) / 2000 end)
    c.b = floats(rows * heads, function() return irand(1000) / 1000 end)
    c.S = floats(heads * n * n, function() return zero and 0 or normal() end)
    c.want_S, c.want = NT.floats_of(c.S, heads * n * n), {}   -- (lists from 1)
    for t = 0, rows - 1 do
        local out = NT.delta_step({ size = n, heads = heads, kheads = kheads }, NT.floats_of(c.x + t * width, width), c.want_S,
            NT.floats_of(c.g + t * heads, heads), NT.floats_of(c.b + t * heads, heads), eps)
        for _, v in ipairs(out) do c.want[#c.want + 1] = v end
    end
    return c
end
-- the kernel over the rows in calls of `step` rows → out, S, x
local function run(k, c, step)
    local S, x = copy(c.S, c.heads * c.n * c.n), copy(c.x, c.rows * c.width)
    local out = floats(c.rows * c.heads * c.n)
    for t = 0, c.rows - 1, step do
        k.delta(S, x + t * c.width, c.g + t * c.heads, c.b + t * c.heads, math.min(step, c.rows - t), c.heads, c.kheads,
            c.n, c.eps, out + t * c.heads * c.n)
    end
    return out, S, x
end

section("delta: near the definition, the twin's bits everywhere, a prompt in any pieces", function()
    local bad, cut, runs = {}, {}, 0
    -- { rows, heads, kheads, n }: the models' size, sizes with a rest past the last 64 values and below 64, more rows
    -- than one run of the kernel takes (16), heads that share their q and k
    for it, s in ipairs({ { 1, 2, 2, 128 }, { 19, 2, 1, 128 }, { 5, 4, 2, 64 }, { 33, 3, 3, 16 }, { 17, 6, 2, 7 }, { 3, 2, 2, 70 },
                          { 16, 2, 1, 99 }, { 40, 1, 1, 1 }, { 2, 3, 1, 192 } }) do
        local c = case(s[1], s[2], s[3], s[4], it % 2 == 0 and 1e-6 or 1e-5, it % 3 == 0)
        local outs, states = c.rows * c.heads * c.n, c.heads * c.n * c.n
        local tout, tS, tx = run(K, c, c.rows)
        every(function(k, who)
            local name = ("%s, %d rows of %d/%d heads of %d"):format(who, s[1], s[2], s[3], s[4])
            local out, S, x = run(k, c, c.rows)
            compare(bad, name, out, tout, outs, function(i) return c.want[i + 1] end, 1e-4)
            compare(bad, name .. ", state", S, tS, states, function(i) return c.want_S[i + 1] end, 1e-4)
            compare(bad, name .. ", x", x, tx, c.rows * c.width)
            for _, step in ipairs({ 1, 7 }) do
                local o2, S2 = run(k, c, step)
                if not (NT.same_floats(o2, out, outs) and NT.same_floats(S2, S, states)) then
                    cut[#cut + 1] = name .. " in calls of " .. step
                end
            end
            runs = runs + 1
        end)
    end
    none(("outputs, state, and q and k at length 1 (%d runs)"):format(runs), bad)
    none("the rows one at a time, or seven, give the same bits as all in one call", cut)
end)

section("a NaN with a payload, an infinity: one NaN out, where the value belongs", function()
    local NAN, CANON = 0xfff80001, 0x7fc00000
    local function plant(p, i) ffi.cast("uint32_t *", p)[i] = NAN end
    local function bits(p, i) return ffi.cast("uint32_t *", p)[i] end
    every(function(k, who)
        local one = function() return 1 end
        local x, y = floats(20, one), floats(20)
        plant(x, 3); plant(x, 18)   -- (one among the sixteens, one in the rest)
        k.silu(x, 1, 20, y)
        check(who .. ": silu", bits(y, 3) == CANON and bits(y, 18) == CANON and y[2] == y[4] and y[2] == y[2])
        local z = floats(4, one)
        plant(z, 1)
        k.gate(z, x, 4)
        check(who .. ": gate, in the values and in the gate", bits(z, 1) == CANON and bits(z, 3) == CANON and z[0] == z[2])
        local c, o = floats(5 * 2, one), floats(2 * 2)
        plant(c, 1)   -- (channel 1 of the first row: only the first output row reaches back to it)
        k.conv(c, 2, 2, floats(8, one), 4, o)
        check(who .. ": conv", o[0] == 4 and bits(o, 1) == CANON and o[2] == 4 and o[3] == 4)
        local g, b = floats(2, one), floats(2, one)
        plant(g, 0); plant(b, 1)
        k.delta_gates(g, b, 1, 2, floats(2), floats(2, one))
        check(who .. ": delta_gates", bits(g, 0) == CANON and bits(b, 1) == CANON and g[1] == g[1] and b[0] == b[0])
        -- a NaN in one value of v spoils that output of its head, in this row and the next (the state keeps it)
        local n = 64
        local X, S, out = floats(2 * 4 * n, one), floats(2 * n * n), floats(2 * 2 * n)
        plant(X, (2 + 1) * n + 5)   -- (row 0: q, k, v of head 0, then v of head 1)
        k.delta(S, X, floats(4, one), floats(4, function() return 0.5 end), 2, 2, 1, n, 1e-6, out)
        local nans = 0
        for i = 0, 4 * n - 1 do if bits(out, i) == CANON then nans = nans + 1 end end
        check(who .. ": delta", nans == 2 and bits(out, n + 5) == CANON and bits(out, 3 * n + 5) == CANON, nans)
    end)
end)

T.finish()
