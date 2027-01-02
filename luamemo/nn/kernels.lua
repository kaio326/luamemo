-- luamemo.nn.kernels — the own engine's arithmetic, native or pure Lua, behind one interface (plan Phase 6.6).
-- The native library is nnkern/nnkern.c, put at <data dir>/native/nnkern.so by `memo nn install` (luamemo.nn.install: a
-- release's prebuilt one, or nnkern/build.sh run here) or by nnkern/build.sh itself; without it the pure-Lua twin
-- (luamemo.nn.kernels_pure) gives the same results, slower. What the kernels compute is llama.cpp's arithmetic on the
-- same file (D17): see nnkern.c's header; but the kernels of whole numbers (k.codes …) are luamemo's own, for a model
-- llama.cpp has no kernels for. On arm64 the native library may round some sums differently, to be fast there: k.exact.
--
--   local k, why = kernels.load({ kernels = "auto" | "native" | "pure", path = "/…/nnkern.so" })
--       auto (the default): the native library when it is there, else the twin. A library that is there but can't be
--       used (it fails to load, was built for another ABI, lacks a kernel, or needs an instruction set this CPU does
--       not have — kernels.ISA: a library built on another machine, which run here would die of SIGILL) is an error
--       that names it, in auto and native mode (pure never loads it): a stale build is reported, never silently
--       replaced by something forty times slower, and never run. The default place is not used when it depends on
--       the working directory (HOME unset, XDG_DATA_HOME relative): auto takes the twin, native says why. What is wrong
--       in the default place comes with the command that puts it right: memo nn install.
--   kernels.ISA, kernels.ISA_ORDER       nnkern.h's NN_ISA_* by nnkern/build.sh's --isa names, and their order
--   kernels.symbols()                    every function a native library must export (load checks each one)
--   k.name, k.path                       "native" (and its path) or "pure"
--   k.isa_built, k.isa_cpu               native: the instruction sets the library was built for, and those this CPU
--                                        offers (kernels.isa_names: "v2,v3,…", "" for the baseline)
--   k.exact([on])                        whether k.linear of weights over a Q8_0 input ("q8_0", "q5_0", "q4_0", "iq4_nl"
--                                        and the last two's "…x8") and k.attention give the twin's bits. True, and
--                                        nothing changes it, for the twin and for a library without the fast path. An
--                                        arm64 library built with dotprod and fp16 has one (plan 7.14) and starts with
--                                        false: sums made for that CPU, the same numbers up to rounding, about as far
--                                        from the twin's as llama.cpp's ARM build is. true / false: choose, for
--                                        everything this process computes with the library; no argument: ask. → what is
--                                        in force
--   k.quant(vtype, x, rows, n, out)      input rows of n floats → rows in vtype ("f16", "bf16", "q8_0", "q8_k"; "f16f",
--                                        "bf16f": each value rounded to F16 / BF16 and kept as a float, the input of a
--                                        batch of F16 / BF16 — the same numbers, widened once instead of at every load)
--   k.linear(wtype, xq, rows, d_in, W, d_out, bias, out)
--                                        out[r][j] = dot(input row r, weight row j) (+ bias[j]); xq in VEC[wtype],
--                                        as k.quant writes it (a Q8_0 / Q8_K input never holds −128, which the native
--                                        integer dots assume, as ggml's do; the weights may hold any byte).
--                                        wtype "q2_kx8", "q4_kx8": Q2_K / Q4_K weights as llama.cpp computes them
--                                        once repacked (kernels.matmul_type; a batch's first rows − rows % 4 rows as
--                                        its gemm, the rest as its gemv); "iq4_nlx8", "q4_0x8": IQ4_NL / Q4_0
--                                        weights repacked (their gemm and gemv give an output the same bits);
--                                        "f32x16", "f16x16", "bf16x16": a batch of F32 / F16 / BF16 as llama.cpp
--                                        computes it (llamafile's tinyBLAS); "q2_kt" …
--                                        "q6_kt", "iq4_xst": a batch of Q2_K … Q6_K, IQ4_XS (ggml's tiled matmul) —
--                                        both chosen by kernels.batch_type
--   k.dequant(wtype, src, n, out)        n values of a weight type → floats
--   The graph's operations take rows (plan 7.4: a prompt's tokens at once), each row computed as one is:
--   k.rms_norm(x, rows, n, eps, w, out)  RMS norm of rows of n floats, times the weight w
--   k.rope_cache(pos, rows, freq_base, n_dims, cache)
--                                        row r (positions pos + r), n_dims floats: cache[2i], cache[2i+1] = cos, sin of
--                                        that position's angle i (n_dims / 2 pairs)
--   k.rope(x, rows, heads, hd, n_dims, halves, cache)
--                                        RoPE in place on rows of heads × hd floats, row r with cache row r: the first
--                                        n_dims values of a head turn, the rest stay; the pairs are neighbours, or with
--                                        halves true values i and i + n_dims / 2 (llama.cpp's NORM and NEOX)
--   k.fwht(x, rows, width, n)            in place on rows of width floats: each run of n (a power of 2 dividing width)
--                                        times the n × n Hadamard matrix over √n (kernels.kv_rot says when)
--   k.softmax(s, n, npad, scale)         attention's softmax in place on n scores, of a row llama.cpp makes npad long
--   k.swiglu(g, u, rows, n, out)         out = silu(g)·u on rows of n (out may be u)
--   k.add(x, y, n)                       x = x + y (the residual)
--   k.attention(kv, causal, Q, n, nh, group, hd, Kc, Vc, ctx, npos, npad, scale, S, kq, kp, A[, window])
--                                        one layer's attention for n rows, every head (blocks of rows of a head shared
--                                        among the threads): the rows are the last n of npos positions, already in the
--                                        cache of ctx positions and kind kv (kernels.KV: K position by position,
--                                        llama.cpp's [ctx][nh / group][hd], k.quant's rows in the kind's K type; V
--                                        transposed in blocks of kernels.KV_BLOCK positions, [blocks][nh / group ·
--                                        hd][KV_BLOCK], k.store_v; kernels.kv_bytes);
--                                        causal true: row t sees npos − n + t + 1 positions (a language model's
--                                        mask); false: every row sees all npos (BERT's). Head i of a row of Q
--                                        (nh heads of hd floats) against kv head i / group: K·q, the softmax as
--                                        k.softmax with scale in a row of npad, V·p — each as llama.cpp computes that
--                                        many rows with flash attention off (nnkern.c's nn_attention: one row = the
--                                        generation step's dots; two or more = llamafile's tinyBLAS where llama.cpp
--                                        takes it). Scratch S: kernels.attn_scratch(ctx, hd) floats (a slot for each
--                                        thread). kq, kp: nil, or n·nh rows of npad floats (row t·nh + i) whose first
--                                        visible ones get the scores before / probabilities after the softmax (a
--                                        trace). Q and A: n rows of nh·hd floats. window (a causal attention, without
--                                        a trace): a row sees only the last `window` of its positions, itself included
--   k.store_v(kv, x, rows, width, Vc, pos, ctx)  rows of width floats (a position's every kv head) into the V of a
--                                        cache of ctx positions as positions pos … pos + rows − 1: value c of row r at
--                                        ((p / KV_BLOCK)·width + c)·KV_BLOCK + p % KV_BLOCK, p = pos + r, as halves
--                                        (k.quant's "f16" numbers) or floats, as the kind kv holds V
--   kernels.KV[kv]                       the kinds of cache: "f16" (llama.cpp's default), "f32", "q8_0" (K Q8_0, V
--                                        F16: llama.cpp's --cache-type-k q8_0, about half of F16's K; heads of a
--                                        multiple of 32 values only) → { id, k = K's type, v = V's type }
--   kernels.kv_rot(kv, hd)               → the n of the k.fwht llama.cpp applies to q and k (after RoPE, before the
--                                        cache) for a cache of kind kv and heads of hd values, or nil: none. A
--                                        rotation of both leaves q·k as it was and spreads a head's outliers over its
--                                        values, which a block's one scale then rounds less
--   kernels.kv_bytes(kv, ctx, nkv, hd)   → the bytes of one layer's K, those of its V, for ctx positions (rounded up
--                                        to whole blocks) | nil, why; untouched pages of a mapped buffer cost no memory
--   k.layer_norm(x, n, eps, w, b, out)   BERT's layer norm of n floats, times w, plus b (b may be nil; out may be x)
--   k.gelu(x, n, out)                    GELU as llama.cpp's table gives it (out may be x)
--   k.scale(x, n, s)                     x = x·s
--   k.silu(x, rows, n, out)              silu(x) on rows of n (out may be x)
--   k.gate(x, g, n)                      x = x·sigmoid(g)
--   A gated delta net (plan 20.2, Qwen3.5's layers without attention; nnkern/delta.h):
--   k.conv(x, rows, width, w, taps, out) a short convolution along the rows, each of the width channels on its own: row
--                                        r, channel c of out = Σ_j x[r + j][c] · w[j][c], j < taps. x holds taps − 1
--                                        rows more than rows: the ones before the first. w: [taps][width]
--   k.delta_gates(g, b, rows, heads, dt, a)
--                                        in place on rows of heads floats: g = exp(softplus(g + dt)·a), how much of a
--                                        head's state a token leaves; b = sigmoid(b), how much of its correction it
--                                        writes (dt, a: heads floats)
--   k.delta(S, x, g, b, rows, heads, kheads, n, eps, out)
--                                        the tokens' rows, one after the other, through the heads' states S, [heads][n]
--                                        [n] floats (all 0 at the start; no number of it may be read in Lua: a NaN
--                                        there is any NaN). x: rows of kheads q, kheads k, heads v of n floats; q and k
--                                        are scaled to length 1 in place (eps: the model's norms'), and head h takes the
--                                        q and k of h mod kheads. g, b as k.delta_gates leaves them; out: rows of
--                                        heads·n floats. The rows in one call or in several: the same bits
--   A model whose matmuls work on whole numbers (plan 8.7b, luamemo.nn.gemma4): rows of 8-bit codes, each with the
--   sum of its codes (int8_t *q, int32_t *sum). Whole sums, so the same bits on every build, arm64's fast path too.
--   k.codes(x, rows, n, inv, q, sum)     rows of n floats → codes: x·inv rounded half to even, clipped to −128 … 127
--                                        → how many x were NaN (no code can say so: the caller must stop at any)
--   k.codes_gate(g, u, T, rows, n, q, sum), k.codes_gatef(g, y, T, rows, n, q, sum)
--                                        T[g + 128]·u (codes) or ·y (floats) → codes the same way, and the same
--                                        answer: T a gate's 256 activations, times the scales
--   k.codes16(x, n, q, sum)              n floats → 16-bit codes round(x / step), as two rows of n codes at q (the
--                                        high byte, then the low one) with their two sums; n at most CODE_MAX_WIDE →
--                                        the step: the largest |x| / 32000; NaN when an x is no finite number, 1 when
--                                        every |x| is below 32000·2^−126 (the codes are 0 in both cases)
--   k.codes_linear(w, x, sum, rows, mode, f, q, out)
--                                        rows of codes x (their sums at sum) times the weight w = { ptr, m, bits, d_in,
--                                        d_out }: codes of 2, 4 or 8 bits in kernels.code_tile's layout, one float
--                                        scale m[j] a row. y = (the exact whole sum)·m[j]; mode "codes": y made a code,
--                                        into q and, times f, into out (either may be nil); "floats": y·f into out;
--                                        "wide": x is codes16's two rows (w of 2 bits, d_in at most CODE_MAX_WIDE),
--                                        y·f of the one row they make into out
--   k.codes_row(W, stride, bits, n, scale, add, out)
--                                        one weight row as floats: code·scale into out, or added to it (add true). Its
--                                        groups of 4 bytes are stride bytes apart: 64 in a tile, 4 on its own
--   kernels.code_tile(bits, d_in, d_out) → the bytes of such a weight, the bytes of a tile (16 rows) | nil, why (d_out
--                                        a multiple of 16, d_in of 32 / bits and at most CODE_MAX_IN). Row j's code of
--                                        input i: tile j / 16, byte 64·(i / (4·S)) + 4·(j % 16) + i % 4 of it, bits
--                                        bits·(i / 4 % S) on, S = 8 / bits; stored as code + 2^(bits − 1)
--   k.threads([n])                       compute with n threads, at most kernels.MAX_THREADS (the caller's and n − 1
--                                        workers, plan 7.3): k.linear,
--                                        k.codes_linear, k.attention, k.swiglu, and k.quant, k.store_v and the row
--                                        operations from 16,384 values; no n: ask. → the count in force. Any count gives the same
--                                        bits (each output is one thread's whole dot). The twin computes on the
--                                        caller's thread: 1.
--   k.threads_state()                    → workers running, workers asleep (for the tests)
--   kernels.VEC[wtype]                   the type a weight type's input is converted to (nil for f32: used as is)
--   kernels.matmul_type(wtype, d_out)    the type a weight that only matmuls read is computed as: llama.cpp repacks
--                                        a Q2_K, Q4_K, Q4_0 or IQ4_NL weight whose d_out is a multiple of 8 ("…x8":
--                                        REPACK, below); else wtype
--   kernels.batch_type(wtype, rows, d_out)  the type to compute rows input rows of a matmul as, the way llama.cpp
--                                        does (a batch of F32 / F16 / BF16 with d_out % 4 == 0: "…x16"; of eight
--                                        rows or more of Q2_K … Q6_K or IQ4_XS, not repacked: "…t" — TILED, below)
--   kernels.row_bytes(type, n)           bytes of a row of n values → bytes | nil, why (n not a multiple of the block)
--   kernels.block(type)                  → values per block, bytes per block | nil (a type the kernels don't know)
-- Pointers are FFI pointers; the sizes behind them are the caller's to get right (luamemo.nn.tensor, 6.7) — this
-- checks the types, counts and block multiples, which no pointer carries.

local ffi = require("luamemo.native.loader").ffi
local bit = require("bit")
local util = require("luamemo.util")

local M = {}

M.ABI = 18
-- the instruction sets a build may need (nnkern.h's NN_ISA_*, by build.sh's --isa names): a library needing one that
-- nn_isa_cpu() lacks is refused (x86-64's v2 … avxvnni; arm64's dotprod, fp16, i8mm)
M.ISA = { v2 = 0x01, v3 = 0x02, v4 = 0x04, vnni512 = 0x08, avxvnni = 0x10, dotprod = 0x20, fp16 = 0x40, i8mm = 0x80 }
M.ISA_ORDER = { "v2", "v3", "v4", "vnni512", "avxvnni", "dotprod", "fp16", "i8mm" }
--- NN_ISA_* bits → their names, comma-separated in ISA_ORDER ("" for none); a bit no name has is named by its value
function M.isa_names(bits)
    local out, known = {}, 0
    for _, name in ipairs(M.ISA_ORDER) do
        known = bit.bor(known, M.ISA[name])
        if bit.band(bits, M.ISA[name]) ~= 0 then out[#out + 1] = name end
    end
    local rest = bit.band(bits, bit.bnot(known))
    if rest ~= 0 then out[#out + 1] = ("0x%x"):format(rest) end
    return table.concat(out, ",")
end
M.MAX_THREADS = 64  -- (nnkern.c's NN_MAX_THREADS: the most k.threads takes)
M.ATTN_SLOTS = 64   -- (nnkern.h's NN_ATTN_SLOTS: k.attention's scratch slots, one per thread)
M.ATTN_BLOCK = 16   -- (NN_ATTN_BLOCK: the rows of a head one slot holds)
M.KV_BLOCK = 256    -- (NN_KV_BLOCK: the positions of a block of the cache's V)

--- k.attention's scratch for a cache of ctx positions and heads of hd values: floats
function M.attn_scratch(ctx, hd) return M.ATTN_SLOTS * M.ATTN_BLOCK * (ctx + hd) end

-- The kinds of KV cache, the one list: name → { id = nnkern.h's NN_KV_*, k, v = the types K and V are held in }.
-- "q8_0": K quantised, V as halves — llama.cpp's --cache-type-k q8_0 (it quantises V only with flash attention on)
M.KV = {
    f32  = { id = 0, k = "f32", v = "f32" },
    f16  = { id = 1, k = "f16", v = "f16" },
    q8_0 = { id = 2, k = "q8_0", v = "f16" },
}

-- Every type the kernels know, the one list: type → { values per block, bytes per block, linear = a weight type
-- (nn_linear_<type>), vec = the type its input is converted to (nil: F32 as is), quant = an input type (nn_quant_<type>),
-- dequant = read back as floats (nn_dequant_<type>) }
local TYPE = {
    f32     = { 1, 4, linear = true },
    f16     = { 1, 2, linear = true, vec = "f16", quant = true, dequant = true },
    bf16    = { 1, 2, linear = true, vec = "bf16", quant = true, dequant = true },
    f32x16  = { 1, 4, linear = true },
    f16x16  = { 1, 2, linear = true, vec = "f16f" },
    bf16x16 = { 1, 2, linear = true, vec = "bf16f" },
    f16f    = { 1, 4, quant = true },
    bf16f   = { 1, 4, quant = true },
    q8_0    = { 32, 34, linear = true, vec = "q8_0", quant = true, dequant = true },
    q5_0    = { 32, 22, linear = true, vec = "q8_0", dequant = true },
    iq4_nl  = { 32, 18, linear = true, vec = "q8_0", dequant = true },
    iq4_nlx8 = { 32, 18, linear = true, vec = "q8_0" },
    q4_0    = { 32, 18, linear = true, vec = "q8_0", dequant = true },
    q4_0x8  = { 32, 18, linear = true, vec = "q8_0" },
    q2_k    = { 256, 84, linear = true, vec = "q8_k", dequant = true },
    q2_kx8  = { 256, 84, linear = true, vec = "q8_k" },
    q3_k    = { 256, 110, linear = true, vec = "q8_k", dequant = true },
    q4_k    = { 256, 144, linear = true, vec = "q8_k", dequant = true },
    q4_kx8  = { 256, 144, linear = true, vec = "q8_k" },
    q5_k    = { 256, 176, linear = true, vec = "q8_k", dequant = true },
    q6_k    = { 256, 210, linear = true, vec = "q8_k", dequant = true },
    q2_kt   = { 256, 84, linear = true, vec = "q8_k" },
    q3_kt   = { 256, 110, linear = true, vec = "q8_k" },
    q4_kt   = { 256, 144, linear = true, vec = "q8_k" },
    q5_kt   = { 256, 176, linear = true, vec = "q8_k" },
    q6_kt   = { 256, 210, linear = true, vec = "q8_k" },
    iq4_xs  = { 256, 136, linear = true, vec = "q8_k", dequant = true },
    iq4_xst = { 256, 136, linear = true, vec = "q8_k" },
    q8_k    = { 256, 292, quant = true },
}
-- llama-kv-cache.cpp's rule: K quantised and hd a multiple of 64 → the largest power of 2 from 64 up dividing hd
function M.kv_rot(kv, hd)
    if TYPE[M.KV[kv].k][1] == 1 or hd % 64 ~= 0 then return nil end
    local n = 64
    while hd % (2 * n) == 0 do n = 2 * n end
    return n
end
M.VEC = {}
for t, d in pairs(TYPE) do M.VEC[t] = d.vec end
-- The weight type llama.cpp's arithmetic for `rows` input rows of a matmul with d_out outputs is: a batch (two rows
-- or more) of F32 / F16 / BF16 with d_out a multiple of 4 goes through llamafile's tinyBLAS ("…x16"); a batch of
-- eight rows or more of Q2_K … Q6_K or IQ4_XS (not repacked) through ggml's tiled matmul ("…t", ggml-cpu/tiled, on
-- unless GGML_CPU_TILED_MM=0); anything else is computed row by row as it is.
local BATCH = { f32 = "f32x16", f16 = "f16x16", bf16 = "bf16x16" }
local TILED = { q2_k = "q2_kt", q3_k = "q3_kt", q4_k = "q4_kt", q5_k = "q5_kt", q6_k = "q6_kt", iq4_xs = "iq4_xst" }
-- llama.cpp's CPU backend repacks a weight that only matmuls read when its type and row count allow it; on x86 that
-- is, with d_out a multiple of 8, Q4_0, Q4_K and IQ4_NL (AVX2 or better) and Q2_K (AVX-512 — D17's build; this
-- file's bits do not depend on the CPU) (ggml repack.cpp's optimal repack type). A tensor some other
-- op reads (token_embd, read by get_rows) stays as it is in the file; a tied head is not that tensor but llama.cpp's
-- duplicate of it in the output layer's buffer, read by the matmul only, so it is repacked (plan 7.10, seen on the
-- fixture's tied Q4_K head).
local REPACK = { q4_0 = "q4_0x8", q2_k = "q2_kx8", q4_k = "q4_kx8", iq4_nl = "iq4_nlx8" }
local REPACKED = {}
for _, r in pairs(REPACK) do REPACKED[r] = true end
function M.matmul_type(wt, d_out)
    if REPACK[wt] and d_out % 8 == 0 then return REPACK[wt] end
    return wt
end
function M.batch_type(wt, rows, d_out)
    if rows >= 2 and d_out % 4 == 0 and BATCH[wt] then return BATCH[wt] end
    if rows >= 8 and TILED[wt] then return TILED[wt] end
    return wt
end
--- A type's block → values per block, bytes per block | nil (a type the kernels do not know).
function M.block(t)
    local b = TYPE[t]
    if b then return b[1], b[2] end
end
function M.row_bytes(t, n)
    local b = TYPE[t]
    if not b then return nil, "kernels: unknown type " .. tostring(t) end
    if type(n) ~= "number" or n < 0 or n % b[1] ~= 0 then
        return nil, ("kernels: a %s row holds a multiple of %d values, not %s"):format(t, b[1], tostring(n))
    end
    return n / b[1] * b[2]
end
--- The bytes of one layer's K, and of its V, in a cache of kind kv for ctx positions (whole blocks of KV_BLOCK) of nkv
--- heads of hd values → K's, V's | nil, why (a kind there is not; heads that are no whole blocks of K's type)
function M.kv_bytes(kv, ctx, nkv, hd)
    local t = M.KV[kv]
    if not t then return nil, ("kernels: no cache of kind %s (%s)"):format(tostring(kv), util.names(M.KV)) end
    local kh, why = M.row_bytes(t.k, hd)
    if not kh then return nil, why end
    local heads = math.ceil(ctx / M.KV_BLOCK) * M.KV_BLOCK * nkv
    return heads * kh, heads * M.row_bytes(t.v, hd)
end

-- nn_attention's arguments: nnkern.h's struct nn_attn, field for field (the tests compare them). One pointer instead of
-- sixteen arguments, so none goes on the stack (nnkern.h says why). A type of its own, not a cdef: the twin takes it too.
M.ATTN_FIELDS = [[
    const float *Q;
    const void *Kc, *Vc;
    float *S, *kq, *kp, *A;
    int kv, causal, window, n, nh, group, hd, npos, npad;
    float scale;
]]
local attn_args = ffi.typeof("struct {" .. M.ATTN_FIELDS .. "}")
-- nn_codes_linear's, the same way (nnkern.h's struct nn_codes_linear)
M.CODES_FIELDS = [[
    const int8_t *x;
    const int32_t *sum;
    const uint8_t *W;
    const float *m;
    int8_t *q;
    float *out;
    int bits, rows, d_in, d_out, round, wide;
    float f;
]]
local codes_args = ffi.typeof("struct {" .. M.CODES_FIELDS .. "}")
-- nn_delta's (nnkern.h's struct nn_delta)
M.DELTA_FIELDS = [[
    float *S, *x;
    const float *g, *b;
    float *out;
    int rows, heads, kheads, n;
    float eps;
]]
local delta_args = ffi.typeof("struct {" .. M.DELTA_FIELDS .. "}")

-- (Σ of d_in products of an unsigned 8-bit weight and a code fits 32 bits up to CODE_MAX_IN; 256·high + low of
-- nn_codes16's rows with 2-bit weights up to CODE_MAX_WIDE)
M.CODE_MAX_IN, M.CODE_MAX_WIDE = 65536, 16384
function M.code_tile(bits, d_in, d_out)
    if bits ~= 2 and bits ~= 4 and bits ~= 8 then return nil, "kernels: codes of 2, 4 or 8 bits, not " .. tostring(bits) end
    if type(d_in) ~= "number" or d_in < 1 or d_in % (32 / bits) ~= 0 or d_in > M.CODE_MAX_IN then
        return nil, ("kernels: a row of %d-bit codes holds a multiple of %d values, at most %d, not %s"):format(bits,
            32 / bits, M.CODE_MAX_IN, tostring(d_in))
    end
    if type(d_out) ~= "number" or d_out < 1 or d_out % 16 ~= 0 then
        return nil, ("kernels: codes lie in tiles of 16 rows, not %s"):format(tostring(d_out))
    end
    return d_in * bits / 8 * d_out, d_in * 2 * bits
end

local CDEF = [[
    int  nn_abi(void);
    unsigned nn_isa_built(void);
    unsigned nn_isa_cpu(void);
    int  nn_exact(int n);
    int  nn_threads(int n);
    void nn_threads_state(int *running, int *sleeping);
    void nn_quant_f16(const float *x, int rows, int n, void *out);
    void nn_quant_bf16(const float *x, int rows, int n, void *out);
    void nn_quant_f16f(const float *x, int rows, int n, void *out);
    void nn_quant_bf16f(const float *x, int rows, int n, void *out);
    void nn_quant_q8_0(const float *x, int rows, int n, void *out);
    void nn_quant_q8_k(const float *x, int rows, int n, void *out);
    void nn_linear_f32(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_f16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_bf16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q8_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q5_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_iq4_nl(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_iq4_nlx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_0x8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_f32x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_f16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_bf16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q2_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q2_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q2_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q3_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q5_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q6_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q3_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q5_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q6_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_iq4_xs(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_iq4_xst(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_rms_norm(const float *x, int rows, int n, float eps, const float *w, float *out);
    void nn_rope_cache(int pos, int rows, float freq_base, int n_dims, float *cache);
    void nn_rope(float *x, int rows, int heads, int hd, int n_dims, int halves, const float *cache);
    void nn_fwht(float *x, int rows, int width, int n);
    void nn_softmax(float *s, int n, int npad, float scale);
    void nn_swiglu(const float *g, const float *u, int rows, int n, float *out);
    void nn_add(float *x, const float *y, int n);
    void nn_attention(const void *args);
    void nn_store_v(int kv, const float *x, int rows, int width, void *Vc, int pos);
    void nn_layer_norm(const float *x, int n, float eps, const float *w, const float *b, float *out);
    void nn_gelu(const float *x, int n, float *out);
    void nn_scale(float *x, int n, float s);
    void nn_silu(const float *x, int rows, int n, float *out);
    void nn_gate(float *x, const float *g, int n);
    void nn_conv(const float *in, int rows, int width, const float *w, int taps, float *out);
    void nn_delta_gates(float *g, float *b, int rows, int heads, const float *dt, const float *a);
    void nn_delta(const void *args);
    int  nn_codes(const float *x, int rows, int n, float inv, int8_t *q, int32_t *sum);
    int  nn_codes_gate(const int8_t *g, const int8_t *u, const float *T, int rows, int n, int8_t *q, int32_t *sum);
    int  nn_codes_gatef(const int8_t *g, const float *y, const float *T, int rows, int n, int8_t *q, int32_t *sum);
    float nn_codes16(const float *x, int n, int8_t *q, int32_t *sum);
    void nn_codes_linear(const void *args);
    void nn_codes_row(const uint8_t *W, int stride, int bits, int n, float scale, int add, float *out);
    void nn_dequant_f16(const void *src, int n, float *out);
    void nn_dequant_bf16(const void *src, int n, float *out);
    void nn_dequant_q8_0(const void *src, int n, float *out);
    void nn_dequant_q5_0(const void *src, int n, float *out);
    void nn_dequant_iq4_nl(const void *src, int n, float *out);
    void nn_dequant_q4_0(const void *src, int n, float *out);
    void nn_dequant_q2_k(const void *src, int n, float *out);
    void nn_dequant_q3_k(const void *src, int n, float *out);
    void nn_dequant_q4_k(const void *src, int n, float *out);
    void nn_dequant_q5_k(const void *src, int n, float *out);
    void nn_dequant_q6_k(const void *src, int n, float *out);
    void nn_dequant_iq4_xs(const void *src, int n, float *out);
]]
local declared = false

--- Every function a library must have, sorted: each one the declarations above name, and each kernel the type list
--- promises (a type whose kernel is missing from them is refused at load as a missing symbol, never at its first call).
function M.symbols()
    local set, out = {}, {}
    for fn in CDEF:gmatch("(nn_[%w_]+)%(") do set[fn] = true end
    for t, d in pairs(TYPE) do
        if d.linear then set["nn_linear_" .. t] = true end
        if d.quant then set["nn_quant_" .. t] = true end
        if d.dequant then set["nn_dequant_" .. t] = true end
    end
    for fn in pairs(set) do out[#out + 1] = fn end
    table.sort(out)
    return out
end

--- Where the library goes: memo nn install and nnkern/build.sh put it there.
function M.default_path() return util.data_dir() .. "/native/nnkern.so" end

local function count(v) return type(v) == "number" and v >= 0 and v == math.floor(v) and v < 2 ^ 31 end
local function positive(v) return count(v) and v >= 1 end
local function finite(v) return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge end

-- The checked interface over a table of nn_* functions (the library's namespace or the twin).
local function wrap(fns, name, path)
    local k = { name = name, path = path }
    -- (k.attention's, k.codes_linear's and k.delta's, filled at every call)
    local at, ct, da = attn_args(), codes_args(), delta_args()
    function k.quant(vt, x, rows, n, out)
        if not (TYPE[vt] and TYPE[vt].quant) then error("kernels.quant: no conversion to " .. tostring(vt), 2) end
        local _, why = M.row_bytes(vt, n)
        if why then error(why, 2) end
        if not count(rows) or x == nil or out == nil then error("kernels.quant: bad rows or pointer", 2) end
        fns["nn_quant_" .. vt](x, rows, n, out)
    end
    function k.linear(wt, xq, rows, d_in, W, d_out, bias, out)
        local f = TYPE[wt] and TYPE[wt].linear and fns["nn_linear_" .. wt]
        if not f then error("kernels.linear: no kernel for weights of type " .. tostring(wt), 2) end
        local _, why = M.row_bytes(wt, d_in)
        if why then error(why, 2) end
        if not (count(rows) and count(d_out)) or xq == nil or W == nil or out == nil then
            error("kernels.linear: bad count or pointer", 2)
        end
        if REPACKED[wt] and d_out % 8 ~= 0 then
            error(("kernels.linear: %s needs a multiple of 8 weight rows, not %d"):format(wt, d_out), 2)
        end
        f(xq, rows, d_in, W, d_out, bias, out)
    end
    function k.rms_norm(x, rows, n, eps, w, out)
        if not count(rows) or not positive(n) or not finite(eps) or eps < 0 or x == nil or w == nil or out == nil then
            error("kernels.rms_norm: bad count, epsilon or pointer", 2)
        end
        fns.nn_rms_norm(x, rows, n, eps, w, out)
    end
    function k.rope_cache(pos, rows, freq_base, n_dims, cache)
        if not count(pos) or not count(rows) or pos + rows >= 2 ^ 31 or not finite(freq_base) or freq_base <= 0
            or not positive(n_dims) or n_dims % 2 ~= 0 or cache == nil then
            error("kernels.rope_cache: bad position, rows, base, dimensions or pointer", 2)
        end
        fns.nn_rope_cache(pos, rows, freq_base, n_dims, cache)
    end
    function k.rope(x, rows, heads, hd, n_dims, halves, cache)
        if type(halves) ~= "boolean" then error("kernels.rope: halves is true or false, not " .. tostring(halves), 2) end
        if not count(rows) or not count(heads) or not positive(hd) or not positive(n_dims) or n_dims % 2 ~= 0
            or n_dims > hd or x == nil or cache == nil then
            error("kernels.rope: bad count or pointer", 2)
        end
        fns.nn_rope(x, rows, heads, hd, n_dims, halves and 1 or 0, cache)
    end
    function k.fwht(x, rows, width, n)
        if not (count(rows) and count(width) and positive(n)) or bit.band(n, n - 1) ~= 0 or width % n ~= 0
            or rows * width >= 2 ^ 53 or x == nil then
            error("kernels.fwht: bad count, size (a power of 2 dividing the width) or pointer", 2)
        end
        fns.nn_fwht(x, rows, width, n)
    end
    function k.softmax(s, n, npad, scale)
        if not positive(n) or not count(npad) or npad < n or not finite(scale) or s == nil then
            error("kernels.softmax: bad count, scale or pointer", 2)
        end
        fns.nn_softmax(s, n, npad, scale)
    end
    function k.swiglu(g, u, rows, n, out)
        if not (count(rows) and count(n)) or g == nil or u == nil or out == nil then
            error("kernels.swiglu: bad count or pointer", 2)
        end
        fns.nn_swiglu(g, u, rows, n, out)
    end
    function k.add(x, y, n)
        if not count(n) or x == nil or y == nil then error("kernels.add: bad count or pointer", 2) end
        fns.nn_add(x, y, n)
    end
    function k.attention(kv, causal, Q, n, nh, group, hd, Kc, Vc, ctx, npos, npad, scale, S, kq, kp, A, window)
        local t = M.KV[kv]
        if not t then error(("kernels.attention: no cache of kind %s (%s)"):format(tostring(kv), util.names(M.KV)), 2) end
        if type(causal) ~= "boolean" then error("kernels.attention: causal is true or false, not " .. tostring(causal), 2) end
        if not (positive(n) and positive(nh) and positive(group) and nh % group == 0 and positive(hd)
                and positive(npos) and npos >= n and count(npad) and npad >= npos and positive(ctx) and npad <= ctx
                and n * nh < 2 ^ 31 and nh * hd < 2 ^ 31 and ctx * nh * hd < 2 ^ 53 and finite(scale))
            or Q == nil or Kc == nil or Vc == nil or S == nil or A == nil then
            error("kernels.attention: bad count, scale or pointer", 2)
        end
        if hd % TYPE[t.k][1] ~= 0 then
            error(("kernels.attention: a K of %s holds heads of a multiple of %d values, not %d")
                :format(t.k, TYPE[t.k][1], hd), 2)
        end
        at.Q, at.Kc, at.Vc, at.S, at.kq, at.kp, at.A = Q, Kc, Vc, S, kq, kp, A
        if window ~= nil and not (positive(window) and causal and kq == nil and kp == nil) then
            error("kernels.attention: a window is a whole number ≥ 1, of a causal attention without a trace", 2)
        end
        at.kv, at.causal, at.n, at.nh, at.group, at.hd = t.id, causal and 1 or 0, n, nh, group, hd
        at.window = window or 0
        at.npos, at.npad, at.scale = npos, npad, scale
        fns.nn_attention(at)
    end
    function k.store_v(kv, x, rows, width, Vc, pos, ctx)
        local t = M.KV[kv]
        if not t then error(("kernels.store_v: no cache of kind %s (%s)"):format(tostring(kv), util.names(M.KV)), 2) end
        if not (count(rows) and count(width) and count(pos) and positive(ctx) and pos + rows <= ctx
                and ctx < 2 ^ 31 and width * ctx < 2 ^ 53) or x == nil or Vc == nil then
            error("kernels.store_v: bad count, position or pointer", 2)
        end
        fns.nn_store_v(t.id, x, rows, width, Vc, pos)
    end
    function k.layer_norm(x, n, eps, w, b, out)
        if not positive(n) or not finite(eps) or eps < 0 or x == nil or w == nil or out == nil then
            error("kernels.layer_norm: bad count, epsilon or pointer", 2)
        end
        fns.nn_layer_norm(x, n, eps, w, b, out)
    end
    function k.gelu(x, n, out)
        if not count(n) or x == nil or out == nil then error("kernels.gelu: bad count or pointer", 2) end
        fns.nn_gelu(x, n, out)
    end
    function k.scale(x, n, s)
        if not count(n) or not finite(s) or x == nil then error("kernels.scale: bad count, scale or pointer", 2) end
        fns.nn_scale(x, n, s)
    end
    function k.silu(x, rows, n, out)
        if not (count(rows) and count(n)) or x == nil or out == nil then error("kernels.silu: bad count or pointer", 2) end
        fns.nn_silu(x, rows, n, out)
    end
    function k.gate(x, g, n)
        if not count(n) or x == nil or g == nil then error("kernels.gate: bad count or pointer", 2) end
        fns.nn_gate(x, g, n)
    end
    function k.conv(x, rows, width, w, taps, out)
        if not (count(rows) and count(width) and positive(taps) and rows + taps < 2 ^ 31)
            or x == nil or w == nil or out == nil then
            error("kernels.conv: bad count or pointer", 2)
        end
        fns.nn_conv(x, rows, width, w, taps, out)
    end
    function k.delta_gates(g, b, rows, heads, dt, a)
        if not (count(rows) and positive(heads) and 3 * heads < 2 ^ 31) or g == nil or b == nil or dt == nil or a == nil then
            error("kernels.delta_gates: bad count or pointer", 2)
        end
        fns.nn_delta_gates(g, b, rows, heads, dt, a)
    end
    function k.delta(S, x, g, b, rows, heads, kheads, n, eps, out)
        if not (count(rows) and positive(heads) and positive(kheads) and heads % kheads == 0 and positive(n)
                and (2 * kheads + heads) * n < 2 ^ 31 and finite(eps) and eps >= 0)
            or S == nil or x == nil or g == nil or b == nil or out == nil then
            error("kernels.delta: bad count, epsilon or pointer", 2)
        end
        da.S, da.x, da.g, da.b, da.out = S, x, g, b, out
        da.rows, da.heads, da.kheads, da.n, da.eps = rows, heads, kheads, n, eps
        fns.nn_delta(da)
    end
    function k.codes(x, rows, n, inv, q, sum)
        if not (count(rows) and positive(n) and finite(inv)) or x == nil or q == nil or sum == nil then
            error("kernels.codes: bad count, scale or pointer", 2)
        end
        return fns.nn_codes(x, rows, n, inv, q, sum)
    end
    function k.codes_gate(g, u, T, rows, n, q, sum)
        if not (count(rows) and positive(n)) or g == nil or u == nil or T == nil or q == nil or sum == nil then
            error("kernels.codes_gate: bad count or pointer", 2)
        end
        return fns.nn_codes_gate(g, u, T, rows, n, q, sum)
    end
    function k.codes_gatef(g, y, T, rows, n, q, sum)
        if not (count(rows) and positive(n)) or g == nil or y == nil or T == nil or q == nil or sum == nil then
            error("kernels.codes_gatef: bad count or pointer", 2)
        end
        return fns.nn_codes_gatef(g, y, T, rows, n, q, sum)
    end
    function k.codes16(x, n, q, sum)
        if not positive(n) or n > M.CODE_MAX_WIDE or x == nil or q == nil or sum == nil then
            error("kernels.codes16: bad count or pointer", 2)
        end
        return fns.nn_codes16(x, n, q, sum)
    end
    function k.codes_linear(w, x, sum, rows, mode, f, q, out)
        local size, why = M.code_tile(w.bits, w.d_in, w.d_out)
        if not size then error(why, 2) end
        if mode ~= "codes" and mode ~= "floats" and mode ~= "wide" then
            error("kernels.codes_linear: mode is codes, floats or wide, not " .. tostring(mode), 2)
        end
        if mode == "wide" and not (w.bits == 2 and rows == 2 and w.d_in <= M.CODE_MAX_WIDE) then
            error(("kernels.codes_linear: wide takes two rows and a weight of 2 bits and at most %d inputs")
                :format(M.CODE_MAX_WIDE), 2)
        end
        if not (count(rows) and finite(f)) or w.ptr == nil or w.m == nil or x == nil or sum == nil
            or (out == nil and (q == nil or mode ~= "codes")) then
            error("kernels.codes_linear: bad count, factor or pointer", 2)
        end
        ct.x, ct.sum, ct.W, ct.m, ct.q, ct.out = x, sum, w.ptr, w.m, mode == "codes" and q or nil, out
        ct.bits, ct.rows, ct.d_in, ct.d_out, ct.f = w.bits, rows, w.d_in, w.d_out, f
        ct.round, ct.wide = mode == "codes" and 1 or 0, mode == "wide" and 1 or 0
        fns.nn_codes_linear(ct)
    end
    function k.codes_row(W, stride, bits, n, scale, add, out)
        if (bits ~= 2 and bits ~= 4 and bits ~= 8) or not count(n) or n % (32 / bits) ~= 0 or not positive(stride)
            or type(scale) ~= "number" or W == nil or out == nil then
            error("kernels.codes_row: bad bits, count, stride, scale or pointer", 2)
        end
        fns.nn_codes_row(W, stride, bits, n, scale, add and 1 or 0, out)
    end
    function k.dequant(wt, src, n, out)
        if not (TYPE[wt] and TYPE[wt].dequant) then error("kernels.dequant: no dequantisation of " .. tostring(wt), 2) end
        local _, why = M.row_bytes(wt, n)
        if why then error(why, 2) end
        if src == nil or out == nil then error("kernels.dequant: bad pointer", 2) end
        fns["nn_dequant_" .. wt](src, n, out)
    end
    function k.threads(n)
        if n ~= nil and not (positive(n) and n <= M.MAX_THREADS) then
            error(("kernels.threads: 1 … %d threads, not %s"):format(M.MAX_THREADS, tostring(n)), 2)
        end
        return tonumber(fns.nn_threads(n or 0))
    end
    function k.exact(on)
        if on ~= nil and type(on) ~= "boolean" then error("kernels.exact: true, false or nothing, not " .. tostring(on), 2) end
        return fns.nn_exact(on == nil and -1 or on and 1 or 0) == 1
    end
    local state = ffi.new("int[2]")
    function k.threads_state()
        fns.nn_threads_state(state, state + 1)
        return state[0], state[1]
    end
    return k
end

local function load_native(path)
    if not declared then
        local ok, err = pcall(ffi.cdef, CDEF)
        if not ok and not tostring(err):find("redefin", 1, true) then return nil, "kernels: " .. tostring(err) end
        declared = true
    end
    local ok, lib = pcall(ffi.load, path)
    if not ok then return nil, ("kernels: %s can't be loaded (%s)"):format(path, tostring(lib)) end
    local got
    ok, got = pcall(function() return lib.nn_abi() end)
    if not ok or got ~= M.ABI then
        return nil, ("kernels: %s is built for ABI %s, this luamemo needs %d")
            :format(path, ok and tostring(got) or "unknown", M.ABI)
    end
    for _, fn in ipairs(M.symbols()) do
        if not pcall(function() return lib[fn] end) then
            return nil, ("kernels: %s has no %s"):format(path, fn)
        end
    end
    -- (nn_abi, nn_isa_built and nn_isa_cpu are compiled for the baseline: nothing else runs before this answer)
    local built, cpu = tonumber(lib.nn_isa_built()), tonumber(lib.nn_isa_cpu())
    local missing = M.isa_names(bit.band(built, bit.bnot(cpu)))
    if missing ~= "" then
        return nil, ("kernels: %s is built for instruction sets this CPU does not have (%s): run, it would crash the "
            .. "process"):format(path, missing)
    end
    local k = wrap(lib, "native", path)
    k.isa_built, k.isa_cpu = M.isa_names(built), M.isa_names(cpu)
    return k
end

--- → kernels | nil, why (see the header).
function M.load(opts)
    opts = opts or {}
    local mode = opts.kernels or "auto"
    if mode ~= "auto" and mode ~= "native" and mode ~= "pure" then
        return nil, "kernels: kernels must be auto, native or pure, not " .. tostring(mode)
    end
    local function pure() return wrap(require("luamemo.nn.kernels_pure"), "pure") end
    if mode == "pure" then return pure() end
    -- (the data directory relative to the working directory — HOME unset, XDG_DATA_HOME relative — is never a place
    -- code is loaded from: a library planted there would run inside this process)
    local refusal = not opts.path and util.data_dir_refusal()
    if refusal then
        if mode == "native" then return nil, "kernels: no native library: " .. refusal end
        return pure()
    end
    local path = opts.path or M.default_path()
    local there = util.exists(path)
    if not there and mode == "auto" then return pure() end
    local k, why = nil, "kernels: no native library at " .. path
    if there then k, why = load_native(path) end
    if not k and not opts.path then why = why .. " — memo nn install gets the right one" end
    return k, why
end

return M
