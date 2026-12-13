-- luamemo.nn.kernels — the own engine's arithmetic, native or pure Lua, behind one interface (plan Phase 6.6).
-- The native library is nnkern/nnkern.c built by nnkern/build.sh into <data dir>/native/nnkern.so; without it the
-- pure-Lua twin (luamemo.nn.kernels_pure) gives the same results, slower. What the kernels compute is llama.cpp's
-- arithmetic on the same file (D17): see nnkern.c's header.
--
--   local k, why = kernels.load({ kernels = "auto" | "native" | "pure", path = "/…/nnkern.so" })
--       auto (the default): the native library when it is there, else the twin. A library that is there but can't be
--       used (it fails to load, was built for another ABI or lacks a kernel) is an error that names it, in auto and
--       native mode (pure never loads it): a stale build is reported, never silently replaced by something forty times
--       slower. The default place is not used when it depends on the working directory (HOME unset, XDG_DATA_HOME
--       relative): auto takes the twin, native says why.
--   kernels.symbols()                    every function a native library must export (load checks each one)
--   k.name, k.path                       "native" (and its path) or "pure"
--   k.quant(vtype, x, rows, n, out)      input rows of n floats → rows in vtype ("f16", "bf16", "q8_0", "q8_k")
--   k.linear(wtype, xq, rows, d_in, W, d_out, bias, out)
--                                        out[r][j] = dot(input row r, weight row j) (+ bias[j]); xq in VEC[wtype].
--                                        wtype "q4_kx8": Q4_K weights as llama.cpp computes them once repacked
--                                        (kernels.matmul_type; a batch's first rows − rows % 4 rows as its gemm, the
--                                        rest as its gemv); "f32x16", "f16x16", "bf16x16": a batch of F32 / F16 /
--                                        BF16 as llama.cpp computes it (llamafile's tinyBLAS); "q4_kt", "q6_kt": a
--                                        batch of Q4_K / Q6_K (ggml's tiled matmul) — both chosen by
--                                        kernels.batch_type
--   k.dequant(wtype, src, n, out)        n values of a weight type → floats
--   k.rms_norm(x, n, eps, w, out)        RMS norm of n floats, times the weight w
--   k.rope_cache(pos, freq_base, n_dims, cache)
--                                        cache[2i], cache[2i+1] = cos, sin of position pos's angle i (n_dims / 2 pairs)
--   k.rope_norm(x, heads, hd, cache)     RoPE NORM (adjacent pairs) in place on heads rows of hd floats
--   k.softmax(s, n, npad, scale)         attention's softmax in place on n scores, of a row llama.cpp makes npad long
--   k.swiglu(g, u, n, out)               out = silu(g)·u (out may be u)
--   k.dots(vtype, x, n, npad, W, stride, nrows, out)
--                                        out[j] = dot(x, W + j·stride) over n values (vtype "f32" or "f16"), in a loop
--                                        of npad as llama.cpp's V·p
--   k.layer_norm(x, n, eps, w, b, out)   BERT's layer norm of n floats, times w, plus b (b may be nil; out may be x)
--   k.gelu(x, n, out)                    GELU as llama.cpp's table gives it (out may be x)
--   kernels.VEC[wtype]                   the type a weight type's input is converted to (nil for f32: used as is)
--   kernels.matmul_type(wtype, d_out)    the type a weight that only matmuls read is computed as: llama.cpp repacks
--                                        a Q4_K weight whose d_out is a multiple of 8 ("q4_kx8"); else wtype
--   kernels.batch_type(wtype, rows, d_out)  the type to compute rows input rows of a matmul as, the way llama.cpp
--                                        does (a batch of F32 / F16 / BF16 with d_out % 4 == 0: "…x16"; of eight
--                                        rows or more of Q4_K / Q6_K: "…t")
--   kernels.row_bytes(type, n)           bytes of a row of n values → bytes | nil, why (n not a multiple of the block)
--   kernels.block(type)                  → values per block, bytes per block | nil (a type the kernels don't know)
-- Pointers are FFI pointers; the sizes behind them are the caller's to get right (luamemo.nn.tensor, 6.7) — this
-- checks the types, counts and block multiples, which no pointer carries.

local ffi = require("luamemo.native.loader").ffi
local util = require("luamemo.util")

local M = {}

M.ABI = 4

-- Every type the kernels know, the one list: type → { values per block, bytes per block, linear = a weight type
-- (nn_linear_<type>), vec = the type its input is converted to (nil: F32 as is), quant = an input type (nn_quant_<type>),
-- dequant = read back as floats (nn_dequant_<type>) }
local TYPE = {
    f32     = { 1, 4, linear = true },
    f16     = { 1, 2, linear = true, vec = "f16", quant = true, dequant = true },
    bf16    = { 1, 2, linear = true, vec = "bf16", quant = true, dequant = true },
    f32x16  = { 1, 4, linear = true },
    f16x16  = { 1, 2, linear = true, vec = "f16" },
    bf16x16 = { 1, 2, linear = true, vec = "bf16" },
    q8_0    = { 32, 34, linear = true, vec = "q8_0", quant = true, dequant = true },
    q5_0    = { 32, 22, linear = true, vec = "q8_0", dequant = true },
    q4_k    = { 256, 144, linear = true, vec = "q8_k", dequant = true },
    q4_kx8  = { 256, 144, linear = true, vec = "q8_k" },
    q6_k    = { 256, 210, linear = true, vec = "q8_k", dequant = true },
    q4_kt   = { 256, 144, linear = true, vec = "q8_k" },
    q6_kt   = { 256, 210, linear = true, vec = "q8_k" },
    q8_k    = { 256, 292, quant = true },
}
M.VEC = {}
for t, d in pairs(TYPE) do M.VEC[t] = d.vec end
-- The weight type llama.cpp's arithmetic for `rows` input rows of a matmul with d_out outputs is: a batch (two rows
-- or more) of F32 / F16 / BF16 with d_out a multiple of 4 goes through llamafile's tinyBLAS ("…x16"); a batch of
-- eight rows or more of Q4_K (not repacked) or Q6_K through ggml's tiled matmul ("…t", ggml-cpu/tiled, on unless
-- GGML_CPU_TILED_MM=0); anything else is computed row by row as it is.
local BATCH = { f32 = "f32x16", f16 = "f16x16", bf16 = "bf16x16" }
local TILED = { q4_k = "q4_kt", q6_k = "q6_kt" }
-- llama.cpp's CPU backend repacks a weight that only matmuls read when its type and row count allow it; on x86 with
-- AVX2 or better that is Q4_K with d_out a multiple of 8 (ggml repack.cpp's optimal repack type). A tensor some other
-- op reads (token_embd, read by get_rows) stays as it is in the file, so a tied head is not repacked.
function M.matmul_type(wt, d_out)
    if wt == "q4_k" and d_out % 8 == 0 then return "q4_kx8" end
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

local CDEF = [[
    int  nn_abi(void);
    void nn_quant_f16(const float *x, int rows, int n, void *out);
    void nn_quant_bf16(const float *x, int rows, int n, void *out);
    void nn_quant_q8_0(const float *x, int rows, int n, void *out);
    void nn_quant_q8_k(const float *x, int rows, int n, void *out);
    void nn_linear_f32(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_f16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_bf16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q8_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q5_0(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_kx8(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_f32x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_f16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_bf16x16(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q6_k(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q4_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_linear_q6_kt(const void *xq, int rows, int d_in, const void *W, int d_out, const float *bias, float *out);
    void nn_rms_norm(const float *x, int n, float eps, const float *w, float *out);
    void nn_rope_cache(int pos, float freq_base, int n_dims, float *cache);
    void nn_rope_norm(float *x, int heads, int hd, const float *cache);
    void nn_softmax(float *s, int n, int npad, float scale);
    void nn_swiglu(const float *g, const float *u, int n, float *out);
    void nn_dots_f32(const void *x, int n, int npad, const void *W, int stride, int nrows, float *out);
    void nn_dots_f16(const void *x, int n, int npad, const void *W, int stride, int nrows, float *out);
    void nn_layer_norm(const float *x, int n, float eps, const float *w, const float *b, float *out);
    void nn_gelu(const float *x, int n, float *out);
    void nn_dequant_f16(const void *src, int n, float *out);
    void nn_dequant_bf16(const void *src, int n, float *out);
    void nn_dequant_q8_0(const void *src, int n, float *out);
    void nn_dequant_q5_0(const void *src, int n, float *out);
    void nn_dequant_q4_k(const void *src, int n, float *out);
    void nn_dequant_q6_k(const void *src, int n, float *out);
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

--- Where nnkern/build.sh puts the library.
function M.default_path() return util.data_dir() .. "/native/nnkern.so" end

local function count(v) return type(v) == "number" and v >= 0 and v == math.floor(v) and v < 2 ^ 31 end
local function positive(v) return count(v) and v >= 1 end
local function finite(v) return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge end

-- The checked interface over a table of nn_* functions (the library's namespace or the twin).
local function wrap(fns, name, path)
    local k = { name = name, path = path }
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
        if wt == "q4_kx8" and d_out % 8 ~= 0 then
            error(("kernels.linear: q4_kx8 needs a multiple of 8 weight rows, not %d"):format(d_out), 2)
        end
        f(xq, rows, d_in, W, d_out, bias, out)
    end
    function k.rms_norm(x, n, eps, w, out)
        if not positive(n) or not finite(eps) or eps < 0 or x == nil or w == nil or out == nil then
            error("kernels.rms_norm: bad count, epsilon or pointer", 2)
        end
        fns.nn_rms_norm(x, n, eps, w, out)
    end
    function k.rope_cache(pos, freq_base, n_dims, cache)
        if not count(pos) or not finite(freq_base) or freq_base <= 0 or not positive(n_dims) or n_dims % 2 ~= 0
            or cache == nil then
            error("kernels.rope_cache: bad position, base, dimensions or pointer", 2)
        end
        fns.nn_rope_cache(pos, freq_base, n_dims, cache)
    end
    function k.rope_norm(x, heads, hd, cache)
        if not count(heads) or not positive(hd) or hd % 2 ~= 0 or x == nil or cache == nil then
            error("kernels.rope_norm: bad count or pointer", 2)
        end
        fns.nn_rope_norm(x, heads, hd, cache)
    end
    function k.softmax(s, n, npad, scale)
        if not positive(n) or not count(npad) or npad < n or not finite(scale) or s == nil then
            error("kernels.softmax: bad count, scale or pointer", 2)
        end
        fns.nn_softmax(s, n, npad, scale)
    end
    function k.swiglu(g, u, n, out)
        if not count(n) or g == nil or u == nil or out == nil then error("kernels.swiglu: bad count or pointer", 2) end
        fns.nn_swiglu(g, u, n, out)
    end
    function k.dots(vt, x, n, npad, W, stride, nrows, out)
        local f = (vt == "f32" or vt == "f16") and fns["nn_dots_" .. vt]
        if not f then error("kernels.dots: no dots of " .. tostring(vt), 2) end
        if not (count(n) and count(npad) and npad >= n and count(stride) and stride >= n and count(nrows))
            or x == nil or W == nil or out == nil then
            error("kernels.dots: bad count or pointer", 2)
        end
        f(x, n, npad, W, stride, nrows, out)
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
    function k.dequant(wt, src, n, out)
        if not (TYPE[wt] and TYPE[wt].dequant) then error("kernels.dequant: no dequantisation of " .. tostring(wt), 2) end
        local _, why = M.row_bytes(wt, n)
        if why then error(why, 2) end
        if src == nil or out == nil then error("kernels.dequant: bad pointer", 2) end
        fns["nn_dequant_" .. wt](src, n, out)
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
    if not ok then return nil, ("kernels: %s can't be loaded (%s) — rebuild it: nnkern/build.sh"):format(path, tostring(lib)) end
    local got
    ok, got = pcall(function() return lib.nn_abi() end)
    if not ok or got ~= M.ABI then
        return nil, ("kernels: %s is built for ABI %s, this luamemo needs %d — rebuild it: nnkern/build.sh")
            :format(path, ok and tostring(got) or "unknown", M.ABI)
    end
    for _, fn in ipairs(M.symbols()) do
        if not pcall(function() return lib[fn] end) then
            return nil, ("kernels: %s has no %s — rebuild it: nnkern/build.sh"):format(path, fn)
        end
    end
    return wrap(lib, "native", path)
end

--- → kernels | nil, why (see the header).
function M.load(opts)
    opts = opts or {}
    local mode = opts.kernels or "auto"
    if mode ~= "auto" and mode ~= "native" and mode ~= "pure" then
        return nil, "kernels: kernels must be auto, native or pure, not " .. tostring(mode)
    end
    if mode == "pure" then return wrap(require("luamemo.nn.kernels_pure"), "pure") end
    -- (the data directory relative to the working directory — HOME unset, XDG_DATA_HOME relative — is never a place
    -- code is loaded from: a library planted there would run inside this process)
    local refusal = not opts.path and util.data_dir_refusal()
    if refusal then
        if mode == "native" then return nil, "kernels: no native library: " .. refusal end
        return wrap(require("luamemo.nn.kernels_pure"), "pure")
    end
    local path = opts.path or M.default_path()
    if not util.exists(path) then
        if mode == "native" then return nil, ("kernels: no native library at %s — build it: nnkern/build.sh"):format(path) end
        return wrap(require("luamemo.nn.kernels_pure"), "pure")
    end
    return load_native(path)
end

return M
