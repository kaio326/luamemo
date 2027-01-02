-- luamemo.nn.tensor — the own engine's memory (plan Phase 6.7): working buffers in native memory, and weights as
-- views into a mapped GGUF file, each checked before a kernel is handed its pointer.
--
-- Buffers come from calloc and are freed by the garbage collector (ffi.gc): outside LuaJIT's heap, so a KV cache of
-- hundreds of megabytes neither counts against it nor is scanned by it. Weights are never copied: a weight is the
-- file's bytes where the mapping has them, its size checked here against the shape the graph expects, so a kernel
-- (which trusts its sizes: luamemo.nn.kernels) never reads past a tensor.
--
--   tensor.floats(n)               → float * to n zeroed floats (n ≥ 1)
--   tensor.bytes(n)                → uint8_t * to n zeroed bytes (n ≥ 1)
--   tensor.mapped(n)               → uint8_t * to n zeroed bytes from an anonymous mapping (the KV cache): a page
--                                    takes memory only once it is written, whatever malloc's thresholds — so a
--                                    cache costs what its positions in use touch (unmapped by the GC)
--   tensor.weight(g, name, d_in, d_out)
--                                  → { name, type, d_in, d_out, row_bytes, ptr } | nil, why: a matrix of d_out rows
--                                    of d_in values (GGUF dims { d_in, d_out }), in a type the kernels compute
--                                    ("f32", "f16", "bf16", "q8_0", "q5_0", "q4_0", "q2_k" … "q6_k", "iq4_xs",
--                                    "iq4_nl");
--                                    anything else is refused by name
--   tensor.vector(g, name, n)      → float * to a copy of the tensor's n values | nil, why: a norm's weights or a
--                                    bias (F32, F16 or BF16), read through their bits; a value that is not a finite
--                                    number is refused (luamemo.native.floats)
--   tensor.taps(g, name, taps, width)
--                                  → float * to a short convolution's weights as kernels.conv reads them, [taps][width]:
--                                    a copy of an F32 tensor, in which a channel's taps lie side by side | nil, why
--   tensor.split(x, rows, n, a, b) rows of 2·n floats → their first n into a, their last n into b
--   tensor.finite(name, p, n)      → p | nil, why: n floats at p, of the tensor `name`, are all finite numbers (their
--                                    bits read). For a copy, not the file: the bits checked are then the bits used,
--                                    whatever the file does after
--   tensor.kernels(opts)           → opts.kernels (a luamemo.nn.kernels table), else kernels.load() | nil, why
--   tensor.TYPES                   the GGUF type names the kernels compute → the kernels' names
--   tensor.row(k, w, i, out)       weight w's row i as w.d_in floats into out (an F32 row read through its bits,
--                                  the others dequantised by the kernels k)
--   tensor.meta(g, key, default, whole, lo)
--                                  → a metadata number | nil, why: the file's (default when absent; nil default:
--                                    required), a whole number when `whole`, at least lo
--   tensor.loader(g, arch)         → L, what an architecture's load shares: every reading below records only the
--                                    first refusal (L.err, "<arch>: why") and does nothing after one
--       L.need(field, key, default, whole, lo)   L.c[field] = tensor.meta(g, "<arch>." .. key, …)
--       L.layers()                 L.c.n_layer = "<arch>.block_count", refused when the file has fewer tensors: a loop
--                                    over the layers is then no longer than the file
--       L.room(bytes)              refuses a file whose sizes ask for that much working memory when it is past what a
--                                    file of its size may take (M.ROOM, M.ROOM_TIMES)
--       L.rows(name, optional)     → the row count of a matrix that must hold one row or more (nil: absent and
--                                    optional)
--       L.weight(name, d_in, d_out, matmul)      tensor.weight; `matmul`: read by matmuls only, so computed as
--                                    llama.cpp computes it (kernels.matmul_type: repacked, where it does that)
--       L.vector(name, n, optional)              tensor.vector (nil: absent and optional)
--       L.taps(name, taps, width)  tensor.taps
--       L.all_read()               refuses a file with a tensor that none of L.weight, L.vector and L.taps was asked for: a
--                                    graph that leaves a weight out computes another model
--       L.kernels(opts)            tensor.kernels
--       L.refuse(why)              the architecture's own refusal → nil, L.err

local ffi = require("luamemo.native.loader").ffi
local floats = require("luamemo.native.floats")
local kernels = require("luamemo.nn.kernels")

local M = {}

-- The most working memory a file's sizes may ask for: 64 MB, or this many times the file's own size when that is more.
-- A weight is small when one of its two sides is, whatever the other: a file of a few MB can have heads of a million
-- values (one of a few KB can name them, when no layer of it is attention), and then every row a graph computes takes
-- megabytes. What is counted: a decoder's prompt that fills the default context, an encoder's longest text. The real
-- models tried (135M to 27B, MiniLM) take at most 1.2 times their file; a small encoder with a long context takes more.
M.ROOM, M.ROOM_TIMES = 64 * 2 ^ 20, 4

pcall(ffi.cdef, "void *calloc(size_t nmemb, size_t size);")
pcall(ffi.cdef, "void free(void *ptr);")
-- (the same prototypes as luamemo.nn.mapfile's: LuaJIT accepts an identical declaration twice)
pcall(ffi.cdef, "void *mmap(void *addr, size_t length, int prot, int flags, int fd, long offset);")
pcall(ffi.cdef, "int munmap(void *addr, size_t length);")
local PROT_RW, MAP_PRIVATE = 3, 2
local MAP_ANON = ffi.os == "OSX" and 0x1000 or 0x20
local MAP_FAILED = ffi.cast("void *", -1)

M.TYPES = { F32 = "f32", F16 = "f16", BF16 = "bf16", Q8_0 = "q8_0", Q5_0 = "q5_0", Q4_0 = "q4_0", Q2_K = "q2_k",
            Q3_K = "q3_k", Q4_K = "q4_k", Q5_K = "q5_k", Q6_K = "q6_k", IQ4_XS = "iq4_xs", IQ4_NL = "iq4_nl" }
local COMPUTED   -- (the names above, for the refusal: "BF16, F16, …, Q6_K and Q8_0")
do
    local names = {}
    for name in pairs(M.TYPES) do names[#names + 1] = name end
    table.sort(names)
    COMPUTED = table.concat(names, ", ", 1, #names - 1) .. " and " .. names[#names]
end

local function alloc(ctype, size, n)
    if type(n) ~= "number" or n < 1 or n ~= math.floor(n) then
        error(("tensor: a buffer of %s values"):format(tostring(n)), 3)
    end
    local p = ffi.C.calloc(n, size)
    if p == nil then error(("tensor: out of memory for %d bytes"):format(n * size), 3) end
    return ffi.gc(ffi.cast(ctype, p), ffi.C.free)
end

function M.floats(n) return alloc("float *", 4, n) end
function M.bytes(n) return alloc("uint8_t *", 1, n) end
function M.mapped(n)
    if type(n) ~= "number" or n < 1 or n ~= math.floor(n) then
        error(("tensor: a mapping of %s bytes"):format(tostring(n)), 2)
    end
    local p = ffi.C.mmap(nil, n, PROT_RW, MAP_PRIVATE + MAP_ANON, -1, 0)
    if p == MAP_FAILED then error(("tensor: out of memory for %d bytes"):format(n), 2) end
    return ffi.gc(ffi.cast("uint8_t *", p), function(q) ffi.C.munmap(q, n) end)
end

local function shape(t) return table.concat(t.dims, "x") end

-- the file's tensor `name`, of d2 rows of d1 values | nil, why
local function matrix(g, name, d1, d2)
    local t, err = g:tensor(name)
    if not t then return nil, err end
    if #t.dims ~= 2 or t.dims[1] ~= d1 or t.dims[2] ~= d2 then
        return nil, ("%s is %s, the model's metadata says %sx%s"):format(name, shape(t), tostring(d1), tostring(d2))
    end
    return t
end

function M.weight(g, name, d_in, d_out)
    local t, err = matrix(g, name, d_in, d_out)
    if not t then return nil, err end
    local kt = M.TYPES[t.type]
    if not kt then return nil, ("%s is %s: the engine computes %s"):format(name, t.type, COMPUTED) end
    local rb, rerr = kernels.row_bytes(kt, d_in)
    if not rb then return nil, name .. ": " .. rerr end
    if rb * d_out ~= t.bytes then   -- (gguf.lua already checked this; a second look costs nothing)
        return nil, ("%s holds %d bytes, %d rows of %d"):format(name, t.bytes, d_out, rb)
    end
    return { name = name, type = kt, d_in = d_in, d_out = d_out, row_bytes = rb, ptr = t.ptr }
end

function M.finite(name, p, n)
    if floats.first_nonfinite(ffi.cast("const uint32_t *", p), 0, n) then
        return nil, name .. " holds a value that is not a finite number"
    end
    return p
end

function M.kernels(opts)
    if opts.kernels then return opts.kernels end
    local k, why = kernels.load()
    return k, not k and tostring(why) or nil
end

function M.vector(g, name, n)
    local t, err = g:tensor(name)
    if not t then return nil, err end
    if #t.dims ~= 1 or t.dims[1] ~= n then
        return nil, ("%s is %s, the model's metadata says %s"):format(name, shape(t), tostring(n))
    end
    local out = M.floats(n)
    if t.type == "F32" then
        ffi.copy(out, t.ptr, 4 * n)
    elseif t.type == "F16" or t.type == "BF16" then
        kernels.load({ kernels = "pure" }).dequant(M.TYPES[t.type], t.ptr, n, out)
    else
        return nil, ("%s is %s: a vector must be F32, F16 or BF16"):format(name, t.type)
    end
    return M.finite(name, out, n)
end

function M.taps(g, name, taps, width)
    local t, err = matrix(g, name, taps, width)
    if not t then return nil, err end
    if t.type ~= "F32" then return nil, ("%s is %s: a convolution's weights must be F32"):format(name, t.type) end
    local out = M.floats(taps * width)
    local from, to = ffi.cast("const uint32_t *", t.ptr), ffi.cast("uint32_t *", out)   -- (bits, never floats)
    for c = 0, width - 1 do
        for j = 0, taps - 1 do to[j * width + c] = from[c * taps + j] end
    end
    return M.finite(name, out, taps * width)
end

function M.split(x, rows, n, a, b)
    for r = 0, rows - 1 do
        ffi.copy(a + r * n, x + 2 * r * n, 4 * n)
        ffi.copy(b + r * n, x + (2 * r + 1) * n, 4 * n)
    end
end

function M.row(k, w, i, out)
    local p = w.ptr + i * w.row_bytes
    if w.type == "f32" then
        local b = ffi.cast("const uint32_t *", p)
        for j = 0, w.d_in - 1 do out[j] = floats.get(b, j) end
    else
        k.dequant(w.type, p, w.d_in, out)
    end
end

function M.meta(g, key, default, whole, lo)
    local v = g:get(key)
    if v == nil then
        if default == nil then return nil, key .. " is missing" end
        return default
    end
    if type(v) ~= "number" or v ~= v then return nil, key .. " is not a number" end
    if whole and v ~= math.floor(v) then return nil, key .. " is not a whole number" end
    if lo and v < lo then return nil, ("%s is %s, less than %s"):format(key, tostring(v), tostring(lo)) end
    return v
end

function M.loader(g, arch)
    local L = { c = {} }
    local asked = {}   -- (the tensors' names)
    local function refuse(why)
        L.err = L.err or arch .. ": " .. why
        return nil, L.err
    end
    L.refuse = refuse
    function L.need(field, key, default, whole, lo)
        if L.err then return end
        local v, why = M.meta(g, arch .. "." .. key, default, whole, lo)
        if v == nil then refuse(why) else L.c[field] = v end
    end
    function L.rows(name, optional)
        if L.err then return end
        local t, why = g:tensor(name)
        if not t then
            if not optional then refuse(why) end
            return
        end
        if #t.dims ~= 2 then refuse(("%s is %s, not a matrix"):format(name, shape(t))); return end
        if t.dims[2] < 1 then refuse(name .. " has no row"); return end
        return t.dims[2]
    end
    function L.layers()
        L.need("n_layer", "block_count", nil, true, 1)
        if L.err then return end
        local n, has = L.c.n_layer, #g:names()   -- (a layer has a tensor or more)
        if n > has then refuse(("%s.block_count is %.0f, for a file of %d tensors"):format(arch, n, has)) end
    end
    function L.room(bytes)
        if L.err then return end
        if bytes > math.max(M.ROOM, M.ROOM_TIMES * g.size) then
            refuse(("the sizes it gives need %.0f MB of working memory, beyond any model in a file of %.1f MB"):format(
                bytes / 1e6, g.size / 1e6))
        end
    end
    -- what `read` (M.weight, M.vector, M.taps) makes of the tensor `name`
    local function ask(read, name, ...)
        if L.err then return end
        asked[name] = true
        local got, why = read(g, name, ...)
        if not got then refuse(why) end
        return got
    end
    function L.weight(name, d_in, d_out, matmul)
        local w = ask(M.weight, name, d_in, d_out)
        if w and matmul then w.type = kernels.matmul_type(w.type, d_out) end
        return w
    end
    function L.vector(name, n, optional)
        if optional and not g:tensor(name) then return end
        return ask(M.vector, name, n)
    end
    function L.taps(name, taps, width) return ask(M.taps, name, taps, width) end
    function L.all_read()
        if L.err then return end
        for _, name in ipairs(g:names()) do
            if not asked[name] then refuse(name .. " is a tensor this graph does not compute"); return end
        end
    end
    function L.kernels(opts)
        if L.err then return end
        local k, why = M.kernels(opts)
        if not k then refuse(why) end
        return k
    end
    return L
end

return M
