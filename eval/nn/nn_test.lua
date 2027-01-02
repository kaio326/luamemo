-- eval/nn/nn_test.lua — what the engine's tests share (test_nn_*, test_fields), eval/nn/nn_fixture.lua,
-- eval/nn/gemma4_write.lua and eval/nn/quality_check.lua: the C library built as a user builds it, a seeded generator, the GGUF type ids, the scale
-- fields of quantised blocks, a weight's values as the engine reads them, a model that says what it is told, and
-- comparisons.
--
--   NT.native(base)          the C library built into <base>/data/luamemo/native (nnkern/build.sh, as a user builds
--                            it) → { K = the pure-Lua twin, N = the library's kernels | nil, S = the library as it
--                            ships | nil, fast, built, out (the build's output), have_cc, path }. N computes exactly
--                            (k.exact(true)), so its bits are the twin's on every machine; S is N but that its matmuls
--                            and attention use what the library starts with, and fast says whether that is the fast
--                            path (arm64, plan 7.14), whose results are only near the twin's (elsewhere S computes what
--                            N does). Needs the test harness (a test file's own process). Compiled once a run of the
--                            suite, like NT.portable's: each test file has a copy of its own.
--   NT.sets(base)            the kernels a check compares → native(base)'s answer; the sets, { label, kernels }: the twin
--                            and, where there is a compiler, the native and the portable build; and every(fn), which
--                            calls fn(kernels, label) for each, a build with 1 and with 3 threads
--   NT.installed(base, T)    the same as a user has it, for a test that goes through luamemo.llm: native(base), found by
--                            this process and those it starts, and none of the language model's settings set → its
--                            answer | nil (not built: T, the test file's, has failed and finished)
--   NT.portable(base)        the same library built --portable, into <base>/portable → its kernels: the baseline (on x86-64
--                            the generic vector code a CPU without AVX2 runs, on arm64 NEON without the dot product), so a
--                            run on this CPU checks code it does not run itself. Only where NT.native could build
--   NT.stand_in(path, { abi, built, cpu, without })  a library whose kernels do nothing, built at `path` with cc → path:
--                            the ABI it says it has (kernels.ABI when nil), the instruction sets (bits) it says it is
--                            built for and the CPU has (none when nil); `without`: the one function it lacks
--   NT.struct_is(name, fields)  whether nnkern.h's struct `name` has exactly these fields (white space aside) → true |
--                            false, and the fields it has
--   NT.FAST_COSINE        the least cosine between the fast path's outputs of the test models and the exact ones
--   NT.random(seed)          → rnd() in (0, 1), normal(), irand(n) in 0 .. n − 1: eval/lib's MINSTD stream, the same
--                            numbers every run and on every machine
--   NT.TYPE_ID               a kernel type name ("q4_k") → its GGUF type id (12), from luamemo.nn.gguf.TYPES
--   NT.each_scale(wt, n, f)  calls f(offset) for each fp16 scale field of n values of type wt, block after block (Q4_K:
--                            d, then dmin); nothing for a type without block scales
--   NT.pack_codes(code, bits, d_in, d_out)  a weight of codes (k.codes_linear's) of 2, 4 or 8 bits: code(j, i), the
--                            whole number of row j and input i, in kernels.code_tile's layout → a uint8_t array
--   NT.pack_tile(out, first, code, bits, d_in)  one tile of it: rows first … first + 15 into out (d_in · 2 · bits
--                            bytes); eval/nn/gemma4_write.lua writes the real model's with it
--   NT.half_even(v), NT.code_of(v)  v rounded to a whole number, a half to the even one; and that clipped to −128 … 127,
--                            the code of a value divided by its scale: Gemma 4's rule, from its definition
--   NT.values(K, wt, bytes, n)  the n values a weight's bytes hold, as the engine reads them (a 1-based list)
--   NT.model(kv, o, make_weight, normal)  → B, a test model being built: the metadata kv with o.kv_extra added,
--                            o.kv_set's entries in place of theirs (key → entry), o.drop's keys and tensor names left
--                            out (a dropped tensor still gets its reference values). B.weight(name, wt, d_in, d_out,
--                            sigma) (make_weight(wt, d_in, d_out, sigma) → bytes, values); B.vector(name, n, around,
--                            spread) (F32 values around + normal() · spread, spread 0.1 when nil); B.ref = { W = { name
--                            → { d_in, d_out, v, type } }, V = { name → values } }; B.write(path) writes the GGUF, with
--                            o.tensors_extra added. Needs the test harness.
--   NT.decoder_layout(o)     what a file of luamemo.nn.llama's families holds, for every writer of one → its metadata's
--                            entries; its tensors, in the order they are drawn: { name, what (tok, norm, q, k, v, o, gate,
--                            up, down, bias, out; a delta layer's qkv, z, taps, alpha, beta, dt, a, and o), layer (nil
--                            outside the layers), d_in, d_out (nil: a vector), around (a vector's: what its values are
--                            drawn around) }; the heads' size. o: d, n_layer, n_ff, n_head, n_head_kv, vocab, ctx_train, eps; hd (the heads'
--                            size, written as the file's own; nil: d / n_head, not in the file), base and scale (nil: not
--                            in the file), bias (every optional one), out (given: a head of its own), arch ("llama"
--                            when nil: the family's name, and its keys'), ffn_norm (the norm before the feed-forward, by
--                            another name). What Qwen3.5 has besides: n_rot (the head's values RoPE turns; nil: all),
--                            sections (rope.dimension_sections' four), qk_norm, out_gate (attn_q twice as wide), delta =
--                            { taps, size, heads, kheads, interval (nil: not in the file, 4), layers (nil: not in the
--                            file; a list of true and false) }: the layers that are gated delta nets
--   NT.qwen35(o)             → o with what every Qwen3.5 file has: its arch, ffn_norm, qk_norm, out_gate
--   NT.delta_step(D, y, S, g, b, eps[, open])  a token of a gated delta net from its definition, in doubles → the heads'
--                            answers, D.heads × D.size. D: o.delta above; y: the token's q, k and v (D.kheads q, as
--                            many k, D.heads v, D.size values each); S: the states, D.heads × D.size × D.size, changed
--                            (nil: 0); g, b: how much of its state a head keeps, and of its correction it writes; open:
--                            the correction leaves out what the state holds (S k). Every list from 1
--   NT.scripted(ids, n_vocab[, ctx])  → m, a stand-in for a luamemo.nn.llama model of n_vocab tokens that writes `ids`,
--                            the last one again and again (ctx: 1000 when nil), for luamemo.nn.generate's loop; and its
--                            logits (the float * every answer of m is written to). m:reset() starts the script over;
--                            m.prompts and m.steps list what it was asked, in order
--   NT.cosine(a, b, n)       a: a float *, b: a 1-based list; −1 where it is no number (a NaN in either, a zero
--                            vector), so that the least of several cosines never forgets one (math.min drops a NaN);
--                            a check that wants a small cosine must refuse −1
--   NT.floats_of(p, n)       n floats at p as a 1-based list
--   NT.same_floats(a, b, n)  n floats at a and at b, bit for bit (the sign of a zero and the one NaN included)
--                            → true | false, the first index (from 0) that differs
--   NT.finite(p, n)          no NaN and no infinity in n floats at p, judged by their bits → true | false, the index
--   NT.bits_of(p, n)         n floats at p as their bits (a 1-based list of integers)
--   NT.same_bits(a, b)       → true | false, which value differs (or that the lengths do)
--   NT.fenced()              → F, buffers that end where unmapped memory begins: F.alloc(nbytes, ctype, off) a zeroed
--                            buffer of nbytes (64-byte aligned) at the end of pages of its own, FENCE_BYTES of pages
--                            mapped with no access after it, as ctype + off; F.mark() → the count made so far;
--                            F.release(mark) unmaps every one made since; F.section(section) → a test file's section(name,
--                            fn, …) whose buffers are unmapped when it ends. A read or write past a buffer's end (a
--                            kernel, C or Lua, handed a buffer smaller than its counts say) faults at that access —
--                            one past an ffi.new array lands in LuaJIT's heap, silently, until a later collection
--                            crashes somewhere else (plan 7.7: V's 256-position blocks written into a 12-float buffer).
--                            F.tensors(fn, …) → what fn(…) gives, every buffer luamemo.nn.tensor makes meanwhile being one
--                            of F's: a model loaded and run in it can't write past any of its own. Needs the harness.

local bit = require("bit")
local ffi = require("luamemo.native.loader").ffi
local kernels = require("luamemo.nn.kernels")

local NT = {}

-- (the same prototypes as luamemo.nn.tensor's and mapfile's: LuaJIT accepts an identical declaration twice)
pcall(ffi.cdef, "void *mmap(void *addr, size_t length, int prot, int flags, int fd, long offset);")
pcall(ffi.cdef, "int munmap(void *addr, size_t length);")
pcall(ffi.cdef, "int mprotect(void *addr, size_t len, int prot);")
pcall(ffi.cdef, "int getpagesize(void);")
local FENCE_BYTES = 256 * 1024
function NT.fenced()
    local PROT_NONE, PROT_RW, MAP_PRIVATE = 0, 3, 2
    local MAP_ANON = ffi.os == "OSX" and 0x1000 or 0x20
    local MAP_FAILED = ffi.cast("void *", -1)
    local page = ffi.C.getpagesize()
    local fence = math.ceil(FENCE_BYTES / page) * page
    local live, F = {}, {}
    function F.alloc(nbytes, ctype, off)
        local data = math.ceil(math.max(nbytes, 1) / page) * page
        local base = ffi.C.mmap(nil, data + fence, PROT_RW, MAP_PRIVATE + MAP_ANON, -1, 0)
        assert(base ~= MAP_FAILED, "NT.fenced: mmap failed")
        local p = ffi.cast("uint8_t *", base)
        live[#live + 1] = { base, data + fence }
        assert(ffi.C.mprotect(p + data, fence, PROT_NONE) == 0, "NT.fenced: mprotect failed")
        -- (aligned down to 64 bytes: at most 63 bytes between the buffer's end and the fence)
        return ffi.cast(ctype, p + (data - nbytes) - (data - nbytes) % 64) + (off or 0)
    end
    function F.mark() return #live end
    function F.release(mark)
        for i = #live, mark + 1, -1 do
            assert(ffi.C.munmap(live[i][1], live[i][2]) == 0, "NT.fenced: munmap failed")
            live[i] = nil
        end
    end
    function F.section(section)
        return function(name, fn, ...)
            local mark = F.mark()
            section(name, fn, ...)
            F.release(mark)
        end
    end
    function F.tensors(fn, ...)
        local tensor, with = require("luamemo.nn.tensor"), require("eval.tests._harness").with
        local function floats(n) return F.alloc(4 * n, "float *") end
        local function bytes(n) return F.alloc(n, "uint8_t *") end
        return with(tensor, "floats", floats, with, tensor, "bytes", bytes, with, tensor, "mapped", bytes, fn, ...)
    end
    return F
end

-- The library as nnkern/build.sh [flag] builds it into the data directory `dir` → its path | nil (the build failed), the
-- build's output. Built once a run of the suite (half a minute and more): the first file that asks builds it in the
-- run's own directory, and every one has a copy.
local function built(dir, flag)
    local H, util = require("eval.tests._harness"), require("luamemo.util")
    local q = util.shell_quote
    local once = H.tmp_path("nnkern" .. (flag or ""))
    local made, said = once .. "/luamemo/native/nnkern.so", once .. "/build.txt"
    if not util.exists(said) then
        local out, code = H.sh(("mkdir -p %s && XDG_DATA_HOME=%s bash nnkern/build.sh %s 2>&1"):format(q(once), q(once), flag or ""))
        if code ~= 0 then return nil, out end
        H.write_file(said, out)
    end
    local to = dir .. "/luamemo/native"
    local err, code = H.sh(("mkdir -p %s && cp %s %s 2>&1"):format(q(to), q(made), q(to .. "/")))
    assert(code == 0, err)
    return to .. "/nnkern.so", util.read_file(said)
end

function NT.portable(base)
    return assert(kernels.load({ kernels = "native", path = assert(built(base .. "/portable", "--portable")) }))
end

function NT.sets(base)
    local NAT = NT.native(base)
    local sets = { { "the twin", NAT.K } }
    if NAT.built then sets[2], sets[3] = { "native", NAT.N }, { "portable", NT.portable(base) } end
    return NAT, sets, function(fn)
        for _, s in ipairs(sets) do
            local label, k = s[1], s[2]
            for _, threads in ipairs(k == NAT.K and { 1 } or { 1, 3 }) do
                k.threads(threads)
                fn(k, ("%s, %d thread(s)"):format(label, threads))
            end
            k.threads(1)
        end
    end
end

function NT.stand_in(path, o)
    local H = require("eval.tests._harness")
    local q = require("luamemo.util").shell_quote
    local says = { nn_abi = o.abi or kernels.ABI, nn_isa_built = o.built or 0, nn_isa_cpu = o.cpu or 0 }
    local src = {}
    for _, fn in ipairs(kernels.symbols()) do
        if fn ~= o.without then
            src[#src + 1] = says[fn] and ("int %s(void) { return %d; }"):format(fn, says[fn]) or ("void %s(void) {}"):format(fn)
        end
    end
    H.write_file(path .. ".c", table.concat(src, "\n") .. "\n")
    local out, code = H.sh(("cc -shared -fPIC %s -o %s"):format(q(path .. ".c"), q(path)))
    assert(code == 0, out)
    os.remove(path .. ".c")
    return path
end

function NT.struct_is(name, fields)
    local function squeeze(s) return (s:gsub("%s+", " "):gsub("^ ", ""):gsub(" $", "")) end
    local hdr = require("eval.tests._harness").slurp("nnkern/nnkern.h") or ""
    local has = squeeze(hdr:match("struct " .. name .. " {(.-)}") or "")
    return has ~= "" and has == squeeze(fields), has
end

function NT.native(base)
    local H = require("eval.tests._harness")
    local r = { path = base .. "/data/luamemo/native/nnkern.so", out = "", built = false,
        have_cc = (H.sh("command -v cc")) ~= "" }
    if r.have_cc then
        local path
        path, r.out = built(base .. "/data")
        r.built = path ~= nil
    end
    r.K = assert(kernels.load({ kernels = "pure" }))
    r.N = r.built and assert(kernels.load({ kernels = "native", path = r.path })) or nil
    local N = r.N
    if N then
        local start = N.exact()
        r.fast = not start
        N.exact(true)
        local function as_shipped(fn)
            return function(...)
                N.exact(start)
                local ok, err = pcall(fn, ...)
                N.exact(true)
                if not ok then error(err, 0) end
            end
        end
        r.S = setmetatable({ linear = as_shipped(N.linear), attention = as_shipped(N.attention) }, { __index = N })
    end
    return r
end

function NT.installed(base, T)
    local H = require("eval.tests._harness")
    local r = NT.native(base)
    if not r.built then
        T.check("the C kernels built (needs cc)", false, r.out)
        T.finish()
        return nil
    end
    H.setenv("XDG_DATA_HOME", base .. "/data")
    H.clear_model_settings()
    return r
end
NT.FAST_COSINE = 0.999

function NT.random(seed)
    local rnd = require("eval.lib").uniform(seed)
    local function normal() return math.sqrt(-2 * math.log(rnd() + 1e-300)) * math.cos(2 * math.pi * rnd()) end
    local function irand(n) return math.floor(rnd() * n) end
    return rnd, normal, irand
end

NT.TYPE_ID = {}
do
    local names = require("luamemo.nn.tensor").TYPES   -- (the GGUF names the engine computes → the kernels' names)
    for id, t in pairs(require("luamemo.nn.gguf").TYPES) do
        if names[t.name] then NT.TYPE_ID[names[t.name]] = id end
    end
end

-- where each block's fp16 scales are (byte offsets in the block)
local SCALES = { q8_0 = { 0 }, q5_0 = { 0 }, q4_k = { 0, 2 }, q4_kx8 = { 0, 2 }, q5_k = { 0, 2 }, q6_k = { 208 },
                 q3_k = { 108 }, q2_k = { 80, 82 }, q2_kx8 = { 80, 82 }, iq4_xs = { 0 }, iq4_nl = { 0 },
                 iq4_nlx8 = { 0 }, q4_0 = { 0 }, q4_0x8 = { 0 } }
function NT.each_scale(wt, n, f)
    local at = SCALES[wt]
    if not at then return end
    local per, bytes = kernels.block(wt)
    for b = 0, n / per - 1 do
        for _, o in ipairs(at) do f(bytes * b + o) end
    end
end

-- (by nnkern/codes.h's description of the layout, value by value)
function NT.pack_tile(out, first, code, bits, d_in)
    local S, half, floor = 8 / bits, 2 ^ (bits - 1), math.floor
    ffi.fill(out, d_in * 2 * bits)
    for j = 0, 15 do
        for i = 0, d_in - 1 do
            local at = 64 * floor(i / (4 * S)) + 4 * j + i % 4
            out[at] = out[at] + bit.lshift(code(first + j, i) + half, floor(i / 4) % S * bits)
        end
    end
end
function NT.pack_codes(code, bits, d_in, d_out)
    local size, tile = kernels.code_tile(bits, d_in, d_out)
    if not size then error(tile, 2) end
    local b = ffi.new("uint8_t[?]", size)
    for first = 0, d_out - 1, 16 do NT.pack_tile(b + first / 16 * tile, first, code, bits, d_in) end
    return b
end

function NT.half_even(v)
    local lo = math.floor(v)
    local d = v - lo
    return (d > 0.5 or (d == 0.5 and lo % 2 == 1)) and lo + 1 or lo
end
function NT.code_of(v) return math.max(-128, math.min(127, NT.half_even(v))) end

function NT.values(K, wt, bytes, n)
    local vals = {}
    if wt == "f32" then
        local u = ffi.new("uint32_t[?]", n)   -- (the file's floats as bits, made floats through luamemo.native.floats)
        ffi.copy(u, bytes, 4 * n)
        local get = require("luamemo.native.floats").get
        for i = 0, n - 1 do vals[i + 1] = get(u, i) end
        return vals
    end
    local src = ffi.new("uint8_t[?]", #bytes)
    ffi.copy(src, bytes, #bytes)
    local out = ffi.new("float[?]", n)
    K.dequant(wt, src, n, out)
    for i = 0, n - 1 do vals[i + 1] = out[i] end
    return vals
end

function NT.model(kv, o, make_weight, normal)
    for _, e in ipairs(o.kv_extra or {}) do kv[#kv + 1] = e end
    local drop = {}
    for _, k in ipairs(o.drop or {}) do drop[k] = true end
    local kept = {}
    for _, e in ipairs(kv) do
        if o.kv_set and o.kv_set[e[1]] then e = o.kv_set[e[1]] end
        if not drop[e[1]] then kept[#kept + 1] = e end
    end
    local tensors = {}
    local B = { ref = { W = {}, V = {} } }
    function B.weight(name, wt, d_in, d_out, sigma)
        local bytes, vals = make_weight(wt, d_in, d_out, sigma)
        if not drop[name] then
            tensors[#tensors + 1] = { name = name, dims = { d_in, d_out }, type = NT.TYPE_ID[wt], data = bytes }
        end
        B.ref.W[name] = { d_in = d_in, d_out = d_out, v = vals, type = wt }
    end
    function B.vector(name, n, around, spread)
        local x = ffi.new("float[?]", n)
        local vals = {}
        for i = 0, n - 1 do x[i] = around + normal() * (spread or 0.1); vals[i + 1] = x[i] end
        if not drop[name] then tensors[#tensors + 1] = { name = name, dims = { n }, type = 0, data = ffi.string(x, 4 * n) } end
        B.ref.V[name] = vals
    end
    function B.write(path)
        local H = require("eval.tests._harness")
        for _, t in ipairs(o.tensors_extra or {}) do tensors[#tensors + 1] = t end
        H.write_file(path, H.gguf({ kv = kept, tensors = tensors }))
    end
    return B
end

-- (a: below 0, or a delta net's state would grow with every token)
local AROUND = { norm = 1, bias = 0, dt = 0.5, a = -1 }
function NT.decoder_layout(o)
    local arch, d, ff = o.arch or "llama", o.d, o.n_ff
    local hd = o.hd or d / o.n_head
    local q_width, kv_width = o.n_head * hd, o.n_head_kv * hd
    local kv = { { "general.architecture", "string", arch } }
    local function key(name, kind, value) kv[#kv + 1] = { arch .. "." .. name, kind, value } end
    key("embedding_length", "u32", d); key("block_count", "u32", o.n_layer); key("feed_forward_length", "u32", ff)
    key("attention.head_count", "u32", o.n_head); key("attention.head_count_kv", "u32", o.n_head_kv)
    key("context_length", "u32", o.ctx_train); key("attention.layer_norm_rms_epsilon", "f32", o.eps)
    key("rope.dimension_count", "u32", o.n_rot or hd)
    if o.sections then kv[#kv + 1] = { arch .. ".rope.dimension_sections", "array", "i32", o.sections } end
    local D = o.delta
    if D then
        key("ssm.conv_kernel", "u32", D.taps); key("ssm.inner_size", "u32", D.heads * D.size)
        key("ssm.state_size", "u32", D.size); key("ssm.time_step_rank", "u32", D.heads)
        key("ssm.group_count", "u32", D.kheads)
        if D.interval then key("full_attention_interval", "u32", D.interval) end
        if D.layers then kv[#kv + 1] = { arch .. ".attention.recurrent_layers", "array", "bool", D.layers } end
    end
    local function is_delta(l)
        if not D then return false end
        if D.layers then return D.layers[l + 1] end
        return (l + 1) % (D.interval or 4) ~= 0
    end
    if o.hd then key("attention.key_length", "u32", hd); key("attention.value_length", "u32", hd) end
    if o.base then key("rope.freq_base", "f32", o.base) end
    if o.scale then key("attention.scale", "f32", o.scale) end
    local tensors = {}
    local function put(name, what, layer, d_in, d_out)
        tensors[#tensors + 1] = { name = name, what = what, layer = layer, d_in = d_in, d_out = d_out,
            around = not d_out and assert(AROUND[what], what) or nil }
    end
    put("token_embd.weight", "tok", nil, d, o.vocab)
    for l = 0, o.n_layer - 1 do
        local p = "blk." .. l .. "."
        put(p .. "attn_norm.weight", "norm", l, d)
        if is_delta(l) then
            local width, inner = (2 * D.kheads + D.heads) * D.size, D.heads * D.size
            put(p .. "attn_qkv.weight", "qkv", l, d, width); put(p .. "attn_gate.weight", "z", l, d, inner)
            put(p .. "ssm_conv1d.weight", "taps", l, D.taps, width)
            put(p .. "ssm_alpha.weight", "alpha", l, d, D.heads); put(p .. "ssm_beta.weight", "beta", l, d, D.heads)
            put(p .. "ssm_dt.bias", "dt", l, D.heads); put(p .. "ssm_a", "a", l, D.heads)
            put(p .. "ssm_norm.weight", "norm", l, D.size); put(p .. "ssm_out.weight", "o", l, inner, d)
        else
            put(p .. "attn_q.weight", "q", l, d, (o.out_gate and 2 or 1) * q_width)
            put(p .. "attn_k.weight", "k", l, d, kv_width); put(p .. "attn_v.weight", "v", l, d, kv_width)
            put(p .. "attn_output.weight", "o", l, q_width, d)
            if o.qk_norm then
                put(p .. "attn_q_norm.weight", "norm", l, hd); put(p .. "attn_k_norm.weight", "norm", l, hd)
            end
        end
        put(p .. (o.ffn_norm or "ffn_norm") .. ".weight", "norm", l, d)
        put(p .. "ffn_gate.weight", "gate", l, d, ff); put(p .. "ffn_up.weight", "up", l, d, ff)
        put(p .. "ffn_down.weight", "down", l, ff, d)
        if o.bias then
            put(p .. "attn_q.bias", "bias", l, q_width); put(p .. "attn_k.bias", "bias", l, kv_width)
            put(p .. "attn_v.bias", "bias", l, kv_width); put(p .. "attn_output.bias", "bias", l, d)
            put(p .. "ffn_gate.bias", "bias", l, ff); put(p .. "ffn_up.bias", "bias", l, ff)
            put(p .. "ffn_down.bias", "bias", l, d)
        end
    end
    put("output_norm.weight", "norm", nil, d)
    if o.out then put("output.weight", "out", nil, d, o.vocab) end
    return kv, tensors, hd
end

function NT.qwen35(o)
    o.arch, o.ffn_norm, o.qk_norm, o.out_gate = "qwen35", "post_attention_norm", true, true
    return o
end

function NT.delta_step(D, y, S, g, b, eps, open)
    local n, heads, kheads = D.size, D.heads, D.kheads
    local function unit(from)   -- (the n values after the first `from`, scaled to length 1)
        local ss, out = 0, {}
        for i = 1, n do ss = ss + y[from + i] ^ 2 end
        for i = 1, n do out[i] = y[from + i] / math.sqrt(ss + eps) end
        return out
    end
    local out = {}
    for h = 0, heads - 1 do
        local q, k = unit(h % kheads * n), unit((kheads + h % kheads) * n)
        for j = 0, n - 1 do
            local row, sk, sq = (h * n + j) * n, 0, 0
            for i = 1, n do
                S[row + i] = (S[row + i] or 0) * g[h + 1]
                sk = sk + S[row + i] * k[i]
            end
            local d = (y[(2 * kheads + h) * n + j + 1] - (open and 0 or sk)) * b[h + 1]
            for i = 1, n do
                S[row + i] = S[row + i] + d * k[i]
                sq = sq + S[row + i] * q[i]
            end
            out[h * n + j + 1] = sq / math.sqrt(n)
        end
    end
    return out
end

function NT.scripted(ids, n_vocab, ctx)
    local m = { vocab_size = n_vocab, ctx = ctx or 1000, pos = 0, prompts = {}, steps = {} }
    local logits, at = ffi.new("float[?]", n_vocab), 0
    local function nxt()
        at = math.min(at + 1, #ids)
        for t = 0, n_vocab - 1 do logits[t] = -1 - t end
        logits[ids[at]] = 5
        return logits
    end
    function m:reset() self.pos, at = 0, 0 end
    function m:prompt(p, o)
        self.prompts[#self.prompts + 1] = p
        if o and o.cut and o.cut() then return nil end
        self.pos = self.pos + #p
        return nxt()
    end
    function m:step(id) self.pos = self.pos + 1; self.steps[#self.steps + 1] = id; return nxt() end
    return m, logits
end

function NT.cosine(a, b, n)
    local ab, aa, bb = 0, 0, 0
    for i = 0, n - 1 do ab = ab + a[i] * b[i + 1]; aa = aa + a[i] * a[i]; bb = bb + b[i + 1] * b[i + 1] end
    local c = ab / math.sqrt(aa * bb)
    return c == c and c or -1
end

function NT.floats_of(p, n)
    local t = {}
    for i = 0, n - 1 do t[i + 1] = p[i] end
    return t
end

function NT.same_floats(a, b, n)
    local ua, ub = ffi.cast("const uint32_t *", a), ffi.cast("const uint32_t *", b)
    for i = 0, n - 1 do if ua[i] ~= ub[i] then return false, i end end
    return true
end

function NT.finite(p, n)
    local u = ffi.cast("const uint32_t *", p)
    for i = 0, n - 1 do if u[i] % 0x80000000 >= 0x7f800000 then return false, i end end
    return true
end

function NT.bits_of(p, n)
    local u = ffi.cast("const uint32_t *", p)
    local t = {}
    for i = 0, n - 1 do t[i + 1] = u[i] end
    return t
end

function NT.same_bits(a, b)
    if #a ~= #b then return false, ("lengths differ: %d vs %d"):format(#a, #b) end
    for i = 1, #a do
        if a[i] ~= b[i] then return false, ("value %d differs: %08x vs %08x"):format(i - 1, a[i], b[i]) end
    end
    return true
end

return NT
