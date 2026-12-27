-- eval/nn/quality_check.lua — is the own engine as good as it ships as when it computes exactly? (plan 7.14). On
-- arm64 the native library rounds some sums otherwise than the exact code (kernels.lua's k.exact); its unit checks
-- bound every kernel's distance (eval/nn/arch_check.sh, test_nn_kernels), this one what a user would notice, on real
-- models: the same library, the same file, the same ids, once exact and once as it ships.
--
--   luajit eval/nn/quality_check.lua [--llama NAME=GGUF]… [--bert NAME=GGUF]… [options]
--     --inputs DIR   long.txt, embed.txt (default eval/fixtures/speed; the ids are speed_bench's)
--     --lib PATH     the native library (default: nnkern/build.sh's place)
--     --threads N    (default 1)
--     --steps N      how many of long.txt's ids are also computed one at a time, as a generation does (default: all)
--   (eval/nn/speed_models.lua flags DIR [NAME…] prints the first two for the pinned models)
--
-- A Llama reads long.txt as one prompt, then its ids as steps; for each:
--   perplexity   of the text: exp of the mean −log p(the id that comes next). Within 1 % of the exact one
--   top token    the share of positions with the same most likely next token. At least 93 %
-- A BERT file embeds embed.txt's texts:
--   cosine       of a text's vector to its exact one. The worst at least 0.999
--   nearest      for each text the other one the shipped vectors put nearest, against the one the exact vectors do: how
--                much less similar it is, by the exact vectors. At most 0.01
-- (Where the limits come from: on the pinned SmolLM2-135M and MiniLM the prototype of plan 7.14 gave 36.33 for 36.31,
-- 96.6 % and 0.99983; llama.cpp's own ARM build is as far from the exact numbers: 36.26, 96.1 %. The limits need the
-- whole text: a quantised model turns a last digit's error into other 8-bit inputs, so random errors of the fast path's
-- size (1e-7 in a matmul, 3e-4 in a batch's attention; eight seeds) moved a Llama's perplexity by up to 0.9 % and kept
-- 93.3 % or more of the tokens over 904 ids, but moved it by 1.2 % and kept 90.6 % over 128. Errors of 1 % fail there.)
-- A NaN or an infinity in either run is a failure. Where the library has no fast path both runs are the same code, and
-- any different bit is one too.
-- Exit: 0 · 1 a run failed · 2 usage · 4 a limit passed.

package.path = "./?.lua;./?/init.lua;" .. package.path
local ffi = require("luamemo.native.loader").ffi
local gguf = require("luamemo.nn.gguf")
local kernels = require("luamemo.nn.kernels")
local speed_bench = require("eval.nn.speed_bench")
local NT = require("eval.nn.nn_test")

local M = {}
M.PERPLEXITY, M.TOP, M.COSINE, M.NEAREST = 0.01, 0.93, 0.999, 0.01

-- (asked first of every comparison: a NaN is lost in a maximum, a minimum or a comparison)
local function both_finite(a, b, n) return (NT.finite(a, n)) and (NT.finite(b, n)) end

-- a row's largest value and its index, log Σ e^(v − largest)
local function row_stats(p, n)
    local top, at, z = p[0], 0, 0
    for i = 1, n - 1 do if p[i] > top then top, at = p[i], i end end
    for i = 0, n - 1 do z = z + math.exp(p[i] - top) end
    return top, at, math.log(z)
end

--- Logits after each of `ids` (#ids rows of n floats), exact and as shipped →
--- { perplexity = { exact, shipped }, top = share with the same top token, same = every bit equal,
---   finite = every value a number, ok = finite and within the limits }
function M.compare_logits(exact, shipped, ids, n)
    local rows, nll, same_top = #ids, { 0, 0 }, 0
    for r = 0, rows - 1 do
        local tops = {}
        for k, l in ipairs({ exact, shipped }) do
            local p = l + r * n
            local top, at, lz = row_stats(p, n)
            tops[k] = at
            if r + 2 <= rows then nll[k] = nll[k] + lz - (p[ids[r + 2]] - top) end
        end
        if tops[1] == tops[2] then same_top = same_top + 1 end
    end
    local out = { perplexity = { math.exp(nll[1] / (rows - 1)), math.exp(nll[2] / (rows - 1)) }, top = same_top / rows,
                  same = NT.same_floats(exact, shipped, rows * n), finite = both_finite(exact, shipped, rows * n) }
    out.ok = out.finite and math.abs(out.perplexity[2] / out.perplexity[1] - 1) <= M.PERPLEXITY and out.top >= M.TOP
    return out
end

--- `count` vectors of `dim` floats of length 1, exact and as shipped →
--- { cosine = the worst, nearest = the most similarity lost by a nearest text (0 for one text), same, finite, ok }
function M.compare_vectors(exact, shipped, count, dim)
    local function dot(a, i, b, j)
        local s = 0
        for d = 0, dim - 1 do s = s + a[i * dim + d] * b[j * dim + d] end
        return s
    end
    local worst, lost = 1, 0
    for i = 0, count - 1 do
        local c = dot(exact, i, shipped, i) / math.sqrt(dot(exact, i, exact, i) * dot(shipped, i, shipped, i))
        worst = math.min(worst, c == c and c or -1)   -- (a vector of zeros has none)
        local best, at, want = -math.huge, nil, -math.huge
        for j = 0, count - 1 do
            if j ~= i then
                local s = dot(shipped, i, shipped, j)
                if s > best then best, at = s, j end
                want = math.max(want, dot(exact, i, exact, j))
            end
        end
        if at then lost = math.max(lost, want - dot(exact, i, exact, at)) end
    end
    local finite = both_finite(exact, shipped, count * dim)
    return { cosine = worst, nearest = lost, same = NT.same_floats(exact, shipped, count * dim), finite = finite,
             ok = finite and worst >= M.COSINE and lost <= M.NEAREST }
end

--- Does a comparison pass? Within the limits, and by the same bits where the library ships computing exactly (no fast
--- path: both runs were the same code)
function M.passes(c, ships_exact) return c.ok and (c.same or not ships_exact) end

-- fn(out) computed exactly, then as the library ships → two buffers of n floats
local function both(K, ships_exact, n, fn)
    local a, b = ffi.new("float[?]", n), ffi.new("float[?]", n)
    K.exact(true); fn(a)
    K.exact(ships_exact); fn(b)
    return a, b
end

local function open(module, path, K)
    local g, why = gguf.open(path)
    if not g then error(why, 0) end
    local m, merr = require(module).load(g, { kernels = K })
    if not m then error(merr, 0) end
    return m, g
end

-- (a model's checks → { { what was run, its comparison }, … })
local function check_llama(K, ships_exact, path, o)
    local m, g = open("luamemo.nn.llama", path, K)
    local ids = speed_bench.llama_ids(g, speed_bench.read_file(o.inputs .. "/long.txt"), "long.txt")
    if #ids < 2 or #ids > m.ctx then error(("long.txt is %d ids: 2 … %d wanted"):format(#ids, m.ctx), 0) end
    local n = m.vocab_size
    local first = {}
    for i = 1, math.min(o.steps or #ids, #ids) do first[i] = ids[i] end
    local a, b = both(K, ships_exact, #ids * n, function(out)
        m:reset()
        ffi.copy(out, m:prompt(ids, { logits = "all" }), #ids * n * 4)
    end)
    local results = { { ("prompt of %d"):format(#ids), M.compare_logits(a, b, ids, n) } }
    a, b = both(K, ships_exact, #first * n, function(out)
        m:reset()
        for i, id in ipairs(first) do ffi.copy(out + (i - 1) * n, m:step(id), n * 4) end
    end)
    results[2] = { ("%d steps"):format(#first), M.compare_logits(a, b, first, n) }
    g:close()
    return results
end

local function check_bert(K, ships_exact, path, o)
    local m, g = open("luamemo.nn.bert", path, K)
    local texts = {}
    for _, set in ipairs(speed_bench.bert_sets(g, speed_bench.read_file(o.inputs .. "/embed.txt"))) do
        for _, t in ipairs(set.texts) do texts[#texts + 1] = t end
    end
    local a, b = both(K, ships_exact, #texts * m.dim, function(out)
        for i, t in ipairs(texts) do ffi.copy(out + (i - 1) * m.dim, m:embed(t), m.dim * 4) end
    end)
    local r = M.compare_vectors(a, b, #texts, m.dim)
    g:close()
    return { { ("%d texts"):format(#texts), r } }
end

local function usage(why)
    io.stderr:write("quality_check: " .. why .. "\nusage: luajit eval/nn/quality_check.lua [--llama NAME=GGUF]… "
        .. "[--bert NAME=GGUF]… [--inputs DIR] [--lib PATH] [--threads N] [--steps N]\n")
    return 2
end

function M.main(argv)
    local o = { inputs = "eval/fixtures/speed", threads = 1 }
    local files = {}
    for i = 1, #argv, 2 do
        local a, v = argv[i], argv[i + 1]
        if v == nil then return usage(a .. " needs a value") end
        if a == "--llama" or a == "--bert" then
            local ok, f = pcall(speed_bench.name_path, a, v)
            if not ok then return usage(f) end
            f.kind = a:sub(3)
            files[#files + 1] = f
        elseif a == "--inputs" then o.inputs = v
        elseif a == "--lib" then o.lib = v
        elseif a == "--threads" or a == "--steps" then
            local n = tonumber(v)
            if not n or n ~= math.floor(n) or n < (a == "--steps" and 2 or 1) or a == "--threads" and n > 64 then
                return usage(a .. " does not take " .. v)
            end
            o[a:sub(3)] = n
        else return usage("unknown option " .. a) end
    end
    if #files == 0 then return usage("no model: --llama or --bert NAME=GGUF") end
    local K, why = kernels.load({ kernels = "native", path = o.lib })
    if not K then io.stderr:write("quality_check: " .. why .. "\n"); return 1 end
    K.threads(o.threads)
    local ships_exact = K.exact()
    io.write(("%s: %s\n"):format(K.path, ships_exact and "exact arithmetic only, so both runs must give the same bits"
        or "ships with the fast path, compared with its exact code"))
    local code = 0
    for _, f in ipairs(files) do
        local ok, res = pcall(f.kind == "llama" and check_llama or check_bert, K, ships_exact, f.path, o)
        if not ok then io.stderr:write(("quality_check: %s: %s\n"):format(f.name, res)); return 1 end
        for _, r in ipairs(res) do
            local what, c = r[1], r[2]
            local good = M.passes(c, ships_exact)
            io.write(("%s %s, %s: "):format(good and "ok  " or "FAIL", f.name, what), c.perplexity
                and ("perplexity %.3f, exact %.3f; the same top token at %.1f %% of the positions"):format(c.perplexity[2],
                    c.perplexity[1], 100 * c.top)
                or ("worst cosine %.6f; nearest text at most %.5f less similar"):format(c.cosine, c.nearest),
                c.finite and "" or "; a NaN or an infinity", c.same and "; the same bits\n" or "\n")
            if not good then code = 4 end
        end
    end
    return code
end

-- Run as a script (not when a test requires it), as eval/nn_bench.lua decides it
if arg and arg[0] and (arg[0] == "quality_check.lua" or arg[0]:match("[/\\]quality_check%.lua$")) then os.exit(M.main(arg)) end
return M
