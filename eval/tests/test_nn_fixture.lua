-- eval/tests/test_nn_fixture.lua — the own engine on its hermetic fixture, against llama.cpp's own answers (plan 6.8).
--
-- eval/nn/nn_fixture.lua writes a tiny Llama and a tiny BERT (every weight exact, the same bytes on every machine;
-- every weight type the engine computes appears), and eval/fixtures/nn/expected.txt holds what llama.cpp b11829 itself
-- computes on them (eval/nn/gen_nn_fixture.lua, a dev step: CI has no llama.cpp): the Llama's logits after each of 40
-- steps with the KV cache in F16 at a context of 64 and in F32 at 50 — a softmax with a libm tail (its generation
-- path, flash attention off), the BERT's embedding of five texts of 1 to 64 tokens. Here the engine runs both files with the pure-Lua kernels and, when a C compiler is there,
-- with the C library (nnkern/build.sh), and is checked against those pins:
--   * where this machine's libm answers the graph's calls as the pinning machine's did (the libm fingerprint,
--     nn_fixture.libm_fingerprint, is the same: x86-64 Linux, glibc): every value bit for bit, as llama.cpp gave it;
--   * elsewhere (macOS: another libm, so cosf, sinf, expf or tanhf may round an argument otherwise): every step's
--     logits within a cosine of 0.99999 with the same top token, every embedding within 0.99999 — and said so;
--   * the pure path and the C library equal each other bit for bit on every platform.
-- The files' SHA-256 are pinned too: a fixture generator that writes other bytes fails here, not as a wrong engine.
--
--   luajit eval/tests/run.lua --only nn_fixture

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn fixture")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local gguf = require("luamemo.nn.gguf")
local llama = require("luamemo.nn.llama")
local bert = require("luamemo.nn.bert")
local F = require("eval.nn.nn_fixture")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.tmp_path("nn_fixture")
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))

-- the C library, built as a user builds it (into <data dir>/native)
local NAT = require("eval.nn.nn_test").native(base)
local KS = { { "pure", NAT.K } }
if NAT.N then KS[2] = { "native", NAT.N } end

-- the pins
local pins = { gguf = {}, llama = { f16 = {}, f32 = {} }, bert = {} }
for line in io.lines("eval/fixtures/nn/expected.txt") do
    local w = {}
    for x in line:gmatch("%S+") do w[#w + 1] = x end
    if w[1] == "gguf" then pins.gguf[w[2]] = w[3]
    elseif w[1] == "libm" then pins.libm = w[2]
    elseif w[1] == "llama" then pins.llama[w[2]][tonumber(w[3])] = { unpack(w, 4) }
    elseif w[1] == "bert" then pins.bert[tonumber(w[2])] = { unpack(w, 3) } end
end

local paths = F.write(base)
local exact = F.libm_fingerprint() == pins.libm

local u = ffi.new("union { float f; uint32_t u; }")
local function hex(p, n)
    local out = {}
    for i = 0, n - 1 do u.f = p[i]; out[i + 1] = ("%08x"):format(u.u) end
    return out
end
local function value(h) u.u = tonumber(h, 16); return u.f end
-- a row of hex bits against the pinned row: equal bits (exact) or cosine and top index → ok, what differs
local function compare(got, want, top)
    if exact then
        for i = 1, #want do
            if got[i] ~= want[i] then return false, ("value %d: %s, llama.cpp %s"):format(i - 1, got[i], want[i]) end
        end
        return true
    end
    local dot, na, nb, ga, wa = 0, 0, 0, 1, 1
    for i = 1, #want do
        local a, b = value(got[i]), value(want[i])
        dot, na, nb = dot + a * b, na + a * a, nb + b * b
        if value(got[ga]) < a then ga = i end
        if value(want[wa]) < b then wa = i end
    end
    local cos = dot / math.sqrt(na * nb)
    if not (cos >= 0.99999) then return false, ("cosine %.7f"):format(cos) end
    if top and ga ~= wa then return false, ("top token %d, llama.cpp's %d"):format(ga - 1, wa - 1) end
    return true
end

section("the fixture: the same bytes as when the pins were made", function()
    check("the Llama file's SHA-256 is the pinned one", H.sha256_file(paths.llama) == pins.gguf.llama, H.sha256_file(paths.llama))
    check("the BERT file's SHA-256 is the pinned one", H.sha256_file(paths.bert) == pins.gguf.bert, H.sha256_file(paths.bert))
    check("pins for every step and text", #pins.llama.f16 == #F.LLAMA_TOKENS and #pins.llama.f32 == #F.LLAMA_TOKENS
        and #pins.bert == #F.BERT_TEXTS)
    if exact then io.write("[INFO] libm fingerprint as the pins': checked bit for bit against llama.cpp\n")
    else io.write("[INFO] another libm than the pins' (" .. jit.os .. "/" .. jit.arch .. "): checked within a cosine of "
        .. "0.99999 and the top token, not bit for bit\n") end
end)

local runs = {}   -- [kernels name] = { llama = { f16 = { step hex rows }, f32 = … }, bert = { text hex rows } }

section("the Llama: llama.cpp's logits at every step, KV F16 (ctx 64) and F32 (ctx 50)", function()
    for _, k in ipairs(KS) do
        runs[k[1]] = { llama = {}, bert = {} }
        for _, r in ipairs(F.LLAMA_RUNS) do
            local kv = r.kv
            local g = assert(gguf.open(paths.llama))
            local m = assert(llama.load(g, { kernels = k[2], kv = kv, ctx = r.ctx }))
            local rows, ok, why = {}, true, nil
            for s, t in ipairs(F.LLAMA_TOKENS) do
                rows[s] = hex(m:step(t), m.vocab_size)
                local same, w = compare(rows[s], pins.llama[kv][s], true)
                if ok and not same then ok, why = false, ("step %d: %s"):format(s, w) end
            end
            runs[k[1]].llama[kv] = rows
            check(("%s kernels, KV %s, ctx %d: %d steps as llama.cpp computed them"):format(k[1], kv, r.ctx,
                #F.LLAMA_TOKENS), ok, why)
            g:close()
        end
    end
end)

section("the BERT: llama.cpp's embedding of texts of 1 to 64 tokens", function()
    for _, k in ipairs(KS) do
        local g = assert(gguf.open(paths.bert))
        local m = assert(bert.load(g, { kernels = k[2] }))
        local ok, why = true, nil
        for t, ids in ipairs(F.BERT_TEXTS) do
            local row = hex(m:embed(ids), m.dim)
            runs[k[1]].bert[t] = row
            local same, w = compare(row, pins.bert[t])
            if ok and not same then ok, why = false, ("text %d (%d tokens): %s"):format(t, #ids, w) end
        end
        check(("%s kernels: %d embeddings as llama.cpp computed them"):format(k[1], #F.BERT_TEXTS), ok, why)
        g:close()
    end
end)

section("the pure path and the C library: the same bits, on every platform", function()
    if not NAT.built then io.write("[SKIP] no native library: " .. (NAT.have_cc and NAT.out or "no C compiler") .. "\n") return end
    local a, b = runs.pure, runs.native
    local same = true
    for _, kv in ipairs({ "f16", "f32" }) do
        for s = 1, #F.LLAMA_TOKENS do
            if table.concat(a.llama[kv][s], " ") ~= table.concat(b.llama[kv][s], " ") then same = false end
        end
    end
    for t = 1, #F.BERT_TEXTS do
        if table.concat(a.bert[t], " ") ~= table.concat(b.bert[t], " ") then same = false end
    end
    check("every logit and every embedding value: equal bits", same)
end)

os.execute("rm -rf " .. q(base))
T.finish()
