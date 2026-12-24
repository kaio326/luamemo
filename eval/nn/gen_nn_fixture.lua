-- eval/nn/gen_nn_fixture.lua — development only, never shipped (plan Phase 6.8).
--
-- Records what llama.cpp itself computes on the hermetic fixture (eval/nn/nn_fixture.lua: a tiny Llama and a tiny BERT
-- whose files are the same bytes everywhere), so eval/tests/test_nn_fixture.lua can check the own engine against
-- llama.cpp in CI, where there is no llama.cpp, no model and no binary in the repository:
--
--   eval/fixtures/nn/expected.txt
--     gguf llama|bert|quants… SHA-256  the fixture's files as written here (a changed generator is caught, not
--                                    pinned)
--     libm SHA-256                   nn_fixture.libm_fingerprint on this machine: where a machine's
--                                    fingerprint is the same, its libm answers the graph's calls the same, and the
--                                    pins hold bit for bit
--     llama f16|f32 STEP HEX…        the logits after each step of nn_fixture.LLAMA_TOKENS (llama_ref logits --mode
--                                    step --fa off --kv f16|f32 --ctx N, as nn_fixture.LLAMA_RUNS says: llama.cpp's
--                                    generation path), each float's bits
--     llama-batch f16|f32 ROW HEX…   every row's logits of the same tokens as one prompt (llama_ref logits --mode
--                                    batch, the same options: llama.cpp's prompt path, one llama_decode), bits
--     llama-long[-batch]-sha f16|f32 SHA-256   nn_fixture.LLAMA_LONG (520 tokens, ctx 600: across V's blocks and
--                                    the prompt's chunks of 512) as steps / as one prompt: every row's bits in one
--                                    hash (nn_fixture.rows_sha)
--     llama-long[-batch] f16|f32 ROW HEX…  the rows of nn_fixture.LLAMA_LONG.rows in full
--     bert TEXT HEX…                 the embedding of each of nn_fixture.BERT_TEXTS (llama_ref embed-ids --fa off:
--                                    llama.cpp's embedding with flash attention off, as G-ENG compares it), bits
--     quants…-step|batch|batch6 ROW HEX…  each quantised Llama of nn_fixture.QUANTS (plan 7.10) on
--                                    nn_fixture.QUANT_RUNS: 24 steps, the 24 tokens as one prompt, the first 6 as
--                                    one (KV f16, ctx 64), bits
--     kq…-RUN-sha SHA-256, kq…-RUN ROW HEX…  nn_fixture.KQ_RUNS (plan 7.11): K in Q8_0 (--kv q8_0), heads of 64, 32,
--                                    128 and 192 values: every row's bits in one hash, and the pinned rows in full
--                                    (kq192f16, plan 7.12: K in F16, a prompt of 127 in a context of 127)
--
-- llama_ref is the dev build over libllama, eval/nn/llama_ref.c (eval/nn/llama_ref.sh builds it); it is named here,
-- never searched for. The pins were made with llama.cpp b11829's x86-64 build (AVX-512), the build the engine
-- reproduces (D17).
--
--   luajit eval/nn/gen_nn_fixture.lua --llama-ref PATH [--check-only]
--       --check-only: compares what it would write with the committed file; writes nothing in the repository
-- Exit: 0 written / the same · 1 a step failed, or --check-only found a difference · 2 usage.

package.path = "./?.lua;./?/init.lua;" .. package.path
local ffi = require("luamemo.native.loader").ffi
local F = require("eval.nn.nn_fixture")
local util = require("luamemo.util")
local q = util.shell_quote

local OUT = "eval/fixtures/nn/expected.txt"

local ref, check_only
do
    local i = 1
    while arg[i] do
        if arg[i] == "--llama-ref" and arg[i + 1] then ref = arg[i + 1]; i = i + 2
        elseif arg[i] == "--check-only" then check_only = true; i = i + 1
        else ref = nil; break end
    end
end
if not ref then
    io.stderr:write("usage: luajit eval/nn/gen_nn_fixture.lua --llama-ref PATH [--check-only]\n")
    os.exit(2)
end
local function fail(why) io.stderr:write("gen_nn_fixture: ", why, "\n"); os.exit(1) end

local tmp = util.trim((io.popen("mktemp -d"):read("*a")))
if tmp == "" then fail("mktemp -d failed") end
local paths = F.write(tmp)

local function write(path, text) local f = assert(io.open(path, "wb")); f:write(text); f:close() end
local function sha(path) return util.to_hex(require("luamemo.native.sodium").sha256(assert(util.read_file(path)))):lower() end

-- an LREF file (llama_ref's output: "LREF", version, rows, cols, then the float32 values) → rows of hex bit strings
local function lref(path)
    local s = util.read_file(path)
    if not s or s:sub(1, 4) ~= "LREF" or #s < 16 then fail(path .. " is not llama_ref's output") end
    local h = ffi.new("uint32_t[3]")
    ffi.copy(h, s:sub(5, 16), 12)
    local rows, cols = h[1], h[2]
    if #s ~= 16 + 4 * rows * cols then fail(path .. ": its size is not rows × cols floats") end
    local b = ffi.new("uint32_t[?]", rows * cols)
    ffi.copy(b, s:sub(17), 4 * rows * cols)
    local out = {}
    for r = 0, rows - 1 do
        local line = {}
        for c = 0, cols - 1 do line[c + 1] = ("%08x"):format(b[r * cols + c]) end
        out[r + 1] = table.concat(line, " ")
    end
    return out, cols
end

local function run(cmd)
    local ok = util.exec_ok(os.execute(cmd .. " > /dev/null 2>&1"))
    if not ok then fail("failed: " .. cmd) end
end

-- llama_ref's logits of the Llama at `path` over the first n tokens, one row (of `vocab` values) a token → hex rows
local function logits(path, tokens, n, vocab, mode, kv, ctx)
    local ids, o = tmp .. "/ids.txt", tmp .. "/logits.lref"
    write(ids, table.concat(tokens, " ", 1, n) .. "\n")
    run(("%s logits %s %s %s --mode %s --fa off --kv %s --ctx %d"):format(q(ref), q(path), q(ids), q(o), mode, kv, ctx))
    local rows, cols = lref(o)
    if #rows ~= n or cols ~= vocab then
        fail(("llama_ref gave %d rows of %d for %s, not %d of %d"):format(#rows, cols, path, n, vocab))
    end
    return rows
end

local texts = tmp .. "/texts.txt"
local lines = {}
for i, t in ipairs(F.BERT_TEXTS) do lines[i] = table.concat(t, " ") end
write(texts, table.concat(lines, "\n") .. "\n")

local out = {
    "# The own engine's hermetic fixture (plan 6.8): what llama.cpp b11829 (x86-64, AVX-512) computes on",
    "# eval/nn/nn_fixture.lua's files. Written by eval/nn/gen_nn_fixture.lua; read by eval/tests/test_nn_fixture.lua.",
    "gguf llama " .. sha(paths.llama),
    "gguf bert " .. sha(paths.bert),
}
for _, list in ipairs({ F.QUANTS, F.KQ }) do
    for _, qm in ipairs(list) do out[#out + 1] = ("gguf %s %s"):format(qm.name, sha(paths[qm.name])) end
end
out[#out + 1] = "libm " .. F.libm_fingerprint()
for _, mode in ipairs({ { "step", "llama" }, { "batch", "llama-batch" } }) do
    for _, r in ipairs(F.LLAMA_RUNS) do
        local rows = logits(paths.llama, F.LLAMA_TOKENS, #F.LLAMA_TOKENS, F.VOCAB, mode[1], r.kv, r.ctx)
        for s, line in ipairs(rows) do out[#out + 1] = ("%s %s %d %s"):format(mode[2], r.kv, s, line) end
    end
end
for _, mode in ipairs({ { "step", "llama-long" }, { "batch", "llama-long-batch" } }) do
    local L = F.LLAMA_LONG
    for _, kv in ipairs(L.runs) do
        local rows = logits(paths.llama, L.tokens, #L.tokens, F.VOCAB, mode[1], kv, L.ctx)
        out[#out + 1] = ("%s-sha %s %s"):format(mode[2], kv, F.rows_sha(rows))
        for _, r in ipairs(L.rows) do out[#out + 1] = ("%s %s %d %s"):format(mode[2], kv, r, rows[r]) end
    end
end
local o = tmp .. "/bert.lref"
run(("%s embed-ids %s %s %s --fa off"):format(q(ref), q(paths.bert), q(texts), q(o)))
local rows, cols = lref(o)
if #rows ~= #F.BERT_TEXTS or cols ~= 32 then fail("llama_ref gave " .. #rows .. " embeddings of " .. cols) end
for t, line in ipairs(rows) do out[#out + 1] = ("bert %d %s"):format(t, line) end
for _, qm in ipairs(F.QUANTS) do
    for _, r in ipairs(F.QUANT_RUNS) do
        local rows = logits(paths[qm.name], F.QUANT_TOKENS, r.n, F.QUANT_VOCAB, r.mode, "f16", 64)
        for s, line in ipairs(rows) do out[#out + 1] = ("%s-%s %d %s"):format(qm.name, r.name, s, line) end
    end
end
for _, kr in ipairs(F.KQ_RUNS) do
    for _, r in ipairs(kr.runs) do
        local rows = logits(paths[kr.model], kr.tokens, r.n, kr.vocab or F.VOCAB, r.mode, kr.kv or "q8_0", kr.ctx)
        local name, pinned = kr.pin .. "-" .. r.name, kr.rows
        out[#out + 1] = ("%s-sha %s"):format(name, F.rows_sha(rows))
        if not pinned then pinned = {}; for s = 1, r.n do pinned[s] = s end end
        for _, s in ipairs(pinned) do out[#out + 1] = ("%s %d %s"):format(name, s, rows[s]) end
    end
end
os.execute("rm -rf " .. q(tmp))

local text = table.concat(out, "\n") .. "\n"
if check_only then
    local have = util.read_file(OUT)
    if have ~= text then io.write(OUT, " differs from what llama.cpp gives now\n"); os.exit(1) end
    io.write(OUT, ": the same\n")
    os.exit(0)
end
os.execute("mkdir -p " .. q(OUT:match("^(.*)/")))
write(OUT, text)
io.write(("%s: %d lines, %d bytes\n"):format(OUT, #out, #text))
