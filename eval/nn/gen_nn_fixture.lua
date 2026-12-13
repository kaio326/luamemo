-- eval/nn/gen_nn_fixture.lua — development only, never shipped (plan Phase 6.8).
--
-- Records what llama.cpp itself computes on the hermetic fixture (eval/nn/nn_fixture.lua: a tiny Llama and a tiny BERT
-- whose files are the same bytes everywhere), so eval/tests/test_nn_fixture.lua can check the own engine against
-- llama.cpp in CI, where there is no llama.cpp, no model and no binary in the repository:
--
--   eval/fixtures/nn/expected.txt
--     gguf llama|bert SHA-256        the fixture's files as written here (a changed generator is caught, not pinned)
--     libm SHA-256                   nn_fixture.libm_fingerprint on this machine: where a machine's
--                                    fingerprint is the same, its libm answers the graph's calls the same, and the
--                                    pins hold bit for bit
--     llama f16|f32 STEP HEX…        the logits after each step of nn_fixture.LLAMA_TOKENS (llama_ref logits --mode
--                                    step --fa off --kv f16|f32 --ctx N, as nn_fixture.LLAMA_RUNS says: llama.cpp's
--                                    generation path), each float's bits
--     bert TEXT HEX…                 the embedding of each of nn_fixture.BERT_TEXTS (llama_ref embed-ids --fa off:
--                                    llama.cpp's embedding with flash attention off, as G-ENG compares it), bits
--
-- llama_ref is the dev build over libllama kept outside the repository with the other engine references
-- (~/.claude/projects/-root-projects-luamemo/spike-lua-engine/build_ref.sh); it is named here, never searched for. The
-- pins were made with llama.cpp b11829's x86-64 build (AVX-512), the build the engine reproduces (D17).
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

local ids = tmp .. "/ids.txt"
write(ids, table.concat(F.LLAMA_TOKENS, " ") .. "\n")
local texts = tmp .. "/texts.txt"
local lines = {}
for i, t in ipairs(F.BERT_TEXTS) do lines[i] = table.concat(t, " ") end
write(texts, table.concat(lines, "\n") .. "\n")

local out = {
    "# The own engine's hermetic fixture (plan 6.8): what llama.cpp b11829 (x86-64, AVX-512) computes on",
    "# eval/nn/nn_fixture.lua's files. Written by eval/nn/gen_nn_fixture.lua; read by eval/tests/test_nn_fixture.lua.",
    "gguf llama " .. sha(paths.llama),
    "gguf bert " .. sha(paths.bert),
    "libm " .. F.libm_fingerprint(),
}
for _, r in ipairs(F.LLAMA_RUNS) do
    local o = tmp .. "/llama_" .. r.kv .. ".lref"
    run(("%s logits %s %s %s --mode step --fa off --kv %s --ctx %d"):format(q(ref), q(paths.llama), q(ids), q(o), r.kv,
        r.ctx))
    local rows, cols = lref(o)
    if #rows ~= #F.LLAMA_TOKENS or cols ~= 64 then fail("llama_ref gave " .. #rows .. " steps of " .. cols) end
    for s, line in ipairs(rows) do out[#out + 1] = ("llama %s %d %s"):format(r.kv, s, line) end
end
local o = tmp .. "/bert.lref"
run(("%s embed-ids %s %s %s --fa off"):format(q(ref), q(paths.bert), q(texts), q(o)))
local rows, cols = lref(o)
if #rows ~= #F.BERT_TEXTS or cols ~= 32 then fail("llama_ref gave " .. #rows .. " embeddings of " .. cols) end
for t, line in ipairs(rows) do out[#out + 1] = ("bert %d %s"):format(t, line) end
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
