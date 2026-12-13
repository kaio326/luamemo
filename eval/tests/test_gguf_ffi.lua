-- eval/tests/test_gguf_ffi.lua
-- Phase 7 — in-process EmbeddingGemma FFI embedder.
--   * loads cleanly
--   * with the shim + a GGUF model present: 768-d L2-normalised vectors,
--     Matryoshka truncation renormalised. (Skips those live checks if the
--     shim/model are absent — they are built/downloaded locally, gitignored.)
--
-- Usage (the runner finds a shim built in the real data directory and hands it to this file alone as
-- LUAMEMO_TEST_GGUF_SHIM, and ~/models/embeddinggemma-300M-Q8_0.gguf; MEMO_GGUF_SHIM / MEMO_GGUF_MODEL name others):
--   MEMO_GGUF_MODEL=~/models/embeddinggemma-2-Q8_0.gguf luajit eval/tests/run.lua --only gguf_ffi

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
require("eval.tests._isolated")   -- (only through eval/tests/run.lua: never the real settings or data)

local pass, fail = 0, 0
local function check(l, ok, d) if ok then io.write("[PASS] "..l.."\n"); pass=pass+1
    else io.write("[FAIL] "..l..(d and (" — "..d) or "").."\n"); fail=fail+1 end end

local ok_req, g = pcall(require, "luamemo.embedders.gguf_ffi")
check("module loads without error", ok_req, tostring(g))
if not ok_req then io.write("\n0 passed, 1 failed\n"); os.exit(1) end

-- The stand-in shim (eval/fixtures/stub_gguf_shim.c): a "@@NAN" text gives every value as a NaN LuaJIT would read as a
-- table, as llama.cpp does for a model whose weights are such NaNs. The output is looked at as bits first: the embed
-- fails with a reason and the process lives (before: 384 tables, then a segfault on the first arithmetic).
do
    local H = require("eval.tests._harness")
    local stub = H.stub_shim(H.tmp_path("gguf_ffi_stub.so"))
    if not stub then
        io.write("[SKIP] the stand-in shim did not build (no cc)\n")
    else
        -- (a loaded shim stays loaded for the process: fresh module copies here, and again after for the live checks)
        H.fresh_gguf()
        g = require("luamemo.embedders.gguf_ffi")
        local scfg = { embedder_model = H.tmp_path("unused.gguf"), gguf_shim_path = stub }
        local sv, serr = g.embed("the memory store", scfg)
        check("stand-in shim: a text embeds (384 numbers)", type(sv) == "table" and #sv == 384 and type(sv[1]) == "number",
            serr)
        for _, text in ipairs({ "@@NAN", "@@NAN_END" }) do
            local nv, nerr = g.embed(text, scfg)
            check(("stand-in shim: a crafted NaN as the %s value — nil and the reason, no crash"):format(
                text == "@@NAN" and "first" or "last"), nv == nil
                and tostring(nerr):find("not a finite number", 1, true) ~= nil, nv and "a vector" or nerr)
        end
        local mcfg = { embedder_model = scfg.embedder_model, gguf_shim_path = stub, embed_dim = 128 }
        local mv, merr = g.embed("@@NAN", mcfg)
        check("… also when the vector is cut to embed_dim (the branch that computes on the values)", mv == nil
            and tostring(merr):find("not a finite number", 1, true) ~= nil, mv and "a vector" or merr)
        local av = g.embed("the memory store", scfg)
        check("… and the next text embeds as before", type(av) == "table" and #av == 384)
        g.reset()
        H.fresh_gguf()
        g = require("luamemo.embedders.gguf_ffi")
    end
end

-- The shim + a model are needed to exercise the real embed.
local model = os.getenv("MEMO_GGUF_MODEL")
if not model or model == "" then model = (os.getenv("HOME") or "") .. "/models/embeddinggemma-300M-Q8_0.gguf" end
local shim = os.getenv("LUAMEMO_TEST_GGUF_SHIM") or require("luamemo.embedders.native.ffi_shim").shim_path()
local function exists(p) local f=io.open(p,"r"); if f then f:close(); return true end return false end

if not (exists(model) and exists(shim)) then
    io.write(string.format("[SKIP] live embed — shim or model absent (shim=%s model=%s)\n",
        tostring(exists(shim)), tostring(exists(model))))
    io.write(string.format("\n%d passed, %d failed  (LuaJIT: live embed skipped)\n", pass, fail))
    if fail > 0 then os.exit(1) end
    return
end

-- (a 2,048-token context whatever the model: EmbeddingGemma 2 would otherwise read 8K,
-- and the truncation checks below would need a text four times as long)
local cfg = { embedder_model = model, gguf_n_ctx = 2048, gguf_shim_path = shim }
local v, err = g.embed("Never commit or push autonomously.", cfg)
check("embed returns a vector", type(v) == "table" and #v > 0, tostring(err))
if type(v) == "table" and #v > 0 then
    check("native dim is 768 (EmbeddingGemma)", #v == 768, tostring(#v))
    local ss = 0; for i=1,#v do ss = ss + v[i]*v[i] end
    check("output is L2-normalised", math.abs(math.sqrt(ss) - 1.0) < 1e-3, string.format("%.5f", math.sqrt(ss)))
end
local v2 = g.embed("test", { embedder_model = model, embed_dim = 256, gguf_shim_path = shim })
if type(v2) == "table" then
    local ss2 = 0; for i=1,#v2 do ss2 = ss2 + v2[i]*v2[i] end
    check("Matryoshka truncation to 256 dims, renormalised", #v2 == 256 and math.abs(math.sqrt(ss2)-1.0) < 1e-3,
        string.format("dim=%d L2=%.4f", #v2, math.sqrt(ss2)))
end
check("selftest passes", (g.selftest(cfg)))

-- Longer than the context (default 2048 tokens): embedded from its start, reported
-- truncated — it used to fail outright (the token buffer was never filled).
local _, _, t_short = g.embed("a short text", cfg)
check("a text that fits is not reported truncated", t_short == false, tostring(t_short))
local vl, el, tl = g.embed(("deploy pipeline notes "):rep(1200), cfg)
check("a text past the context still embeds", type(vl) == "table" and #vl == 768, tostring(el))
check("… and is reported truncated", tl == true, tostring(tl))

io.write(string.format("\n%d passed, %d failed\n", pass, fail))
if fail > 0 then os.exit(1) end
