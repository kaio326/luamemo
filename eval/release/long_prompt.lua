-- eval/release/long_prompt.lua SHIM DIR — texts longer than the context, given to the real llama.cpp through the shim at
-- SHIM (development and CI only; source_build.sh runs it): llama.cpp ENDS THE PROCESS at one, so the shim has to refuse
-- the language model's and cut the embedder's. The model is the engine fixture's tiny Llama (eval/nn/nn_fixture.lua),
-- written into DIR; the context, 300, is no multiple of the 256 llama.cpp rounds it up to. Run from the checkout's root.
-- Prints "ok", or what went wrong and exits 1 — or dies.

package.path = "./?.lua;./?/init.lua;" .. package.path
local shim, dir = assert(arg[1], "usage: long_prompt.lua SHIM DIR"), assert(arg[2], "usage: long_prompt.lua SHIM DIR")
local ffi = require("luamemo.native.loader").ffi
local llm = require("luamemo.llm")
require("luamemo.embedders.gguf_ffi")   -- (declares lmembed_*)

local path = dir .. "/tiny.gguf"
local f = assert(io.open(path, "wb"))
f:write(require("eval.nn.gguf_write").bytes(require("eval.nn.nn_fixture").chat_llama_spec()))
f:close()

local LONG = ("word "):rep(200)   -- (a token a byte)
local wrong = {}
local function expect(what, ok, got) if not ok then wrong[#wrong + 1] = what .. ": " .. tostring(got) end end

local cfg = { gen_model = path, gen_backend = "llama", gguf_shim_path = shim, gen_n_ctx = 300 }
local out, why = llm.chat("say hi", cfg, { max_tokens = 5 })
expect("a short prompt is answered", type(out) == "string", why)
out, why = llm.chat(LONG, cfg)
expect("a long one is refused with both numbers", out == nil
    and tostring(why):find("the prompt is %d+ tokens and the context holds 300 %(MEMO_GEN_NCTX%)") ~= nil, out or why)
local lib = ffi.load(shim)
local buf = ffi.new("char[100]")
local n = lib.lmgen_complete(lib.lmgen_load(path, 300, 0), LONG, buf, 100, 5)
expect("… by the shim too, for a caller that did not count", n == -1, n)
local vec = ffi.new("float[?]", 4096)
local h = lib.lmembed_load(path, 300, 0)
n = lib.lmembed_embed(h, LONG, vec, 4096)
expect("the embedder reads what fits, and says it was cut", n == lib.lmembed_dim(h) and lib.lmembed_last_truncated(h) == 1, n)

print(#wrong == 0 and "ok" or table.concat(wrong, "\n"))
os.exit(#wrong == 0 and 0 or 1)
