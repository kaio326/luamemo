-- eval/release/smoke_nn.lua — the smoke test's look at the own engine (development only; never shipped):
--   smoke_nn.lua write DIR    from the checkout: the tiny Llama of eval/nn/nn_fixture.lua → its path
--   smoke_nn.lua run FILE     with the installed rock: twelve tokens of it, each the last one's best → the kernels it
--                             ran on ("native" or "pure") and, on the second line, the tokens and the last logits

local mode, path = arg[1], arg[2]
if mode == "write" then
    package.path = "./?.lua;./?/init.lua;" .. package.path
    io.write(require("eval.nn.nn_fixture").write(path).llama, "\n")
    return
end
assert(mode == "run" and path, "usage: smoke_nn.lua write DIR | run FILE")
local k = assert(require("luamemo.nn.kernels").load())
k.exact(true)   -- (arm64: the pure-Lua kernels' bits, so that both give one answer)
local m = assert(require("luamemo.nn.llama").load(assert(require("luamemo.nn.gguf").open(path)), { kernels = k }))
local greedy = require("luamemo.nn.generate").greedy   -- (refuses logits that are not numbers)
local out, logits = {}, m:prompt({ 1, 7, 42, 9, 30 })
for i = 1, 12 do
    out[i] = greedy(logits, m.vocab_size)
    logits = m:step(out[i])
end
for i = 0, m.vocab_size - 1 do out[#out + 1] = ("%.9g"):format(logits[i]) end
io.write(k.name, "\n", table.concat(out, " "), "\n")
