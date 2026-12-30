-- luamemo.nn.lm — what the language models of the own engine (luamemo.nn.llama, luamemo.nn.gemma4) share: the checks of a
-- call, made before anything is computed, and the step of one token.
--
--   lm.context(asked, trained)  → the most positions a run may take: asked (a load's opts.ctx), or the file's own number,
--                               at most DEFAULT_CTX | nil, why
--   lm.tokens(m, ids)           → how many. An error at the caller's caller unless ids is a list of one token id or more,
--                               each in m's vocabulary, that fits the positions left; m.arch names the model in it
--   lm.step(m, token)           m:step: one token at position m.pos → m:_forward's logits

local M = {}

-- (never compiled, as the models: luamemo.nn.llama says why)
jit.off(true, true)

M.DEFAULT_CTX = 4096
local MAX_CTX = 2 ^ 24   -- (beyond any model; a cache of more would only fail to be allocated)

local floor, min = math.floor, math.min

function M.context(asked, trained)
    local ctx = asked or min(trained, M.DEFAULT_CTX)
    if type(ctx) ~= "number" or ctx ~= floor(ctx) or ctx < 1 or ctx > MAX_CTX then
        return nil, ("ctx must be a whole number from 1 to %d"):format(MAX_CTX)
    end
    return ctx
end

-- (level: of the error, as seen from here)
local function check(m, ids, n, level)
    for i = 1, n do
        local t = ids[i]
        if type(t) ~= "number" or t ~= floor(t) or t < 0 or t >= m.vocab_size then
            error(("%s: token %s is not an id of this vocabulary (0..%d)"):format(m.arch, tostring(t), m.vocab_size - 1), level)
        end
    end
    if m.pos + n > m.ctx then
        error(("%s: the context is full (%d positions): %d used, %d more asked"):format(m.arch, m.ctx, m.pos, n), level)
    end
end

function M.tokens(m, ids)
    if type(ids) ~= "table" or #ids < 1 then error(m.arch .. ": prompt takes a list of one token id or more", 3) end
    check(m, ids, #ids, 4)
    return #ids
end

function M.step(m, token)
    local one = m.one or {}   -- (one list for every step)
    m.one, one[1] = one, token
    check(m, one, 1, 3)
    return m:_forward(one, 1, 1, "last")
end

return M
