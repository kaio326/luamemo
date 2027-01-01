-- luamemo.nn.generate — the own engine's token loop (plan Phase 8.1): a prompt in, an answer out, and why it ended.
-- Greedy, as the GGUF runtime's shim generates (gguf_shim.c, lmgen_complete2): the first largest logit, until a stop
-- token. The same prompt gives the same answer. Lua owns the loop, so a caller sees every token as it comes and can end
-- the answer there, and a time box ends it within a token's work, or in the prompt within a layer's.
--
--   local r = generate.run(m, tok, prompt, opts)
--       m: a luamemo.nn.llama or luamemo.nn.gemma4 model (reset here: the answer starts from an empty cache) · tok: its
--           tokenizer, a luamemo.nn.bpe or a luamemo.nn.spbpe
--       prompt: text in the model's chat format (chat.wrap: control tokens in it are read as such, the BOS / EOS the
--           file asks for added), or a list of token ids used as they are
--       opts.stops: { [id] = true }, the ids an answer ends at (chat.stops for a GGUF, the tokenizer's `ends` for a
--           luamemo.nn.spbpe) — required: without them no answer is ever whole (`ended` is never "stop")
--       opts.max_tokens: the most tokens to write (default 256)
--       opts.deadline: a time (seconds since the epoch, a fraction allowed; as os.time() gives it) to stop at: checked
--           before every computation — the prompt and each of its layers, then each token's step. What is computed by
--           then is still used: an answer whose stop token came with the last step is whole
--       opts.on_token(id, piece): called for each token of the answer, in order (piece: its bytes, which may be part of
--           a character); false ends the answer after that token
--   → { text, ended, ids, n_prompt }: the answer's text and its token ids (the stop token in neither), the prompt's
--     length in tokens, and what ended it:
--       "stop"      the model finished: the only whole answer
--       "length"    max_tokens written      "context"  the cache is full (m.ctx positions)
--       "deadline"  the time box is over    "caller"   on_token said so
--     A text cut short never ends inside a character: the bytes of an unfinished one are left out of `text` (their
--     tokens stay in `ids`, and on_token has seen them). Whether a cut answer is worth anything is the caller's to say.
--   → nil, why: the prompt is empty, or does not fit the context — never cut to fit; or the tokenizer and the model's
--     weights do not hold the same number of tokens (a broken file, which llama.cpp refuses too). Third, "context" when
--     it is the one that does not fit.
--   Bad arguments, and logits that are no numbers (a broken file), are errors.
--
--   generate.greedy(p, n) → the id of the first largest of n logits at p (a float *)

local util = require("luamemo.util")

local M = {}

M.MAX_TOKENS = 256

-- As llama.cpp's greedy sampler picks. (The logits are the kernels', whose NaN is always floats.NAN: safe to read as
-- floats.) A NaN compares false with everything, so one would go unseen: refused.
function M.greedy(p, n)
    local best, id = -math.huge, nil
    for i = 0, n - 1 do
        local v = p[i]
        if v > best then best, id = v, i
        elseif v ~= v then id = nil; break end
    end
    if not id then error("generate: the model's logits are not numbers — a broken model file", 0) end
    return id
end

-- s, without its last UTF-8 character when that one is unfinished (its first 1 to 3 bytes: a character can be several
-- tokens).
local function whole_characters(s)
    for i = 1, math.min(3, #s) do
        local c = s:byte(-i)
        if c >= 0xC0 then
            local need = c >= 0xF0 and 4 or c >= 0xE0 and 3 or 2
            return need > i and s:sub(1, -i - 1) or s
        elseif c < 0x80 then return s end
    end
    return s
end

function M.run(m, tok, prompt, opts)
    local stops = opts and opts.stops
    if type(stops) ~= "table" then error("generate: opts.stops is needed (chat.stops, or a luamemo.nn.spbpe's ends)", 2) end
    local max_tokens = opts.max_tokens or M.MAX_TOKENS
    if type(max_tokens) ~= "number" or max_tokens < 1 then error("generate: max_tokens must be 1 or more", 2) end
    local deadline, on_token = opts.deadline, opts.on_token
    local over
    if deadline ~= nil then
        if type(deadline) ~= "number" then error("generate: deadline is a time in seconds", 2) end
        over = function() return util.now_us() >= deadline * 1e6 end
    end
    if tok.n_vocab ~= m.vocab_size then
        return nil, ("generate: a broken model file: its vocabulary has %d tokens, its weights %d"):format(tok.n_vocab,
            m.vocab_size)
    end

    local ids = type(prompt) == "string" and tok:encode(prompt, { parse_special = true }) or prompt
    local np = #ids
    if np == 0 then return nil, "generate: the prompt has no tokens" end
    if np > m.ctx then
        return nil, ("generate: the prompt is %d tokens and the context holds %d"):format(np, m.ctx), "context"
    end

    local out, pieces, n = {}, {}, 0
    local function answer(ended)
        local text = table.concat(pieces)
        return { text = ended == "stop" and text or whole_characters(text), ended = ended, ids = out, n_prompt = np }
    end

    m:reset()
    if over and over() then return answer("deadline") end
    local logits = m:prompt(ids, { cut = over })
    while logits do
        local id = M.greedy(logits, m.vocab_size)
        if stops[id] then return answer("stop") end
        n = n + 1
        out[n], pieces[n] = id, tok:piece(id)
        if on_token and on_token(id, pieces[n]) == false then return answer("caller") end
        if n >= max_tokens then return answer("length") end
        if m.pos >= m.ctx then return answer("context") end
        if over and over() then break end
        logits = m:step(id)
    end
    return answer("deadline")   -- (between two tokens, or in the prompt: no logits)
end

return M
