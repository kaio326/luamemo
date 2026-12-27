-- eval/tests/test_nn_generate.lua — luamemo.nn.generate, the own engine's token loop (plan Phase 8.1).
--
--   * how an answer ends — a stop token, max_tokens, a full context, the time box, the caller — each on a scripted
--     model (a table that hands out logits for a list of tokens), so every case is exact and none waits for a clock
--   * what is refused: an empty prompt, one that does not fit, no stop tokens, a vocabulary of another size than the
--     weights', logits that are no numbers
--   * a text prompt gets the BOS and EOS the file asks for
--   * a text cut short never ends inside a character; a whole answer is given as the model wrote it
--   * on the fixture's real Llama (eval/nn/nn_fixture.lua), the twin and the C library: the ids are the loop's written
--     out by hand, a text prompt is its ids, a time box over in the middle of the prompt ends it there, and the next
--     answer is the same as if it had not been
-- The same text as llama.cpp's on real models is a dev check (plan.md 8.1: CI has no llama.cpp).
--
--   luajit eval/tests/run.lua --only nn_generate

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn generate")
local check, section, same = T.check, T.section, H.same
local ffi = require("luamemo.native.loader").ffi
local bpe = require("luamemo.nn.bpe")
local chat = require("luamemo.chat")
local corpus = require("eval.nn.bpe_corpus")
local generate = require("luamemo.nn.generate")
local gguf = require("luamemo.nn.gguf")
local llama = require("luamemo.nn.llama")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.tmp_path("nn_generate")
assert(os.execute(("rm -rf %s && mkdir -p %s"):format(q(base), q(base))))

-- A tokenizer of 64 tokens, the fixture's vocabulary size; a token per byte, é, € and the emoji 2, 3 and 4 tokens.
local VOCAB, START, END = 64, 1, 2
local tokens, types, ID = corpus.byte_vocab({ "<|endoftext|>", "<|im_start|>", "<|im_end|>" },
    "abcdefghijklmnopqrstuvwxyz \n\xC3\xA9\xE2\x82\xAC\xF0\x9F\x99\x82", VOCAB)
local function tokenizer(more)
    local v = { tokens = tokens, token_type = types, eos_token_id = END }
    for k, x in pairs(more or {}) do v[k] = x end
    local g = H.gguf_open(corpus.vocab_gguf(v))
    return assert(bpe.from_gguf(g)), g
end
local tok, vg = tokenizer()
local STOPS = chat.stops(vg, tok, "chatml")
local function script(s, ...)   -- the ids of a text's bytes, then more ids
    local ids = {}
    for i = 1, #s do ids[i] = assert(ID[s:sub(i, i)]) end
    for _, id in ipairs({ ... }) do ids[#ids + 1] = id end
    return ids
end

-- A model that writes `ids` (its last again and again), and records what it was asked.
local function scripted(ids, ctx)
    local m = { vocab_size = VOCAB, ctx = ctx or 1000, pos = 0, prompts = {}, steps = {} }
    local logits, i = ffi.new("float[?]", VOCAB), 0
    local function nxt()
        i = math.min(i + 1, #ids)
        for t = 0, VOCAB - 1 do logits[t] = -1 - t end
        logits[ids[i]] = 5
        return logits
    end
    function m:reset() self.pos = 0 end
    function m:prompt(p, o)
        self.prompts[#self.prompts + 1] = p
        if o and o.cut and o.cut() then return nil end
        self.pos = self.pos + #p
        return nxt()
    end
    function m:step(id) self.pos = self.pos + 1; self.steps[#self.steps + 1] = id; return nxt() end
    return m, logits
end
local function run(m, opts)
    opts.stops = opts.stops or STOPS
    return generate.run(m, tok, { 5, 6, 7 }, opts)
end

section("how an answer ends", function()
    check("the format's stops hold <|im_end|> and <|endoftext|>", STOPS[END] and STOPS[0] and not STOPS[START])
    local m = scripted(script("hello", END))
    local r = assert(run(m, {}))
    check("a stop token: the whole text, the token in neither", r.ended == "stop" and r.text == "hello"
        and same(r.ids, script("hello")) and r.n_prompt == 3, r.text)
    check("… every token but the stop was computed, none after it", same(m.steps, script("hello")))

    r = run(scripted({ END }), {})
    check("a stop token at once: an empty answer that is whole", r.ended == "stop" and r.text == "" and #r.ids == 0)

    m = scripted(script("abcdefgh"))
    r = run(m, { max_tokens = 4 })
    check("max_tokens: that many, the last one not computed for nothing", r.ended == "length" and r.text == "abcd"
        and #m.steps == 3, r.text)
    check("max_tokens unset: " .. generate.MAX_TOKENS, #run(scripted(script("a")), {}).ids == generate.MAX_TOKENS)

    m = scripted(script("abcdefgh"), 5)   -- (three for the prompt, two more)
    r = run(m, {})
    check("a full context: the token that no longer fits is still written", r.ended == "context" and r.text == "abc"
        and m.pos == 5, r.text)

    local seen = {}
    r = run(scripted(script("abcdef", END)), { on_token = function(id, piece)
        seen[#seen + 1] = id .. piece
        return #seen < 3
    end })
    check("on_token sees every token in order, and false ends the answer after it", r.ended == "caller" and r.text == "abc"
        and same(seen, { ID.a .. "a", ID.b .. "b", ID.c .. "c" }), r.text)
    seen = {}
    r = run(scripted(script("ab", END)), { on_token = function(id) seen[#seen + 1] = id end })
    check("… nil goes on; the stop token is not shown", r.ended == "stop" and same(seen, script("ab")))
end)

section("the time box", function()
    local now = 1e15   -- (every look at the clock is a second later: before the prompt, in it, then before each step)
    H.with(util, "now_us", function() now = now + 1e6; return now end, function()
        local m = scripted(script("abcdefgh"))
        local r = run(m, { deadline = now / 1e6 + 1 })
        check("over before it began: nothing computed", r.ended == "deadline" and r.text == "" and #m.prompts == 0)
        m = scripted(script("abcdefgh"))
        r = run(m, { deadline = now / 1e6 + 2 })
        check("over in the prompt", r.ended == "deadline" and r.text == "" and #m.prompts == 1 and #m.steps == 0)
        m = scripted(script("abcdefgh"))
        r = run(m, { deadline = now / 1e6 + 5 })
        check("over between two tokens: what was computed by then, marked, no step more", r.ended == "deadline"
            and r.text == "abc" and #m.steps == 2, r.text)
        r = run(scripted(script("ab", END)), { deadline = now / 1e6 + 4.5 })
        check("over during the step that gave the stop token: the answer is whole", r.ended == "stop" and r.text == "ab",
            r.ended)
        r = run(scripted(script("ab", END)), { deadline = now / 1e6 + 1000 })
        check("a box that is not over changes nothing", r.ended == "stop" and r.text == "ab")
    end)
end)

section("a text cut short never ends inside a character", function()
    for _, ch in ipairs({ "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x99\x82" }) do
        for n = 1, #ch do
            local r = run(scripted(script("a" .. ch .. "b")), { max_tokens = 1 + n })
            check(("%d of a character's %d bytes"):format(n, #ch), r.text == (n == #ch and "a" .. ch or "a")
                and #r.ids == 1 + n, r.text)
        end
    end
    local r = run(scripted(script("a\xC3", END)), {})
    check("a whole answer is what the model wrote, whatever that is", r.text == "a\xC3")
end)

section("which token: the first largest logit; numbers only", function()
    local m, logits = scripted(script("a", END))
    m.prompt = function() for t = 0, VOCAB - 1 do logits[t] = -3 end; logits[9], logits[20] = 2, 2; return logits end
    check("the first of two equal ones", run(m, { max_tokens = 1 }).ids[1] == 9)
    for _, at in ipairs({ 0, 30, VOCAB - 1 }) do
        m.prompt = function()
            for t = 0, VOCAB - 1 do logits[t] = t end
            logits[at] = require("luamemo.native.floats").NAN
            return logits
        end
        local ok, err = pcall(run, m, {})
        check("a NaN at " .. at .. " is an error, not a token", not ok and tostring(err):find("not numbers", 1, true) ~= nil)
    end
end)

section("a text prompt: the BOS and EOS the file asks for", function()
    local text, ids = "<|im_start|>ab<|im_end|>", script("ab", END)
    table.insert(ids, 1, START)
    local function asked(t)
        local m = scripted({ END })
        local r = generate.run(m, t, text, { stops = STOPS })
        return m.prompts[1], r.n_prompt
    end
    local got, n = asked(tok)
    check("none asked for: the text's own ids, its markers read as such", same(got, ids) and n == 4)
    got, n = asked((tokenizer({ bos_token_id = 0, add_bos_token = true, add_eos_token = true })))
    check("both asked for: the BOS first, the EOS last", got[1] == 0 and got[6] == END and same({ unpack(got, 2, 5) }, ids)
        and n == 6, table.concat(got, " "))
end)

section("refusals", function()
    local m = scripted(script("a", END), 4)
    local r, why = generate.run(m, tok, {}, { stops = STOPS })
    check("an empty prompt", r == nil and why:find("no tokens", 1, true) ~= nil, why)
    r, why = generate.run(m, tok, { 1, 2, 3, 4, 5 }, { stops = STOPS })
    check("a prompt longer than the context: both numbers", r == nil
        and why:find("5 tokens and the context holds 4", 1, true) ~= nil, why)
    for _, w in ipairs({ VOCAB - 1, VOCAB + 1 }) do
        m.vocab_size = w
        r, why = generate.run(m, tok, { 1 }, { stops = STOPS })
        check(("weights for %d tokens, a vocabulary of %d: both numbers"):format(w, VOCAB), r == nil
            and why:find(("has %d tokens, its weights %d"):format(VOCAB, w), 1, true) ~= nil, why)
    end
    m.vocab_size = VOCAB
    for _, c in ipairs({ { "no opts", nil, "opts.stops is needed" }, { "no stops", {}, "opts.stops is needed" },
                         { "max_tokens 0", { stops = STOPS, max_tokens = 0 }, "max_tokens must be 1 or more" },
                         { "a deadline in words", { stops = STOPS, deadline = "soon" }, "deadline is a time in seconds" },
                         { "a deadline as text", { stops = STOPS, deadline = "5" }, "deadline is a time in seconds" } }) do
        local ok, err = pcall(generate.run, m, tok, { 1 }, c[2])
        check(c[1] .. " raises, naming it", not ok and tostring(err):find(c[3], 1, true) ~= nil, err)
    end
    check("… and nothing was computed for any of them", #m.prompts == 0)
    r = generate.run(m, tok, { 1, 2, 3, 4 }, { stops = STOPS })
    check("a prompt that fills the context: one token can still be written", r.ended == "context" and r.text == "a")
end)

section("on the fixture's Llama", function()
    local NAT = require("eval.nn.nn_test").native(base)
    local path = require("eval.nn.nn_fixture").write(base).llama
    local g = assert(gguf.open(path))
    for _, ks in ipairs({ { "the twin", NAT.K }, NAT.N and { "the C library", NAT.S } or nil }) do
        local name, k = ks[1], ks[2]
        local m = assert(llama.load(g, { kernels = k }))
        check(name .. ": the fixture's vocabulary is the test tokenizer's size", m.vocab_size == VOCAB, m.vocab_size)
        local text = "<|im_start|>user\nabc<|im_end|>\n"
        local prompt = tok:encode(text, { parse_special = true })
        local want, logits = {}, m:prompt(prompt)
        for i = 1, 12 do
            local best = 0
            for t = 1, VOCAB - 1 do if logits[t] > logits[best] then best = t end end
            want[i] = best
            logits = m:step(best)
        end
        local r = assert(generate.run(m, tok, prompt, { stops = {}, max_tokens = 12 }))
        check(name .. ": the ids are the loop's written out by hand", same(r.ids, want) and r.ended == "length",
            table.concat(r.ids, " "))
        r = assert(generate.run(m, tok, text, { stops = {}, max_tokens = 12 }))
        check(name .. ": a text prompt is its ids", same(r.ids, want) and r.n_prompt == #prompt)
        check(name .. ": a stop token met on the way ends it there",
            #generate.run(m, tok, prompt, { stops = { [want[1]] = true } }).ids == 0)
        -- a clock that runs out at the second layer of the prompt
        local looks = 0
        local cut = H.with(util, "now_us", function() looks = looks + 1; return looks >= 3 and 2e6 or 0 end,
            generate.run, m, tok, prompt, { stops = {}, deadline = 1 })
        check(name .. ": a time box over inside the prompt ends it there", cut.ended == "deadline" and looks == 3
            and m.pos == 0, looks)
        r = assert(generate.run(m, tok, prompt, { stops = {}, max_tokens = 12, deadline = os.time() + 3600 }))
        check(name .. ": the next answer is the same as if it had not been", same(r.ids, want))
    end
end)

os.execute("rm -rf " .. q(base))
T.finish()
