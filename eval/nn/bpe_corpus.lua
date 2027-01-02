-- eval/nn/bpe_corpus.lua — the texts luamemo.nn.bpe is checked on against llama.cpp (plan Phase 6.4); never shipped.
-- eval/nn/gen_bpe_fixture.lua records llama.cpp's answers for them, and eval/tests/test_nn_bpe.lua checks the Lua
-- tokenizer gives the same; both build the list here, so nothing but the answers is stored.
--
--   require("eval.nn.bpe_corpus").texts(repo) → { text, … }   (repo: the checkout's root)
--   .PRE → the pre-tokenizers checked, a list: { name, file = its answers', in eval/fixtures/bpe, … }
--   .pre_texts(repo, pre) → the texts for one of them: texts(repo), then edges and mixes of its own rules
--   .sp_texts(repo) → those, then the edges of a SentencePiece-style vocabulary and mixes with its markers
--                     (luamemo.nn.spbpe, plan 8.7a, checked against Hugging Face's tokenizers:
--                     eval/nn/gen_spbpe_fixture.lua)
--   .vocab_gguf(v) → an eval/nn/gguf_write spec of a vocabulary-only GGUF (v: eval/fixtures/bpe/vocab.json's table)
--   .byte_vocab(markers, bytes[, size]) → tokens, types, id_of_byte: a small vocabulary for it, a token per byte
--
-- 1. The WordPiece corpus's texts (eval/fixtures/wordpiece/corpus.jsonl: English, Portuguese, CJK, emoji, code,
--    every class of code point, controls). 2. Edges written by hand: whitespace runs of every kind, contractions,
--    numbers in several scripts, special tokens inside text (whole, partial, adjacent, repeated), bytes that are not
--    UTF-8, code points Unicode 16 added (llama.cpp's table is 15.1), long runs. 3. Seeded mixes over every block.
-- No text holds a NUL byte: llama_ref reads the texts NUL-separated.

local json = require("luamemo.json")
local rng = require("eval.lib").rng
local u = require("luamemo.util").utf8_char

local M = {}

M.SEED = 20261210
M.MIXES = 1400
M.SP_MIXES = 600

local EDGES = {
    "  leading", "trailing  ", "a  b", "a   b", "a\tb", "a\n\nb", "a \n b", "\n", "  ", " ", "\t\t", "x\r\ny",
    "a" .. u(0xA0) .. "b", "a" .. u(0x3000) .. u(0x3000) .. "b", u(0x2028) .. "x", "x" .. u(0x85) .. "y",
    u(0x1680) .. " a", " " .. u(0xA0) .. " x", "x " .. u(0x2003),
    "it's", "IT'S", "we're they've I'm you'll he'd", "'s", "''", "'", "' s", "o'clock", "rock'n'roll", "don't'",
    "'re'll'", "x'", "x'r", "x'l",
    "123", "1234567", "3.14159", "v1.2.3", "x2", "2x", u(0xFF11) .. u(0xFF12), u(0x663) .. u(0x664), u(0x6F1),
    u(0xB2) .. u(0xB3), u(0xBD) .. " " .. u(0xBC), u(0x216B), u(0x1D7D8) .. u(0x1D7D9), u(0x2460) .. " " .. u(0x2461),
    "a 1 b", " 1 ", "1 2  3", " 12ab", "ab12 ",
    "<|im_start|>", "<|im_end|>", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "x<|endoftext|>y",
    "<|im_start|><|im_end|>", "<|im_", "<|im_start", "|im_start|>", "<<|im_start|>>", "<|im_start|><|im_start|>",
    "<repo_name>a<file_sep>b", " <|im_end|> ", "<|endoftext|><|endoftext|>", "text <filename>x.lua\n<gh_stars>5",
    "<tool>run</tool>", "<|im<tool>", "a<unk>b", "<|im_start|>x<tool>y<|im_end|>",
    "\xff", "a\xffb", "\xc3", "\xc3(", "\xe2\x82", "\xf0\x9f\x98", "\xed\xa0\x80", "\xc0\xaf", "\xf4\x90\x80\x80",
    "\x80\x80", "\xe0\x80\xaf", "ok\xfe\xfd", "\xf8\x88\x80\x80\x80",
    u(0x897) .. "x", u(0x1C89) .. u(0x1C8A), u(0x2427) .. "!", u(0x31E4), "a" .. u(0x1B4E) .. "b",
    ("a"):rep(5000), ("="):rep(3000), (" "):rep(1000) .. "x", ("ab "):rep(1500), ("9"):rep(2000),
    (u(0x1F600)):rep(500), (u(0x4E2D) .. u(0x6587)):rep(800),
    u(0xFB01) .. " " .. u(0xFB02) .. " " .. u(0x212B) .. " " .. u(0xC5) .. " e" .. u(0x301) .. " " .. u(0xE9),
    u(0x1F1E7) .. u(0x1F1F7) .. u(0x1F1F5) .. u(0x1F1F9),
    u(0x1F469) .. u(0x200D) .. u(0x1F469) .. u(0x200D) .. u(0x1F467), "a" .. u(0x200D) .. "b",
    "function f(x) return x * 2 end -- 'q'", "if (a && b) { c->d[i++] = 0x1F; }", "SELECT * FROM t WHERE id='5';",
    "https://example.com/a?b=c&d=e#f", "user@example.org", "C:\\Users\\x", "#!/bin/bash\nset -eu\n", "$HOME/~",
}

-- code point blocks the mixes draw from (ASCII three times as often; none holds a surrogate)
local POOLS = {
    { 0x20, 0x7E }, { 0x20, 0x7E }, { 0x20, 0x7E }, { 0xA0, 0x24F }, { 0x370, 0x3FF }, { 0x400, 0x4FF },
    { 0x590, 0x6FF }, { 0x900, 0x97F }, { 0xE00, 0xE7F }, { 0x1100, 0x11FF }, { 0x2000, 0x206F }, { 0x2070, 0x22FF },
    { 0x3000, 0x30FF }, { 0x4E00, 0x9FFF }, { 0xAC00, 0xD7A3 }, { 0xFF00, 0xFFEF }, { 0x1F300, 0x1FAFF },
    { 0x10000, 0x1FFFF }, { 0x20000, 0x2FFFF }, { 0xE0000, 0x10FFFF }, { 0x1, 0x1F },
}
local WORDS = { " ", "  ", "\n", "\t", "'s", "'ll", "123", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool>",
                "<|im" }

-- Add n random texts of 1 to 40 parts to `out`: one part in `one_in` is of `words`, the others a code point of POOLS.
local function mixes(out, n, words, one_in)
    local rnd = rng(M.SEED)
    for _ = 1, n do
        local parts = {}
        for i = 1, rnd(40) do
            if rnd(one_in) == 1 then parts[i] = words[rnd(#words)]
            else
                local p = POOLS[rnd(#POOLS)]
                parts[i] = u(p[1] + rnd(p[2] - p[1] + 1) - 1)
            end
        end
        out[#out + 1] = table.concat(parts)
    end
end

-- The keys llama.cpp needs to load a vocabulary alone (llama_ref tokenize loads vocab_only). v.tokens, v.token_type
-- (nil: every token normal), v.merges (nil: none); v.model / v.pre (nil: gpt2 / smollm); v.bos_token_id,
-- v.eos_token_id, v.add_bos_token, v.add_eos_token each written when given; v.kv: more entries, last.
function M.vocab_gguf(v)
    local types = v.token_type
    if not types then
        types = {}
        for i = 1, #v.tokens do types[i] = 1 end
    end
    local kv = {
        { "general.architecture", "string", "llama" },
        { "tokenizer.ggml.model", "string", v.model or "gpt2" },
        { "tokenizer.ggml.pre", "string", v.pre or "smollm" },
        { "tokenizer.ggml.tokens", "array", "string", v.tokens },
        { "tokenizer.ggml.token_type", "array", "i32", types },
        { "tokenizer.ggml.merges", "array", "string", v.merges or {} },
    }
    for _, e in ipairs({ { "bos_token_id", "u32" }, { "eos_token_id", "u32" }, { "add_bos_token", "bool" },
                         { "add_eos_token", "bool" } }) do
        if v[e[1]] ~= nil then kv[#kv + 1] = { "tokenizer.ggml." .. e[1], e[2], v[e[1]] } end
    end
    for _, e in ipairs(v.kv or {}) do kv[#kv + 1] = e end
    return { kv = kv }
end

-- A small vocabulary to write by hand: `markers` (control tokens), then a token for each different byte of `bytes`, so
-- a character of several bytes is several tokens, then fillers up to `size` tokens (nil: none) → tokens, their types
-- (vocab_gguf's), and each byte's id.
function M.byte_vocab(markers, bytes, size)
    local symbols = require("luamemo.nn.bpe")._byte_symbols
    local tokens, types, id_of = {}, {}, {}
    local function add(text, ty) tokens[#tokens + 1], types[#types + 1] = text, ty; return #tokens - 1 end
    for _, m in ipairs(markers) do add(m, 3) end
    for b in bytes:gmatch(".") do
        if not id_of[b] then id_of[b] = add(symbols(b), 1) end
    end
    while #tokens < (size or 0) do add("filler" .. #tokens, 1) end
    return tokens, types, id_of
end

function M.texts(repo)
    local out = {}
    for line in io.lines(repo .. "/eval/fixtures/wordpiece/corpus.jsonl") do
        local t = json.decode(line).text
        if t ~= "" and not t:find("\0", 1, true) then out[#out + 1] = t end
    end
    for _, e in ipairs(EDGES) do out[#out + 1] = e end
    mixes(out, M.MIXES, WORDS, 6)
    return out
end

-- Qwen3.5's own rules: line ends after punctuation and in runs of white space, contractions in capitals (and with
-- letters that Unicode lower-cases to ASCII ones, or nearly: the Kelvin sign, a long s), marks before, inside and
-- after letters, a character before a word.
local QWEN35_EDGES = {
    "a.\n", "a.\r\n\r\nb", "a !\n\n b", "?\n ?", ".\r.", ".\n\t.", "x \n", "x \n ", "x \n  y", "x\n\n  y", " \r\n \n\t y", "\r", "\r\r\n ",
    " \n", "\n ", "  \n  \n  ", "\t\n!", "!\t\n", " !", "  !", " \t!", "! ", "\n!", "\nx", "\rx", "\tx", " \tx",
    "I'M", "WE'RE WE'Re", "you'LL you'lL", "'D'T'S'M", "'V", "'VE", "'R", "'Re", "'L", "'1", "'\n", "''s", " 's", "'" .. u(0x17F), "'" .. u(0x212A),
    u(0x301), " " .. u(0x301), "1" .. u(0x301) .. "2", u(0x301) .. "1", "." .. u(0x301), "\n" .. u(0x301), "a" .. u(0x301) .. u(0x302) .. "b",
    "'" .. u(0x301), "-" .. u(0x301) .. "x", u(0x915) .. u(0x93F) .. u(0x924) .. u(0x93E) .. u(0x92C), " " .. u(0x94D), u(0x378) .. "x", u(0x378) .. " " .. u(0x378),
    ".x", "..x", " .x", "$x$", "(a)(b)", "a1b2", " 1", "  1", "1 ", ".1", "1.\n2.\n", u(0xBD) .. "x", "<|im_start|>\n\n'S<|im_end|>\r\n",
}
local QWEN35_WORDS = { " ", "  ", "\n", "\r\n", "\t", "'", "'S", "'rE", "'Ll", "'v", "s", "1", ".", "!?", u(0x301),
                       u(0x93F), "a", "Bc", u(0xE9), "<|im_end|>", "<tool>" }

M.PRE = {
    { name = "smollm", file = "expected.txt" },
    { name = "qwen35", file = "expected_qwen35.txt", edges = QWEN35_EDGES, words = QWEN35_WORDS },
}

function M.pre_texts(repo, pre)
    local out = M.texts(repo)
    for _, e in ipairs(pre.edges or {}) do out[#out + 1] = e end
    if pre.words then mixes(out, M.SP_MIXES, pre.words, 1) end      -- (1: made of its words alone)
    return out
end

-- What such a vocabulary has and GPT-2's does not: a space is the character ▁ (which a text can hold itself), the runs
-- of a line break, of a space and of a tab have the first ranks of all merges (up to 31 long in Gemma 4's), a byte is a
-- token written <0x0A>, and other markers. (<spare0>, [ledger], <grid> and <loud> are ordinary tokens that no merge
-- makes; the names are made up, none is in Gemma's vocabulary.)
local SP = u(0x2581)
local SP_EDGES = {
    SP, " " .. SP .. " ", "a" .. SP .. "b", SP .. SP .. "x", "\r", "a\rb", "\v\v x", "a" .. u(0xA0) .. "b", u(0xAD) .. "x",
    u(0xFFFD), u(0xE000), u(0xE0041) .. "x", u(0x1F600) .. u(0x1F3FD), "\n<|turn>", " <|turn> ", "\n<turn|>\n",
    "<|turn>user\nhi<turn|>\n<|turn>model\n", "<|turn><turn|>", "<turn|><|turn>", "<|turn", "<|turn>>", "<<|turn>",
    "<|image|><image|><|image>", "<|\"|>x<|\"|>", "a <bos> b", "<bos><eos><pad><unk><mask>", "<|think|>",
    "<|channel>thought\nx<channel|>y", "<spare0>", "<spare99> x", "[ledger]", "<grid><tr><td>x</td></tr></grid>",
    "<0x0A>", "<0x0a> <0xFF>", "</s><s>", "<loud>b</loud> <h1>t</h1>",
}
local SP_WORDS = { " ", "  ", "   ", "\n", "\n\n", "\n\n\n", "\t", "\t\t", SP, "<|turn>", "<turn|>", "<bos>", "<eos>", "<|\"|>",
                   "<|turn", "turn|>", "<spare0>", "<grid>", "<0x0A>", "user\n", "model\n", " the ", "the", "tion", " and ", "ing " }

function M.sp_texts(repo)
    local out = M.texts(repo)
    for n = 1, 36 do
        for _, c in ipairs({ "\n", " ", "\t", SP, "\r\n", " \n", "ab" }) do out[#out + 1] = c:rep(n) end
        out[#out + 1] = "a" .. ("\n"):rep(n) .. "b"
        out[#out + 1] = "a" .. (" "):rep(n) .. "b"
    end
    for _, e in ipairs(SP_EDGES) do out[#out + 1] = e end
    mixes(out, M.SP_MIXES, SP_WORDS, 2)
    return out
end

return M
