-- eval/tests/test_nn_bpe.lua — luamemo.nn.bpe and luamemo.nn.bpe_unicode (plan Phase 6.4): a GGUF model's byte-level
-- BPE tokenizer, id for id what llama.cpp gives.
--
-- 1. The Unicode table is llama.cpp's (spot checks; the full comparison, 0 of 1,114,112 code points different, is a
--    dev check against libllama, in plan.md). 2. Conformance: eval/fixtures/bpe/ holds llama.cpp's own answers
--    (eval/nn/gen_bpe_fixture.lua) on a vocabulary of our own, a file for each pre-tokenizer of bpe_corpus.PRE (smollm:
--    3,469 texts; qwen35: those and its own rules', 4,137): its ids without and with special tokens, and its
--    pre-tokenizer pieces. A pre-tokenizer bpe.lua reads and that list has not, fails. 3. Each rule on small vocabularies worked out by
--    hand. 4. Broken files give nil and a reason. (SmolLM2's own files, 3,459 texts and 8,472 real memories, are a
--    dev check in plan.md: CI has no model.)
--
--   luajit eval/tests/run.lua --only nn_bpe

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn bpe")
local check, section = T.check, T.section
local bit = require("bit")
local json = require("luamemo.json")
local util = require("luamemo.util")
local bpe = require("luamemo.nn.bpe")
local U = require("luamemo.nn.bpe_unicode")
local corpus = require("eval.nn.bpe_corpus")
local pins = require("eval.nn.pins")

local function open_spec(spec) return (H.gguf_open(spec)) end

-- A small vocabulary's GGUF: o.tokens (byte-encoded text), o.types (default normal), o.merges, o.model, o.pre, o.kv
-- (other keys)
local function vocab(o)
    return corpus.vocab_gguf({ tokens = o.tokens, token_type = o.types, merges = o.merges, model = o.model,
        pre = o.pre, kv = o.kv })
end
local function tok_of(o)
    local g = open_spec(vocab(o))
    return assert(bpe.from_gguf(g)), g
end
local function ids(tok, text, opts) return table.concat(tok:encode(text, opts or { add_special = false }), " ") end

-- GPT-2's byte symbols the small vocabularies use: "Ġ" is the space, "Ã" "©" are é's two bytes
local SP, E1, E2 = "\196\160", "\195\131", "\194\169"

section("the Unicode table is llama.cpp's (Unicode 15.1)", function()
    check("version 15.1.0", U.UNICODE == "15.1.0", U.UNICODE)
    local ok = U.STARTS[1] == 0 and #U.STARTS == #U.FLAGS
    for i = 2, #U.STARTS do if U.STARTS[i] <= U.STARTS[i - 1] or U.FLAGS[i] == U.FLAGS[i - 1] then ok = false end end
    for _, f in ipairs(U.FLAGS) do if f == 0 or bit.band(f, f - 1) ~= 0 or f > 0x80 then ok = false end end
    check("runs ascend, change flag each time, one category bit each", ok)
    local F = bpe._flags
    local cases = {
        { 0x41, U.LETTER }, { 0x30, U.NUMBER }, { 0x20, U.SEPARATOR + U.WHITESPACE }, { 0x0A, U.CONTROL + U.WHITESPACE },
        { 0x3000, U.SEPARATOR + U.WHITESPACE }, { 0x85, U.CONTROL + U.WHITESPACE }, { 0x21, U.PUNCTUATION },
        { 0x24, U.SYMBOL }, { 0x301, U.ACCENT_MARK }, { 0x1F600, U.SYMBOL }, { 0x4E2D, U.LETTER }, { 0xB2, U.NUMBER },
        { 0xD800, U.CONTROL }, { 0xE000, U.CONTROL }, { 0x378, U.UNDEFINED },
        { 0x897, U.UNDEFINED }, { 0x1C89, U.UNDEFINED },         -- added in Unicode 16: llama.cpp's table has neither
        { 0x10FFFF, U.UNDEFINED }, { 0x110000, U.UNDEFINED },
    }
    local bad = {}
    for _, c in ipairs(cases) do
        if F(c[1]) ~= c[2] then bad[#bad + 1] = ("U+%04X %X (want %X)"):format(c[1], F(c[1]), c[2]) end
    end
    check("flags of 19 code points", #bad == 0, table.concat(bad, ", "))
    local both = {}
    for _, cp in ipairs(U.WHITE_SPACE) do
        if bit.band(F(cp), U.NUMBER) ~= 0 then both[#both + 1] = ("U+%04X"):format(cp) end
    end
    check("no White_Space code point is a number (bpe's \\p{N} split relies on it)", #both == 0,
          table.concat(both, ", "))
    check("White_Space is llama.cpp's 25 code points", #U.WHITE_SPACE == 25 and U.WHITE_SPACE[1] == 9
          and U.WHITE_SPACE[25] == 0x3000, #U.WHITE_SPACE)
end)

section("conformance: llama.cpp's own answers on 3,469 texts, and more for each pre-tokenizer's own rules", function()
    local v = assert(json.decode(assert(util.read_file("eval/fixtures/bpe/vocab.json"))))
    local pinned = {}
    for _, pre in ipairs(corpus.PRE) do
        pinned[pre.name] = true
        v.pre = pre.name
        local tok = assert(bpe.from_gguf((open_spec(corpus.vocab_gguf(v)))))
        local texts, exp = corpus.pre_texts(".", pre), pins.read("eval/fixtures/bpe/" .. pre.file)
        check(pre.name .. ": one answer per text", #exp == #texts, ("%d answers, %d texts"):format(#exp, #texts))
        local bad = { {}, {}, {} }
        for i, t in ipairs(texts) do
            local e0, e1, ep = (exp[i] or ""):match("^(%x+) (%x+) (%x+)$")
            local p = {}
            for k, piece in ipairs(bpe._pieces(pre.name, t)) do  -- (as llama.cpp prints them)
                p[k] = util.to_hex(bpe._byte_symbols(piece))
            end
            if pins.h16(ids(tok, t, { add_special = false, parse_special = false })) ~= e0 then bad[1][#bad[1] + 1] = i end
            if pins.h16(ids(tok, t, { add_special = true, parse_special = true })) ~= e1 then bad[2][#bad[2] + 1] = i end
            if pins.h16(table.concat(p, " ")) ~= ep then bad[3][#bad[3] + 1] = i end
        end
        check(pre.name .. ": ids, no special tokens: all equal llama.cpp's", #bad[1] == 0, pins.texts(bad[1]))
        check(pre.name .. ": ids, BOS/EOS and special tokens: all equal llama.cpp's", #bad[2] == 0, pins.texts(bad[2]))
        check(pre.name .. ": pre-tokenizer pieces: all equal llama.cpp's", #bad[3] == 0, pins.texts(bad[3]))
    end
    check("every pre-tokenizer bpe.lua reads has llama.cpp's answers here", util.names(pinned) == util.names(bpe._PRE),
          util.names(bpe._PRE))
end)

section("qwen35's pre-tokenizer, rule by rule", function()
    local function pre(t) return table.concat(bpe._pieces("qwen35", t), "|") end
    local cases = {
        { "a contraction in capitals is one", "IT'S we'Re", "IT|'S| we|'Re" },
        { "a mark belongs to the word, also one that begins it", "a\204\129b \204\129c", "a\204\129b| \204\129c" },
        { "any character but a line end or a number goes with the word after it", ".x\tx\nx1x", ".x|\tx|\n|x|1|x" },
        { "each digit is a piece, the space before it another", "x 12", "x| |1|2" },
        { "punctuation takes the line ends after it", "a!?\r\n\nb", "a|!?\r\n\n|b" },
        { "white space up to its last line end is one piece", "a \n \n  b", "a| \n \n| | b" },
        { "a run with no line end gives back its last space", "a   b", "a|  | b" },
        { "a run at the end is kept whole", "x  ", "x|  " },
    }
    for _, c in ipairs(cases) do check(c[1], pre(c[2]) == c[3], pre(c[2])) end
end)

section("smollm's pre-tokenizer, rule by rule", function()
    local function pre(t) return table.concat(bpe._pieces("smollm", t), "|") end
    check("letters, a space before them", pre("hi there") == "hi| there")
    check("\\s+(?!\\S): a run gives back its last space", pre("a   b") == "a|  | b")
    check("a run at the end is kept whole", pre("x  ") == "x|  ")
    check("non-space whitespace is not the optional prefix", pre("a\tb") == "a|\t|b")
    check("contractions", pre("it's we're I'll") == "it|'s| we|'re| I|'ll")
    check("an uppercase contraction is not one", pre("IT'S") == "IT|'|S", pre("IT'S"))
    check("each digit is its own piece", pre("a12b") == "a|1|2|b")
    check("a space before a digit stays with the text before", pre("x 1") == "x| |1")
    check("punctuation runs, a space before them", pre("a !!?b") == "a| !!?|b")
    check("a non-ASCII number is a piece of its own", pre("x\194\178y") == "x|\194\178|y")
    check("a code point Unicode 16 added is not a letter here", pre("a\224\162\151b") == "a|\224\162\151|b")
    check("a byte that is not UTF-8 is U+FFFD", pre("a\255b") == "a|\239\191\189|b")
    check("a lead byte without its continuation is U+FFFD, then the next byte", pre("\195(") == "\239\191\189(")
    check("an overlong form is U+FFFD per byte", pre("\192\175") == "\239\191\189\239\191\189")
    check("an encoded surrogate is accepted", pre("\237\160\128") == "\237\160\128")
    check("above U+10FFFF is U+FFFD", pre("\244\144\128\128"):sub(1, 3) == "\239\191\189")
end)

section("merges: by rank, leftmost on a tie, stale pairs skipped", function()
    local tok = tok_of({ tokens = { "a", "b", "c", "ab", "bc", "abc" }, merges = { "b c", "a b" } })
    check("the lower rank first, wherever it is", ids(tok, "abc") == "0 4", ids(tok, "abc"))
    tok = tok_of({ tokens = { "a", "b", "c", "ab", "bc" }, merges = { "a b", "b c" } })
    check("…and with the ranks the other way", ids(tok, "abc") == "3 2", ids(tok, "abc"))
    tok = tok_of({ tokens = { "a", "aa" }, merges = { "a a" } })
    check("a tie goes to the leftmost pair", ids(tok, "aaa") == "1 0", ids(tok, "aaa"))
    tok = tok_of({ tokens = { "a", "b", "ab", "abab" }, merges = { "a b", "ab ab" } })
    check("a merged pair merges again", ids(tok, "abab") == "3", ids(tok, "abab"))
    tok = tok_of({ tokens = { "a", "b", "ab", "ba" }, merges = { "b a", "a b", "b a" } })
    check("a merge listed twice keeps its first rank", ids(tok, "aba") == "0 3", ids(tok, "aba"))
    tok = tok_of({ tokens = { "a", "b", "ab" }, merges = { "ab", "a b" } })
    check("a merge with no space is skipped, not misread", ids(tok, "ab") == "2", ids(tok, "ab"))
    -- llama.cpp splits a merge at the first space after its first byte; bpe.lua looks the pair (a, b) up as the string
    -- a .. " " .. b, which is the same merge only because no symbol holds a space (Tok:_tables): that is checked here
    local spaced = {}
    for b = 0, 255 do
        if bpe._byte_symbols(string.char(b)):find(" ", 1, true) then spaced[#spaced + 1] = b end
    end
    check("no byte's symbol holds a space (what makes a pair's lookup llama.cpp's split)", #spaced == 0,
          table.concat(spaced, " "))
    -- "a  b" is llama.cpp's pair ("a", " b"), " a b" is (" a", "b"): parts with a space, which no text's symbols are
    tok = tok_of({ tokens = { "a", "b", "ab" }, merges = { "a  b", " a b", "nospace", "a b" } })
    check("merges whose parts hold a space never merge; the pair after them does", ids(tok, "ab") == "2"
          and ids(tok, "a b") == "0 1", ids(tok, "a b"))
end)

section("a part that is no token: its bytes' tokens, if any", function()
    local tok = tok_of({ tokens = { "a", "b", "c" }, merges = { "a b" } })
    check("a merged part not in the vocabulary falls back to its bytes", ids(tok, "abc") == "0 1 2", ids(tok, "abc"))
    tok = tok_of({ tokens = { "x", E1 }, merges = {} })
    -- é is the symbols Ã © ; "©" (bytes C2 A9) has no token and no one-byte token of its bytes exists
    check("a byte with no token is dropped", ids(tok, "x\195\169") == "0 1", ids(tok, "x\195\169"))
    tok = tok_of({ tokens = { "x", "\194", "\169" }, merges = {} })
    -- "©" is the bytes C2 A9 → symbols "Â" (C3 82) and "©" (C2 A9); neither is a token, so llama.cpp looks up each
    -- byte of each symbol's own UTF-8 as a one-byte token: C3 and 82 have none, C2 and A9 do
    check("the fallback looks up the bytes of the symbol's UTF-8, one by one (as llama.cpp does)",
          ids(tok, "\194\169") == "1 2", ids(tok, "\194\169"))
end)

section("special tokens", function()
    local toks = { "<s>", "</s>", "<tool>", "<unk>", "<", "s", ">", "t", "o", "l", "x", "<|im", "<|im_start|>", "|", "i",
                   "m", "_", "a", "r" }
    local types = { 3, 3, 4, 2, 1, 1, 1, 1, 1, 1, 1, 4, 3, 1, 1, 1, 1, 1, 1 }
    local tok = tok_of({ tokens = toks, types = types, merges = {},
                         kv = { { "tokenizer.ggml.bos_token_id", "u32", 0 }, { "tokenizer.ggml.eos_token_id", "u32", 1 },
                                { "tokenizer.ggml.add_bos_token", "bool", true },
                                { "tokenizer.ggml.add_eos_token", "bool", true } } })
    check("parse_special: a control token in the text is that token",
          ids(tok, "x<s>x", { add_special = false, parse_special = true }) == "10 0 10")
    check("without it, a control token is text", ids(tok, "x<s>x") == "10 4 5 6 10", ids(tok, "x<s>x"))
    check("a user-defined token is matched either way", ids(tok, "x<tool>x") == "10 2 10", ids(tok, "x<tool>x"))
    check("an unknown-type token only with parse_special", ids(tok, "<unk>") ~= "3"
          and ids(tok, "<unk>", { add_special = false, parse_special = true }) == "3")
    check("the longest special first", ids(tok, "<|im_start|>", { add_special = false, parse_special = true }) == "12")
    check("…a shorter user-defined one when the longer is not parsed",
          ids(tok, "<|im_start|>"):match("^11 ") ~= nil, ids(tok, "<|im_start|>"))
    local alike = tok_of({ tokens = { "<t", "<tool>", "<", "t", "o", "l", ">" }, types = { 4, 4, 1, 1, 1, 1, 1 }, merges = {} })
    check("…of two user-defined ones that begin alike, the longer", ids(alike, "<tool><t") == "1 0", ids(alike, "<tool><t"))
    check("adjacent and repeated", ids(tok, "<s><s></s>", { add_special = false, parse_special = true }) == "0 0 1")
    check("BOS and EOS when the file asks", ids(tok, "x", { add_special = true }) == "0 10 1")
    check("empty text: BOS and EOS only", ids(tok, "", { add_special = true }) == "0 1")
    check("add_special defaults on", ids(tok, "x", {}) == "0 10 1")
    check("pieces: a control token only when special", tok:piece(0, true) == "<s>" and tok:piece(0, false) == ""
          and tok:piece(2, false) == "<tool>" and tok:piece(3, false) == "")
end)

section("pieces and token texts", function()
    local tok, g = tok_of({ tokens = { SP .. "hi", "", E1 .. E2, "\240\159\152\128", "old" }, types = { 1, 1, 1, 1, 5 },
                         merges = {} })
    check("a token's bytes: GPT-2's symbols decoded", tok:piece(0) == " hi" and tok:piece(2) == "\195\169")
    check("an empty token is named as llama.cpp names it", tok:text(1) == "[EMPTY_1]", tok:text(1))
    check("a code point that is no byte symbol is marked", tok:piece(3):find("^%[UNK_BYTE_0xf09f9880") ~= nil,
          tok:piece(3))
    check("an unused token has no piece", tok:piece(4) == "")
    check("an id outside the vocabulary has none", tok:piece(5) == nil and tok:piece(-1) == nil)
    local file_tokens = g:array("tokenizer.ggml.tokens")
    check("the file's own list is left as the file has it (the empty token stays empty), and is not the tokenizer's",
        file_tokens[2] == "" and tok._tokens ~= file_tokens, tostring(file_tokens[2]))
    check("token → id is there from the start (built with the repeat check); the merge table waits for the first "
        .. "encode", tok:id("[EMPTY_1]") == 1 and tok:id("old") == 4 and tok._rank_of == nil)
    tok:encode("hi")
    check("…which builds it", tok._rank_of ~= nil)
end)

section("the piece cache stays bounded", function()
    local tok = tok_of({ tokens = { "a", "b", "ab", SP }, merges = { "a b" } })
    local keep = bpe.CACHE_WORDS
    bpe.CACHE_WORDS = 5
    local words = {}
    for i = 1, 40 do words[i] = ("ab"):rep(i) end
    local first = ids(tok, table.concat(words, " "))
    local max = tok._ncache
    local again = ids(tok, table.concat(words, " "))
    bpe.CACHE_WORDS = keep
    check("never more than CACHE_WORDS pieces", max <= 5, max)
    check("the same ids with the cache starting over", first == again)
end)

section("a broken file gives nil and a reason", function()
    local function refused(name, o, pattern)
        local g = open_spec(vocab(o))
        local tok, why = bpe.from_gguf(g)
        check(name, tok == nil and type(why) == "string" and why:find(pattern) ~= nil, why)
    end
    local base_toks = { "a", "b" }
    refused("not a BPE vocabulary", { model = "llama", tokens = base_toks }, "not a byte%-level BPE")
    refused("a pre-tokenizer not checked against llama.cpp", { pre = "llama3", tokens = base_toks }, "llama3")
    refused("an empty vocabulary", { tokens = {} }, "empty")
    refused("a token twice", { tokens = { "a", "b", "a" } }, "token 2 repeats token 0")
    refused("a token text over MAX_TOKEN_TEXT", { tokens = { "a", ("x"):rep(bpe.MAX_TOKEN_TEXT + 1) } },
            "token 1 is 513 bytes of text %(at most 512%)")
    -- (a space and a stray byte stand for no byte: the piece holds the whole text once for each of them)
    local longest = {}
    for i, c in ipairs({ "x", " ", "\x80" }) do
        local t = bpe.from_gguf(open_spec(vocab({ tokens = { "a", c:rep(bpe.MAX_TOKEN_TEXT) } })))
        longest[i] = t and #t:piece(1) or -1
    end
    check("… one that long exactly is read, and its piece is at most 280 KB whatever it is made of", longest[1] == 512
        and longest[2] > 200000 and longest[2] < 280000 and longest[3] > 200000 and longest[3] < 280000,
        table.concat(longest, " "))
    refused("types of another length", { tokens = base_toks, types = { 1 } }, "1 token types for 2")
    refused("a BOS id outside the vocabulary", { tokens = base_toks, kv = { { "tokenizer.ggml.bos_token_id", "u32", 2 } } },
            "not a token id")
    refused("a BOS id that is no integer", { tokens = base_toks, kv = { { "tokenizer.ggml.bos_token_id", "f32", 0.5 } } },
            "not a token id")
    refused("add_bos_token not a bool", { tokens = base_toks, kv = { { "tokenizer.ggml.add_bos_token", "u8", 1 } } },
            "not a bool")
    refused("add_bos_token with no BOS", { tokens = base_toks, kv = { { "tokenizer.ggml.add_bos_token", "bool", true } } },
            "no BOS")
    local g = open_spec({ kv = { { "tokenizer.ggml.model", "string", "gpt2" }, { "tokenizer.ggml.pre", "string", "smollm" },
                                 { "tokenizer.ggml.tokens", "array", "string", base_toks } } })
    local tok, why = bpe.from_gguf(g)
    check("no merges", tok == nil and why:find("no merges") ~= nil, why)
    g = open_spec({ kv = { { "tokenizer.ggml.model", "string", "gpt2" }, { "tokenizer.ggml.pre", "string", "smollm" },
                           { "tokenizer.ggml.tokens", "array", "i32", { 1, 2 } },
                           { "tokenizer.ggml.merges", "array", "string", {} } } })
    tok, why = bpe.from_gguf(g)
    check("tokens that are not strings", tok == nil and why:find("not an array of strings") ~= nil, why)
    g = open_spec({ kv = { { "tokenizer.ggml.model", "string", "gpt2" }, { "tokenizer.ggml.pre", "string", "smollm" },
                           { "tokenizer.ggml.tokens", "array", "string", base_toks },
                           { "tokenizer.ggml.token_type", "array", "u8", { 1, 1 } },
                           { "tokenizer.ggml.merges", "array", "string", {} } } })
    tok, why = bpe.from_gguf(g)
    check("types that are not i32", tok == nil and why:find("not an array of i32") ~= nil, why)
    tok = tok_of({ tokens = base_toks })
    check("no token types: every token is normal, and BOS defaults to none past the vocabulary",
          tok.bos == nil and not tok.add_bos and ids(tok, "<s>ab") ~= "")
    local ok, err = pcall(function() tok:encode(5) end)
    check("encode takes a string", not ok and tostring(err):find("takes a string") ~= nil, err)
end)

T.finish()
