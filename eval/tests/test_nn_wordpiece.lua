-- eval/tests/test_nn_wordpiece.lua — luamemo.nn.wordpiece (plan Phase 5.2): BERT's uncased WordPiece in pure Lua gives,
-- token for token, what Hugging Face's `tokenizers` gives. The fixture (eval/fixtures/wordpiece/, written by
-- eval/nn/gen_wordpiece.py from the reference) holds 2,000 strings — English, Portuguese, CJK, emoji, code, words over
-- 100 characters, controls — with the reference's tokens, and a vocabulary of our own made from those strings (the
-- reference runs the model's own configuration with it). Also: ids are the
-- vocabulary's line numbers, the word cache stays bounded, broken text and broken tokenizer files give a reason.
--
-- Run: luajit eval/tests/run.lua --only nn_wordpiece   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn wordpiece")
local check, section = T.check, T.section
local json = require("luamemo.json")
local util = require("luamemo.util")
local wordpiece = require("luamemo.nn.wordpiece")

local FIX = "eval/fixtures/wordpiece"
local tok = assert(wordpiece.load(FIX .. "/vocab.txt"))

local corpus = {}
for line in io.lines(FIX .. "/corpus.jsonl") do corpus[#corpus + 1] = json.decode(line) end

section("the reference's tokens, string for string", function()
    check("the corpus holds at least 2,000 strings", #corpus >= 2000, #corpus)
    local kinds = { portuguese = 0, cjk = 0, four_byte = 0, long_word = 0, control = 0 }
    for _, r in ipairs(corpus) do
        local t = r.text
        if t:find("ç", 1, true) or t:find("ã", 1, true) or t:find("é", 1, true) then kinds.portuguese = kinds.portuguese + 1 end
        if t:find("[\228-\233][\128-\191][\128-\191]") then kinds.cjk = kinds.cjk + 1 end
        if t:find("[\240-\244]") then kinds.four_byte = kinds.four_byte + 1 end
        if t:find("[^%s]" .. ("[^%s]"):rep(100)) then kinds.long_word = kinds.long_word + 1 end
        if t:find("[%z\1-\8\11\12\14-\31\127]") then kinds.control = kinds.control + 1 end
    end
    for kind, n in pairs(kinds) do check("… with " .. kind .. " text in it", n > 0, n) end
    -- (the vocabulary is our own, eval/nn/gen_wordpiece.py; the generator refuses one that takes WordPiece's paths
    -- less often than BERT's reduced to this corpus did — its four COVERAGE_FLOOR paths. This test keeps two floors
    -- visible in the fixture: [UNK] words (the generator's unk_words) and ## continuations (BERT's reduced vocabulary
    -- gave 8,664; not a generator floor — only this test holds it))
    local unk, cont = 0, 0
    for _, r in ipairs(corpus) do
        for t in r.tokens:gmatch("%S+") do
            if t == "[UNK]" then unk = unk + 1 elseif t:sub(1, 2) == "##" then cont = cont + 1 end
        end
    end
    check("… words that are [UNK] whole: at least BERT's 3,653", unk >= 3653, unk)
    check("… ## continuations: at least BERT's 8,664", cont >= 8664, cont)
    local differ, first = 0, nil
    for i, r in ipairs(corpus) do
        local got = table.concat(tok:tokens(r.text), " ")
        if got ~= r.tokens then
            differ = differ + 1
            first = first or ("#%d %q: got %q, the reference %q"):format(i, r.text, got, r.tokens)
        end
    end
    check(("all %d strings tokenized as the reference does (0 differ)"):format(#corpus), differ == 0,
        differ .. " differ; first: " .. tostring(first))
end)

section("ids are the vocabulary's line numbers", function()
    local lines = {}
    for line in io.lines(FIX .. "/vocab.txt") do lines[#lines + 1] = line end
    check("the vocabulary's size is its lines", tok.vocab_size == #lines, tok.vocab_size .. " vs " .. #lines)
    check("[UNK]'s id is its line − 1", lines[tok.unk_id + 1] == "[UNK]", tok.unk_id)
    local ok_all = true
    for _, r in ipairs(corpus) do
        local toks, ids = tok:tokens(r.text), tok:ids(r.text)
        for i, t in ipairs(toks) do if lines[ids[i] + 1] ~= t then ok_all = false end end
        if #ids ~= #toks then ok_all = false end
    end
    check("every token's id names that token's line, over the whole corpus", ok_all)
end)

section("the rules that are easy to get wrong", function()
    -- (accents go: the Portuguese the agent writes must reach the same tokens as the reference)
    check("accents are stripped (ação → acao, são → sao)", table.concat(tok:tokens("ação são"), " ")
        == table.concat(tok:tokens("acao sao"), " "), table.concat(tok:tokens("ação são"), " "))
    check("a word over 100 characters is [UNK] whole", table.concat(tok:tokens(("a"):rep(101)), " ") == "[UNK]",
        table.concat(tok:tokens(("a"):rep(101)), " "))
    check("text that is not UTF-8: each bad byte is dropped, the rest tokenized",
        table.concat(tok:tokens("the\255\254 memory"), " ") == table.concat(tok:tokens("the memory"), " "),
        table.concat(tok:tokens("the\255\254 memory"), " "))
    check("nothing in, nothing out", #tok:tokens("") == 0 and #tok:tokens(nil) == 0)
    check("no [CLS] or [SEP]: the caller adds them", not table.concat(tok:tokens("the memory"), " "):find("[CLS]", 1, true))
end)

section("the word cache stays bounded", function()
    local saved = wordpiece.CACHE_WORDS
    wordpiece.CACHE_WORDS = 3
    local small = assert(wordpiece.load(FIX .. "/vocab.txt"))
    local words = { "the", "memory", "store", "keeps", "every", "decision", "and", "fact" }
    local most = 0
    for _, w in ipairs(words) do
        small:tokens(w)
        if small._cached > most then most = small._cached end
    end
    wordpiece.CACHE_WORDS = saved
    check("never more than CACHE_WORDS words cached (it starts over)", most <= 3, most)
    check("… and the tokens are the same after it starts over", table.concat(small:tokens("the memory"), " ")
        == table.concat(tok:tokens("the memory"), " "))
    check("CACHE_WORDS is a bound a long-running server can live with", saved > 0 and saved <= 100000, saved)
end)

section("a tokenizer file that is not one luamemo can use gives a reason", function()
    local dir = H.tmp_path("wordpiece_" .. (os.time() % 100000))
    assert(os.execute("mkdir -p " .. util.shell_quote(dir)))
    local t, err = wordpiece.load(dir .. "/missing.txt")
    check("a missing file: nil and the path", t == nil and tostring(err):find("missing.txt", 1, true) ~= nil, err)
    H.write_file(dir .. "/novocab.txt", "the\nmemory\n")
    t, err = wordpiece.load(dir .. "/novocab.txt")
    check("a vocabulary without [UNK]: nil, said", t == nil and tostring(err):find("[UNK]", 1, true) ~= nil, err)
    H.write_file(dir .. "/notjson.json", "{ not json")
    t, err = wordpiece.load(dir .. "/notjson.json")
    check("a tokenizer.json that is not JSON: nil, said", t == nil and tostring(err):find("not JSON", 1, true) ~= nil, err)
    local cased = { normalizer = { type = "BertNormalizer", clean_text = true, handle_chinese_chars = true, lowercase = false },
        pre_tokenizer = { type = "BertPreTokenizer" }, model = { type = "WordPiece", vocab = { ["[UNK]"] = 0 } } }
    H.write_file(dir .. "/cased.json", json.encode(cased))
    t, err = wordpiece.load(dir .. "/cased.json")
    check("a cased BERT tokenizer (not the uncased pipeline this implements): nil, said",
        t == nil and tostring(err):find("uncased", 1, true) ~= nil, err)
    local bpe = { normalizer = cased.normalizer, pre_tokenizer = cased.pre_tokenizer, model = { type = "BPE", vocab = {} } }
    bpe.normalizer = { type = "BertNormalizer", clean_text = true, handle_chinese_chars = true, lowercase = true }
    H.write_file(dir .. "/bpe.json", json.encode(bpe))
    t, err = wordpiece.load(dir .. "/bpe.json")
    check("a model that is not WordPiece: nil, said", t == nil and tostring(err):find("not WordPiece", 1, true) ~= nil, err)
    local good = { normalizer = bpe.normalizer, pre_tokenizer = cased.pre_tokenizer,
        model = { type = "WordPiece", vocab = { ["[UNK]"] = 0, the = 1, memory = 2, ["[SEP]"] = 3 } },
        added_tokens = { { content = "[SEP]", normalized = false, lstrip = false, rstrip = false, single_word = false } } }
    H.write_file(dir .. "/good.json", json.encode(good))
    t, err = wordpiece.load(dir .. "/good.json")
    check("(control) BERT's uncased tokenizer.json loads, and tokenizes, its added token matched as written",
        t ~= nil and table.concat(t:tokens("The Memory[SEP]the"), " ") == "the memory [SEP] the", err)
    -- strip_accents: unset follows lowercase (BERT's rule: accents stripped), true says so; false keeps them, which
    -- this tokenizer does not do — refused
    local accents = {}
    for _, v in ipairs({ "unset", true, false }) do
        local other = json.decode(json.encode(good))
        if v ~= "unset" then other.normalizer.strip_accents = v end
        H.write_file(dir .. "/accents.json", json.encode(other))
        local tk, why = wordpiece.load(dir .. "/accents.json")
        accents[tostring(v)] = tk and table.concat(tk:tokens("Thé"), " ") or ("nil: " .. tostring(why))
    end
    check("strip_accents unset or true: loads, \"Thé\" is \"the\"; false: nil, said as not BERT's uncased normalizer",
        accents.unset == "the" and accents["true"] == "the" and accents["false"]:find("uncased", 1, true) ~= nil,
        accents.unset .. " | " .. accents["true"] .. " | " .. accents["false"])
    -- added tokens that work some other way would be tokenized differently: refused, not guessed
    for _, option in ipairs({ "normalized", "lstrip", "rstrip", "single_word" }) do
        local other = json.decode(json.encode(good))
        other.added_tokens[1][option] = true
        H.write_file(dir .. "/" .. option .. ".json", json.encode(other))
        t, err = wordpiece.load(dir .. "/" .. option .. ".json")
        check("an added token with " .. option .. ": nil, said", t == nil and tostring(err):find("[SEP]", 1, true) ~= nil
            and tostring(err):find("does not implement", 1, true) ~= nil, err)
    end
    -- (two added tokens at one place — one the start of the other: the longest, as the reference's leftmost-longest
    -- matcher does)
    local overlap = json.decode(json.encode(good))
    overlap.model.vocab["[SEP]x"] = 4
    overlap.added_tokens[2] = { content = "[SEP]x", normalized = false, lstrip = false, rstrip = false, single_word = false }
    H.write_file(dir .. "/overlap.json", json.encode(overlap))
    t, err = wordpiece.load(dir .. "/overlap.json")
    check("two added tokens at one place: the longest is the token", t ~= nil
        and table.concat(t:tokens("the[SEP]xmemory [SEP] the"), " ") == "the [SEP]x memory [SEP] the",
        t and table.concat(t:tokens("the[SEP]xmemory [SEP] the"), " ") or err)
    local missing = json.decode(json.encode(good))
    missing.added_tokens[1].content = "[MASK]"
    H.write_file(dir .. "/missing_added.json", json.encode(missing))
    t, err = wordpiece.load(dir .. "/missing_added.json")
    check("an added token that is not in the vocabulary: nil, said", t == nil
        and tostring(err):find("not in its vocabulary", 1, true) ~= nil, err)
    -- every field the file sets is checked (it is data, maybe hostile): refused with a reason, never a crash
    local function refused(name, change, says)
        local bad = json.decode(json.encode(good))
        change(bad)
        H.write_file(dir .. "/" .. name .. ".json", json.encode(bad))
        local ok, lt, lerr = pcall(wordpiece.load, dir .. "/" .. name .. ".json")
        check(name .. ": nil, said (no error raised)", ok and lt == nil and tostring(lerr):find(says, 1, true) ~= nil,
            ok and lerr or lt)
    end
    refused("unk_token a table", function(b) b.model.unk_token = { "[UNK]" } end, "unk_token is not a non-empty string")
    refused("unk_token empty", function(b) b.model.unk_token = "" end, "unk_token is not a non-empty string")
    refused("prefix a number", function(b) b.model.continuing_subword_prefix = 5 end, "continuing_subword_prefix")
    for _, v in ipairs({ 0, wordpiece.MAX_WORD_CHARS + 1, 1e9, 1.5, "100" }) do
        refused("max_input_chars_per_word " .. tostring(v), function(b) b.model.max_input_chars_per_word = v end,
            "max_input_chars_per_word is not a whole number")
    end
    for name, id in pairs({ negative = -1, fraction = 1.5, text = "x" }) do
        refused("a vocabulary id that is " .. name, function(b) b.model.vocab.memory = id end, "not a token and a whole-number id")
    end
    refused("an added token with empty content", function(b) b.added_tokens[1].content = "" end, "no content")
    refused("an added token that is not a table", function(b) b.added_tokens[1] = "[SEP]" end, "no content")
    local edge = json.decode(json.encode(good))
    edge.model.max_input_chars_per_word = wordpiece.MAX_WORD_CHARS
    H.write_file(dir .. "/edge.json", json.encode(edge))
    check("(control) max_input_chars_per_word at the bound loads", wordpiece.load(dir .. "/edge.json") ~= nil)
    os.execute("rm -rf " .. util.shell_quote(dir))
end)

section("a limit, added tokens in bulk, and the normalization cache", function()
    check("tokens(text, 2): the first two", table.concat(tok:tokens("the memory store keeps", 2), " ")
        == table.concat({ tok:tokens("the memory store keeps")[1], tok:tokens("the memory store keeps")[2] }, " "))
    check("ids(text, 2): two ids", #tok:ids("the memory store keeps", 2) == 2)
    check("a limit past the end: every token", #tok:tokens("the memory", 100) == #tok:tokens("the memory"))
    -- … and with added tokens in the text: reached before one, and among them
    local before = tok:tokens("a b [SEP] c", 1)
    check("limit 1, reached before an added token: that token is not added", #before == 1 and before[1] == "a",
        table.concat(before, " "))
    local among = tok:tokens(("a[SEP]"):rep(1000), 10)
    check("limit 10 among 1,000 added tokens: exactly 10, the first 10", #among == 10 and among[9] == "a"
        and among[10] == "[SEP]", #among)
    -- a word with no space in it is [UNK] past max_chars: held only that far, never whole (an ASCII word: its cache
    -- key max_chars + 1 bytes, not the text's 256 KB)
    local blob = ("abcdef0123456789"):rep(16 * 1024)   -- (256 KB, one word)
    tok._cache, tok._cached = {}, 0
    local cut = table.concat(tok:tokens("the " .. blob .. " memory", 513), " ")
    local longest = 0
    for key in pairs(tok._cache) do longest = math.max(longest, #key) end
    local want = table.concat(tok:tokens("the"), " ") .. " [UNK] " .. table.concat(tok:tokens("memory"), " ")
    check("a 256 KB word: [UNK] (the words around it as they are), the cache's longest word max_chars + 1 bytes",
        cut == want and longest == tok.max_chars + 1, cut .. " / " .. longest)
    -- the limit stops the reading: a long text costs what its first tokens cost
    local long = ("the memory store keeps every decision "):rep(20000)
    local t0 = os.clock()
    local first = tok:tokens(long, 10)
    local limited = os.clock() - t0
    t0 = os.clock()
    local all = tok:tokens(long)
    local whole = os.clock() - t0
    check("… a 760 KB text with limit 10: 10 tokens, at most a tenth of the whole text's time", #first == 10
        and #all > 100000 and limited < whole / 10, ("%.4f s vs %.4f s"):format(limited, whole))
    -- many added tokens: each found once, in order, in time that grows with the text, not with its square
    local function seps(n) return ("a[SEP]"):rep(n) end
    local toks = tok:tokens(seps(1000))
    local ok_order = #toks == 2000
    for i = 1, #toks, 2 do ok_order = ok_order and toks[i] == "a" and toks[i + 1] == "[SEP]" end
    check("1,000 [SEP] between letters: all of them, in order", ok_order, #toks)
    -- (the fastest of three runs: a few ms measured once failed under the suite's parallel load, 2026-12-10)
    local function cost(n)
        local best = math.huge
        for _ = 1, 3 do
            local c0 = os.clock()
            tok:tokens(seps(n))
            best = math.min(best, os.clock() - c0)
        end
        return best
    end
    cost(500)   -- (warm)
    local small, big = cost(4000), cost(16000)
    check("4x the added tokens: under 8x the time (a rescan per match would be 16x)", big < 8 * math.max(small, 1e-3),
        ("%.3f s vs %.3f s"):format(small, big))
    -- the normalization cache: tens of thousands of distinct code points never grow it past 0x10000
    local function utf8(cp)
        return string.char(0xF0 + math.floor(cp / 0x40000), 0x80 + math.floor(cp / 0x1000) % 0x40,
            0x80 + math.floor(cp / 0x40) % 0x40, 0x80 + cp % 0x40)
    end
    local parts = {}
    for cp = 0x20000, 0x20000 + 0x11000 do parts[#parts + 1] = utf8(cp) end   -- (69,633 distinct, 4 bytes each)
    tok:tokens(table.concat(parts, " "))
    local n = wordpiece._norm_count()
    check("69,633 distinct code points: the cache holds at most 0x10000 (it starts over)", n > 0 and n <= 0x10000, n)
end)

section("tokenizer.wordpiece: the compact form, the same tokens, every field checked (plan 6.9)", function()
    local dir = H.tmp_path("wp_compact_" .. (os.time() % 100000))
    assert(os.execute("mkdir -p " .. util.shell_quote(dir)))
    -- the fixture's vocabulary, with a tokenizer.json's settings that differ from the defaults, so each is carried
    local list = {}
    for line in io.lines(FIX .. "/vocab.txt") do list[#list + 1] = line end
    local vocab = {}
    for i, t in ipairs(list) do vocab[t] = i - 1 end
    local added = {}
    for _, s in ipairs({ "[SEP]", "[CLS]", "[UNK]" }) do
        added[#added + 1] = { content = s, normalized = false, lstrip = false, rstrip = false, single_word = false }
    end
    H.write_file(dir .. "/tokenizer.json", json.encode({
        normalizer = { type = "BertNormalizer", clean_text = true, handle_chinese_chars = true, lowercase = true },
        pre_tokenizer = { type = "BertPreTokenizer" },
        model = { type = "WordPiece", vocab = vocab, unk_token = "[UNK]", continuing_subword_prefix = "##",
            max_input_chars_per_word = 37 }, added_tokens = added }))
    local src = assert(wordpiece.load(dir .. "/tokenizer.json"))
    local text = assert(wordpiece.compact(src))
    H.write_file(dir .. "/tokenizer.wordpiece", text)
    local back, err = wordpiece.load(dir .. "/tokenizer.wordpiece")
    check("it loads", back ~= nil, err)
    if not back then return end
    check("the header: size, unk, prefix, max_chars, the added tokens' ids in the JSON's order",
        text:sub(1, 200):find(("luamemo-wordpiece 1\ntokens %d\nunk %d\nprefix ##\nmax_chars 37\nadded %d %d %d\n")
            :format(#list, vocab["[UNK]"], vocab["[SEP]"], vocab["[CLS]"], vocab["[UNK]"]), 1, true) == 1, text:sub(1, 120))
    check("the same tokenizer: size, unk, prefix, max_chars, added tokens in order", back.vocab_size == src.vocab_size
        and back.unk_id == src.unk_id and back.prefix == src.prefix and back.max_chars == 37
        and table.concat(back.added, " ") == "[SEP] [CLS] [UNK]")
    local differ = 0
    for _, r in ipairs(corpus) do
        local a, b = src:ids(r.text), back:ids(r.text)
        if table.concat(a, ",") ~= table.concat(b, ",") then differ = differ + 1 end
    end
    check(("all %d corpus strings: the same ids as the tokenizer.json (0 differ)"):format(#corpus), differ == 0, differ)
    check("written again: the same bytes (the asset is reproducible)", wordpiece.compact(back) == text)

    -- a file is data: each field broken in turn
    local head, body = text:match("^(.-\nadded[^\n]*\n)(.*)$")
    local function try(name, bytes, want)
        H.write_file(dir .. "/" .. name .. ".wordpiece", bytes)
        local t, e = wordpiece.load(dir .. "/" .. name .. ".wordpiece")
        check(("%s: refused, said (%s)"):format(name, want), t == nil and tostring(e):find(want, 1, true) ~= nil, e)
    end
    local function sub_head(pat, rep) return (head:gsub(pat, rep, 1)) .. body end
    try("magic", "luamemo-wordpiece 2" .. text:sub(#"luamemo-wordpiece 1" + 1), "first line")
    try("empty", "", "first line")
    try("count_huge", sub_head("tokens %d+", "tokens 999999999"), "tokens line")
    try("count_zero", sub_head("tokens %d+", "tokens 0"), "tokens line")
    try("count_more", sub_head("tokens (%d+)", function(n) return "tokens " .. (n + 1) end), "not the")
    try("count_less", sub_head("tokens (%d+)", function(n) return "tokens " .. (n - 1) end), "more than")
    try("unk_past", sub_head("unk %d+", "unk " .. #list), "unk line")
    try("unk_word", sub_head("unk %d+", "unk x"), "unk line")
    try("prefix_none", sub_head("prefix ##", "prefix "), "prefix")
    try("max_chars_big", sub_head("max_chars 37", "max_chars " .. (wordpiece.MAX_WORD_CHARS + 1)), "max_chars")
    try("max_chars_zero", sub_head("max_chars 37", "max_chars 0"), "max_chars")
    try("added_past", sub_head("added [%d ]+", "added " .. #list), "added line")
    try("added_twice", sub_head("added [%d ]+", "added 1 1"), "added line")
    try("added_spaces", sub_head("added [%d ]+", "added 1  2"), "added line")
    try("added_word", sub_head("added [%d ]+", "added one"), "added line")
    try("dup_token", head .. body:gsub("^([^\n]+)\n([^\n]+)\n", "%1\n%1\n", 1), "the same")
    try("empty_token", head .. body:gsub("^([^\n]+)\n", "\n", 1), "empty")
    try("cr_token", head .. body:gsub("^([^\n]+)\n", "%1\r\n", 1), "\\r")
    try("trailing", text .. "extra\n", "more than")
    try("no_newline", text:sub(1, -2), "not the")
    try("crlf", text:gsub("\n", "\r\n"), "first line")

    -- what compact refuses to write
    local function fake(v, extra)
        local t = { vocab = v, unk_id = 0, prefix = "##", max_chars = 100, added = {} }
        for k, x in pairs(extra or {}) do t[k] = x end
        return t
    end
    local s, why = wordpiece.compact(fake({ ["[UNK]"] = 0, a = 2 }))
    check("compact: ids with a gap — refused, said", s == nil and tostring(why):find("no token has id 1", 1, true) ~= nil, why)
    s, why = wordpiece.compact(fake({ ["[UNK]"] = 0, a = 0 }))
    check("compact: two tokens on one id — refused", s == nil and tostring(why):find("share id", 1, true) ~= nil, why)
    s, why = wordpiece.compact(fake({ ["[UNK]"] = 0, ["a\nb"] = 1 }))
    check("compact: a token with a line break — refused", s == nil and tostring(why):find("line break", 1, true) ~= nil, why)
    s, why = wordpiece.compact(fake({ ["[UNK]"] = 0 }, { prefix = "" }))
    check("compact: no prefix — refused", s == nil and tostring(why):find("prefix", 1, true) ~= nil, why)
    os.execute("rm -rf " .. util.shell_quote(dir))
end)

section("a GGUF's vocabulary: llama.cpp's rewrite undone, Hugging Face's tokens (plan 6.4)", function()
    local function open(kv) return (H.gguf_open({ kv = kv })) end
    -- the fixture's vocabulary, rewritten as llama.cpp's converter does (conversion/bert.py: a control token stays,
    -- "##x" → "x", anything else → "▁x"), plus an older converter's habit of leaving "[…]" as it is
    local lines, types, toks = {}, {}, {}
    for line in io.lines(FIX .. "/vocab.txt") do lines[#lines + 1] = line end
    local SPECIAL = { ["[PAD]"] = true, ["[UNK]"] = true, ["[CLS]"] = true, ["[SEP]"] = true, ["[MASK]"] = true }
    for i, t in ipairs(lines) do
        if SPECIAL[t] then toks[i], types[i] = t, 3
        elseif t:sub(1, 2) == "##" then toks[i], types[i] = t:sub(3), 1
        else toks[i], types[i] = "\226\150\129" .. t, 1 end
    end
    toks[#toks + 1], types[#types + 1] = "[unused0]", 1
    local function kv(over)
        local list = {
            { "tokenizer.ggml.model", "string", "bert" },
            { "tokenizer.ggml.tokens", "array", "string", over and over.tokens or toks },
            { "tokenizer.ggml.token_type", "array", "i32", over and over.types or types },
        }
        for _, e in ipairs(over and over.kv or {}) do list[#list + 1] = e end
        return list
    end
    local cls_id = 0
    for i, t in ipairs(lines) do if t == "[CLS]" then cls_id = i - 1 end end
    local g = open(kv({ kv = { { "tokenizer.ggml.bos_token_id", "u32", cls_id },
                               { "tokenizer.ggml.unknown_token_id", "u32", tok.unk_id } } }))
    local gt = assert(wordpiece.from_gguf(g))
    local same = gt.vocab_size == tok.vocab_size + 1 and gt.vocab["[unused0]"] == #lines
    for t, id in pairs(tok.vocab) do if gt.vocab[t] ~= id then same = false end end
    check("the vocabulary reads back as the original, id for id", same)
    check("the special ids come from the file", gt.cls_id == cls_id and gt.unk_id == tok.unk_id and gt.sep_id == nil)
    local differ = 0
    for _, r in ipairs(corpus) do
        if table.concat(gt:tokens(r.text), " ") ~= r.tokens then differ = differ + 1 end
    end
    check(("all %d strings tokenized as the reference does"):format(#corpus), differ == 0, differ)
    check("a control token written in the text is that token", table.concat(gt:tokens("a [SEP] b"), " "):find("[SEP]", 1, true) ~= nil)
    local other = assert(wordpiece.from_gguf(open(kv({ tokens = { "\226\150\129a", "<oov>" }, types = { 1, 3 },
                                                       kv = { { "tokenizer.ggml.unknown_token_id", "u32", 1 } } }))))
    check("the unknown token is the one the file names", other.unk == "<oov>" and other.unk_id == 1
          and table.concat(other:ids("a zz"), " ") == "0 1", table.concat(other:ids("a zz"), " "))

    local function refused(name, kvs, pattern)
        local t, why = wordpiece.from_gguf(open(kvs))
        check(name, t == nil and type(why) == "string" and why:find(pattern) ~= nil, why)
    end
    refused("not a BERT vocabulary", { { "tokenizer.ggml.model", "string", "gpt2" } }, "not a BERT vocabulary")
    refused("a cased vocabulary", kv({ kv = { { "tokenizer.ggml.normalizer.lowercase", "bool", false } } }), "uncased")
    refused("accents kept", kv({ kv = { { "tokenizer.ggml.normalizer.strip_accents", "bool", false } } }), "uncased")
    local dup = { toks[1], toks[2], "\226\150\129x", "[x]", "x" }
    refused("two tokens that read back the same", kv({ tokens = { "\226\150\129##x", "x", "[UNK]" }, types = { 1, 1, 3 } }),
            "both read back as")
    refused("a token that reads back as nothing", kv({ tokens = { "\226\150\129", "[UNK]" }, types = { 1, 3 } }),
            "reads back as no token")
    refused("token types of another length", kv({ tokens = dup, types = { 1 } }), "1 token types for 5 tokens")
    refused("an unknown id outside the vocabulary",
            kv({ kv = { { "tokenizer.ggml.unknown_token_id", "u32", #toks } } }), "not a token id")
    refused("a separator id outside the vocabulary",
            kv({ kv = { { "tokenizer.ggml.seperator_token_id", "u32", #toks + 5 } } }), "not a token id")
    refused("no [UNK] at all", kv({ tokens = { "\226\150\129a" }, types = { 1 } }), "no %[UNK%] token")
end)

section("speed (a report; the plan's targets are measured on a quiet machine)", function()
    local t0 = os.clock()
    local n = 0
    for _ = 1, 3 do for _, r in ipairs(corpus) do n = n + #tok:tokens(r.text) end end
    local secs = math.max(os.clock() - t0, 1e-6)
    io.write(("[INFO] %d tokens in %.2f s CPU: %.0f tokens/s (cache warm after the first pass)\n"):format(n, secs, n / secs))
    check("tokenizes the corpus three times in under 10 s of CPU (a gross slowdown, not a benchmark)", secs < 10, secs)
end)

T.finish()
