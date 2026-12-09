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
    local function cost(n)
        local c0 = os.clock()
        tok:tokens(seps(n))
        return os.clock() - c0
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

section("speed (a report; the plan's targets are measured on a quiet machine)", function()
    local t0 = os.clock()
    local n = 0
    for _ = 1, 3 do for _, r in ipairs(corpus) do n = n + #tok:tokens(r.text) end end
    local secs = math.max(os.clock() - t0, 1e-6)
    io.write(("[INFO] %d tokens in %.2f s CPU: %.0f tokens/s (cache warm after the first pass)\n"):format(n, secs, n / secs))
    check("tokenizes the corpus three times in under 10 s of CPU (a gross slowdown, not a benchmark)", secs < 10, secs)
end)

T.finish()
