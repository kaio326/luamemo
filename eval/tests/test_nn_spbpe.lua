-- eval/tests/test_nn_spbpe.lua — luamemo.nn.spbpe, Gemma's kind of tokenizer (plan 8.7a), and what it shares with
-- luamemo.nn.bpe (luamemo.nn.bpe_common).
--
-- 1. Conformance: eval/fixtures/spbpe/ holds Hugging Face's own answers (eval/nn/gen_spbpe_fixture.lua) for 4,429 texts on
--    Gemma 4's tokenizer.json with a small vocabulary of our own: the ids with special tokens as text, and with them
--    read; and every text comes back from its ids. 2. Merging against its definition, on random merge tables. 3. Each
--    rule on small vocabularies worked out by hand. 4. The own engine's token loop runs on it as on bpe's. 5. The merges
--    and the tokens they make are not copied into Lua's heap. 6. Broken files give nil and a reason, or an error where
--    they are used: never a crash. 7. The writer refuses every pipeline the tokenizer does not compute. 8. The scripts
--    that record another program's answers refuse an option they do not know, and write nothing when they only check.
-- (Google's own vocabulary — each token's text, 60,000 mixes of tokens, this repository's files, 8,487 real notes: 0
-- different from Hugging Face's, and from llama.cpp's too but for the two things spbpe.lua's header names — is a dev
-- check in plan.md: CI has no model.)
--
--   luajit eval/tests/run.lua --only nn_spbpe

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn spbpe")
local check, section = T.check, T.section
local ffi = require("luamemo.native.loader").ffi
local json = require("luamemo.json")
local util = require("luamemo.util")
local common = require("luamemo.nn.bpe_common")
local safetensors = require("luamemo.nn.safetensors")
local spbpe = require("luamemo.nn.spbpe")
local lib = require("eval.lib")
local corpus = require("eval.nn.bpe_corpus")
local pins = require("eval.nn.pins")
local writer = require("eval.nn.spbpe_write")
local file_bytes = require("eval.nn.safetensors_write").bytes
local NT = require("eval.nn.nn_test")

local SP = spbpe.SPACE
local dir = H.project("nn_spbpe")

local files = 0
local function file_of(tensors, metadata)       -- → the open file, its path
    files = files + 1
    local path = ("%s/%d.nn"):format(dir, files)
    H.write_file(path, file_bytes(tensors, metadata))
    return assert(safetensors.open(path)), path
end

-- A small vocabulary as a tokenizer.json, decoded: the special tokens, the 256 bytes' tokens, then `tokens`; merges by
-- rank, each "left right".
local SPECIAL = { "<bos>", "<eos>", "<|turn>", "<turn|>" }
local function tokenizer_json(tokens, merges, special)
    local t = assert(json.decode("{" .. writer.PIPELINE .. ', "model": {' .. writer.MODEL .. "}}"))
    t.added_tokens, t.model.vocab, t.model.merges = {}, {}, {}
    local n = 0
    local function add(text) t.model.vocab[text], n = n, n + 1 end
    for i, s in ipairs(special or SPECIAL) do
        t.added_tokens[i] = { id = n, content = s, special = true, normalized = false, lstrip = false, rstrip = false,
            single_word = false }
        add(s)
    end
    for b = 0, 255 do add(("<0x%02X>"):format(b)) end
    for _, text in ipairs(tokens) do add(text) end
    for i, m in ipairs(merges or {}) do t.model.merges[i] = { m:match("^(%S+) (%S+)$") } end
    return t
end
local MARKS = { bos = 0, ends = { 1, 3 } }
local function tok_of(tokens, merges, special)
    return assert(spbpe.from_safetensors(file_of(assert(writer.tables(tokenizer_json(tokens, merges, special), MARKS)))))
end
-- The tokens of a text as the file writes them, "|" between them.
local function cut(tok, text, opts)
    local out = {}
    for i, id in ipairs(tok:encode(text, opts or { add_special = false })) do out[i] = tok:text(id) end
    return table.concat(out, "|")
end
local READ = { add_special = false, parse_special = true }

section("conformance: Hugging Face's own answers on 4,429 texts", function()
    local t = assert(json.decode(assert(util.read_file("eval/fixtures/spbpe/tokenizer.json"))))
    local tok = assert(spbpe.from_safetensors(file_of(assert(writer.tables(t, { bos = 2, ends = { 1 } })))))
    local texts, exp = corpus.sp_texts("."), pins.read("eval/fixtures/spbpe/expected.txt")
    check("one answer per text", #exp == #texts and #texts == 4429, ("%d answers, %d texts"):format(#exp, #texts))
    local bad = { {}, {}, {} }
    for i, text in ipairs(texts) do
        local as_text, read = (exp[i] or ""):match("^(%x+) (%x+)$")
        local a, b = tok:encode(text, { add_special = false }), tok:encode(text, READ)
        if pins.h16(table.concat(a, " ")) ~= as_text then bad[1][#bad[1] + 1] = i end
        if pins.h16(table.concat(b, " ")) ~= read then bad[2][#bad[2] + 1] = i end
        local back = {}
        for k, id in ipairs(b) do back[k] = tok:piece(id, true) end
        if table.concat(back) ~= (util.fix_utf8(text):gsub(SP, " ")) then bad[3][#bad[3] + 1] = i end
    end
    check("ids, special tokens as text: all equal the reference's", #bad[1] == 0, pins.texts(bad[1]))
    check("ids, special tokens read: all equal the reference's", #bad[2] == 0, pins.texts(bad[2]))
    check("every text comes back from its ids", #bad[3] == 0, pins.texts(bad[3]))
end)

section("merging, against its definition", function()
    -- the definition, word for word: of all neighbours that may merge, the lowest rank, the leftmost on a tie, again and
    -- again
    local function plainly(syms, rank_of)
        while true do
            local best, at
            for i = 1, #syms - 1 do
                local r = rank_of(syms[i], syms[i + 1])
                if r and (not best or r < best) then best, at = r, i end
            end
            if not best then return syms end
            syms[at] = syms[at] .. table.remove(syms, at + 1)
        end
    end
    local rnd = lib.rng(7)
    local wrong, merged = {}, 0
    for case = 1, 400 do
        local parts, ranks = { "a", "b", "c" }, {}              -- merges of parts already made, ranks in random order
        for _ = 1, 4 + rnd(12) do
            local l, r = parts[rnd(#parts)], parts[rnd(#parts)]
            if not ranks[l .. " " .. r] and #l + #r < 12 then
                ranks[l .. " " .. r], parts[#parts + 1] = true, l .. r
            end
        end
        local order = {}
        for key in pairs(ranks) do order[#order + 1] = key end
        table.sort(order)
        for k, key in ipairs(lib.shuffle(order, rnd)) do ranks[key] = k - 1 end
        local function rank_of(a, b) return ranks[a .. " " .. b] end
        local syms, same = {}, {}
        for i = 1, rnd(60) do syms[i] = parts[rnd(3)]; same[i] = syms[i] end
        local before = #syms
        local m = common.merge(syms, #syms, rank_of, function(_, a, b) return a .. b end)
        merged = merged + before - m
        if m ~= #syms or table.concat(syms, "|") ~= table.concat(plainly(same, rank_of), "|") then
            wrong[#wrong + 1] = case
        end
    end
    check("400 random merge tables: the same as merging one pair at a time", #wrong == 0, table.concat(wrong, " "))
    check("… and the texts did merge", merged > 3000, merged)
    local none = {}
    check("no symbols: none", common.merge(none, 0, error, error) == 0 and #none == 0)

    -- (a pair is looked up once at the start and at most twice for each merge: no text makes it look again and again)
    local syms, calls, ranks = {}, 0, { ["a a"] = 0, ["aa aa"] = 1 }
    for i = 1, 20000 do syms[i] = "a" end
    local m = common.merge(syms, 20000, function(a, b) calls = calls + 1; return ranks[a .. " " .. b] end,
        function(_, a, b) return a .. b end)
    check("20,000 symbols: at most three lookups for each", m == 5000 and calls <= 60000, m .. " left, " .. calls)
end)

section("cutting out the special tokens", function()
    local specials = { { id = 7, text = "<ab>" }, { id = 8, text = "<a" } }     -- longest first
    for text, want in pairs({ [""] = "", x = "x", ["<ab>"] = "7", ["x<ab>"] = "x,7", ["<ab>x"] = "7,x",
        ["<ab><ab>"] = "7,7", ["xx<ab>yy<a<ab><a>z"] = "xx,7,yy,8,7,8,>z", ["<ab"] = "8,b", ["<b"] = "<b" }) do
        local got = table.concat(common.fragments(text, specials), ",")
        check(("%q"):format(text), got == want, got)
    end
    check("without special tokens: the text as it is", table.concat(common.fragments("<ab>", {}), ",") == "<ab>")
end)

section("the rules, one by one", function()
    local tok = tok_of({ "a", "b", "c", "ab", "bc" }, { "b c", "a b" })
    check("the lowest rank first, wherever it is", cut(tok, "abc") == "a|bc", cut(tok, "abc"))
    tok = tok_of({ "a", "b", "c", "ab", "bc" }, { "a b", "b c" })
    check("… and with the ranks the other way", cut(tok, "abc") == "ab|c", cut(tok, "abc"))
    tok = tok_of({ "a", "aa" }, { "a a" })
    check("a tie goes to the leftmost pair", cut(tok, "aaa") == "aa|a", cut(tok, "aaa"))
    tok = tok_of({ "a", "b", "c", "bc", "ab", "abc" }, { "b c", "a b", "a bc" })
    check("a pair whose right side has merged is out of date", cut(tok, "abc") == "abc", cut(tok, "abc"))
    check("a token no merge makes is never written", cut(tok_of({ "a", "b", "ab" }, {}), "ab") == "a|b")

    tok = tok_of({ SP, "a", "b", "a" .. SP, "a" .. SP .. "b", "\n", "a\n" }, { "a " .. SP, "a" .. SP .. " b" })
    check("a space is ▁, and a token can reach over it", cut(tok, "a b") == "a" .. SP .. "b", cut(tok, "a b"))
    check("a ▁ in the text is the same token", cut(tok, "a" .. SP .. "b") == "a" .. SP .. "b")
    check("… and reads back as a space", tok:piece(tok:id("a" .. SP .. "b")) == "a b")
    local t = tokenizer_json({ "a", "\n", "a\n" })
    t.model.merges = { { "a", "\n" } }
    tok = assert(spbpe.from_safetensors(file_of(assert(writer.tables(t, MARKS)))))
    check("… and over a line break", cut(tok, "a\na") == "a\n|a", cut(tok, "a\na"))
    t = tokenizer_json({ "a", "b", "ba" }, { "b a" })
    t.model.vocab["a"], t.model.vocab["<bos>"], t.added_tokens[1].id = 0, 260, 260
    tok = assert(spbpe.from_safetensors(file_of(assert(writer.tables(t, MARKS)))))
    check("a merge whose right part is token 0", tok:id("a") == 0 and cut(tok, "aba") == "a|ba", cut(tok, "aba"))

    tok = tok_of({ "a", "\195\169" }, {})
    check("a character that is no token is its bytes' tokens", cut(tok, "a\226\130\172\195\169")
        == "a|<0xE2>|<0x82>|<0xAC>|\195\169", cut(tok, "a\226\130\172\195\169"))
    check("… which read back as the bytes", tok:piece(tok:id("<0xE2>")) == "\226" and tok:piece(tok:id("<0x0A>")) == "\n")
    check("a NUL and a carriage return too", cut(tok, "a\0\r") == "a|<0x00>|<0x0D>", cut(tok, "a\0\r"))
    check("a byte's token written in the text is text", cut(tok, "<0x41>") == "<0x3C>|<0x30>|<0x78>|<0x34>|<0x31>|<0x3E>",
        cut(tok, "<0x41>"))
    tok = tok_of({ "<0x0a>" })
    check("a byte's name in small letters is an ordinary token", tok:piece(tok:id("<0x0a>")) == "<0x0a>"
        and cut(tok, "\n") == "<0x0A>", cut(tok, "\n"))
    tok = tok_of({ "a", "\239\191\189" }, {})
    check("a byte that is not UTF-8 is U+FFFD, each one", cut(tok, "a\255\226\130a") == ("a|%s|%s|%s|a"):format(
        "\239\191\189", "\239\191\189", "\239\191\189"), cut(tok, "a\255\226\130a"))
    check("… half a surrogate pair as well", cut(tok, "\237\160\128") == ("\239\191\189|"):rep(2) .. "\239\191\189")
    check("empty text: no tokens", #tok:encode("", { add_special = false }) == 0)
end)

section("special tokens, BOS, and the ends", function()
    local tok = tok_of({ "a", "<", "|", "t", ">" }, {}, { "<bos>", "<eos>", "<|t>", "<turn|>", "<|t|>" })
    check("read: a special token in the text is that token", cut(tok, "a<|t>a<turn|>", READ) == "a|<|t>|a|<turn|>")
    check("not read: it is text", cut(tok, "a<|t>") == "a|<|||t|>", cut(tok, "a<|t>"))
    check("one that begins like another", cut(tok, "<|t|><|t>", READ) == "<|t|>|<|t>", cut(tok, "<|t|><|t>", READ))
    check("half of one is text", cut(tok, "<|t<|t>", READ) == "<|||t|<|t>", cut(tok, "<|t<|t>", READ))
    check("only special tokens", cut(tok, "<bos><bos><eos>", READ) == "<bos>|<bos>|<eos>")
    check("BOS comes first unless add_special is false", cut(tok, "a", {}) == "<bos>|a" and cut(tok, "a") == "a"
        and cut(tok, "", {}) == "<bos>")
    check("is_control: the special tokens and no other", tok:is_control(0) == true and tok:is_control(4) == true
        and tok:is_control(5) == false and tok:is_control(tok:id("a")) == false)
    check("their pieces only when asked for", tok:piece(2) == "" and tok:piece(2, true) == "<|t>")
    check("the ends are the file's, as the token loop takes them", H.same(tok.ends, { [1] = true, [3] = true }))
    local without = assert(spbpe.from_safetensors(file_of(assert(writer.tables(tokenizer_json({ "a" }), { ends = {} })))))
    check("a file that names no BOS: none is added", without.bos == nil and cut(without, "a", {}) == "a"
        and next(without.ends) == nil)
    check("id: a token by its text, nil for none", tok:id("a") == 5 + 256 and tok:id("<eos>") == 1 and tok:id("aa") == nil
        and tok:id("") == nil)
    check("no such id: nil", tok:text(-1) == nil and tok:text(tok.n_vocab) == nil and tok:text(0.5) == nil
        and tok:piece(tok.n_vocab) == nil and tok:text("1") == nil)
end)

section("the own engine's token loop runs on it", function()
    local generate, chat = require("luamemo.nn.generate"), require("luamemo.chat")
    local tok = tok_of({ "a", "h", "i", "hi", SP, "\n", "u", "s", "e", "r", "m", "o", "d", "l" }, { "h i" })
    local turn, eot = tok:id("<|turn>"), tok:id("<turn|>")
    -- a model that writes: hi a€ and the end of its turn (€ is three tokens)
    local says = {}
    for i, t in ipairs({ "hi", SP, "a", "<0xE2>", "<0x82>", "<0xAC>", "<turn|>" }) do says[i] = assert(tok:id(t)) end
    local m = NT.scripted(says, tok.n_vocab)
    local prompt = chat.wrap("hi <turn|>", "gemma4")
    local r = assert(generate.run(m, tok, prompt, { stops = tok.ends }))
    local asked = m.prompts[1]
    check("a prompt in Gemma 4's format: BOS, the turn's markers read, one in the text not", asked[1] == tok.bos
        and asked[2] == turn and select(2, table.concat(asked, " "):gsub("%f[%d]" .. eot .. "%f[%D]", "")) == 1,
        table.concat(asked, " "))
    check("the answer's text, a character of three tokens whole, and the file's end", r.text == "hi a\226\130\172"
        and r.ended == "stop" and #r.ids == 6, r.text .. " (" .. r.ended .. ")")
    r = assert(generate.run(m, tok, prompt, { stops = tok.ends, max_tokens = 5 }))
    check("cut inside that character: the text ends before it", r.text == "hi a" and r.ended == "length", r.text)
end)

-- 62,500 tokens of two characters, each one merge: what a vocabulary costs shows.
local function large()
    local chars, tokens, merges = {}, {}, {}
    for i = 1, 250 do chars[i] = "\228" .. string.char(0xB8 + math.floor((i - 1) / 64), 0x80 + (i - 1) % 64) end
    for i, c in ipairs(chars) do tokens[i] = c end
    for _, a in ipairs(chars) do
        for _, b in ipairs(chars) do
            tokens[#tokens + 1], merges[#merges + 1] = a .. b, a .. " " .. b
        end
    end
    return chars, tokens, merges
end

section("the merges and the tokens they make are not copied into Lua's heap", function()
    local chars, tokens, merges = large()
    local w = file_of(assert(writer.tables(tokenizer_json(tokens, merges), MARKS)))
    collectgarbage(); collectgarbage()
    local before = collectgarbage("count")
    local tok = assert(spbpe.from_safetensors(w))
    collectgarbage(); collectgarbage()
    local grown = collectgarbage("count") - before
    check("63,010 tokens and 62,500 merges opened: less than 200 KB", tok.n_vocab == 63010 and grown < 200,
        ("%d tokens, %.0f KB"):format(tok.n_vocab, grown))
    local wrong = 0
    for i = 1, 250 do
        local pair = chars[i] .. chars[251 - i]
        if cut(tok, pair) ~= pair then wrong = wrong + 1 end
    end
    check("… and every pair looked up among them is found", wrong == 0, wrong)
end)

section("a broken file: nil and a reason, or an error where it is used", function()
    local function parts(change)                  -- a good file's tensors and header, changed
        local tensors, metadata = assert(writer.tables(tokenizer_json({ "a", "b", "ab" }, { "a b" }), MARKS))
        local by, head = {}, json.decode(metadata.tokenizer)
        for _, x in ipairs(tensors) do by[x.name:match("%.(.*)")] = x end
        change(by, head, tensors)
        return tensors, { tokenizer = json.encode(head) }
    end
    local function refused(name, pattern, change, metadata)
        local tensors, meta = parts(change or function() end)
        local tok, why = spbpe.from_safetensors(file_of(tensors, metadata or meta))
        check(name, tok == nil and type(why) == "string" and why:find(pattern) ~= nil, tostring(why))
    end
    -- value i (from 0) of a U32 table becomes v
    local function put(x, i, v)
        local b = ffi.new("uint32_t[1]", v)
        x.bytes = x.bytes:sub(1, 4 * i) .. ffi.string(b, 4) .. x.bytes:sub(4 * i + 5)
    end
    check("(the file these start from is good)", spbpe.from_safetensors(file_of(parts(function() end))) ~= nil)
    refused("no tokenizer in the file", "holds no tokenizer", nil, {})
    refused("a header that is not JSON", "not in the format", nil, { tokenizer = "{" })
    refused("another format", "not in the format", function(_, head) head.format = "spbpe 2" end)
    refused("a table missing", "no tensor tokenizer.rank", function(_, _, t) table.remove(t, 4) end)
    refused("a table of another type", "tokenizer.into is F32", function(by) by.into.dtype = "F32" end)
    refused("a table of two dimensions", "tokenizer.at is U32 %[", function(by) by.at.shape = { by.at.shape[1], 1 } end)
    refused("fewer ranks than merges", "tokenizer.rank is U32 %[0%], not U32 %[1%]", function(by)
        by.rank.shape, by.rank.bytes = { 0 }, ""
    end)
    refused("fewer results than merges", "tokenizer.into is U32 %[0%], not U32 %[1%]", function(by)
        by.into.shape, by.into.bytes = { 0 }, ""
    end)
    refused("fewer left parts than tokens", "tokenizer.left is U32", function(by)
        by.left.shape, by.left.bytes = { 1 }, by.left.bytes:sub(1, 4)
    end)
    refused("an empty vocabulary", "vocabulary is empty", function(by)
        for _, x in ipairs({ by.at, by.left }) do x.shape, x.bytes = { 1 }, x.bytes:sub(1, 4) end
    end)
    refused("no table of starts at all", "vocabulary is empty", function(by)
        for _, x in ipairs({ by.at, by.left }) do x.shape, x.bytes = { 0 }, "" end
    end)
    refused("an empty token", "token 7's text is not 1 to 512", function(by) put(by.at, 8, 5 + 5 + 7 + 7 + 6 * 3) end)
    refused("texts that go backwards", "token 7's text", function(by) put(by.at, 8, 0) end)
    refused("a text that ends a byte past the last", "token 262's text", function(by) put(by.at, 263, #by.text.bytes + 1) end)
    refused("a token over 512 bytes", "token 262's text", function(by)
        by.text.bytes = by.text.bytes .. ("x"):rep(600)
        by.text.shape = { #by.text.bytes }
        put(by.at, 263, #by.text.bytes)
    end)
    local function text(old, new) return function(by) by.text.bytes = by.text.bytes:gsub(old, new) end end
    refused("a byte without its token", "255 of the 256 bytes", text("<0x41>", "<0x4G>"))
    refused("a byte with two", "token 70 repeats token 69", text("<0x42>", "<0x41>"))
    refused("a character with two", "token 261 repeats token 260", text("abab$", "aaab"))
    refused("a special token with two", "token 1 repeats token 0", text("<eos>", "<bos>"))
    for name, v in pairs({ ["not a list"] = "0", ["null"] = json.null, ["an id past the vocabulary"] = { 263 },
        ["a fraction"] = { 0.5 }, ["one id twice"] = { 1, 1 }, ["names"] = { a = 1 }, ["negative"] = { -1 } }) do
        refused("special: " .. name, "not a list of token ids", function(_, head) head.special = v end)
        refused("ends: " .. name, "not a list of token ids", function(_, head) head.ends = v end)
    end
    refused("a special token that is not <…>", "special token 260 is not of the form", function(_, head)
        head.special = { 0, 260 }
    end)
    refused("… or that could overlap another", "special token 0 is not of the form", text("<bos>", "<b<s>"))
    refused("… at its end too", "special token 0 is not of the form", text("<bos>", "<b>s>"))
    refused("… or with a space, which chat.wrap would leave in a text", "special token 0 is not of the form", text("<bos>", "<b s>"))
    refused("a BOS that is no token", "bos is not a token id", function(_, head) head.bos = 263 end)
    refused("a BOS that is text", "bos is not a token id", function(_, head) head.bos = "<bos>" end)
    refused("a BOS of null", "bos is not a token id", function(_, head) head.bos = json.null end)

    -- the merges' numbers are looked at when they are used: "a b" is the only merge, a = 260, b = 261
    local function fails(name, pattern, change)
        local tok = assert(spbpe.from_safetensors(file_of(parts(change))))
        local ok, err = pcall(tok.encode, tok, "ab")
        check(name, not ok and tostring(err):find(pattern) ~= nil and #tok:encode("b") == 2, tostring(err))
    end
    fails("a left part's merges past the end: an error, not a read outside", "broken: tokenizer.left", function(by)
        put(by.left, 261, 4000000000)
    end)
    fails("a rank past the merges", "broken: tokenizer.rank", function(by) put(by.rank, 0, 1) end)
    fails("a merge into no token", "broken: tokenizer.into", function(by) put(by.into, 0, 263) end)

    -- a file rewritten in place while it is open (Linux shows it through the mapping, macOS does not)
    local w, path = file_of(parts(function() end))
    local tok = assert(spbpe.from_safetensors(w))
    local s = assert(util.read_file(path))
    local f = assert(io.open(path, "r+b"))
    f:seek("set", 8 + tonumber(ffi.cast("const uint64_t *", ffi.cast("const char *", s))[0]))
    f:write(("\255"):rep(4 * 200))                -- the first 200 starts of the texts
    f:close()
    for id, old in pairs({ [0] = "<bos>", [199] = "<0xC3>" }) do      -- (199's text would start past the end, and end before it)
        local ok, got = pcall(tok.text, tok, id)
        check(("rewritten while it is open: token %d's old text or an error"):format(id), ok and got == old
            or not ok and tostring(got):find("broken: tokenizer.at") ~= nil, tostring(got))
    end

    w:close()
    for name, call in pairs({ encode = "a", text = 1, id = "a", piece = 1 }) do
        local fine, why = pcall(function() local used = tok[name](tok, call); return used end)      -- (no tail call: the
        check(name .. " after the file is closed: an error that names who asked, not a crash", not fine       -- error's place)
            and why:find("^%S*test_nn_spbpe%.lua:%d+: .*file is closed") ~= nil, tostring(why))
    end
    local fine, why = pcall(function() tok:encode(5) end)
    check("encode takes a string", not fine and tostring(why):find("takes a string") ~= nil, tostring(why))
end)

section("the writer refuses what the tokenizer does not compute", function()
    local function refused(name, pattern, change)
        local t = tokenizer_json({ "a", "b", "ab" }, { "a b" })
        local marks = change(t, t.model)
        local tensors, why = writer.tables(t, marks or MARKS)
        check(name, tensors == nil and type(why) == "string" and why:find(pattern) ~= nil, tostring(why))
    end
    refused("another normalizer", "normalizer", function(t) t.normalizer = { type = "NFC" } end)
    refused("no normalizer", "normalizer", function(t) t.normalizer = json.null end)
    refused("another pre-tokenizer", "pre%-tokenizer", function(t) t.pre_tokenizer.behavior = "Isolated" end)
    refused("another decoder", "decoder", function(t) table.remove(t.decoder.decoders, 2) end)
    refused("a cut", "cuts or pads", function(t) t.truncation = { max_length = 512 } end)
    refused("padding", "cuts or pads", function(t) t.padding = { pad_id = 0 } end)
    refused("a post-processor that adds a token", "adds tokens", function(t)
        t.post_processor = { type = "TemplateProcessing", single = { { SpecialToken = { id = "<bos>" } } } }
    end)
    refused("a post-processor of another kind", "not a template", function(t) t.post_processor = { type = "ByteLevel" } end)
    refused("another model", "not BPE", function(_, m) m.type = "Unigram" end)
    refused("no byte fallback", "byte fallback", function(_, m) m.byte_fallback = false end)
    refused("merges skipped", "skips merges", function(_, m) m.ignore_merges = true end)
    refused("dropout", "skips merges", function(_, m) m.dropout = 0.1 end)
    refused("a prefix for the parts of words", "parts of words", function(_, m) m.continuing_subword_prefix = "##" end)
    refused("an ending for whole words", "parts of words", function(_, m) m.end_of_word_suffix = "</w>" end)
    for _, field in ipairs({ "vocab", "merges" }) do
        refused(field .. " left out", "no vocabulary or no merges", function(_, m) m[field] = nil end)
        refused(field .. " null", "no vocabulary or no merges", function(_, m) m[field] = json.null end)
    end
    refused("no model", "not BPE", function(t) t.model = nil end)
    refused("a special token that could overlap another", "added token <a<b>", function(t, m)
        t.added_tokens[1].content, m.vocab["<a<b>"], m.vocab["<bos>"] = "<a<b>", 0, nil
    end)
    for field, v in pairs({ special = false, normalized = true, lstrip = true, rstrip = true, single_word = true }) do
        refused(("an added token with %s %s"):format(field, tostring(v)), "added token <bos> is not a special token",
            function(t) t.added_tokens[1][field] = v end)
    end
    refused("a special token with a space", "added token <b s>", function(t, m)
        t.added_tokens[1].content, m.vocab["<b s>"], m.vocab["<bos>"] = "<b s>", 0, nil
    end)
    refused("a special token of another id", "<bos> is not in the vocabulary under its id", function(t) t.added_tokens[1].id = 9 end)
    refused("one the vocabulary does not have", "<new> is not in the vocabulary", function(t) t.added_tokens[1].content = "<new>" end)
    refused("an end by its text", "the end <eos> is not a token id", function() return { ends = { 1, "<eos>" }, bos = 0 } end)
    refused("an end past the vocabulary", "the end 263 is not", function() return { ends = { 263 } } end)
    refused("a BOS by its text", "the BOS <bos> is not", function() return { ends = {}, bos = "<bos>" } end)
    refused("an id twice", "have one id", function(_, m) m.vocab.c = m.vocab.a end)
    refused("an id left out", "no token has the id 263", function(_, m) m.vocab.c = 264 end)
    for name, v in pairs({ ["a fraction"] = 1.5, ["below 0"] = -1, ["text"] = "263" }) do
        refused("an id that is " .. name, "not a token and its id", function(_, m) m.vocab.c = v end)
    end
    refused("a merge of no token", "merge 1 is not of two tokens", function(_, m) m.merges[2] = { "a", "x" } end)
    refused("a merge into no token", "merge 1 is not of two tokens", function(_, m) m.merges[2] = { "b", "a" } end)
    refused("a merge twice", "merges 0 and 1 are the same", function(_, m) m.merges[2] = { "a", "b" } end)
    check("not a table", writer.tables(nil, MARKS) == nil)
    local t = tokenizer_json({ "a", "b", "ab" }, { "a b" })
    local as_pairs = assert(writer.tables(t, MARKS))
    t.model.merges, t.pre_tokenizer, t.post_processor = { "a b" }, nil, json.null
    local as_text = assert(writer.tables(t, MARKS))
    check("merges written as \"left right\", no pre-tokenizer, no post-processor: the same tables",
        file_bytes(as_pairs, {}) == file_bytes(as_text, {}))
    local odd = { z = "", ["a\"b"] = "c\\d\n\1\226\150\129", m = "x" }
    check("the file's metadata: in one order, as JSON has it", file_bytes({}, odd):find(
        [[{"__metadata__":{"a\"b":"c\\d\n\u0001]] .. SP .. [[","m":"x","z":""}}]], 1, true) == 9)
    check("… and it reads back as it was written", util.same_value(file_of(as_pairs, odd).metadata, odd))
    local many, want, got = {}, {}, {}
    for i = 1, 20 do want[i] = ("k%02d"):format(i); many[want[i]] = "v" end
    for name in file_bytes({}, many):gmatch('"(k%d+)":') do got[#got + 1] = name end
    check("… by name, however many there are", H.same(got, want), table.concat(got, " "))
end)

section("the scripts that record another program's answers", function()
    -- (the programs named are not there: a script that goes on past its command line fails with another code)
    for script, tools in pairs({ gen_bpe_fixture = "--llama-ref /none --unicode-check /none", gen_nn_fixture = "--llama-ref /none",
        gen_spbpe_fixture = "--tokenizer /none --python /none" }) do
        local function run(args)
            return H.sh(("%s eval/nn/%s.lua %s 2>&1"):format(util.shell_quote(H.lua_bin()), script, args))
        end
        local out, code = run(tools .. " --check-onyl")
        check(script .. ": a mistyped --check-only is refused, not left out", code == 2 and out:find("usage: ", 1, true) ~= nil,
            ("%s: %s"):format(code, out))
        out, code = run("--check-only")
        check("… and so is a command without its programs", code == 2, ("%s: %s"):format(code, out))
    end
    -- a right command line, as the scripts give it to pins.args, and what it gives to pins.save
    local function given(...) return H.with(_G, "arg", { [0] = "script", ... }, pins.args, "usage", { "--a", "--b" }) end
    local recording, checking = given("--a", "1", "--b", "2"), given("--b", "2", "--check-only", "--a", "1")
    check("a right command line: each value, and that nothing is only checked", H.same(recording,
        { check = false, ["--a"] = "1", ["--b"] = "2" }), json.encode(recording))
    check("… --check-only among them, wherever it is", H.same(checking, { check = true, ["--a"] = "1", ["--b"] = "2" }),
        json.encode(checking))
    local path, other = dir .. "/pinned/answers.txt", dir .. "/pinned/more.txt"
    local function quiet(pinned, args) return H.with(_G, "print", function() end, pins.save, pinned, args) end
    check("only checking: a file that is not there is a difference, and is not made", quiet({ [path] = "one\n" }, checking) == 1
        and util.read_file(path) == nil)
    for name, args in pairs({ ["nothing"] = false, ["another table"] = { ["--a"] = "1" }, ["its check alone"] = true }) do
        local ok, why = pcall(quiet, { [path] = "one\n" }, args or nil)
        check("given " .. name .. " instead of the command line: an error, nothing written", not ok
            and tostring(why):find("what pins.args gave is needed", 1, true) ~= nil and util.read_file(path) == nil, tostring(why))
    end
    check("recording: written", quiet({ [path] = "one\n", [other] = "1\n" }, recording) == 0 and util.read_file(path) == "one\n"
        and util.read_file(other) == "1\n")
    check("only checking: the same", quiet({ [path] = "one\n", [other] = "1\n" }, checking) == 0)
    check("only checking: another text is a difference, whichever of the files has it, and both stay",
        quiet({ [path] = "two\n", [other] = "1\n" }, checking) == 1 and quiet({ [path] = "one\n", [other] = "2\n" }, checking) == 1
        and util.read_file(path) == "one\n" and util.read_file(other) == "1\n")
end)

T.finish()
