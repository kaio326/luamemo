-- luamemo.nn.wordpiece — BERT's uncased WordPiece tokenizer in pure Lua, token for token what Hugging Face's
-- `tokenizers` gives (plan Phase 5.2): eval/tests/test_nn_wordpiece.lua checks 2,000 strings against the reference,
-- and every code point's normalization is the reference's own (luamemo/nn/bert_unicode.lua, generated from it).
--
--   local tok, err = wordpiece.load(path)  → a tokenizer | nil, why
--       path: a tokenizer.json whose pipeline is BERT's uncased one (BertNormalizer with clean_text,
--       handle_chinese_chars and lowercase, accents stripped; BertPreTokenizer; WordPiece with "##"), or a vocab.txt
--       (one token per line, the id is the line number − 1) for which that pipeline is assumed
--   tok:tokens(text[, limit]) → { "token", … }     tok:ids(text[, limit]) → { id, … }
--       (no [CLS]/[SEP]: the caller adds them; limit: stop once that many tokens are there, reading no further)
--   tok.vocab_size, tok.unk_id
--
-- The pipeline: each code point is removed (controls, format characters, private use, U+FFFD, nonspacing marks —
-- so accents go once a character is decomposed), becomes a space (whitespace), is spaced out (CJK ideographs),
-- becomes its lowercase and/or accent-free form, or stays; a Hangul syllable becomes its jamo (its canonical
-- decomposition). Words are split at spaces, and each punctuation character is a word of its own. A word longer
-- than max_input_chars_per_word (100) characters is [UNK]; otherwise it is split greedily into the longest
-- vocabulary pieces, a piece after the first written with "##", and a word with any part that matches nothing is
-- [UNK] whole. Text that is not valid UTF-8 has each bad byte read as U+FFFD, which is removed. Before all that, an
-- added token written in the text (BERT's [CLS], [SEP], [PAD], [UNK], [MASK]) is that token, matched exactly as
-- written ("[sep]" is not one) — as the reference does; a tokenizer.json whose added tokens work otherwise
-- (normalized first, stripping the spaces beside them, single-word) is refused.
--
-- Words seen are cached, up to CACHE_WORDS, then the cache starts over: a long-running MCP server's memory stays
-- bounded.

local json = require("luamemo.json")

local M = {}

M.CACHE_WORDS = 50000
M.MAX_WORD_CHARS = 1000   -- the largest max_input_chars_per_word a tokenizer.json may set (BERT's and potion's: 100)

-- ── the Unicode tables (generated), turned into lookups once ─────────────────────────────────────────────────────
local U
local function tables()
    if U then return U end
    local t = require("luamemo.nn.bert_unicode")
    U = { removed = t.REMOVED, space = t.SPACE, cjk = t.CJK, punct = t.PUNCT, mapped = t.MAPPED }
    return U
end

-- Is cp in a flat { lo, hi, lo, hi, … } list of sorted ranges? (binary search)
local function in_ranges(r, cp)
    local lo, hi = 1, #r / 2
    while lo <= hi do
        local mid = math.floor((lo + hi) / 2)
        local a, b = r[2 * mid - 1], r[2 * mid]
        if cp < a then hi = mid - 1 elseif cp > b then lo = mid + 1 else return true end
    end
    return false
end

local char = string.char
local function utf8(cp)
    if cp < 0x80 then return char(cp) end
    if cp < 0x800 then return char(0xC0 + math.floor(cp / 0x40), 0x80 + cp % 0x40) end
    if cp < 0x10000 then
        return char(0xE0 + math.floor(cp / 0x1000), 0x80 + math.floor(cp / 0x40) % 0x40, 0x80 + cp % 0x40)
    end
    return char(0xF0 + math.floor(cp / 0x40000), 0x80 + math.floor(cp / 0x1000) % 0x40,
        0x80 + math.floor(cp / 0x40) % 0x40, 0x80 + cp % 0x40)
end

-- The code point at byte i of a UTF-8 string → cp, its length in bytes. A byte that does not start a valid sequence
-- (or a sequence that is overlong, a surrogate or past U+10FFFF) is U+FFFD, one byte long.
local byte = string.byte
local function next_cp(s, i, n)
    local c = byte(s, i)
    if c < 0x80 then return c, 1 end
    if c >= 0xC2 and c <= 0xF4 then
        local need = c < 0xE0 and 1 or (c < 0xF0 and 2 or 3)
        local v = c % (c < 0xE0 and 0x20 or (c < 0xF0 and 0x10 or 0x08))
        local ok = i + need <= n
        for k = 1, need do
            local b = ok and byte(s, i + k)
            if not b or b < 0x80 or b > 0xBF then ok = false; break end
            v = v * 0x40 + (b - 0x80)
        end
        local min = need == 1 and 0x80 or (need == 2 and 0x800 or 0x10000)
        if ok and v >= min and v <= 0x10FFFF and not (v >= 0xD800 and v <= 0xDFFF) then return v, need + 1 end
    end
    return 0xFFFD, 1
end

-- The code points of a UTF-8 string, appended to `out`.
local function decode(s, out)
    local i, n = 1, #s
    while i <= n do
        local cp, len = next_cp(s, i, n)
        out[#out + 1] = cp
        i = i + len
    end
    return out
end

-- What one code point becomes: false (removed), " ", or a string of code points (UTF-8 chars as a list) to append.
-- Memoized per code point (a bounded set: at most the code points ever seen).
local norm_cache, norm_count = {}, 0
local SPACE, REMOVED = { 0x20 }, false
local function normalize_cp(cp)
    local r = norm_cache[cp]
    if r ~= nil then return r end
    local t = tables()
    if in_ranges(t.removed, cp) then r = REMOVED
    elseif in_ranges(t.space, cp) then r = SPACE
    elseif in_ranges(t.cjk, cp) then r = { 0x20, cp, 0x20 }
    elseif cp >= 0xAC00 and cp <= 0xD7A3 then   -- Hangul syllable → leading, vowel (, trailing) jamo
        local s = cp - 0xAC00
        r = { 0x1100 + math.floor(s / 588), 0x1161 + math.floor((s % 588) / 28) }
        if s % 28 ~= 0 then r[3] = 0x11A7 + s % 28 end
    elseif t.mapped[cp] then r = decode(t.mapped[cp], {})
    else r = { cp } end
    if norm_count >= 0x10000 then norm_cache, norm_count = {}, 0 end
    norm_cache[cp], norm_count = r, norm_count + 1
    return r
end

local punct_cache = {}
local function is_punct(cp)
    local p = punct_cache[cp]
    if p == nil then p = in_ranges(tables().punct, cp); punct_cache[cp] = p end
    return p
end

-- Hand each word of `text` (after normalization and pre-tokenization: a list of code points) to on_word, in order,
-- reading the text only as far as needed: on_word returning true stops it. A word is handed over when it ends.
-- keep (optional): a word longer than that is handed over cut at keep + 1 code points — the tokenizer only needs to
-- know it is too long ([UNK] whole), so a text with no space in it is never held whole.
local function each_word(text, on_word, keep)
    local i, n, cur = 1, #text, nil
    keep = keep and keep + 1 or math.huge
    while i <= n do
        local cp, len = next_cp(text, i, n)
        i = i + len
        local r = normalize_cp(cp)
        if r then
            for _, c in ipairs(r) do
                if c == 0x20 then
                    if cur then if on_word(cur) then return end; cur = nil end
                elseif is_punct(c) then
                    if cur then if on_word(cur) then return end; cur = nil end
                    if on_word({ c }) then return end
                else
                    cur = cur or {}
                    if #cur < keep then cur[#cur + 1] = c end
                end
            end
        end
    end
    if cur then on_word(cur) end
end

--- The words of `text` after normalization and pre-tokenization → { { cp, … }, … } (each word a list of code
--- points; a punctuation character is a word of its own).
function M.words(text)
    local words = {}
    each_word(text, function(w) words[#words + 1] = w end)
    return words
end

--- How many code points the normalization cache holds (tests: it starts over at 0x10000).
function M._norm_count() return norm_count end

-- ── the tokenizer ─────────────────────────────────────────────────────────────────────────────────────────────────
local Tok = {}
Tok.__index = Tok

-- One word (a list of code points) → its pieces (token strings), from the cache when seen.
function Tok:_pieces(word)
    local chars = {}
    for i, c in ipairs(word) do chars[i] = utf8(c) end
    local key = table.concat(chars)
    local hit = self._cache[key]
    if hit then return hit end
    local pieces
    if #chars > self.max_chars then
        pieces = { self.unk }
    else
        pieces = {}
        local start, n = 1, #chars
        while start <= n do
            local found
            for stop = n, start, -1 do
                local piece = table.concat(chars, "", start, stop)
                if start > 1 then piece = self.prefix .. piece end
                if self.vocab[piece] then found = piece; start = stop + 1; break end
            end
            if not found then pieces = { self.unk }; break end
            pieces[#pieces + 1] = found
        end
    end
    if self._cached >= M.CACHE_WORDS then self._cache, self._cached = {}, 0 end
    self._cache[key], self._cached = pieces, self._cached + 1
    return pieces
end

--- The tokens of `text` → { "token", … }. limit (optional): stop once that many are there — the text past them is
--- not read (what the caller would cut anyway).
function Tok:tokens(text, limit)
    text = tostring(text or "")
    limit = limit or math.huge
    local out = {}
    local function full() return #out >= limit end
    local function words_of(s)
        each_word(s, function(word)
            for _, p in ipairs(self:_pieces(word)) do
                out[#out + 1] = p
                if full() then return true end
            end
        end, self.max_chars)
    end
    -- An added token (BERT's [CLS], [SEP], …) written in the text is that token, matched as written before anything
    -- is normalized ("[sep]" is not); the earliest match first, the longest at one place. (Every added token here is
    -- ASCII-free of UTF-8 continuation bytes at its edges, so cutting the text there never splits a character.) Each
    -- token's next match is remembered and searched again only once the text has moved past it: the text is scanned
    -- once per added token, however many matches there are.
    local pos, next_at, next_stop = 1, {}, {}
    while #self.added > 0 and not full() do
        local at, stop
        for k, a in ipairs(self.added) do
            if next_at[k] ~= false and (next_at[k] == nil or next_at[k] < pos) then
                local s, e = text:find(a, pos, true)
                next_at[k], next_stop[k] = s or false, e
            end
            local s, e = next_at[k], next_stop[k]
            if s and (not at or s < at or (s == at and e > stop)) then at, stop = s, e end
        end
        if not at then break end
        words_of(text:sub(pos, at - 1))
        if full() then return out end
        out[#out + 1] = text:sub(at, stop)
        pos = stop + 1
    end
    if not full() then words_of(text:sub(pos)) end
    return out
end

--- The token ids of `text` → { id, … }; limit as for tokens.
function Tok:ids(text, limit)
    local out = {}
    for i, t in ipairs(self:tokens(text, limit)) do out[i] = self.vocab[t] end
    return out
end

-- A string field of the tokenizer's model: absent (the default) or a non-empty string → value | nil, why.
local function text_field(m, key, default)
    local v = m[key]
    if v == nil then return default end
    if type(v) ~= "string" or v == "" then return nil, ("its %s is not a non-empty string"):format(key) end
    return v
end

-- A tokenizer.json → { vocab, unk, prefix, max_chars, added } | nil, why (only BERT's uncased pipeline is luamemo's
-- to write; every field the model sets is checked: the file is data, maybe hostile).
local function from_json(text)
    local t = json.decode(text)
    if type(t) ~= "table" then return nil, "not a tokenizer.json (not JSON)" end
    local n, p, m = t.normalizer, t.pre_tokenizer, t.model
    if type(n) ~= "table" or n.type ~= "BertNormalizer" or n.clean_text ~= true or n.handle_chinese_chars ~= true
        or n.lowercase ~= true or n.strip_accents == false then
        return nil, "its normalizer is not BERT's uncased one (BertNormalizer: clean_text, handle_chinese_chars, lowercase)"
    end
    if type(p) ~= "table" or p.type ~= "BertPreTokenizer" then return nil, "its pre-tokenizer is not BertPreTokenizer" end
    if type(m) ~= "table" or m.type ~= "WordPiece" or type(m.vocab) ~= "table" then return nil, "its model is not WordPiece" end
    local vocab = {}
    for tok, id in pairs(m.vocab) do
        if type(tok) ~= "string" or type(id) ~= "number" or id < 0 or id ~= math.floor(id) then
            return nil, "its vocabulary holds an entry that is not a token and a whole-number id"
        end
        vocab[tok] = id
    end
    -- (added tokens are matched as written: only that kind is implemented — one that is normalized first, strips the
    -- spaces beside it or must stand alone as a word would be tokenized differently, so it is refused, not guessed)
    local added = {}
    for _, a in ipairs(type(t.added_tokens) == "table" and t.added_tokens or {}) do
        if type(a) ~= "table" or type(a.content) ~= "string" or a.content == "" then
            return nil, "its added_tokens hold an entry with no content"
        end
        if a.normalized ~= false or a.lstrip or a.rstrip or a.single_word then
            return nil, ("its added token %s is normalized, strips spaces or is single-word, which luamemo does not "
                .. "implement"):format(a.content)
        end
        if vocab[a.content] == nil then return nil, ("its added token %s is not in its vocabulary"):format(a.content) end
        added[#added + 1] = a.content
    end
    local unk, uwhy = text_field(m, "unk_token", "[UNK]")
    if not unk then return nil, uwhy end
    local prefix, pwhy = text_field(m, "continuing_subword_prefix", "##")
    if not prefix then return nil, pwhy end
    -- (a word longer than this is [UNK] whole; the greedy split costs about its cube, so a huge value from a hostile
    -- file would stall every embedding of a long word — BERT and potion use 100)
    local max_chars = m.max_input_chars_per_word
    if max_chars == nil then max_chars = 100 end
    if type(max_chars) ~= "number" or max_chars ~= math.floor(max_chars) or max_chars < 1 or max_chars > M.MAX_WORD_CHARS then
        return nil, ("its max_input_chars_per_word is not a whole number from 1 to %d"):format(M.MAX_WORD_CHARS)
    end
    return { vocab = vocab, unk = unk, prefix = prefix, max_chars = max_chars, added = added }
end

local function from_vocab_txt(text)
    local vocab, id = {}, 0
    for line in (text .. (text:sub(-1) == "\n" and "" or "\n")):gmatch("([^\n]*)\n") do
        line = line:gsub("\r$", "")
        if vocab[line] == nil then vocab[line] = id end
        id = id + 1
    end
    -- (BERT's special tokens, those in this vocabulary: what BertTokenizer matches as written)
    local added = {}
    for _, s in ipairs({ "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" }) do
        if vocab[s] ~= nil then added[#added + 1] = s end
    end
    return { vocab = vocab, unk = "[UNK]", prefix = "##", max_chars = 100, added = added }
end

--- Load a tokenizer → it | nil, why.
function M.load(path)
    local text, err = require("luamemo.util").read_file(path)
    if not text then return nil, "wordpiece: can't read " .. tostring(path) .. ": " .. tostring(err) end
    local spec, why
    if path:match("%.json$") then spec, why = from_json(text) else spec, why = from_vocab_txt(text) end
    if not spec then return nil, "wordpiece: " .. path .. ": " .. why end
    local vocab, unk = spec.vocab, spec.unk
    if vocab[unk] == nil then return nil, "wordpiece: " .. path .. ": no " .. unk .. " token in its vocabulary" end
    local size = 0
    for _ in pairs(vocab) do size = size + 1 end
    return setmetatable({ vocab = vocab, unk = unk, unk_id = vocab[unk], prefix = spec.prefix,
                          max_chars = spec.max_chars, added = spec.added, vocab_size = size, _cache = {}, _cached = 0 },
                        Tok)
end

return M
