-- luamemo.nn.bpe — a GGUF model's byte-level BPE tokenizer in pure Lua, id for id what llama.cpp gives on the same
-- file (plan Phase 6.4): the vocabulary, token types, merges and special ids are the file's own, and every step
-- follows llama.cpp's (src/llama-vocab.cpp, src/unicode.cpp), including where it differs from Hugging Face's.
--
--   local tok, err = bpe.from_gguf(g)   → a tokenizer | nil, why    (g: an open luamemo.nn.gguf file)
--   tok:encode(text[, opts])            → { id, … }   (0-based ids, as in the file)
--       opts.add_special (default true):    the BOS / EOS the file asks for (add_bos_token, add_eos_token)
--       opts.parse_special (default false): a control token written in the text is that token; otherwise it is
--                                           ordinary text (a user-defined token is always matched, as llama.cpp does)
--   tok:piece(id[, special])            → the bytes a token stands for ("" for a control token unless special)
--   tok:text(id)                        → the token as the file writes it
--   tok:id(text)                        → the id of the token written `text` | nil
--   tok:is_control(id)                  → is it a control token (type 3)?
--   tok.n_vocab, tok.bos, tok.eos, tok.add_bos, tok.add_eos, tok.pre
--
-- The steps, as llama.cpp takes them:
--   1. Special tokens (types control, user-defined, unknown), longest first (equal lengths by id: llama.cpp's sort
--      leaves their order unspecified), split the text into the tokens and the text between them. Types come from the
--      file's tokenizer.ggml.token_type. (llama.cpp also forces the control type on a few dozen token texts it
--      recognises — "<|im_end|>", FIM markers, … — when a file types them otherwise, a list that changes between its
--      versions; it is not reproduced here. SmolLM2's and Qwen3.5's files type every one of them as control already —
--      SmolLM2: all 49,152 tokens' types and pieces were compared with llama.cpp's; Qwen3.5-0.8B: the texts on
--      llama.cpp's list, 8 of its tokens.)
--   2. The text is read as UTF-8 the way llama.cpp reads it: each byte that does not start a valid sequence is
--      U+FFFD (so it reaches the model as the replacement character's bytes); encoded surrogates are accepted.
--   3. The pre-tokenizer named by tokenizer.ggml.pre splits it: those in PRE, each checked against llama.cpp; any
--      other is refused by name. "qwen35" (Qwen3.5's): one pattern, by llama.cpp's hand-written matcher (contractions
--      in capitals too, marks as letters, line ends with the punctuation before them). "smollm": each \p{N} code point
--      is a piece of its own
--      (llama.cpp's std::regex pass on its collapsed text: an ASCII digit, or a non-ASCII code point of category N),
--      then GPT-2's pattern ('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
--      ?[^\s\p{L}\p{N}]+|\s+(?!\S)) within each piece, by llama.cpp's hand-written matcher, whose \s is
--      White_Space and whose \p{…} are luamemo.nn.bpe_unicode (Unicode 15.1, llama.cpp's table).
--   4. Each piece's bytes become GPT-2's printable code points (bytes_to_unicode), and the pair with the lowest merge
--      rank is merged first (the leftmost on a tie) until no listed pair is left. A part that is not in the
--      vocabulary gives each of its bytes' single-byte tokens that exist, and nothing for the rest.
--   5. With add_special: BOS first if add_bos_token, EOS last if add_eos_token.
--
-- The token → id table is built at load (with the check for repeated tokens, in the same pass); the merge table at
-- the first encode (a model used only to decode never builds it), keyed by the file's merge strings as they are (see
-- Tok:_tables); pieces seen are cached, up to CACHE_WORDS, then the cache starts over, so a long-running server stays
-- bounded.
-- A file is data: wrong types, lengths, ids out of range, duplicate tokens, a token text longer than MAX_TOKEN_TEXT
-- (so an answer's size is bounded by its number of tokens) give nil and a reason.

local bit = require("bit")
local common = require("luamemo.nn.bpe_common")
local util = require("luamemo.util")
local utf8 = util.utf8_char

local band, bor = bit.band, bit.bor
local byte, char, sub = string.byte, string.char, string.sub
local concat = table.concat

local M = {}

M.CACHE_WORDS = 50000
-- In bytes. A token's piece can be the square of it: llama.cpp writes the whole text once for each character that stands
-- for no byte ([UNK_BYTE_0x…]), about 270 KB for 512 such characters. Real models stay at 256 or less (Qwen, Llama 3.2,
-- Granite 4; SmolLM2 162).
M.MAX_TOKEN_TEXT = 512

-- token types (llama.cpp's llama_token_type)
local T_NORMAL, T_UNKNOWN, T_CONTROL, T_USER, T_UNUSED, T_BYTE = 1, 2, 3, 4, 5, 6

-- ── Unicode: llama.cpp's flags, from the generated table ─────────────────────────────────────────────────────────
local U, STARTS, FLAGS, NSTARTS
local ASCII_FLAGS, WS = {}, {}
local NUMBER, LETTER, WHITESPACE, UNDEFINED
local function unicode()
    if U then return end
    U = require("luamemo.nn.bpe_unicode")
    STARTS, FLAGS, NSTARTS = U.STARTS, U.FLAGS, #U.STARTS
    NUMBER, LETTER, WHITESPACE, UNDEFINED = U.NUMBER, U.LETTER, U.WHITESPACE, U.UNDEFINED
    for _, cp in ipairs(U.WHITE_SPACE) do WS[cp] = true end
end

-- The flags of a code point (category flag, plus WHITESPACE): llama.cpp's unicode_cpt_flags_from_cpt.
local function flags_of(cp)
    if cp < 128 then
        local f = ASCII_FLAGS[cp]
        if f then return f end
    end
    local f
    if cp > 0x10FFFF then
        f = UNDEFINED
    else
        local lo, hi = 1, NSTARTS            -- the last run starting at or before cp
        while lo < hi do
            local mid = math.floor((lo + hi + 1) / 2)
            if STARTS[mid] <= cp then lo = mid else hi = mid - 1 end
        end
        f = FLAGS[lo]
    end
    if WS[cp] then f = bor(f, WHITESPACE) end
    if cp < 128 then ASCII_FLAGS[cp] = f end
    return f
end
M._flags = function(cp) unicode(); return flags_of(cp) end

-- ── UTF-8, as llama.cpp reads and writes it ─────────────────────────────────────────────────────────────────────
-- unicode_cpts_from_utf8: a lead byte without its continuation bytes, an overlong form or a code point above
-- U+10FFFF is U+FFFD, and reading goes on at the next byte. Surrogates encoded in three bytes are accepted.
local function cont(s, i) local b = byte(s, i); return b and band(b, 0xC0) == 0x80 and band(b, 0x3F) end

local function decode(s, cps)
    local n, i, len = 0, 1, #s
    while i <= len do
        local c = byte(s, i)
        local cp, w
        if c < 0x80 then
            cp, w = c, 1
        elseif c >= 0xC0 and c < 0xE0 then
            local b1 = cont(s, i + 1)
            if b1 then
                local v = band(c, 0x1F) * 64 + b1
                if v >= 0x80 then cp, w = v, 2 end
            end
        elseif c >= 0xE0 and c < 0xF0 then
            local b1, b2 = cont(s, i + 1), cont(s, i + 2)
            if b1 and b2 then
                local v = band(c, 0x0F) * 4096 + b1 * 64 + b2
                if v >= 0x800 then cp, w = v, 3 end
            end
        elseif c >= 0xF0 and c < 0xF8 then
            local b1, b2, b3 = cont(s, i + 1), cont(s, i + 2), cont(s, i + 3)
            if b1 and b2 and b3 then
                local v = band(c, 0x07) * 262144 + b1 * 4096 + b2 * 64 + b3
                if v >= 0x10000 and v <= 0x10FFFF then cp, w = v, 4 end
            end
        end
        if not cp then cp, w = 0xFFFD, 1 end
        n = n + 1
        cps[n] = cp
        i = i + w
    end
    return n
end

-- GPT-2's bytes_to_unicode: each byte → a printable code point's UTF-8, and back.
local BYTE_ENC, BYTE_DEC = {}, {}
do
    local n = 0
    for b = 0, 255 do
        local cp
        if (b >= 0x21 and b <= 0x7E) or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF) then
            cp = b
        else
            cp = 256 + n
            n = n + 1
        end
        BYTE_ENC[b] = utf8(cp)
        BYTE_DEC[cp] = char(b)
    end
end

-- A string's bytes as GPT-2's symbols (what llama.cpp's pre-tokenizer hands to BPE): tests and the fixture generator.
function M._byte_symbols(s)
    local b = {}
    for j = 1, #s do b[j] = BYTE_ENC[byte(s, j)] end
    return concat(b)
end

-- ── the pre-tokenizers ──────────────────────────────────────────────────────────────────────────────────────────
-- What every one of llama.cpp's hand-written matchers reads and writes, over cps[ini .. fin-1] → F(p), the flags of the
-- code point at p; C(p), the code point; add(e), which ends a piece before e. Beyond the ends a code point is "out of
-- range" (no flags, −1), which is what makes \s+(?!\S) give back a piece's last space. Pieces are start, stop pairs
-- (stop exclusive) appended to out.
local function matcher(cps, ini, fin, out)
    local prev, no = ini, #out
    return function(p) if p >= ini and p < fin then return flags_of(cps[p]) end return 0 end,
        function(p) if p >= ini and p < fin then return cps[p] end return -1 end,
        function(e)
            if e > prev then
                out[no + 1], out[no + 2] = prev, e
                no = no + 2
            end
            prev = e
        end
end

-- 's 't 're 've 'm 'll 'd at pos, C(p) being the code point at p (−1 beyond the ends) → where it ends | nil: none there
local function contraction(C, pos)
    if C(pos) ~= 39 then return end
    local a, b = C(pos + 1), C(pos + 2)
    if a == 115 or a == 116 or a == 109 or a == 100 then return pos + 2 end
    if (a == 114 or a == 118) and b == 101 or a == 108 and b == 108 then return pos + 3 end
end

-- GPT-2's pattern, exactly as unicode_regex_split_custom_gpt2 matches it.
local function split_gpt2(cps, ini, fin, out)
    local F, C, add = matcher(cps, ini, fin, out)
    local pos = ini
    while pos < fin do
        local cpt = cps[pos]
        local stop = contraction(C, pos)
        if stop then
            pos = stop; add(pos)
        else
            local f2 = (cpt == 32) and F(pos + 1) or F(pos)
            if band(f2, LETTER) ~= 0 then                                          --  ?\p{L}+
                if cpt == 32 then pos = pos + 1 end
                while band(f2, LETTER) ~= 0 do pos = pos + 1; f2 = F(pos) end
                add(pos)
            elseif band(f2, NUMBER) ~= 0 then                                      --  ?\p{N}+
                if cpt == 32 then pos = pos + 1 end
                while band(f2, NUMBER) ~= 0 do pos = pos + 1; f2 = F(pos) end
                add(pos)
            elseif band(f2, WHITESPACE + LETTER + NUMBER) == 0 and f2 ~= 0 then    --  ?[^\s\p{L}\p{N}]+
                if cpt == 32 then pos = pos + 1 end
                while band(f2, WHITESPACE + LETTER + NUMBER) == 0 and f2 ~= 0 do pos = pos + 1; f2 = F(pos) end
                add(pos)
            else
                local nws = 0
                while band(F(pos + nws), WHITESPACE) ~= 0 do nws = nws + 1 end
                if nws > 1 and C(pos + nws) ~= -1 then                             -- \s+(?!\S)
                    pos = pos + nws - 1
                elseif nws > 0 then                                                -- \s+
                    pos = pos + nws
                else
                    pos = pos + 1
                end
                add(pos)
            end
        end
    end
end

-- \p{N} on llama.cpp's collapsed text: an ASCII digit, or a non-ASCII code point of category N. (llama.cpp collapses
-- White_Space first, but no number is White_Space: test_nn_bpe checks the table for that.)
local function is_pn(cp)
    if cp < 128 then return cp >= 48 and cp <= 57 end
    return band(flags_of(cp), NUMBER) ~= 0
end

-- By the name a file gives its pre-tokenizer: a function of the text's n code points that appends its pieces to out.
local PRE = {}
-- smollm: \p{N} isolated (the pieces between kept as pieces), then GPT-2's pattern inside each piece.
function PRE.smollm(cps, n, out)
    local seg = 1
    for p = 1, n do
        if is_pn(cps[p]) then
            if p > seg then split_gpt2(cps, seg, p, out) end
            split_gpt2(cps, p, p + 1, out)
            seg = p + 1
        end
    end
    if n + 1 > seg then split_gpt2(cps, seg, n + 1, out) end
end

-- qwen35 (Qwen3.5's), exactly as unicode_regex_split_custom_qwen35 matches it, M being the accent marks.
function PRE.qwen35(cps, n, out)
    local fin = n + 1
    local F, C, add = matcher(cps, 1, fin, out)
    -- (llama.cpp lower-cases what follows an apostrophe with Unicode's table: only A–Z become one of these letters)
    local function lower(p) local cp = C(p); return cp >= 65 and cp <= 90 and cp + 32 or cp end
    local WORD = LETTER + U.ACCENT_MARK
    local SPACED = WORD + NUMBER + WHITESPACE
    local pos = 1
    while pos < fin do
        local cpt, f = cps[pos], F(pos)
        local stop = contraction(lower, pos)                                       -- (where the piece found ends)
        if not stop and cpt ~= 13 and cpt ~= 10 and band(f, NUMBER) == 0
            and (band(f, WORD) ~= 0 or band(F(pos + 1), WORD) ~= 0) then           -- [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            stop = pos + 1
            while band(F(stop), WORD) ~= 0 do stop = stop + 1 end
        end
        if not stop and band(f, NUMBER) ~= 0 then stop = pos + 1 end               -- \p{N}
        if not stop then                                                           --  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            local at = cpt == 32 and pos + 1 or pos
            if band(F(at), SPACED) == 0 then
                while F(at) ~= 0 and band(F(at), SPACED) == 0 do at = at + 1 end
                while C(at) == 13 or C(at) == 10 do at = at + 1 end
                stop = at
            end
        end
        if not stop then
            local past, line = pos, nil                                            -- (line: past its last \r or \n)
            while band(F(past), WHITESPACE) ~= 0 do
                if C(past) == 13 or C(past) == 10 then line = past + 1 end
                past = past + 1
            end
            if line then stop = line                                               -- \s*[\r\n]+
            elseif past - pos > 1 and past < fin then stop = past - 1              -- \s+(?!\S)
            else stop = past end                                                   -- \s+
        end
        add(stop)
        pos = stop
    end
end

-- The pieces pre-tokenizer `pre` cuts a text into, as strings.
local function pieces(pre, text)
    local cps, spans, out = {}, {}, {}
    local n = decode(text, cps)
    PRE[pre](cps, n, spans)
    for k = 1, #spans, 2 do
        local b = {}
        for p = spans[k], spans[k + 1] - 1 do b[#b + 1] = utf8(cps[p]) end
        out[#out + 1] = concat(b)
    end
    return out
end
M._PRE = PRE                                                                       -- (for the tests: each has llama.cpp's answers)
function M._pieces(pre, text) unicode(); return pieces(pre, text) end              -- (tests and the dev check)

-- ── BPE merges over one piece ──────────────────────────────────────────────────────────────────────────────────
local Tok = {}
Tok.__index = Tok

local function joined(_, a, b) return a .. b end

-- The ids of one byte-encoded piece, `syms` its symbols (one per byte, GPT-2-encoded).
function Tok:_merge(syms, ns, out, no)
    local vocab = self._vocab
    for i = 1, common.merge(syms, ns, self._rank_of, joined) do
        local s = syms[i]
        local id = vocab[s]
        if id then
            no = no + 1; out[no] = id
        else
            for k = 1, #s do                          -- each byte of the part, as a one-byte token, if one exists
                local b = vocab[sub(s, k, k)]
                if b then no = no + 1; out[no] = b end
            end
        end
    end
    return no
end

-- The merge table: each merge string → its rank (its index from 0), the first listing of a string keeping its rank.
-- llama.cpp splits a merge at the first space after its first byte into the pair (left, right) — none: the pair
-- ("", "") — and looks a pair up by its two parts. Here the pair of symbols a, b is looked up as the string a .. " " ..
-- b, which is the same thing: a symbol is a run of GPT-2's byte symbols (BYTE_ENC), none of which holds a 0x20 byte,
-- so a is not empty and has no space, the first space after its first byte is the one put after it, and the merge that
-- splits into (a, b) is exactly a .. " " .. b. Merges no such pair can be — a part with a space, a merge with no space,
-- ("", "") — are never looked up, as in llama.cpp. Keyed this way the table is one insert per merge, with no strings
-- made and no table per left part: built in a few ms, not ~20 (plan 7.8).
function Tok:_tables()
    if self._rank_of then return end
    local ranks = {}
    for i, m in ipairs(self._merges) do
        if ranks[m] == nil then ranks[m] = i - 1 end
    end
    self._rank_of = function(a, b) return ranks[a .. " " .. b] end
    self._cache, self._ncache = {}, 0
end

-- The ids of one raw-text fragment.
function Tok:_text(text, out, no)
    local cache = self._cache
    for _, piece in ipairs(pieces(self.pre, text)) do
        local ids = cache[piece]
        if not ids then
            local syms = {}
            for j = 1, #piece do syms[j] = BYTE_ENC[byte(piece, j)] end
            ids = {}
            local cnt = self:_merge(syms, #piece, ids, 0)
            ids.n = cnt
            if self._ncache >= M.CACHE_WORDS then
                cache = {}
                self._cache, self._ncache = cache, 0
            end
            cache[piece] = ids
            self._ncache = self._ncache + 1
        end
        for j = 1, ids.n do no = no + 1; out[no] = ids[j] end
    end
    return no
end

function Tok:encode(text, opts)
    if type(text) ~= "string" then error("bpe: encode takes a string", 2) end
    opts = opts or {}
    local add_special = opts.add_special ~= false
    local parse_special = opts.parse_special == true
    self:_tables()
    -- 1. the special tokens
    local frags = common.fragments(text, parse_special and self._specials or self._user_specials)
    -- 2–5.
    local out, no = {}, 0
    if add_special and self.add_bos then no = no + 1; out[no] = self.bos end
    for _, f in ipairs(frags) do
        if type(f) == "number" then no = no + 1; out[no] = f else no = self:_text(f, out, no) end
    end
    if add_special and self.add_eos then no = no + 1; out[no] = self.eos end
    return out
end

function Tok:text(id)
    return self._tokens[id + 1]
end

-- The id of the token the file writes as `text` → id | nil (the whole token, as Tok:text gives it back).
function Tok:id(text)
    return self._vocab[text]
end

-- Is the token a control token (type 3: a marker such as <|im_end|>, written as one only when specials are parsed)?
function Tok:is_control(id)
    return self._types[id + 1] == T_CONTROL
end

-- llama.cpp's token_to_piece for a BPE vocabulary.
function Tok:piece(id, special)
    local t = self._tokens[id + 1]
    if not t then return nil end
    local ty = self._types[id + 1]
    if ty == T_UNKNOWN or ty == T_CONTROL then return special and t or "" end
    if ty == T_USER then return t end
    if ty == T_NORMAL then
        local cps, b = {}, {}
        local n = decode(t, cps)
        for k = 1, n do
            local d = BYTE_DEC[cps[k]]
            if d then
                b[#b + 1] = d
            else
                local u = utf8(cps[k])
                b[#b + 1] = "[UNK_BYTE_0x" .. u:gsub(".", function(c) return ("%02x"):format(byte(c)) end) .. t .. "]"
            end
        end
        return concat(b)
    end
    if ty == T_BYTE then
        local cps = {}
        local n = decode(t, cps)
        return (n == 1 and BYTE_DEC[cps[1]]) or ""
    end
    return ""
end

-- ── loading ────────────────────────────────────────────────────────────────────────────────────────────────────
local function load(g)
    local model = g:get("tokenizer.ggml.model")
    if model ~= "gpt2" then
        return nil, ("not a byte-level BPE vocabulary (tokenizer.ggml.model is %s)"):format(tostring(model))
    end
    local pre = g:get("tokenizer.ggml.pre")
    if type(pre) ~= "string" or not PRE[pre] then
        return nil, ("pre-tokenizer %s is not supported (supported: %s)"):format(tostring(pre), util.names(PRE))
    end

    local file_tokens, types = g:vocabulary()
    if not file_tokens then return nil, types end
    local n = #file_tokens
    -- the tokenizer's own list (the file's is shared: luamemo.nn.gguf), and token → id built with it, once
    local tokens, vocab = {}, {}
    for i = 1, n do
        local t = file_tokens[i]
        if t == "" then t = "[EMPTY_" .. (i - 1) .. "]" end     -- llama.cpp's name for it
        if #t > M.MAX_TOKEN_TEXT then
            return nil, ("token %d is %d bytes of text (at most %d)"):format(i - 1, #t, M.MAX_TOKEN_TEXT)
        end
        if vocab[t] then return nil, ("token %d repeats token %d"):format(i - 1, vocab[t]) end
        tokens[i], vocab[t] = t, i - 1
    end
    if not types then
        types = {}
        for i = 1, n do types[i] = T_NORMAL end
    end

    local merges, mk = g:array("tokenizer.ggml.merges")
    if not merges then return nil, "no merges (tokenizer.ggml.merges)" end
    if mk ~= "string" then return nil, "tokenizer.ggml.merges is not an array of strings" end

    -- special ids: the file's, else llama.cpp's defaults for "gpt2" (11), which hold only inside the vocabulary
    local function id_key(key, default)
        local v, why = g:token_id(key, n)
        if v == false then return nil, why end
        if v == nil and default and default < n then return default end
        return v
    end
    local bos, e1 = id_key("tokenizer.ggml.bos_token_id", 11)
    if e1 then return nil, e1 end
    local eos, e2 = id_key("tokenizer.ggml.eos_token_id", 11)
    if e2 then return nil, e2 end
    local function flag(key)
        local v = g:get(key)
        if v == nil then return false end
        if type(v) ~= "boolean" then return nil, key .. " is not a bool" end
        return v
    end
    local add_bos, e3 = flag("tokenizer.ggml.add_bos_token")
    if add_bos == nil then return nil, e3 end
    local add_eos, e4 = flag("tokenizer.ggml.add_eos_token")
    if add_eos == nil then return nil, e4 end
    if add_bos and not bos then return nil, "add_bos_token is set but there is no BOS token" end
    if add_eos and not eos then return nil, "add_eos_token is set but there is no EOS token" end

    -- the special tokens, longest first (llama.cpp sorts by length only; equal lengths here go by id), and those of them
    -- that are matched in any text
    local specials, user = {}, {}
    for i = 1, n do
        local ty = types[i]
        if ty == T_UNKNOWN or ty == T_CONTROL or ty == T_USER then
            specials[#specials + 1] = { id = i - 1, text = tokens[i] }
        end
    end
    table.sort(specials, function(a, b)
        if #a.text ~= #b.text then return #a.text > #b.text end
        return a.id < b.id
    end)
    for _, sp in ipairs(specials) do
        if types[sp.id + 1] == T_USER then user[#user + 1] = sp end
    end

    return setmetatable({
        n_vocab = n, bos = bos, eos = eos, add_bos = add_bos, add_eos = add_eos, pre = pre,
        _tokens = tokens, _vocab = vocab, _types = types, _merges = merges, _specials = specials, _user_specials = user,
    }, Tok)
end

function M.from_gguf(g)
    unicode()
    local tok, why = load(g)
    if not tok then return nil, "bpe: " .. why end
    return tok
end

M._T = { NORMAL = T_NORMAL, UNKNOWN = T_UNKNOWN, CONTROL = T_CONTROL, USER = T_USER, UNUSED = T_UNUSED, BYTE = T_BYTE }

return M
