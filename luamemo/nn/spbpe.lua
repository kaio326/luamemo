-- luamemo.nn.spbpe — SentencePiece-style BPE in pure Lua (plan 8.7a): over characters, a space written ▁, a character
-- that is no token written as its bytes' tokens <0x00> … <0xFF>. Gemma 4's tokenizer, id for id what Hugging Face's
-- `tokenizers` gives with Google's own tokenizer.json (named in eval/nn/gen_spbpe_fixture.lua). llama.cpp gives the same
-- but for two things: it reads seven of Gemma 4's special tokens in any text, and half a surrogate pair as a character.
--
--   local tok, err = spbpe.from_safetensors(w)   → a tokenizer | nil, why   (w: an open luamemo.nn.safetensors file that
--                                                  holds one; the tokenizer reads from it: w:close() ends its use too)
--   tok:encode, tok:piece, tok:text, tok:id, tok:is_control, tok.n_vocab, tok.bos
--                                                  as luamemo.nn.bpe's: the own engine takes either tokenizer
--   tok.ends                                     → { [id] = true }: the tokens the model's own files name as the end of
--                                                  an answer, as generate.run's opts.stops takes them
--
-- The steps:
--   1. With parse_special, the special tokens written in the text are cut out; without it they are text like any other.
--      Each runs from a `<` to the next `>` with no space between (another is refused), so no two can overlap: whichever
--      is looked for first, the same ones are found. And chat.wrap can defang each of them in a text.
--   2. A byte that is not part of valid UTF-8 is read as U+FFFD, a space as ▁. (A ▁ in the text is the same token, and
--      reads back as a space.)
--   3. Each character is its token, or its bytes' tokens; then the pair of neighbours whose merge has the lowest rank
--      is merged first, the leftmost on a tie, until no two may merge. The text is not split into words first: what
--      stands between two special tokens is merged as one piece, however long.
--   4. With add_special (the default) the file's BOS comes first, when it names one.
--
-- The tables are read where the file is mapped: Gemma 4's 262,144 tokens and 514,906 merges are 11 MB of the file, and
-- would be 55 MB as Lua tables. Only the tokens that are looked up by their text are copied — the single characters, the
-- bytes and the special tokens: 1.6 MB. In the file (written by eval/nn/spbpe_write.lua):
--   metadata "tokenizer"        JSON: { "format": "spbpe 1", "special": [ids], "ends": [ids], "bos": id (or left out) }
--   tokenizer.text  U8  [bytes]   the tokens' texts, one after the other in id order
--   tokenizer.at    U32 [n + 1]   where each token's text starts; the last is the end
--   tokenizer.left  U32 [n + 1]   where the merges that have a token as their left part start; the last is the end
--   tokenizer.right U32 [m]       the merges' right parts, ascending within one left part
--   tokenizer.rank  U32 [m]       the merges' ranks, 0 to m - 1
--   tokenizer.into  U32 [m]       the token each merge makes, by rank
-- A file is data: tables of another type or length, a text that is empty or longer than MAX_TOKEN_TEXT bytes, lists that
-- hold anything but token ids, a special token of another form, a byte without its token and two tokens that are the same
-- character, byte or special token give nil and a reason. (Two longer tokens with the same text are not looked for: the
-- merges name the one they make by its id.) The merges' numbers are checked each time they are used, as a file can change
-- after it was opened: one that points outside its table is an error.

local ffi = require("luamemo.native.loader").ffi
local common = require("luamemo.nn.bpe_common")
local json = require("luamemo.json")
local util = require("luamemo.util")

local M = {}

M.FORMAT = "spbpe 1"
M.MAX_TOKEN_TEXT = 512          -- bytes, so an answer's size is bounded by its number of tokens (Gemma 4's longest: 93)
M.SPACE = "\226\150\129"        -- ▁, U+2581: a space as the vocabulary writes it
M.SPECIAL = "^<[^<>%s]+>$"      -- what a special token must look like (step 1)

local SPACE = M.SPACE
local CHARACTER = "[%z\1-\127\194-\244][\128-\191]*"      -- (of text that is valid UTF-8)
-- the tables above: name, dtype, the table it must be as long as
local COLUMNS = { { "at", "U32" }, { "text", "U8" }, { "left", "U32", "at" }, { "right", "U32" },
                  { "rank", "U32", "right" }, { "into", "U32", "right" } }

local function broken(name) error("spbpe: the file's tokenizer is broken: tokenizer." .. name, 0) end

local Tok = {}
Tok.__index = Tok

-- Every reading of the tables asks this first: those of a closed file are gone, and a read there would end the process.
function Tok:_check()
    if not self._w:tensor("tokenizer.text") then error("spbpe: the tokenizer's file is closed", 3) end
end

function Tok:encode(text, opts)
    if type(text) ~= "string" then error("spbpe: encode takes a string", 2) end
    self:_check()
    opts = opts or {}
    local out, no = {}, 0
    if self.bos and opts.add_special ~= false then no = 1; out[1] = self.bos end
    local ids, bytes = self._ids, self._bytes
    for _, f in ipairs(common.fragments(util.fix_utf8(text), opts.parse_special == true and self._specials or {})) do
        if type(f) == "number" then
            no = no + 1; out[no] = f
        else
            local syms, n = {}, 0
            for c in f:gsub(" ", SPACE):gmatch(CHARACTER) do
                local id = ids[c]
                if id then
                    n = n + 1; syms[n] = id
                else
                    for i = 1, #c do n = n + 1; syms[n] = bytes[c:byte(i)] end
                end
            end
            n = common.merge(syms, n, self._rank_of, self._join)
            for i = 1, n do out[no + i] = syms[i] end
            no = no + n
        end
    end
    return out
end

--- The token as the file writes it | nil (no such id).
function Tok:text(id)
    if type(id) ~= "number" or id < 0 or id >= self.n_vocab or id ~= math.floor(id) then return nil end
    self:_check()
    local col = self._col
    local a, b = col.at[id], col.at[id + 1]
    if a > b or b > col.size then broken("at") end
    return ffi.string(col.text + a, b - a)
end

--- The id of the token the file writes as `text` | nil. (Looked for through the whole vocabulary: for a few markers.)
function Tok:id(text)
    self:_check()
    local at = self._col.at
    for id = 0, self.n_vocab - 1 do
        if at[id + 1] - at[id] == #text and self:text(id) == text then return id end
    end
end

--- Is it one of the special tokens (written as one only with parse_special)?
function Tok:is_control(id) return self._control[id] == true end

--- The bytes a token stands for; "" for a special token unless `special`. nil: no such id.
function Tok:piece(id, special)
    self:_check()
    local t = self:text(id)
    if not t then return nil end
    if self._control[id] then return special and t or "" end
    return self._byte_of[id] or (t:gsub(SPACE, " "))
end

-- A JSON value as a list of different token ids → { [id] = true } | nil. (dkjson's null is a table.)
local function id_set(v, n)
    if type(v) ~= "table" or v == json.null then return nil end
    local set = {}
    for k, id in pairs(v) do
        if type(k) ~= "number" or type(id) ~= "number" or id < 0 or id >= n or id ~= math.floor(id) or set[id] then
            return nil
        end
        set[id] = true
    end
    return set
end

-- The file's tables: a typed pointer for each of COLUMNS by its name, n (tokens), m (merges), size (bytes of texts)
-- | nil, why
local function columns(w)
    local col, len = {}, {}
    for _, c in ipairs(COLUMNS) do
        local name, dtype, as = c[1], c[2], c[3]
        local t, why = w:tensor("tokenizer." .. name)
        if not t then return nil, why end
        if t.dtype ~= dtype or #t.shape ~= 1 or as and t.numel ~= len[as] then
            return nil, ("tokenizer.%s is %s [%s], not %s [%s]"):format(name, t.dtype, table.concat(t.shape, ", "), dtype,
                as and len[as] or "a length")
        end
        col[name], len[name] = ffi.cast(dtype == "U8" and "const uint8_t *" or "const uint32_t *", t.ptr), t.numel
    end
    col.n, col.m, col.size = len.at - 1, len.right, len.text
    if col.n < 1 then return nil, "the vocabulary is empty" end
    return col
end

-- One pass over the texts, for the tokens that are looked up by theirs → { ids: [text] = id · bytes: [byte] = id ·
-- byte_of: [id] = the byte · specials: { { id, text }, … } } | nil, why
local function vocabulary(col, control)
    local at, text = col.at, col.text
    local ids, bytes, byte_of, specials, found = {}, {}, {}, {}, 0
    for id = 0, col.n - 1 do
        local a, b = at[id], at[id + 1]
        if a >= b or b > col.size or b - a > M.MAX_TOKEN_TEXT then
            return nil, ("token %d's text is not 1 to %d bytes of tokenizer.text"):format(id, M.MAX_TOKEN_TEXT)
        end
        local c, l = text[a], b - a
        local character = l == (c < 0x80 and 1 or c < 0xE0 and 2 or c < 0xF0 and 3 or 4)
        if character or control[id] or l == 6 and c == 0x3C then          -- (the last: perhaps a byte's, <0x..>)
            local t = ffi.string(text + a, l)
            if ids[t] then return nil, ("token %d repeats token %d"):format(id, ids[t]) end
            ids[t] = id
            local byte = l == 6 and tonumber(t:match("^<0x([0-9A-F][0-9A-F])>$") or "", 16)
            if control[id] then
                if not t:find(M.SPECIAL) then
                    return nil, ("its special token %d is not of the form <…>, with no space"):format(id)
                end
                specials[#specials + 1] = { id = id, text = t }
            elseif byte then
                bytes[byte], byte_of[id], found = id, string.char(byte), found + 1
            end
        end
    end
    if found ~= 256 then return nil, ("%d of the 256 bytes' tokens <0x00> … <0xFF> are in the vocabulary"):format(found) end
    return { ids = ids, bytes = bytes, byte_of = byte_of, specials = specials }
end

-- What bpe_common.merge asks for: the rank of the merge of the tokens l and r (a binary search among the merges with l
-- on the left) | nil, and the token that the merge of a rank makes.
local function merge_lookups(col)
    local left, right, rank, into, n, m = col.left, col.right, col.rank, col.into, col.n, col.m
    local function rank_of(l, r)
        local lo, hi = left[l], left[l + 1]
        if hi > m then broken("left") end
        while lo < hi do
            local k = math.floor((lo + hi) / 2)
            local v = right[k]
            if v == r then
                local x = rank[k]
                if x >= m then broken("rank") end
                return x
            elseif v < r then lo = k + 1
            else hi = k end
        end
    end
    local function join(x)
        local id = into[x]
        if id >= n then broken("into") end
        return id
    end
    return rank_of, join
end

function M.from_safetensors(w)
    local function refuse(why) return nil, "spbpe: " .. why end
    if not w.metadata.tokenizer then return refuse("the file holds no tokenizer") end
    local head = json.decode(w.metadata.tokenizer)
    if type(head) ~= "table" or head.format ~= M.FORMAT then return refuse("its tokenizer is not in the format " .. M.FORMAT) end
    local col, no_col = columns(w)
    if not col then return refuse(no_col) end
    local control, ends = id_set(head.special, col.n), id_set(head.ends, col.n)
    if not control or not ends then return refuse("its special tokens or its ends are not a list of token ids") end
    if head.bos ~= nil and not id_set({ head.bos }, col.n) then return refuse("its bos is not a token id") end
    local voc, no_voc = vocabulary(col, control)
    if not voc then return refuse(no_voc) end
    local rank_of, join = merge_lookups(col)
    return setmetatable({ n_vocab = col.n, bos = head.bos, ends = ends, _w = w, _col = col, _control = control,
        _ids = voc.ids, _bytes = voc.bytes, _byte_of = voc.byte_of, _specials = voc.specials,
        _rank_of = rank_of, _join = join }, Tok)
end

return M
