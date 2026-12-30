-- luamemo.json — the one JSON reader and writer: plain Lua, written for LuaJIT, the same on every machine.
--
--   json.decode(text)            → the value | nil, why. Never raises.
--   json.encode(value[, sorted]) → the text (nil: null). Raises on what JSON cannot say. sorted: every object's fields in
--                                  the order of their names, so equal values give equal texts; else in no fixed order.
--   json.null                    what a null is read as and written from: not a table, equal only to itself. A field of
--                                it is nil, so a check for a missing field also finds a null in the place of its object
--   json.empty_array             is written [] (a bare empty table is {})
--   json.list(t)                 → t, or json.empty_array for an empty table
--
-- Reading is strict (RFC 8259): one value and nothing after it, no comments, no byte order mark, no comma too many or too
-- few, no NaN, Infinity or hexadecimal numbers. So a text that was damaged is refused, never read in part. Three things are
-- not as the RFC has them: line breaks, tabs and other control characters may stand in a string as they are, for models
-- write them so (a NUL may not); a number too large for a double is refused; and so is an escape that is half of a
-- surrogate pair. Bytes that are not UTF-8 are given as they are, and of two fields with one name the last counts. At most
-- MAX_DEPTH lists and objects may stand in one another.
--
-- A list keeps being one: every table read from a [ ] has the metatable of json.empty_array, so an empty list is written
-- [] again. A table without it is a list when its keys are whole numbers from 1 on. Its gaps are written as null; but when
-- its last place is past 10 and more than half of the places are gaps, it is written as an object. Whole numbers are
-- written with all their digits up to 2^53, others with 14.
--
-- How it is fast: the text is read as bytes through the FFI, which LuaJIT compiles (string.find with a pattern it does
-- not), a number is worked out from its digits without a string for them, and what is written goes into one buffer.

local ffi, bit = require("luamemo.native.loader").ffi, require("bit")
local cast, copy, fstr, sub = ffi.cast, ffi.copy, ffi.string, string.sub
local band, rshift = bit.band, bit.rshift
local BYTES = ffi.typeof("const uint8_t *")

local M = { MAX_DEPTH = 1000 }

local null = newproxy(true)
getmetatable(null).__tostring = function() return "null" end
getmetatable(null).__index = function() return nil end
M.null = null

local LIST = {}                                 -- the metatable of a list
M.empty_array = setmetatable({}, LIST)

--- A list for an answer: an empty one is written [] (a bare empty table {}).
function M.list(t)
    if type(t) == "table" and next(t) == nil then return M.empty_array end
    return t
end

-- JSON's own characters, as bytes.
local QUOTE, BACKSLASH, COMMA, COLON = ('"\\,:'):byte(1, -1)
local OPEN_OBJECT, CLOSE_OBJECT, OPEN_LIST, CLOSE_LIST = ("{}[]"):byte(1, -1)
local MINUS, PLUS, POINT, ZERO, NINE = ("-+.09"):byte(1, -1)
local SPACE, TAB, LINE_FEED, RETURN = (" \t\n\r"):byte(1, -1)
local LOWER_E, UPPER_E, LOWER_U, LOWER_T, LOWER_F, LOWER_N = ("eEutfn"):byte(1, -1)

-- The escapes of one letter, read and written. (A \/ is read too, and a / written as it is.)
local LETTERS = { ['"'] = '"', ["\\"] = "\\", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }

-- ── The buffer ───────────────────────────────────────────────────────────────────────────────────────────────────────
-- Holds the text being written, and a string with escapes while it is read. Nothing else runs meanwhile, so there is one.
local SMALL, KEEP = 2 ^ 16, 2 ^ 22
local buf, cap = ffi.new("uint8_t[?]", SMALL), SMALL

-- Room for `size` bytes, the first `used` kept.
local function room(size, used)
    if size <= cap then return end
    local c = cap
    while c < size do c = c * 2 end
    local b = ffi.new("uint8_t[?]", c)
    copy(b, buf, used)
    buf, cap = b, c
end

-- The first n bytes as a string. (A buffer that one large text made large is not kept.)
local function taken(n)
    local s = fstr(buf, n)
    if cap > KEEP then buf, cap = ffi.new("uint8_t[?]", SMALL), SMALL end
    return s
end

-- ── Reading ──────────────────────────────────────────────────────────────────────────────────────────────────────────
-- b: the text's bytes, s: the text (which keeps them alive), p: a place in b, from 0. The byte after the last is 0, which
-- fits nowhere, so no place needs a check against the length.

local STOPS = ffi.new("uint8_t[256]")           -- 1: a string cannot go on over this byte as it is
STOPS[0], STOPS[QUOTE], STOPS[BACKSLASH] = 1, 1, 1
local ESCAPED = ffi.new("uint8_t[256]")         -- what the letter after a `\` stands for, 0: nothing
for letter, char in pairs(LETTERS) do ESCAPED[letter:byte()] = char:byte() end
ESCAPED[("/"):byte()] = ("/"):byte()
local HEX = ffi.new("int8_t[256]")              -- a hexadecimal digit's value, -1: none
for c = 0, 255 do HEX[c] = tonumber(string.char(c):match("%x") or "-1", 16) end
local TENS = ffi.new("double[23]")              -- the powers of ten that a double holds exactly
for i = 0, 22 do TENS[i] = tonumber("1e" .. i) end

local function fail(p, why) error({ at = p + 1, why = why }, 0) end

local function skip(b, p)
    while true do
        local c = b[p]
        if c ~= SPACE and c ~= LINE_FEED and c ~= RETURN and c ~= TAB then return p end
        p = p + 1
    end
end

-- The four digits of a \u at p.
local function hex4(b, p)
    local v = 0
    for i = p, p + 3 do
        local d = HEX[b[i]]
        if d < 0 then fail(p, "a \\u without four digits") end
        v = v * 16 + d
    end
    return v
end

-- Put the character v into the buffer at o, as UTF-8 → the place after it. (Not util.utf8_char: a string made for each
-- escape took 1.7 times as long over a text full of them.)
local function put_char(o, v)
    if v < 0x80 then
        buf[o] = v
        return o + 1
    end
    if v < 0x800 then
        buf[o], buf[o + 1] = 0xC0 + rshift(v, 6), 0x80 + band(v, 63)
        return o + 2
    end
    if v < 0x10000 then
        buf[o], buf[o + 1], buf[o + 2] = 0xE0 + rshift(v, 12), 0x80 + band(rshift(v, 6), 63), 0x80 + band(v, 63)
        return o + 3
    end
    buf[o], buf[o + 1] = 0xF0 + rshift(v, 18), 0x80 + band(rshift(v, 12), 63)
    buf[o + 2], buf[o + 3] = 0x80 + band(rshift(v, 6), 63), 0x80 + band(v, 63)
    return o + 4
end

-- A string with something in it that is not taken as it is, first at q; from p on. → the string, the place after its `"`.
local function read_escaped(b, s, p, q)
    local o = 0
    while true do
        room(o + (q - p) + 4, o)                -- (4: the longest character)
        copy(buf + o, b + p, q - p)
        o = o + (q - p)
        local c = b[q]
        if c == QUOTE then return taken(o), q + 1 end
        if c == 0 then fail(q, q >= #s and "the text ends inside a string" or "a NUL in a string") end
        local letter = b[q + 1]                 -- (c is a `\`)
        if letter == LOWER_U then
            local v = hex4(b, q + 2)
            p = q + 6
            if v >= 0xD800 and v <= 0xDFFF then
                local low = v <= 0xDBFF and b[p] == BACKSLASH and b[p + 1] == LOWER_U and hex4(b, p + 2) or 0
                if low < 0xDC00 or low > 0xDFFF then fail(q, "half of a surrogate pair") end
                v = 0x10000 + (v - 0xD800) * 1024 + low - 0xDC00
                p = p + 6
            end
            o = put_char(o, v)
        else
            local v = ESCAPED[letter]
            if v == 0 then fail(q, "a \\ that starts no escape") end
            buf[o] = v
            o, p = o + 1, q + 2
        end
        q = p
        while STOPS[b[q]] == 0 do q = q + 1 end
    end
end

-- The string whose first byte is at p.
local function read_string(b, s, p)
    local q = p
    while STOPS[b[q]] == 0 do q = q + 1 end
    if b[q] == QUOTE then return sub(s, p + 1, q), q + 1 end
    return read_escaped(b, s, p, q)
end

local function digit(c) return c >= ZERO and c <= NINE end

-- (On arm64 LuaJIT keeps whole numbers as integers, which have no -0: before 2026, -v of a 0 and the constant -0.0 were 0.)
local MINUS_ZERO = -1 / math.huge
local function negative(v) return v == 0 and MINUS_ZERO or -v end

local function read_number(b, s, p)
    local from, minus = p, b[p] == MINUS
    if minus then p = p + 1 end
    local first, c = p, b[p]
    if not digit(c) then fail(from, "no number") end
    local m, digits = 0, 0                      -- the digits as one whole number, and how many from the first that is not 0
    if c == ZERO then
        p = p + 1; c = b[p]
        if digit(c) then fail(from, "a number that begins with 0") end
    else
        repeat
            m, digits = m * 10 + (c - ZERO), digits + 1
            p = p + 1; c = b[p]
        until not digit(c)
    end
    local e = 0
    if c == POINT then
        local fraction = p + 1
        p = fraction; c = b[p]
        while digit(c) do
            m = m * 10 + (c - ZERO)
            if m > 0 then digits = digits + 1 end
            p = p + 1; c = b[p]
        end
        if p == fraction then fail(from, "a number that ends in a point") end
        e = fraction - p
    end
    if c == LOWER_E or c == UPPER_E then
        p = p + 1; c = b[p]
        local down, x = c == MINUS, 0
        if down or c == PLUS then p = p + 1; c = b[p] end
        if not digit(c) then fail(from, "a number without its exponent") end
        repeat x = x * 10 + (c - ZERO); p = p + 1; c = b[p] until not digit(c)
        e = e + (down and -x or x)
    end
    -- Up to 15 digits and the power of ten are both exact, so one operation rounds as the number itself would be.
    if digits <= 15 and e >= -22 and e <= 22 then
        if e < 0 then m = m / TENS[-e] elseif e > 0 then m = m * TENS[e] end
        return minus and negative(m) or m, p
    end
    local v = tonumber(sub(s, first + 1, p))
    if not v then v = (m == 0 or e < 0) and 0 or math.huge end   -- (an exponent of very many digits)
    if v == math.huge then fail(from, "a number too large") end
    return minus and negative(v) or v, p
end

local read_value

local function read_object(b, s, p, depth)
    local t = {}
    p = skip(b, p)
    if b[p] == CLOSE_OBJECT then return t, p + 1 end
    while true do
        if b[p] ~= QUOTE then fail(p, "a name in quotation marks is missing") end
        local name
        name, p = read_string(b, s, p + 1)
        p = skip(b, p)
        if b[p] ~= COLON then fail(p, "a colon is missing") end
        t[name], p = read_value(b, s, skip(b, p + 1), depth)
        p = skip(b, p)
        local c = b[p]
        if c == CLOSE_OBJECT then return t, p + 1 end
        if c ~= COMMA then fail(p, "a comma or } is missing") end
        p = skip(b, p + 1)
    end
end

local function read_list(b, s, p, depth)
    local t, n = setmetatable({}, LIST), 0
    p = skip(b, p)
    if b[p] == CLOSE_LIST then return t, p + 1 end
    while true do
        n = n + 1
        t[n], p = read_value(b, s, p, depth)
        p = skip(b, p)
        local c = b[p]
        if c == CLOSE_LIST then return t, p + 1 end
        if c ~= COMMA then fail(p, "a comma or ] is missing") end
        p = skip(b, p + 1)
    end
end

-- The value at p → it, the place after it. depth: how many more may stand in one another.
function read_value(b, s, p, depth)
    local c = b[p]
    if c == QUOTE then return read_string(b, s, p + 1) end
    if c == OPEN_OBJECT or c == OPEN_LIST then
        if depth == 0 then fail(p, "more than " .. M.MAX_DEPTH .. " lists and objects in one another") end
        if c == OPEN_OBJECT then return read_object(b, s, p + 1, depth - 1) end
        return read_list(b, s, p + 1, depth - 1)
    end
    if c == MINUS or digit(c) then return read_number(b, s, p) end
    if c == LOWER_T and sub(s, p + 1, p + 4) == "true" then return true, p + 4 end
    if c == LOWER_F and sub(s, p + 1, p + 5) == "false" then return false, p + 5 end
    if c == LOWER_N and sub(s, p + 1, p + 4) == "null" then return null, p + 4 end
    fail(p, c == 0 and p >= #s and "the text ends" or "no value")
end

local function read_text(s)
    local b = cast(BYTES, s)
    local v, p = read_value(b, s, skip(b, 0), M.MAX_DEPTH)
    p = skip(b, p)
    if p < #s then fail(p, "more text after the value") end
    return v
end

function M.decode(s)
    if type(s) ~= "string" then return nil, "json.decode: a string is needed, not a " .. type(s) end
    local ok, v = pcall(read_text, s)
    if ok then return v end
    if type(v) == "table" then v = ("%s (byte %d)"):format(v.why, v.at) end
    return nil, "not JSON: " .. tostring(v)
end

-- ── Writing ──────────────────────────────────────────────────────────────────────────────────────────────────────────
-- Each function puts its text into the buffer at o and gives the place after it.

local ESCAPES = {}                              -- how a byte is written that cannot stand in a string as it is
for c = 0, 31 do ESCAPES[c] = ("\\u%04x"):format(c) end
ESCAPES[127] = "\\u007f"                        -- (it could; but no terminal shows it)
for letter, char in pairs(LETTERS) do ESCAPES[char:byte()] = "\\" .. letter end
local PLAIN = ffi.new("uint8_t[256]")           -- 1: the byte is written as it is
for c = 0, 255 do PLAIN[c] = ESCAPES[c] and 0 or 1 end

local function put(o, s)
    room(o + #s, o)
    copy(buf + o, s, #s)
    return o + #s
end

local function put_string(o, s)
    room(o + #s + 2, o)                         -- (as if every byte were plain; each escape asks for its own room)
    local b, to = cast(BYTES, s), buf
    to[o] = QUOTE
    o = o + 1
    for i = 0, #s - 1 do
        local c = b[i]
        if PLAIN[c] == 1 then
            to[o] = c
            o = o + 1
        else
            local escape = ESCAPES[c]
            room(o + #escape + (#s - i), o)     -- (the escape, the bytes after this one, the closing `"`)
            to = buf
            copy(to + o, escape, #escape)
            o = o + #escape
        end
    end
    to[o] = QUOTE
    return o + 1
end

local function number_text(v)
    if v ~= v or v == math.huge or v == -math.huge then error("json.encode: " .. tostring(v) .. " is no JSON number", 0) end
    if v % 1 == 0 and v >= -2 ^ 53 and v <= 2 ^ 53 then return ("%.17g"):format(v) end
    return ("%.14g"):format(v)
end

-- How many items t has as a list; nil: it is an object.
local function list_length(t)
    local last, count = 0, 0
    for k in next, t do
        if type(k) ~= "number" or k < 1 or k % 1 ~= 0 then return nil end
        if k > last then last = k end
        count = count + 1
    end
    if count == 0 then return getmetatable(t) == LIST and 0 or nil end
    if last > 10 and last > 2 * count then return nil end   -- (a few numbers far apart are names: no thousand nulls for them)
    return last
end

local put_value

local function put_list(o, t, n, depth, sorted)
    o = put(o, "[")
    for i = 1, n do
        if i > 1 then o = put(o, ",") end
        o = put_value(o, t[i], depth, sorted)
    end
    return put(o, "]")
end

local function field_name(k)
    if type(k) == "string" then return k end
    if type(k) == "number" then return number_text(k) end
    error("json.encode: a " .. type(k) .. " is no name for a field", 0)
end

-- The n-th field of an object.
local function put_field(o, n, name, v, depth, sorted)
    if n > 1 then o = put(o, ",") end
    o = put(put_string(o, name), ":")
    return put_value(o, v, depth, sorted)
end

local function put_object(o, t, depth, sorted)
    o = put(o, "{")
    if sorted then
        local names, values = {}, {}
        for k, v in next, t do
            local name = field_name(k)
            names[#names + 1], values[name] = name, v
        end
        table.sort(names)
        for n, name in ipairs(names) do o = put_field(o, n, name, values[name], depth, sorted) end
    else
        local n = 0
        for k, v in next, t do
            n = n + 1
            o = put_field(o, n, field_name(k), v, depth, sorted)
        end
    end
    return put(o, "}")
end

function put_value(o, v, depth, sorted)
    local kind = type(v)
    if kind == "string" then return put_string(o, v) end
    if kind == "number" then return put(o, number_text(v)) end
    if kind == "boolean" then return put(o, v and "true" or "false") end
    if v == null or v == nil then return put(o, "null") end
    if kind ~= "table" then error("json.encode: a " .. kind .. " cannot be written", 0) end
    if depth == 0 then
        error("json.encode: more than " .. M.MAX_DEPTH .. " tables in one another (or one that holds itself)", 0)
    end
    local n = list_length(v)
    if n then return put_list(o, v, n, depth - 1, sorted) end
    return put_object(o, v, depth - 1, sorted)
end

function M.encode(v, sorted) return taken(put_value(0, v, M.MAX_DEPTH, sorted)) end

return M
