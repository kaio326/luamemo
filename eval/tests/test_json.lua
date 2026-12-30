-- eval/tests/test_json.lua — luamemo.json, the one JSON reader and writer. Nothing here needs a second JSON library:
--   * texts written by a generator that knows the value they say, every number, escape and blank in a random spelling:
--     read as that value
--   * random damaged texts: refused or accepted as SQLite's own JSON functions do, but for the exceptions that the module's
--     header names
--   * what is refused and why, what is written and what is not, in tables
--   * random values: written as JSON that SQLite accepts, and read back the same; a list stays a list, also an empty one
--   * nesting up to the limit, a table that holds itself, large texts and the memory they leave behind
--   * texts of every length around the buffer's size, in buffers that end where memory without access begins
--
-- Run: luajit eval/tests/run.lua --only json   (only through the runner)

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("json")
local check, section = T.check, T.section
local json = require("luamemo.json")
local sqlite = require("luamemo.native.sqlite")
local new_rng = require("eval.lib").rng

local db = assert(sqlite.open(":memory:"))
local function sqlite_accepts(text) return db:value("SELECT json_valid(?)", { text }) == 1 end

local LIST = getmetatable(json.empty_array)
local function is_list(t) return getmetatable(t) == LIST end
local MINUS_ZERO = -1 / math.huge   -- (never the constant -0.0: older LuaJITs on arm64 read it as 0)
-- The same value: numbers by their sign too (-0), or as `digits` ("%.14g") writes them; a list only like a list.
local function same(a, b, digits)
    if type(a) == "number" and type(b) == "number" then
        if digits then return digits:format(a) == digits:format(b) end
        return a == b and 1 / a == 1 / b
    end
    if type(a) ~= "table" or type(b) ~= "table" then return rawequal(a, b) end
    if is_list(a) ~= is_list(b) then return false end
    for k, v in pairs(a) do if not same(v, b[k], digits) then return false end end
    for k in pairs(b) do if a[k] == nil then return false end end
    return true
end
local function list(t) return setmetatable(t, LIST) end
local function shown(v) return v == nil and "nil" or type(v) == "string" and ("%q"):format(v) or tostring(v) end

-- ── Texts whose value is known ───────────────────────────────────────────────────────────────────────────────────

local CHARS = { "a", "Z", " ", "/", '"', "\\", "\b", "\f", "\n", "\r", "\t", "\1", "\31", "\127", "\0", "é", "€", "😀", "\226\128\168",
                "\239\191\191", "\223\191", "\224\160\128", "\240\144\128\128", "\244\143\191\191", "the ", "{", "}", "[", ",", ":" }
local CODES = { ["é"] = "\\u00E9", ["€"] = "\\u20ac", ["😀"] = "\\ud83d\\uDE00", ["\226\128\168"] = "\\u2028", ["\239\191\191"] = "\\uffff",
                ["\223\191"] = "\\u07ff", ["\224\160\128"] = "\\u0800", ["\240\144\128\128"] = "\\ud800\\udc00",
                ["\244\143\191\191"] = "\\uDBFF\\uDFFF" }
local SHORT = { ['"'] = '\\"', ["\\"] = "\\\\", ["/"] = "\\/", ["\b"] = "\\b", ["\f"] = "\\f", ["\n"] = "\\n", ["\r"] = "\\r", ["\t"] = "\\t" }

local function a_string(rng)
    local said, written = {}, {}
    for i = 1, rng(9) - 1 do
        local c = CHARS[rng(#CHARS)]
        local as = SHORT[c] and (c ~= "/" or rng(2) == 1) and SHORT[c] or c
        if #c == 1 and (c:byte() < 32 and not SHORT[c] or rng(4) == 1) then as = ("\\u%04x"):format(c:byte())
        elseif CODES[c] and rng(2) == 1 then as = CODES[c] end
        said[i], written[i] = c, as
    end
    return table.concat(said), '"' .. table.concat(written) .. '"'
end

local function a_number(rng)
    local function digits(n) local t = {} for i = 1, n do t[i] = rng(10) - 1 end return table.concat(t) end
    local text = (rng(3) == 1 and "-" or "") .. (rng(4) == 1 and "0" or rng(9) .. digits(rng(rng(3) == 1 and 24 or 6) - 1))
    if rng(2) == 1 then text = text .. "." .. digits(rng(rng(3) == 1 and 24 or 6)) end
    if rng(3) == 1 then text = text .. ({ "e", "E" })[rng(2)] .. ({ "", "+", "-" })[rng(3)] .. digits(rng(2)) end
    return tonumber(text), text                 -- (LuaJIT's own reading of a decimal number is the reference)
end

local BLANKS = { "", "", "", " ", "\n", "\t", "\r\n  " }
local function a_value(rng, depth)
    local function blank() return BLANKS[rng(#BLANKS)] end
    local kind = rng(depth > 4 and 5 or 9)
    if kind == 1 then return a_string(rng) end
    if kind <= 3 then return a_number(rng) end
    if kind == 4 then
        local b = rng(2) == 1
        return b, tostring(b)
    end
    if kind == 5 then return json.null, "null" end
    local v, parts = kind <= 7 and list({}) or {}, {}
    for i = 1, rng(5) - 1 do
        local item, written = a_value(rng, depth + 1)
        if is_list(v) then v[i], parts[i] = item, blank() .. written .. blank()
        else
            local name, name_written = a_string(rng)
            v[name] = item                      -- (of two fields with one name the last counts)
            parts[i] = blank() .. name_written .. blank() .. ":" .. blank() .. written .. blank()
        end
    end
    local inside = #parts > 0 and table.concat(parts, ",") or blank()
    return v, is_list(v) and "[" .. inside .. "]" or "{" .. inside .. "}"
end

section("texts whose value is known", function()
    local rng, wrong, by_sqlite, tables = new_rng(41), nil, nil, 0
    for _ = 1, 40000 do
        local v, text = a_value(rng, 0)
        text = BLANKS[rng(#BLANKS)] .. text .. BLANKS[rng(#BLANKS)]
        local got, why = json.decode(text)
        if not same(got, v) then wrong = wrong or ("%s → %s %s"):format(shown(text), shown(got), tostring(why)) end
        if not sqlite_accepts(text) then by_sqlite = by_sqlite or text end
        if type(v) == "table" then tables = tables + 1 end
    end
    check("40,000 random texts, every number, escape and blank in a random spelling: read as what they say", wrong == nil, wrong)
    check("… (the generator writes JSON, and lists and objects)", by_sqlite == nil and tables > 10000, by_sqlite or tables)

    for _, c in ipairs({
        { "0" }, { "-0" }, { "1e5" }, { "1E+5" }, { "0.1" }, { "-12.50e-3" },
        { "123456789012345" }, { "1234567890123456" }, { "9007199254740993" }, { "123456789012345678901234567890" },
        { "0.1234567890123456789" }, { "100000000000000000000000" }, { "0.00000000000000000000000000000012345" },
        { "123456789012345e22" }, { "123456789012345e23" }, { "123456789012345e-22" }, { "123456789012345e-23" }, { "1e22" }, { "1e23" },
        { "9007199254740991e-5" }, { "5e-324" }, { "2.2250738585072014e-308" }, { "1.7976931348623157e308" },
        { "1e-400", 0 }, { "-1e-400", MINUS_ZERO }, { "0e99999999999999999999", 0 }, { "-0.0e-99999999999999999999", MINUS_ZERO },
        { "5e-99999999999999999999", 0 }, { "0." .. ("0"):rep(400) .. "1", 0 }, { "1" .. ("0"):rep(300), 1e300 },
    }) do
        local got, why = json.decode(c[1])
        check("the number " .. c[1]:sub(1, 40), same(got, c[2] or tonumber(c[1])), ("%s %s"):format(tostring(got), tostring(why)))
    end
end)

section("what is taken though the RFC refuses it, and what stays as it is", function()
    local raw = 'a\nb\tc\r\1\31 d\127'
    check("control characters in a string as they are", json.decode('"' .. raw .. '"') == raw)
    check("… also beside escapes, and in a name", (json.decode('{"\\n' .. raw .. '\\u0041": 1}') or {})["\n" .. raw .. "A"] == 1)
    check("bytes that are not UTF-8", json.decode('"\255\192x"') == "\255\192x")
    check("an escaped NUL", json.decode('"a\\u0000b"') == "a\0b")
    check("of two fields with one name the last", json.decode('{"a": 1, "a": 2}').a == 2)
    check("a field that is null is there", json.decode('{"a": null}').a == json.null and json.null ~= nil)
    check("null is no table, and has a name", type(json.null) ~= "table" and tostring(json.null) == "null")
end)

section("what is refused", function()
    local silent, raised = nil, nil
    for _, c in ipairs({
        { "", "the text ends" }, { " \n", "the text ends" }, { '{"a":1', "a comma or }" }, { "[1", "a comma or ]" }, { "[1,", "the text ends" },
        { '{"a"', "a colon" }, { '{"a":', "the text ends" }, { "{", "a name" }, { "[", "the text ends" }, { '"ab', "ends inside a string" }, { '"ab\\', "\\" },
        { '{"a":1} x', "more text after" }, { '{"a":1}{"b":2}', "more text after" }, { "1 2", "more text after" }, { "{}\0", "more text after" },
        { '{"a":1}\0{"b":2}', "more text after" }, { "[1 2]", "a comma or ]" }, { '{"a":1 "b":2}', "a comma or }" }, { "[1,]", "no value" },
        { '{"a":1,}', "a name" }, { "[,1]", "no value" }, { "[1,,2]", "no value" }, { "{1:2}", "a name" }, { "{,}", "a name" }, { '{"a" 1}', "a colon" }, { '{"a":}', "no value" },
        { "[1}", "a comma or ]" }, { '{"a":1]', "a comma or }" }, { '["a":1]', "a comma or ]" }, { "]", "no value" }, { "x", "no value" }, { "'a'", "no value" },
        { "// a\n1", "no value" }, { "/* a */1", "no value" }, { "\239\187\191{}", "no value" }, { "\f1", "no value" }, { "\v1", "no value" },
        { "truex", "more text after" }, { "True", "no value" }, { "tru", "no value" }, { "nul", "no value" }, { "fals", "no value" },
        { "NaN", "no value" }, { "nan", "no value" }, { "Infinity", "no value" }, { "-Infinity", "no number" }, { "inf", "no value" }, { "0x10", "more text after" },
        { "+1", "no value" }, { "-", "no number" }, { ".5", "no value" }, { "-.5", "no number" }, { "1.", "ends in a point" }, { "[1.]", "ends in a point" },
        { "1.e5", "ends in a point" }, { "1e", "without its exponent" }, { "1e+", "without its exponent" }, { "01", "begins with 0" }, { "-01", "begins with 0" }, { "00", "begins with 0" },
        { "1.2.3", "more text after" }, { "1-2", "more text after" }, { "1e400", "too large" }, { "-1e309", "too large" }, { "1e99999999999999999999", "too large" },
        { "1" .. ("0"):rep(400), "too large" },
        { '"\\q"', "no escape" }, { "\"\\'\"", "no escape" }, { '"\\u12"', "without four digits" }, { '"\\u12G4"', "without four digits" }, { '"\\u+123"', "without four digits" },
        { '"\\u 123"', "without four digits" }, { '"\\ud800"', "surrogate" }, { '"\\udc00"', "surrogate" }, { '"\\ud800x"', "surrogate" }, { '"\\ud800\\n"', "surrogate" },
        { "[1\n2]", "a comma or ] is missing" }, { '{"a":1\n"b":2}', "a comma or } is missing" }, { "[1\0112]", "a comma or ] is missing" },
        { '"\\u\0\0\0\0"', "without four digits" }, { '"\\u00', "without four digits" }, { '"\\u', "without four digits" },
        { '"\\udfff"', "surrogate" }, { '"\\udc00\\udc00"', "surrogate" }, { '"\\udfff\\udfff"', "surrogate" },
        { '"\\ud800\\u0041"', "surrogate" }, { '"\\ud800\\ud800"', "surrogate" }, { '"\\ud800\\ue000"', "surrogate" }, { '"a\0b"', "a NUL in a string" }, { '"\\n\0"', "a NUL in a string" },
    }) do
        local ok, v, why = pcall(json.decode, c[1])
        if not ok then raised = raised or c[1]
        elseif v ~= nil or type(why) ~= "string" or not why:find(c[2], 1, true) then
            silent = silent or ("%s → %s, %s (not: %s)"):format(shown(c[1]), shown(v), tostring(why), c[2])
        end
    end
    check("each with nil and its reason", silent == nil, silent)
    check("… and never by an error", raised == nil, raised)
    local _, why = json.decode('{"a": [1, 2,\n x]}')
    check("the reason says where", tostring(why):find("(byte 15)", 1, true) ~= nil, why)
    local bad
    for _, v in ipairs({ 5, true, {}, json.null }) do
        local got, e = json.decode(v)
        if got ~= nil or not tostring(e):find("a string is needed", 1, true) then bad = type(v) end
    end
    local got, e = json.decode(nil)
    check("what is no string: nil and a reason", bad == nil and got == nil and type(e) == "string", bad or e)
end)

section("random damaged texts: as SQLite's JSON functions judge them", function()
    local PIECES = { "{", "}", "[", "]", ",", ",", ":", '"', '"a"', '"b":', '"\\n"', '"\\u00e9"', "\\", " ", "\n", "\t", "\r", "1", "0", "-", ".", "e", "E", "+", "12.5",
                     "-3e2", "true", "false", "null", "x", "00", "nan", "0x1", "'", "\11", "\12", "\239\187\191", "//", "/*", "\\u", "\255" }
    local rng, other, n = new_rng(42), nil, { taken = 0, refused = 0 }
    for _ = 1, 100000 do
        local text
        if rng(4) == 1 then
            local t = {}
            for i = 1, rng(8) do t[i] = PIECES[rng(#PIECES)] end
            text = table.concat(t)
        else
            text = select(2, a_value(rng, 2))
            for _ = 1, rng(3) do
                local at, how = rng(#text + 1), rng(3)
                if how == 1 then text = text:sub(1, at - 1) .. text:sub(at + 1)
                elseif how == 2 then text = text:sub(1, at - 1) .. PIECES[rng(#PIECES)] .. text:sub(at)
                else text = text:sub(1, at) end
            end
        end
        local v, why = json.decode(text)
        n[v ~= nil and "taken" or "refused"] = n[v ~= nil and "taken" or "refused"] + 1
        if (v ~= nil) ~= sqlite_accepts(text) then
            -- The header's exceptions. A control character in a string: with a blank for each line break and tab, and a
            -- letter for each other one, SQLite takes the text too, unless one of them stands where nothing may.
            local known
            if v ~= nil then known = sqlite_accepts((text:gsub("[\t\n\r]", " "):gsub("%c", "x")))
            else known = why:find("too large", 1, true) or why:find("surrogate", 1, true) end
            if not known then other = other or ("%s → %s %s"):format(shown(text), shown(v), tostring(why)) end
        end
    end
    check("100,000 of them: taken or refused alike", other == nil, other)
    check("… and many of both", n.taken > 10000 and n.refused > 10000, n.taken .. " taken, " .. n.refused .. " refused")
end)

section("what is written", function()
    for _, c in ipairs({
        { "an empty table", {}, "{}" }, { "json.empty_array", json.empty_array, "[]" }, { "json.list of an empty table", json.list({}), "[]" },
        { "json.list of a list", json.list({ 1 }), "[1]" }, { "a list", { 1, "a", true, false }, '[1,"a",true,false]' },
        { "null", json.null, "null" }, { "null in a list", { json.null, 1 }, "[null,1]" }, { "a field n", { n = 7 }, '{"n":7}' },
        { "a list with a gap", { 1, nil, 3 }, "[1,null,3]" }, { "few of many numbers: an object", { [100] = 1 }, '{"100":1}' },
        { "a gap of half", { [6] = 1, [12] = 1, [2] = 1, [4] = 1, [8] = 1, [10] = 1 }, "[null,1,null,1,null,1,null,1,null,1,null,1]" },
        { "10 places for one item: still a list", { [10] = 1 }, "[null,null,null,null,null,null,null,null,null,1]" },
        { "11 for one: an object", { [11] = 1 }, '{"11":1}' },
        { "a name that is a number", { [1.5] = "x" }, '{"1.5":"x"}' }, { "0 is no place in a list", { [0] = "x" }, '{"0":"x"}' },
        { "a / as it is", "a/b", '"a/b"' }, { "the escapes", '"\\\b\f\n\r\t\0\1\31\127', '"\\"\\\\\\b\\f\\n\\r\\t\\u0000\\u0001\\u001f\\u007f"' },
        { "other characters as they are", "é€😀\226\128\168", '"é€😀\226\128\168"' }, { "an empty string", "", '""' },
        { "a blank, and bytes that are no UTF-8, as they are", "a b\128\255", '"a b\128\255"' },
        { "2^53 + 2: 14 digits", 2 ^ 53 + 2, "9.007199254741e+15" }, { "-2^53 - 2: 14 digits", -2 ^ 53 - 2, "-9.007199254741e+15" },
        { "0.1", 0.1, "0.1" }, { "14 digits", 1 / 3, "0.33333333333333" }, { "-0", MINUS_ZERO, "-0" }, { "-2.5e-7", -2.5e-7, "-2.5e-07" },
        { "a time in microseconds, with every digit", 1766900000123456, "1766900000123456" },
        { "2^53", 2 ^ 53, "9007199254740992" }, { "-2^53", -2 ^ 53, "-9007199254740992" }, { "2^60", 2 ^ 60, "1.1529215046068e+18" }, { "1e300", 1e300, "1e+300" },
    }) do
        local ok, text = pcall(json.encode, c[2])
        check(c[1] .. " → " .. c[3], ok and text == c[3], text)
    end
    local six_of_13 = json.encode({ [13] = 1, [1] = 1, [2] = 1, [3] = 1, [4] = 1, [5] = 1 })
    check("more than half of the places empty: an object", six_of_13:sub(1, 1) == "{" and six_of_13:find('"13":1', 1, true) ~= nil, six_of_13)
    check("nil → null", json.encode(nil) == "null")
    check("json.list(nil) is nil: a field that is not there", json.list(nil) == nil)
    local null = json.decode('{"a": null}').a
    check("a null is json.null, no table, and a field of it is nil", null == json.null and type(null) ~= "table" and null.a == nil and null[1] == nil)

    -- sorted: one text for equal values, however the tables were filled
    local names, one, other = {}, {}, {}
    for i = 1, 40 do names[i] = "n" .. i * 7 % 41 end
    for i = 1, 40 do one[names[i]] = { b = i, a = list({ i, { z = 1, y = 2 } }) } end
    for i = 40, 1, -1 do other[names[i]] = { a = list({ i, { y = 2, z = 1 } }), b = i } end
    table.sort(names)
    local at, in_order = 1, true
    for _, name in ipairs(names) do
        at = json.encode(one, true):find('"' .. name .. '":{"a":[', at, true)
        if not at then in_order = false; break end
    end
    check("sorted: the fields by name, in every object", in_order and json.encode({ c = 1, B = { z = 1, y = list({}) }, a = "x" }, true)
        == '{"B":{"y":[],"z":1},"a":"x","c":1}')
    check("… equal values, equal texts; and the same value as unsorted", json.encode(one, true) == json.encode(other, true)
        and same(json.decode(json.encode(one, true)), json.decode(json.encode(one))))
    check("… and a list keeps its items", json.encode({ tags = { "a" } }, true) == '{"tags":["a"]}')
    check("… names that are numbers with them, as text", json.encode({ [1.5] = 1, x = 2, [-3] = 3 }, true) == '{"-3":3,"1.5":1,"x":2}')

    local self_holding, in_a_field = {}, {}
    self_holding.a = { self_holding }
    in_a_field.a = in_a_field
    for _, c in ipairs({
        { "NaN", 0 / 0, "no JSON number" }, { "Infinity", { a = 1 / 0 }, "no JSON number" }, { "-Infinity", { -1 / 0 }, "no JSON number" },
        { "a function", { print }, "a function cannot be written" },
        { "a boolean as a name", { [true] = 1 }, "a boolean is no name" }, { "Infinity as a name", { [1 / 0] = 1 }, "no JSON number" },
        { "a table that holds itself", self_holding, "holds itself" }, { "… as its own field", in_a_field, "holds itself" },
    }) do
        local ok, why = pcall(json.encode, c[2])
        check(c[1] .. ": an error that says why", not ok and tostring(why):find(c[3], 1, true) ~= nil, why)
    end
    check("… and the next one is written as ever", json.encode({ a = 1 }) == '{"a":1}')
end)

section("random values: written, read back, and JSON to SQLite too", function()
    local rng, wrong, refused = new_rng(43), nil, nil
    for _ = 1, 40000 do
        local v = a_value(rng, 0)
        local text = json.encode(v)
        if not same(json.decode(text), v, "%.14g") then wrong = wrong or text end
        if not sqlite_accepts(text) then refused = refused or text end
    end
    check("40,000 values written: SQLite accepts each", refused == nil, refused)
    check("… and read back they are the same, numbers to 14 digits", wrong == nil, wrong)

    local lost
    for _ = 1, 20000 do                         -- (strings, whole numbers and lists alone: equal to the last bit)
        local function exact(depth)
            local kind = rng(depth > 3 and 2 or 4)
            if kind == 1 then return (a_string(rng)) end
            if kind == 2 then return (rng(2 ^ 30) * 2 ^ 23 + rng(2 ^ 23)) * (rng(2) == 1 and 1 or -1) end
            local v = kind == 3 and list({}) or {}
            for i = 1, rng(4) - 1 do v[kind == 3 and i or a_string(rng)] = exact(depth + 1) end
            return v
        end
        local v = exact(0)
        if not same(json.decode(json.encode(v)), v) then lost = lost or json.encode(v) end
    end
    check("20,000 values of strings, whole numbers up to 2^53, lists and objects: read back exactly", lost == nil, lost)
end)

section("nesting, and large texts", function()
    local function nested(n) return ("["):rep(n) .. ("]"):rep(n) end
    local function objects(n) return ('{"a":'):rep(n) .. "1" .. ("}"):rep(n) end
    local most = json.MAX_DEPTH
    check("as many lists and objects in one another as the limit has: read, and written the same",
        json.encode(json.decode(nested(most))) == nested(most) and json.encode(json.decode(objects(most))) == objects(most))
    local bad
    for _, text in ipairs({ nested(most + 1), objects(most + 1), nested(100000), ("["):rep(100000), objects(100000) }) do
        local ok, v, why = pcall(json.decode, text)
        if not ok or v ~= nil or not why:find("in one another", 1, true) then bad = bad or tostring(why) end
    end
    check("one more, or 100,000: refused with a reason", bad == nil, bad)
    local deep = {}
    for _ = 1, most do deep = { deep } end
    check("one more is not written either", not pcall(json.encode, deep))

    -- larger than the buffer in every way it can be: with escapes, without, one string, many
    local plain, quoted = ("word "):rep(400000), ('a "b"\n'):rep(300000)
    local many = list({})
    for i = 1, 60000 do many[i] = "item " .. i .. ' "x"' end
    for label, v in pairs({ ["a string of 2 MB"] = plain, ["a string of 1.8 MB with escapes"] = quoted, ["60,000 strings"] = many }) do
        local text = json.encode(v)
        check(label .. ": written and read back", same(json.decode(text), v) and sqlite_accepts(text))
    end
    local function memory()                     -- (LuaJIT halves its own buffer for joined strings at each collection)
        for _ = 1, 12 do collectgarbage() end
        return collectgarbage("count")
    end
    local before = memory()
    json.encode(("x"):rep(2 ^ 23)); json.decode('"\\n' .. ("x"):rep(2 ^ 23) .. '"')
    local kept = memory() - before
    check("a text of 8 MB leaves no large buffer behind", kept < 1024, ("%.0f KB kept"):format(kept))
end)

section("the edges of UTF-8's lengths", function()
    local wrong
    for escape, char in pairs({ ["\\u007f"] = "\127", ["\\u0080"] = "\194\128", ["\\u07ff"] = "\223\191", ["\\u0800"] = "\224\160\128", ["\\ud7ff"] = "\237\159\191",
        ["\\ue000"] = "\238\128\128", ["\\uffff"] = "\239\191\191", ["\\ud800\\udc00"] = "\240\144\128\128", ["\\udbff\\udfff"] = "\244\143\191\191" }) do
        if json.decode('"' .. escape .. '"') ~= char then wrong = escape end
    end
    check("the first and last character of each length, from its escape", wrong == nil, wrong)
end)

-- A write past the buffer's end would land in LuaJIT's heap and show nowhere near here: this copy of the module gets
-- buffers that end where memory without access begins, and such a write ends the process.
section("no write past the end of the buffer", function()
    local LOADER, JSON = "luamemo.native.loader", "luamemo.json"
    local loader, fence, made = package.loaded[LOADER], require("eval.nn.nn_test").fenced(), 0
    local function new(ctype, ...)
        if ctype ~= "uint8_t[?]" then return loader.ffi.new(ctype, ...) end
        made = made + 1
        return fence.alloc((...), "uint8_t *")
    end
    local fenced
    local function fresh()                      -- a new copy, its buffer of the first size; the last one's are unmapped
        fence.release(0)
        package.loaded[LOADER] = { ffi = setmetatable({ new = new }, { __index = loader.ffi }) }
        package.loaded[JSON] = nil
        local ok, copy = pcall(require, JSON)
        package.loaded[LOADER], package.loaded[JSON] = loader, json
        assert(ok, copy)
        fenced = copy
    end
    fresh()
    check("the copy takes its buffer from the fence", made == 1 and fenced ~= json, made)

    local FIRST, wrong = 2 ^ 16, nil            -- the buffer's first size
    local function round(v)
        local text = fenced.encode(v)           -- (each copy knows its own lists: what is read is compared as text)
        if text ~= json.encode(v) or json.encode(fenced.decode(text)) ~= text then wrong = wrong or #text end
    end
    for over = -8, 8 do
        fresh(); round(("x"):rep(FIRST + over))
        for lead = 0, 5 do                      -- control characters: six bytes each
            fresh(); round(list({ ("x"):rep(lead), ("\1"):rep(math.floor((FIRST + over) / 6)) }))
        end
        for _, last in ipairs({ "\\n", "\\u0041", "\\u00e9", "\\u20ac", "\\ud83d\\ude00" }) do
            fresh()
            local plain = ("x"):rep(FIRST + over)
            if fenced.decode('"' .. plain .. last .. '"') ~= json.decode('"' .. plain .. last .. '"') then wrong = wrong or last end
        end
    end
    local numbers = list({})                    -- numbers and commas alone, across several sizes
    for i = 1, 60000 do numbers[i] = i end
    fresh(); round(numbers)
    for n = 13100, 13110 do                     -- … and the closing bracket, alone past the first size
        local t = list({})
        for i = 1, n do t[i] = 1000 + i % 1000 end
        fresh(); round(t)
    end
    check("texts of every length around the buffer's size: read and written right", wrong == nil, wrong)
    fresh()
    local first = made
    fenced.decode('"' .. ("x"):rep(FIRST - 5) .. '\\n"')   -- (its bytes, and 4 for what may follow: the whole buffer)
    local full = made
    fenced.decode('"' .. ("x"):rep(FIRST - 4) .. '\\n"')
    check("… and one byte more than fits makes a larger buffer", full == first and made == first + 1, made - first)
    fresh()
    first = made
    fenced.encode(("x"):rep(FIRST - 2))         -- (its bytes and two `"`: a plain text asks for no more than it needs)
    full = made
    fenced.encode(("x"):rep(FIRST - 1))
    check("… when a string is written, too", full == first and made == first + 1, made - first)
    fence.release(0)
end)

T.finish()
