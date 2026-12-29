-- eval/tests/test_fields.lua — luamemo.fields, a model's answer as named strings, valid JSON by construction (plan
-- Phase 8.2).
--
--   * an answer that is JSON: read as JSON, in every spacing, with fields nobody asked for before the body; and complete, to
--     the byte, where its line ends, where a field after the body begins, or where a value begins that is no string
--   * one with quotation marks left bare: texts that quote words, objects, code, braces and fields, each with everything
--     that can follow the answer, as the body and as the title; and what the rule says where several places could be the end
--   * random texts with anything before and after them, all there, cut short, or stopped while written: read as the same rule
--     has it, followed a second time in the test; and read wrong only for the reasons that the reader's header names, each of
--     which can do it alone
--   * a model that stops by itself in every place; answers cut short, at every place of a text
--   * a model that writes on after its object, up to its limit: stopped soon after it, and never inside a text
--   * every answer read whole, byte by byte and split at every place, always the same
--   * what is written: escapes, raw control characters, surrogates, bytes that are not UTF-8; random answers always
--     parse, with luamemo's JSON reader and with the bundled one, and give back the text they were made from
--   * fields.run on a scripted model: whole, partial, cut short, the caller's on_token; and on the fixture's real Llama
--
--   luajit eval/tests/run.lua --only fields

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("fields")
local check, section, same = T.check, T.section, H.same
local fields = require("luamemo.fields")
local json = require("luamemo.json")
local util = require("luamemo.util")
local NT = require("eval.nn.nn_test")

local NAMES = { "title", "body" }

-- An answer (without the start the reader gives), in one piece → its values, whether it is whole, whether the reader said
-- "complete" by itself, the object as JSON
local function read(text, cut)
    local r = fields.reader(NAMES)
    local complete = r:take(text)
    local values, object, whole = r:finish(cut)
    return values, whole, complete, object
end
-- The first place where a text split in two, or given byte by byte (0), is read another way; nil: nowhere (up to the place
-- `last`). After "complete" the reader is given nothing more, as fields.run does.
local function split_differs(text, cut, last)
    local _, whole, complete, object = read(text, cut)
    for at = 0, last or #text do
        local r, d = fields.reader(NAMES), false
        if at == 0 then
            for i = 1, #text do d = r:take(text:sub(i, i)); if d then break end end
        else
            d = r:take(text:sub(1, at)) or r:take(text:sub(at + 1))
        end
        local _, o, w = r:finish(cut)
        if d ~= complete or o ~= object or w ~= whole then return at end
    end
end
-- How many bytes of a text the reader takes, one at a time, until it says "complete"; nil: it never does
local function complete_after(text)
    local r = fields.reader(NAMES)
    for i = 1, #text do if r:take(text:sub(i, i)) then return i end end
end
-- Checks that an answer is read as this title and body, whole or not, and the same however it is split → did the reader
-- say "complete" by itself?
local function reads(name, text, title, body, whole, cut)
    local v, w, complete = read(text, cut)
    check(name, w == whole and v.title == title and v.body == body, json.encode(v))
    local at = split_differs(text, cut)
    check("… and however it is split", at == nil, at)
    return complete
end

section("an answer that is JSON", function()
    for _, c in ipairs({       -- name, title, body, the answer up to where it is complete, what comes after that
        { "one line", 'A', 'B', 'A", "body": "B" }\n', 'and on' },
        { "a line each", 'A', 'B', 'A",\n  "body": "B"\n}\n', '' },
        { "no spaces", 'A', 'B', 'A","body":"B"}\n', '' },
        { "spaces and lines wherever JSON allows them", 'A', 'B', 'A" \n\t,\r\n "body" \n:\t "B"\n ,\n"n" :', ' 5\n}\n' },
        { "a line that ends in spaces and \\r\\n", 'A', 'B', 'A", "body": "B" } \t\r', '\nOf "x" }\n' },
        { "a code fence below it", 'A', 'B', 'A",\n"body": "B"\n}\n', '```\n' },
        { "a comma before its brace", 'A', 'B', 'A", "body": "B",\n}\n', '' },
        { "a brace too many", 'A', 'B', 'A", "body": "B"}}\n', '\nAnd on.' }, { "two too many", 'A', 'B', 'A", "body": "B" }}} \n', 'and on' },
        { "quotation marks with their backslash", 'He said "no"', 'a "b"', 'He said \\"no\\"", "body": "a \\"b\\"" }\n', '' },
        { "an object begun with them and never closed", 'A', 'it starts `{"a": "` there',
          'A", "body": "it starts `{\\"a\\": \\"` there" }\n', 'And "more" }\n' },
        { "the frame, escaped, is text", 'A ", "body": "x', 'B', 'A \\", \\"body\\": \\"x", "body": "B" }\n', '' },
        { "a backslash before the end is one of the text's when it is doubled", 'A\\', 'B\\', 'A\\\\", "body": "B\\\\" }\n', '' },
        { "a { of code that is never closed", 'A', 'the `x = {` block', 'A", "body": "the `x = {` block" }\n', '\n### Of "x" }\n' },
        { "a text that ends with a {", 'it starts with {', 'it ends with {', 'it starts with {", "body": "it ends with {" }\n', 'Of "x" }\n' },
        { "a closing brace on its own line in the text", 'A', 'x\n}\ny', 'A", "body": "x\n}\ny" }\n', '' },
        { "a field nobody asked for", 'A', 'B', 'A", "body": "B", "type":', ' "note" }\n' },
        { "one whose name has spaces, a { of code open", 'A', 'x = {', 'A", "body": "x = {",\n "Key facts-1" :', ' ["x"] }\n' },
        { "one named in another language", 'A', 'B', 'A", "body": "B", "observa\xC3\xA7\xC3\xA3o (n.\xC2\xBA 1/2)":', ' "x" }\n' },
        { "text after the object is not read", 'A', 'B', 'A", "body": "B" }\n', '\nNote: "body": "C" }\n' },
        { "empty strings", '', '', '", "body": "" }\n', '' },
        { "a field before the body", 'A', 'B', 'A", "type": "note", "body": "B" }\n', 'and on' },
        { "… numbers, words and lists as JSON writes them", 'A', 'B', 'A", "n": -1.5E+3, "m":1e5, "ok": true, "no" : false,\n'
          .. ' "why": null, "tags": ["a", ["b", {}], [] , 5 ], "body": "B" }\n', '' },
        { "… one with a \"body\" of its own", 'A', 'B', 'A", "meta": { "id": 1, "body": "x" }, "body": "B" }\n', '' },
        { "… one whose string holds the frame, escaped", 'A', 'B', 'A", "x": "y \\", \\"body\\": \\"z\\\\", "body": "B" }\n', '' },
        { "… one with brackets in its strings", 'A', 'B', 'A", "x": ["]", "{"], "y": "}", "body": "B" }\n', '' },
        { "… after a title with a {", 'A {', 'B', 'A {", "x": "}", "body": "B" }\n', '' },
    }) do
        local name, title, body, text, after = c[1], c[2], c[3], c[4], c[5]
        local complete = reads(name, text .. after, title, body, true)
        check("… complete where it should be", complete and complete_after(text .. after) == #text, complete_after(text .. after))
    end
    -- the reader looks 256 bytes past a string's end while the answer is written
    local near, far = 'A",' .. (" "):rep(240) .. '"body": "B" }\n', 'A",' .. (" "):rep(260) .. '"body": "B" }\n'
    check("240 blanks before the next name: complete at once", complete_after(near .. ("w"):rep(200)) == #near, complete_after(near .. ("w"):rep(200)))
    local at = complete_after(far .. ("w"):rep(200))
    check("260 blanks: the same strings, found within an eighth of the answer", reads("… read as JSON", far .. ("w"):rep(200), 'A', 'B', true)
        and at > #far and at <= #far * 1.125 + 1, at)
end)

-- What can follow an answer whose text has bare quotation marks, from its closing one on. `sure`: when it is cut short
-- after this, it is known to be finished.
local FOLLOWS = {
    { "nothing", '" }' }, { "the line's end", '" }\n', sure = true },
    { "its brace on the next line, a fence", '"\n}\n```\n', sure = true }, { "a fence on the line", '" }```' },
    { "a comma before its brace", '",\n}' }, { "no brace", '"' }, { "a brace too many", '" }}' },
    { "text below", '" }\n\n### Why\nIt says "x" of it.\n', sure = true },
    { "a brace too many, text below", '"}}\n\n### Why\nIt says "x" of it.\n', sure = true },
    { "an object below", '"\n}\n```json\n{ "title": "x", "body": "y" }\n```', sure = true },
    { "text on the line", '" } Hope this helps.' },
    { "a field", '", "type": "note" }', sure = true },
    { "a field, text below", '", "type": "note" }\n\nSet "a": "x", "b": "y".\n', sure = true },
    { "fields", '",\n  "tags": ["a", "b"],\n  "n": -5.0,\n  "ok": true, "no": false, "why": null,\n  "type": "x"\n}\n```\n', sure = true },
    { "a field that is no JSON", '", "facts": [{ "a": "the "x" one" }] }' },
}
local SAME_LINE = { "text on the line" }
local BARE_FIELD = { "text on the line", "a field that is no JSON" }
local OPEN = { "text on the line", "an object below", "a field", "a field, text below", "fields", "a field that is no JSON" }
-- Texts with bare quotation marks. The third value names what the reader cannot tell from the text when it follows (each
-- with the reason). `open`: a { is still open at the end, so that an answer cut short is never known to be finished.
-- `cut`: a place in the text looks like the end of an answer cut short below it.
local TEXTS = {
    { "words", 'The "x" is "y", not "z".' }, { "a word that ends the text", 'He said "no"' }, { "an odd mark", 'a 5" pipe' },
    { "a list", 'one of "x", "y", "z".' },
    { "an object", 'send {"a": "b"} now' }, { "one in backticks", 'send `{"a": "b"}` now' },
    { "one with more fields", 'send {"a": "x", "b": "y", "n": 5} now' }, { "one in another", 'send {"a": {"b": "c"}, "d": "e"} now' },
    { "one over several lines", 'so:\n{\n  "a": "b"\n}\nand' }, { "one that ends a line", 'so:\n{"a": "b"}\nand "more"' },
    { "one that ends the text", 'send {"a": "b"}' }, { "one with an odd mark", 'send {"a": "5" pipe"} now' },
    { "one after a \\ that starts no escape", '\\{"a": "b"} now' },
    { "one with the reader's own fields", 'Answer with: { "title": "x", "body": "y" }.' },
    { "code", 'call `f({ a = "b" })` now' }, { "code over several lines", 'local t = {\n  a = "b"\n}\nand "c"' },
    { "code in an object", 'send {"a": { x = "b" }\n} now' },
    { "a field without a name", 'x", "": y' }, { "one whose name is not closed", 'x", "see.: y' },
    { "one whose name goes over the line", 'x", "y\nz": y' }, { "one with a \\ in its name", 'x", "C:\\d": y' },
    -- (another field is better than a `}` with more text on its line, and as good as one that is not JSON)
    { "fields without their braces", 'set "a": "x", "b": "y" now', BARE_FIELD },
    { "fields that end the text", 'set "a": "x", "b": "y"', BARE_FIELD },
    { "a word and one field", 'It sets "x", "a": 5 here', BARE_FIELD }, { "… whose list begins where the text ends", 'Use "x", "a": [', BARE_FIELD },
    { "… whose colon ends the text", 'Set "x", "a":', BARE_FIELD },
    { "a word and a field twenty times", ('"x", "a": z '):rep(20) .. "end", BARE_FIELD },
    -- (every brace counts: one in quotation marks closes what is still open, and the next `"}` looks like the end)
    { "braces in quotation marks", 'between "}}" and "{{x}}"' },
    { "a closing brace in a string of an object", 'set {"end": "}"} now', SAME_LINE },
    { "one in a string of code", 'call f({ close = "}" }) now', SAME_LINE },
    { "a \"} with no { before it", 'prints "x"} here', SAME_LINE },
    -- (nothing open, and it ends a line: only an answer that ends soon after its own is told from it)
    { "a } on a line of its own", 'x "y"\n}\nz',
      { "no brace", "text on the line", "text below", "a brace too many, text below", "an object below", "a field, text below", "fields",
        "a field that is no JSON" }, cut = 'x "y"\n}\n' },
    -- (a { still open at the end: only the end of the answer, or of a line, counts)
    { "an opening brace in a string of an object", 'set {"start": "{"} now', OPEN, open = true },
    { "… in quotation marks", 'between "}" and "{"', OPEN, open = true },
    { "an object never closed", 'it starts `{"a": "` there', OPEN, open = true },
    { "a { of code never closed", 'the `x = {` block, "y"', OPEN, open = true },
    { "… and an object after it", 'the `x = {` block, see {"a": "b"}\nand more', OPEN, open = true },
    { "… and an object before it", 'see {"a": "b"}\nand the `x = {` block',
      { "no brace", "text on the line", "text below", "a brace too many, text below", "an object below", "a field", "a field, text below", "fields",
        "a field that is no JSON" }, open = true },
}
local function told_apart(text, follows)
    for _, name in ipairs(text[3] or {}) do if name == follows[1] then return false end end
    return true
end

section("a text with bare quotation marks, and everything that can follow the answer", function()
    for _, t in ipairs(TEXTS) do
        local n, wrong, right, split = 0, nil, nil, nil
        for _, f in ipairs(FOLLOWS) do
            local text = 'A", "body": "' .. t[2] .. f[2]
            local v, whole = read(text)
            local as_written = whole and v.title == "A" and v.body == t[2]
            if told_apart(t, f) then
                n = n + 1
                if not as_written then wrong = wrong or f[1] .. " → " .. json.encode(v) end
            elseif as_written then right = right or f[1] end
            split = split or split_differs(text) and f[1]
        end
        check(t[1] .. ": read as written, with each of " .. n, wrong == nil and n == #FOLLOWS - #(t[3] or {}), wrong or n)
        if t[3] then check("… and with none of the other " .. #t[3] .. ", the limits that the reader's header names", right == nil, right) end
        check("… and however it is split", split == nil, split)
    end
end)

-- What can stand between the title and the body
local BETWEEN = { { "nothing", '' }, { "a field", ', "type": "note"' },
                  { "fields", ',\n  "tags": ["a", { "body": "c" }],\n  "n": 1e5, "ok": true' } }

-- The rule of the reader's header a second time, slowly: what comes after a `"` is taken apart from its front, for every `"`
-- anew, and nothing is remembered. cut: for an answer that was cut short, or is still being written.

-- What follows the value that s begins with, JSON or as nearly as value_end takes it; nil: there is none.
local function past_value(s)
    local function word(t) return t:match("^%-?%d[%d.eE+-]*(.*)$") or t:match("^true(.*)$") or t:match("^false(.*)$") or t:match("^null(.*)$") end
    local plain = s:gsub("\\.", "__")
    if s:find('^"') then
        local rest = plain:match('^"[^"]*"(.*)$')
        return rest and s:sub(#s - #rest + 1)
    elseif not s:find("^[%[{]") then return word(s) end
    plain = plain:gsub('"[^"]*"', function(t) return (" "):rep(#t) end):gsub("[()]", "?"):gsub("[%[{]", "("):gsub("[%]}]", ")")
    local list = plain:match("^%b()")
    for t in (list or "?"):gsub("[(),:]", " "):gmatch("%S+") do
        while t and t ~= "" do t = word(t) end
        if not t then return nil end
    end
    return s:sub(#list + 1)
end

-- How good an end the `"` before `rest` is, 0 the best (nil: none), what is left after the fields gone over, and whether the
-- model is known to have gone on after the object (always, when the answer is all there).
local function goodness(rest, next_name, open, cut)
    local how, known = nil, not cut                 -- (how: after the last string, once a field follows)
    while true do
        local after = not next_name and rest:match('^%s*,?%s*}+([^"}].*)$')
        if next_name then
            local c = rest:match('^%s*,%s*"' .. next_name .. '"%s*:%s*(%S)')
            if c then return c == '"' and 0 or 1, rest, true end
        elseif not cut and rest:find("^[%s,}`]*$") then return rest:find("}", 1, true) and 0 or 2, rest, true
        elseif after then
            local below = known or how ~= nil or after:find('^[^"\r\n]*[\r\n].') ~= nil
            if after:find("^[ \t]*[\r\n]") then return 1, rest, below end
            return how and (cut and 1 or 3) or 4, nil, below
        end
        rest = rest:match('^%s*,%s*"[^"\\%c]+"%s*:%s*(.*)$')
        if not rest then return how, nil, known end
        if how then how, known = cut and 1 or 3, true elseif not next_name then how = 3 end
        rest = (next_name or open == 0) and past_value(rest)
        if not rest then return how, nil, known end
    end
end

-- Every `"` from the place `from` on that can be the end, in their order: `at` its place, `next` that of the next string,
-- `worse` how good it is, `plain` whether it is outside of any `{` or the first, `sure` whether a string that ends there is
-- finished in an answer cut short. Then the one that is the end, and how many `{` are open at each `"`.
local function ends_by_the_rule(s, from, next_name, cut)
    local found, depth, best, open, first, i = {}, {}, nil, 0, true, from
    while true do
        local p = s:find('["\\{}]', i)
        if not p then return found, best, depth end
        local c = s:sub(p, p)
        i = p + 1
        if c == "\\" then i = s:find('^["\\]', i) and i + 1 or i
        elseif c == "{" then open = open + 1
        elseif c == "}" then open = math.max(open - 1, 0)
        else
            depth[p] = open
            local how, left, known = goodness(s:sub(p + 1), next_name, open, cut)
            local as_json = first and how and how ~= 4
            if how and (next_name or as_json or known and (open == 0 or not cut and how < 3)) then
                local on = next_name and left:match('^%s*,%s*"' .. next_name .. '"%s*:%s*"()')
                local e = { at = p, next = on and #s - #left + on, worse = open * 5 + how, plain = open == 0 or as_json, json = as_json }
                e.sure = as_json or e.worse < 5
                found[#found + 1] = e
                if as_json or not best or not best.json and e.worse < best.worse then best = e end
            end
            if left then i = #s - #left + 1 end
            first = false
        end
    end
end

-- What a text is that a model wrote like this (with no escapes but `\"` and `\\`; a `\` at the very end escapes nothing)
local function said(written)
    return (written:gsub("\\(.?)", function(c) return (c == '"' or c == "\\" or c == "") and c or nil end))
end

-- An answer's title and body by the rule, and whether it is whole. s: with a line break after it, unless it is still written.
local function read_by_the_rule(s, cut)
    local _, t = ends_by_the_rule(s, 1, "body", cut)
    if not (t and t.next) then return { title = said(s:sub(1, (t and t.at or #s) - 1)), body = "" }, false end
    local _, b = ends_by_the_rule(s, t.next, nil, cut)
    local values = { title = said(s:sub(1, t.at - 1)), body = said(s:sub(t.next, (b and b.at or #s) - 1)) }
    return values, not cut or t.sure and b ~= nil and b.sure
end
-- The same at the first of the lengths at which an answer is looked at while it is written that it is whole at; nil: at none
local function look_by_the_rule(answer)
    local size = 64
    while size <= #answer do
        local v, whole = read_by_the_rule(answer:sub(1, size), true)
        if whole then return v end
        size = math.floor(size * 1.125)
    end
end

section("random texts with anything around them: read by the rule, and led astray only as the reader's header says", function()
    local PIECES = { 'a', ' and ', '"x"', '"', '{', '}', ' }', '"}', '"}\n', '{ "a": "b" }', '{"a": "b"}\n', '{"a": {"b": "c"}}\n', '\n', ',', ', ', ':',
                     '"x", "a": 5', '", "a": ', '"x", "a": [', '"a": "x", ', '"x", "body": "y"', '", "body": ', '[', ']', '`', '```\n', '\\\\', '\\"', '5', 'null',
                     '"x", "a": 2026-12-28, "body": "y"', '"x", "a": [5}, "body": "y"', 'true' }
    local FIELDS = { ', "type": "note"', ', "tags": ["a", { "body": "c" }]', ', "day": 2026-12-28', ', "say": "a \\"x\\" }"', ', "note": "the "x" one"', ', "C:\\\\d": 5' }
    local rng = require("eval.lib").rng(87)
    local function some(list, most)
        local t = {}
        for _ = 1, rng(most + 1) - 1 do t[#t + 1] = list[rng(#list)] end
        return table.concat(t)
    end
    local STOPPED = "stopped while it was written"
    local n, plain, other, wrong, astray = { ["all there"] = 0, ["cut short"] = 0, [STOPPED] = 0 }, 0, {}, nil, {}
    for i = 1, 40000 do
        -- a title and a body, each with its own `"`, and what a model may write between them and after them; now and then a
        -- text ends in a `\`, the object's `}` is forgotten, or the model stops by itself inside the body
        local title, body = rng(2) == 1 and 'A "b" c' or some(PIECES, 6), some(PIECES, 8)
        if rng(20) == 1 then title = title .. "\\" end
        if rng(20) == 1 then body = body .. "\\" end
        local start = title .. '"' .. some(FIELDS, 2) .. (rng(8) == 1 and some(PIECES, 2) or "") .. ', "body": "'
        local after = rng(20) == 1 and "\nThat is all."
            or some(FIELDS, 1) .. FOLLOWS[rng(#FOLLOWS)][2]:sub(2) .. (rng(3) == 1 and some(PIECES, 6) or "")
        local answer = start .. body .. (rng(10) == 1 and "" or '"' .. after)
        local own = { #title + 1, #start + #body + 1 }
        local cut = i % 3 == 0
        if cut then answer = answer:sub(1, rng(#answer)) end

        local r, stopped = fields.reader(NAMES), false              -- (stopped: how much of the answer was written)
        for at = 1, #answer, 7 do stopped = r:take(answer:sub(at, at + 6)) and at + 6; if stopped then break end end
        local v, _, whole = r:finish(cut and not stopped)
        local right = v.title == said(title) and v.body == said(body)

        -- the same by the rule
        local function compare(what, got, got_whole, meant, meant_whole)
            n[what] = n[what] + 1
            if not same(got, meant) or got_whole ~= meant_whole then
                other[what] = other[what] or ("%q → %s %s, by the rule %s %s"):format(answer, json.encode(got),
                    tostring(got_whole), json.encode(meant), tostring(meant_whole))
            end
        end
        local looked = look_by_the_rule(answer)
        if stopped and looked then compare(STOPPED, v, whole, looked, true)
        elseif stopped then compare(STOPPED, v, whole, read_by_the_rule(answer:sub(1, stopped) .. "\n"))     -- (read as JSON)
        elseif looked then other[STOPPED] = other[STOPPED] or ("%q: not stopped"):format(answer)
        else
            if cut then compare("cut short", v, whole, read_by_the_rule(answer .. "\n", true)) end
            local all, _, all_whole = r:finish(false)               -- (one cut short: as if the model had stopped there)
            compare("all there", all, all_whole, read_by_the_rule(answer .. "\n"))
        end

        -- the reasons that the header has for a text read wrong
        local s, why = answer .. "\n", {}
        local titles, t, t_depth = ends_by_the_rule(s, 1, "body")
        local bodies, _, b_depth = ends_by_the_rule(s, #start + 1)
        for k, all in ipairs({ { titles, t_depth }, { bodies, b_depth } }) do
            local own_can, open = false, (all[2][own[k]] or 0) > 0
            for _, e in ipairs(all[1]) do
                if e.at == own[k] then own_can = true
                elseif e.at > own[k] then why["a \" after it"] = true
                elseif e.plain then why["another \" in it"] = true end
            end
            if open then why["a { left open"] = true elseif not own_can then why["its own \" cannot be the end"] = true end
        end
        local reason = next(why)
        local twice = t and t.at == own[1] and t.next ~= #start + 1         -- (a "body" among what stands between: that one counts)
        if not reason and not twice then
            plain = plain + 1
            if not (whole and right) and (whole or not cut) then wrong = wrong or ("%q → %s"):format(answer, json.encode(v)) end
        elseif reason and not twice and whole and not right and next(why, reason) == nil then astray[reason] = answer end
    end
    for _, what in ipairs({ "all there", "cut short", STOPPED }) do
        check("an answer " .. what .. ": read as the rule has it", other[what] == nil and n[what] > 10000, other[what] or n[what])
    end
    check("none of the reasons that the header names: whole and as written, never stopped inside", wrong == nil and plain > 2000, wrong or plain)
    for _, reason in ipairs({ "a { left open", "another \" in it", "a \" after it", "its own \" cannot be the end" }) do
        check("… " .. reason .. ", and nothing else: can be read wrong and count as finished", astray[reason] ~= nil)
    end
end)

section("the same texts as the title, and fields nobody asked for between it and the body", function()
    for _, t in ipairs(TEXTS) do
        local wrong
        for _, b in ipairs(BETWEEN) do
            for _, body in ipairs({ 'The "x" is set.', 'Send { "title": "x", "body": "y" } to "z".', "No mark in it." }) do
                local text = t[2] .. '"' .. b[2] .. ', "body": "' .. body .. '" }\n'
                local v, whole = read(text)
                if not whole or v.title ~= t[2] or v.body ~= body or split_differs(text) then
                    wrong = wrong or b[1] .. " → " .. json.encode(v)
                end
            end
        end
        check(t[1] .. ", as the title: read as written, whatever comes before the body", wrong == nil, wrong)
    end
end)

section("a value that is no string", function()
    for _, c in ipairs({ { "a list", '["x", "y"]' }, { "an object", '{ "x": "y", "body": "z" }' }, { "null", 'null' }, { "a number", '5' } }) do
        for _, b in ipairs(BETWEEN) do
            local start = 'A \\"b\\""' .. b[2] .. ',\n  "body": '
            local text = start .. c[2] .. ' }\n'
            check(c[1] .. ", " .. b[1] .. " before it: complete by itself", reads("… not whole, the title is kept", text, 'A "b"', "", false))
            check("… from its first character on", complete_after(text) == #start + 1, complete_after(text))
            check("… the same when it is cut short", split_differs(text, true) == nil and same({ read(text, true) }, { read(text) }))
            for _, title in ipairs({ 'Say "no"', 'Say "no" {' }) do
                text = title .. '"' .. b[2] .. ',\n  "body": ' .. c[2] .. ' }\n'
                check("… after a title with bare marks: found when all is there", not reads("… not whole, the title is kept", text, title, "", false)
                    and same({ read(text, true) }, { read(text) }))
            end
        end
    end
    reads("the next string is better than something else under its name", 'Set "title", "body": now", "body": "B" }', 'Set "title", "body": now', "B", true)
    local r = fields.reader({ "a", "b", "c" })
    check("the second of three: nothing more to read there, either", r:take('x", "b": ["y"], "c": "z" }\n') and not select(3, r:finish())
        and same(r:finish(), { a = "x", b = "", c = "" }), json.encode((r:finish())))
end)

section("where several places could be the end", function()
    for _, c in ipairs({
        { "the first mark, though a better end follows: it is JSON", 'the `x = {` block', 'the `x = {` block" }\nOf "x" }' },
        { "… not when more text follows on its line: a \"} quoted", 'prints "} else" here', 'prints "} else" here" }' },
        { "nothing open is better than the answer's end", 'say "no"', 'say "no"" } or\n{ "a": "b" }' },
        { "the answer's end is better than a line's", 'x "y"\n}\nz', 'x "y"\n}\nz" }' },
        { "a line's end is better than more text on the line", 'set {"end": "}"} now', 'set {"end": "}"} now" }\nSo "it" is.' },
        { "of two lines' ends the first", 'say "no"', 'say "no"" }\nor "yes" }\nand so on' },
        { "a { open, the fewest", 'the `x = {` block, "y"', 'the `x = {` block, "y""\n}\n```json\n{ "title": "A", "body": "the `x = {` block, "y""\n}' },
        { "a line's end is better than a mark that ends the answer", 'say "no"', 'say "no"" }\nI call it "x"' },
        { "… which is better than more text on the line", 'set {"end": "}"} now', 'set {"end": "}"} now"' },
        { "fields named below the answer are none of its own", 'say "no"', 'say "no"" }\nSet "a": "x", "b": "y"' },
        { "a field's string that ends a line in the middle", 'say "no"', 'say "no"", "type": "x"\n}\nor "y" } so' },
        { "a field whose strings have bare marks, too: a list of objects", 'say "no"',
          'say "no"", "facts": [\n  { "a": "the "x" one"\n  },\n  { "a": "b"\n  }\n]\n}' },
        { "fields with a { in one of their strings", 'say "no"', 'say "no"", "a": "}", "b": "{", "c": "x \\"y\\"" }' },
        { "another field is better than more text on the line", 'prints "x"} here', 'prints "x"} here", "n": 5 } Hope this helps.' },
        { "between two fields a word that is none of JSON's: text", 'x "y", "A": true story, "z', 'x "y", "A": true story, "z" }' },
        { "… or a character that is no ASCII", 'x "y", "A": 5 \xE2\x82\xAC, "z', 'x "y", "A": 5 \xE2\x82\xAC, "z" }' },
        { "… or a quotation mark too many", 'x "y", "A": "5" pipe', 'x "y", "A": "5" pipe" }' },
        { "… or a word like one of JSON's", 'x "y", "A": nullable, "z', 'x "y", "A": nullable, "z" }' },
        { "fields whose own objects end lines", 'say "no"', 'say "no"", "meta": {\n  "a": "b"\n}, "n": [\n  { "c": "d" }\n]\n}\n```\nOf "x"' },
        { "a mark among fields that are not JSON after all", 'x "y", "a": "b", "c": d "e"', 'x "y", "a": "b", "c": d "e"" }' },
        { "the next string's name after it has begun", 'The "b", "c": "d", "body": "e" now', 'The "b", "c": "d", "body": "e" now" }\n' },
        -- (read wrong: the reader cannot tell what stands below the object, or on its line, from the text)
        { "a better end below the object is taken for the text's", 'say "no"" }\nOf "x', 'say "no"" }\nOf "x" }' },
        { "… and one on the object's line", 'say no" } I call it "x', 'say no" } I call it "x"' },
        { "a text that ends in a single \\ hides its own mark", 'kept in C:" }', 'kept in C:\\" }' },
        { "a forgotten } with text below: nothing can be the end", 'say no"\nThat is all.', 'say no"\nThat is all.' },
    }) do
        reads(c[1], 'A", "body": "' .. c[3], "A", c[2], true)
    end
    reads("a field that is no JSON goes on nowhere, not at the answer's start either", '}\nA", "body": "The "w" sets "x", "a": z here" }\nmore',
        '}\nA', 'The "w" sets "x", "a": z here', true)
    for _, c in ipairs({       -- the same for the title: name, title, the answer up to the body
        { "a field nobody asked for that more than fields follows is the title's text", 'The "b", "c": "d" and more', 'The "b", "c": "d" and more"' },
        { "… also before real ones", 'The "b", "c": "d" and more', 'The "b", "c": "d" and more", "tags": ["x"]' },
        { "… also one that a model added, with bare marks (read wrong)", 'The b", "note": "the "x" one', 'The b", "note": "the "x" one"' },
        { "… also when a list begins there", 'Use "x", "a": [ and then', 'Use "x", "a": [ and then"' },
        { "… and the answer's own frame could be a part of that list", 'Use "x", "a": ["', 'Use "x", "a": [""' },
        { "the next one's name without a comma before it is text", 'Say "x" "body": "y" now', 'Say "x" "body": "y" now"' },
        { "a mark in a field's string is not the end, whatever its braces", 'Say "x" {', 'Say "x" {", "a": "}", "b": "c"' },
        { "… nor does a } of such a string close a { of the title", 'Say "x" {', 'Say "x" {", "a": "}"' },
        { "… nor the } of a field that is an object", 'Say "x" {', 'Say "x" {", "m": { "a": 1 }' },
        { "no better end for the title: the first with the fewest { open", 'Of {"a": "x', 'Of {"a": "x", "b": "z"' },
        { "twenty fields without their braces, then a real one", ('"a": "x", '):rep(20) .. "end", ('"a": "x", '):rep(20) .. 'end", "type": "note"' },
        { "… when a list begins at the title's end, too", ('"a": "x", '):rep(20) .. 'Use "x", "a": [', ('"a": "x", '):rep(20) .. 'Use "x", "a": [", "type": "note"' },
    }) do                     -- (the body quotes a title and a body of its own)
        reads(c[1], c[3] .. ', "body": "B "x", "body": "y"" }\n', c[2], 'B "x", "body": "y"', true)
    end
end)

section("a model that stops by itself", function()
    for _, c in ipairs({
        { "in the last string: finished", true, 'A', 'B and', 'A", "body": "B and' },
        { "… after an object that is quoted in it", true, 'A', 'send {"a": "b"} and', 'A", "body": "send {"a": "b"} and' },
        { "… after a { and what looks like another field", true, 'A', 'send { "x", "a": and', 'A", "body": "send { "x", "a": and' },
        { "… right after the mark at which another field's string would begin", true, 'A', 'x "y", "type": ', 'A", "body": "x "y", "type": "' },
        { "after its closing quotation mark", true, 'A', 'B', 'A", "body": "B"' },
        { "after the brace", true, 'A', 'B', 'A", "body": "B" }' },
        { "after a comma", true, 'A', 'B', 'A", "body": "B",' },
        { "after the brace, a { of code never closed", true, 'A', 'the `x = {` block', 'A", "body": "the `x = {` block" }' },
        { "in the middle of an escape, which is left out", true, 'A', 'B', 'A", "body": "B\\' },
        { "in the first string: one is missing", false, 'A tit', '', 'A tit' },
        { "before the second begins", false, 'A", "bo', '', 'A", "bo' },
        { "at a name that is not the next one's", false, 'A "b", "c', '', 'A "b", "c' },
        { "after an object that has no body", false, 'A" }\n', '', 'A" }\n' },
        { "after one that has another field instead", false, 'A", "note": "B" }\n', '', 'A", "note": "B" }\n' },
        { "at once", false, '', '', '' },
    }) do
        reads(c[1], c[5], c[3], c[4], c[2])
    end
    local r = fields.reader(NAMES)
    r:take('A", "body": "say "no"" }')
    local _, one = r:finish()
    local _, two, whole = r:finish()
    check("finish asked twice: the same answer", one == two and whole)
end)

section("an answer cut short", function()
    for _, t in ipairs(TEXTS) do
        local place, after, title
        for n = 0, #t[2] do
            local there = t[2]:sub(1, n)
            local as_json = there:match('^([^"\\]*)"}+$')           -- (JSON as it stands, to its last byte)
            local v, whole = read('A", "body": "' .. there, true)
            if whole ~= (as_json ~= nil) or v.title ~= "A"          -- (a `\` cut from what it escapes is left out)
                or v.body ~= (as_json or there:gsub("\\$", "")) then place = place or n end
        end
        if t.cut then
            check(t[1] .. ": cut below it, taken for finished (a limit that the reader's header names)", place == #t.cut, place)
        else
            check(t[1] .. ": cut at every place, whole only as JSON, and what is there is kept", place == nil, place)
            for _, f in ipairs(FOLLOWS) do
                local finished = f.sure == true and not t.open
                if not finished or told_apart(t, f) then
                    local v, whole = read('A", "body": "' .. t[2] .. f[2], true)
                    if whole ~= finished or v.title ~= "A" or v.body ~= (finished and t[2] or t[2] .. f[2]) then
                        after = after or f[1] .. " → " .. json.encode(v)
                    end
                end
            end
            check("… after the object: whole when that is sure and no { is open", after == nil, after)
        end
        local v, whole = read(t[2] .. '", "body": "so it', true)
        if whole or v.title ~= t[2] or v.body ~= "so it" then title = json.encode(v) end
        check("… in the text after it, when it is the title", title == nil, title)
    end
    for _, c in ipairs({
        { "an answer that is JSON, right after its brace: whole", true, 'B', 'B" }' },
        { "… before it", false, 'B"', 'B"' },
        { "a line that ends in \\r, with bare marks: whole", true, 'say "no"', 'say "no"" }\r' },
        { "in a field nobody asked for", false, 'say "no"", "tags": ["a",', 'say "no"", "tags": ["a",' },
        { "… in a list over several lines", false, 'say "no"", "tags": [5,\n6', 'say "no"", "tags": [5,\n6' },
        { "… after a word that is none of JSON's", false, 'say "no"", "a": z, "n":', 'say "no"", "a": z, "n":' },
        { "… after its string", false, 'say "no"", "type": "x"', 'say "no"", "type": "x"' },
        { "… before the next one: whole", true, 'say "no"', 'say "no"", "type": "x", "n":' },
        { "… after a number, a list, an object: whole", true, 'say "no"', 'say "no"", "n": 5, "k":' },
        { "… a list", true, 'say "no"', 'say "no"", "tags": ["a", "b"],\n"k":' }, { "… an object", true, 'say "no"', 'say "no"", "m": { "a": "b" }, "k":' },
        { "… before the brace: whole", true, 'say "no"', 'say "no"", "n": 5 }' },
        { "… inside an object of its own", false, 'say "no"", "m": { "a": "b", "c":', 'say "no"", "m": { "a": "b", "c":' },
        { "… after a string that has bare marks, too", false, 'say "no"", "type": "an "x" one", "n":', 'say "no"", "type": "an "x" one", "n":' },
        { "… whose string starts with a brace", true, 'say "no"', 'say "no"", "a": "} or {", "n":' },
        { "a word after its brace, no line's end", false, 'say "no"" } so', 'say "no"" } so' },
        { "… and the line's end: whole", true, 'say "no"', 'say "no"" } so.\n' },
        { "… a quotation mark on that line: it may be the text's own brace", false, 'say "no" or "} so" and\nsee', 'say "no" or "} so" and\nsee' },
        { "a line's end is better than one after a word", true, 'x "y"} z\nsay "no"', 'x "y"} z\nsay "no"" }\nso' },
        { "a } on a line of its own, more text below it: taken for the end", true, 'x "y', 'x "y"\n}\nz' },
        { "… and before a word: the same", true, 'x "y', 'x "y"} z\nso' },
        { "fields in a text without their braces, three of them: taken for the object going on", true, 'set "a": "x', 'set "a": "x", "b": "y", "c": "z" now' },
    }) do
        reads(c[1], 'A", "body": "' .. c[4], "A", c[3], c[2], true)
    end
end)

-- What a model can go on to write after such an answer, up to its limit: the part after which it is sure that the object
-- ended, and the rest.
local LONG = ("Another sentence that goes on and on. "):rep(12)
local GOES_ON = {
    { "other fields", '", "status": "DONE", "goal":', ' "x", "help": "' .. LONG },
    { "fields that are no strings", '",\n  "tags": ["a", "b"], "n":', ' 5, "ok": null, "goal": "x", "help": "' .. LONG },
    { "a list of objects, the brace, text below", '", "facts": [ { "a": "b" }, { "a": "c" } ]\n}', '\n' .. LONG },
    { "a field, the brace, text below", '", "type": "note"\n}', '\n' .. LONG }, { "text below", '" }\n\n', LONG },
    { "a brace too many, text below", '"}}\nA', 'nd ' .. LONG },
    { "the brace on its own line, text below", '"\n}\nA', 'nd ' .. LONG }, { "a full stop, text below", '" }.\nA', 'nd ' .. LONG },
    { "a sentence, text below", '" } Hope this helps.\r\n', LONG }, { "a second object below", '" }\n{', ' "title": "x", "body": "' .. LONG },
    { "blank lines", '" }\n\n', ("\n"):rep(400) },
}

-- Each text further along by a character at a time, so that the reader looks at it (as one cut short) at every place.
local PADS = 24
local function further(text, at) return ("w"):rep(at) .. " " .. text end

-- The first place where a model that goes on with a text is stopped inside it; nil: nowhere
local function stopped_inside(t)
    for pad = 1, PADS do
        if complete_after('A", "body": "' .. further(t[2], pad + 40) .. " and " .. LONG) then return pad end
    end
end

-- A model that goes on after an answer with this text as the body → what is wrong with where it is stopped, or with what
-- is read; nil: nothing. It is stopped when that is sure, within an eighth of the answer; with a { open never.
local function after_body(t)
    for pad = 1, PADS do
        local text = further(t[2], pad + 40)
        for _, g in ipairs(GOES_ON) do
            local answer = 'A", "body": "' .. text .. g[2]
            local v, whole = read(answer .. g[3])
            local at = complete_after(answer .. g[3])
            if t.open then
                if at then return g[1] .. ": stopped after " .. at end
            elseif not whole or v.title ~= "A" or v.body ~= text then return g[1] .. " → " .. json.encode(v)
            elseif not at or at < #answer or at > #answer * 1.125 + 2 then
                return ("%s: stopped after %s, sure after %d"):format(g[1], at, #answer)
            end
        end
    end
end

-- The same for an answer with this text as the title
local function after_title(t)
    for pad = 1, PADS do
        local text = further(t[2], pad + 20)
        for _, b in ipairs(BETWEEN) do
            local answer = text .. '"' .. b[2] .. ', "body": "say "no""'
            for _, on in ipairs({ ' }\n\n' .. LONG, ', "status": "DONE", "goal": "x", "help": "' .. LONG }) do
                local v, whole, complete = read(answer .. on)
                if not whole or v.title ~= text or v.body ~= 'say "no"' then return b[1] .. " → " .. json.encode(v) end
                if complete ~= not t.open then return b[1] .. (complete and ": stopped" or ": not stopped") end
                if t.open and select(2, read(answer .. on, true)) then return b[1] .. ": whole when it is cut short" end
            end
        end
    end
end

section("a model that writes on after its object", function()
    for _, t in ipairs(TEXTS) do
        local inside = stopped_inside(t)
        if t.cut then
            check(t[1] .. ": stopped inside it (a limit that the reader's header names)", inside ~= nil)
        else
            check(t[1] .. ": never stopped inside it", inside == nil, inside)
            local wrong = after_body(t)
            check(t.open and "… nor after it: a { is open" or "… whatever comes after it: read as written, stopped when that is sure", wrong == nil, wrong)
        end
        local wrong = after_title(t)
        check(t[1] .. ", as the title: " .. (t.open and "right, but sure only when the model ends" or "read as written, stopped"), wrong == nil, wrong)
    end
    local start = 'A", "body": "' .. ("w"):rep(60)
    for _, c in ipairs({
        { "a field before the body, which is JSON", ("w"):rep(60) .. '", "n": 5, "body": "B" }\n' .. LONG, ("w"):rep(60), 'B' },
        { "a { open in a title that is JSON", ("w"):rep(60) .. ' {", "body": "say "no"" }\n\n' .. LONG, ("w"):rep(60) .. ' {', 'say "no"' },
        { "three fields in a text, without their braces: taken for the object going on", start .. ' set "a": "x", "b": "y", "c": "z" now. ' .. LONG,
          "A", ("w"):rep(60) .. ' set "a": "x' },
    }) do
        check(c[1] .. ": stopped", reads("… as it should be read", c[2], c[3], c[4], true))
    end
    local r = fields.reader(NAMES)
    check("nothing more is needed: the same, cut short or not, and whatever comes", r:take(start .. ' "x"" }\n\n' .. LONG)
        and r:take('", "x": "y" }') and select(2, r:finish()) == select(2, r:finish(true)) and select(3, r:finish())
        and r:finish().body == ("w"):rep(60) .. ' "x"', json.encode((r:finish())))
end)

-- The pieces random answers are made of: what the reader looks at, and what must be written another way in JSON.
local BITS = { '"', '\\', '\\"', '", "body": "', '",\n"body" : "', '", "body": [', '", "n": 5, "body": "', '" }', '" }\n', '"}', '",}',
               '", "m": { "body": "x", "n": [1e5] }, "body": "', '", "m": [',
               '", "a": ', '", "n": "x" }', ', "', '": "', ',', ':',
               '{', '}', '{"', '{ x = "', '{ "a": "b" }', '\n', ' ', 'body', 'a', 'word ', '\\u', 'd83d', '\\ude42', '\\uD83D', '\\uDE42', '\\ud800',
               '\\udfff', '0041', '\0', '\1', '\xC3', '\xA9', '\xE2\x82\xAC', '\xF0\x9F', '\xFF', '\t', '`', '```' }

section("what is written is JSON, and says what the model wrote", function()
    local db = assert(require("luamemo.native.sqlite").open(":memory:"))
    local function by_sqlite(object)   -- a second reader: the object's two strings, nil when it is no JSON
        return db:first("SELECT json_extract(?1, '$.title') AS title, json_extract(?1, '$.body') AS body WHERE json_valid(?1)", { object })
    end
    local function body(raw)   -- what the body reads as, with both readers
        local _, _, _, object = read('T", "body": "' .. raw .. '" }\n')
        local a, b = json.decode(object), by_sqlite(object)
        return a and b and a.body == b.body and a.body or json.encode({ a or "no", b or "no" })
    end
    for _, c in ipairs({
        { "the escapes", 'a\\n\\t\\r\\b\\f\\/\\\\z', "a\n\t\r\b\f/\\z" },
        { "raw line breaks, tabs and control characters", "a\nb\tc\r\1\31d\127", "a\nb\tc\r\1\31d\127" },
        { "a \\ that starts no escape", "\\d+ C:\\x \\ .", "\\d+ C:\\x \\ ." },
        { "\\uXXXX", "\\u00e9\\u20AC", "\xC3\xA9\xE2\x82\xAC" },
        { "a surrogate pair, in small letters and in capitals", "\\ud83d\\ude42 \\uD83D\\uDE42", "\xF0\x9F\x99\x82 \xF0\x9F\x99\x82" },
        { "the first pair and the last", "\\ud800\\udc00 \\udbff\\udfff", "\xF0\x90\x80\x80 \xF4\x8F\xBF\xBF" },
        { "half a pair, either half, stays as written", "\\ud83d x \\ude42 \\ud83d\\u0041", "\\ud83d x \\ude42 \\ud83dA" },
        { "… the first and the last of each half too", "\\ud800 \\udbff \\udc00 \\udfff", "\\ud800 \\udbff \\udc00 \\udfff" },
        { "the characters beside the halves", "\\ud7ff\\ue000", "\xED\x9F\xBF\xEE\x80\x80" },
        { "a \\u with too few digits", "\\u12 \\uzz", "\\u12 \\uzz" },
        { "no NUL, raw or escaped", "a\0b\\u0000c", "ab\\u0000c" },
        { "characters of 2, 3 and 4 bytes", "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x99\x82", "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x99\x82" },
        { "bytes that are not UTF-8", "a\xFFb\xE2\x82", "a\xEF\xBF\xBDb\xEF\xBF\xBD\xEF\xBF\xBD" },
    }) do
        check(c[1], body(c[2]) == c[3], body(c[2]))
    end
    local _, _, _, written = read('A \\u00e9 "b"", "body": "a\nb\tc" }\n')
    check("the object as it is written", written == '{ "title": "A \\u00e9 \\"b\\"", "body": "a\\nb\\u0009c" }', written)

    local rng = require("eval.lib").rng(82)
    local bad, differs, unsure, no_string = nil, nil, nil, 0
    for _ = 1, 3000 do
        local t = { rng(2) == 1 and 'A", "body": "' or "" }
        for _ = 1, rng(14) do t[#t + 1] = BITS[rng(#BITS)] end
        local text, n = table.concat(t), 0
        local v, whole, complete, object = read(text)
        local a, b = json.decode(object), by_sqlite(object)
        if type(a) == "table" then for _ in pairs(a) do n = n + 1 end end
        if n ~= 2 or type(a.title) ~= "string" or type(a.body) ~= "string" or not same(a, b) or not same(a, v)
            or util.fix_utf8(a.title .. a.body) ~= a.title .. a.body then bad = bad or text end
        if split_differs(text, false, 0) then differs = differs or text end
        local _, whole_cut, _, object_cut = read(text, true)
        if complete and not whole then no_string = no_string + 1 end
        if complete and (object_cut ~= object or whole_cut ~= whole or not whole and not text:find('"body": [', 1, true))
            or whole_cut and not whole then unsure = unsure or text end
    end
    check("3,000 random answers: always an object of two strings, in UTF-8, for both readers", bad == nil, bad and ("%q"):format(bad))
    check("… and the same byte by byte", differs == nil, differs and ("%q"):format(differs))
    check("… one with nothing more to read is whole, but for a value that is no string, and the same cut short; one whole when cut short is whole",
        unsure == nil and no_string > 20, unsure and ("%q"):format(unsure) or no_string)

    -- texts written as a careful model would, with anything after the object: given back exactly, complete where it ends;
    -- and with fields nobody asked for before the body
    local lost, moved
    for i = 1, 1000 do
        local v, after = {}, {}
        for _, name in ipairs(NAMES) do
            local t = {}
            for _ = 1, rng(13) - 1 do t[#t + 1] = BITS[rng(#BITS)] end
            v[name] = util.fix_utf8((table.concat(t):gsub("%z", "")))
        end
        for _ = 1, rng(6) - 1 do after[#after + 1] = BITS[rng(#BITS)] end
        local layout = ({ '%s, "body": %s }\n', '%s,\n  "body": %s\n}\n', '%s,"body":%s} \t\n', '%s, "body": %s, "a-b c" :' })[i % 4 + 1]
        local title, text_of_body = json.encode(v.title):sub(2), json.encode(v.body)
        local text = layout:format(title, text_of_body)
        local got, whole, complete = read(text .. table.concat(after))
        if not (whole and complete and same(got, v)) or complete_after(text .. table.concat(after)) ~= #text then lost = lost or json.encode(v) end
        local other = json.encode({ a = v.body, b = { v.title, 5, true }, c = {}, d = { body = v.title, n = -1.5e300 } }):sub(2, -2)
        got, whole = read(('%s, %s, "body": %s }\n'):format(title, other, text_of_body))
        if not (whole and same(got, v)) then moved = moved or json.encode(v) end
    end
    check("1,000 random texts written with their escapes: given back exactly", lost == nil, lost)
    check("… and with fields before the body, which hold the same texts", moved == nil, moved)
end)

section("no work that grows with the square of the text", function()
    local function timed(name, start, text, size)      -- what comes after `start`, in pieces of `size`
        local r = fields.reader(NAMES)
        r:take(start)
        local t0 = os.clock()
        for at = 1, #text, size do r:take(text:sub(at, at + size - 1)) end
        r:finish()
        check(("200,000 characters in pieces of %d, %s: under 3 s"):format(size, name), os.clock() - t0 < 3, os.clock() - t0)
    end
    local function many(unit, n) return unit:rep(math.floor((n or 200000) / #unit)) end
    for _, c in ipairs({       -- (each one looked at; copying the rest at each, or counting the open braces anew, took minutes)
        { "quotation marks", '"' }, { "more { than }", '{{"}' }, { "braces after a mark", '"}' }, { "fields", '"b", "a": ' },
        { "spaces", " ", '"b" }' }, { "a list never closed", "[", '"b", "a": ' }, { "backslashes", "\\" },
        { "fields after a mark, then text", '", "a": "b', '"b' }, { "lists that begin after marks", '", "a": [', '"b' },
        { "lists in lists, a field's name before each", '"x", "a": [' },
    }) do
        timed(c[1], 'T", "body": "' .. (c[3] or ""), many(c[2]), 200000)
    end
    timed("the same in the title", 'T', many('"x", "a": ['), 200000)
    for _, c in ipairs({       -- (lists that close; the title's own { stays open, so that no look finds the answer whole)
        { "lists in lists, closed", many("]", 9000) }, { "… by braces", many("}", 9000) }, { "… with blanks between them", many("} ", 18000) },
        { "… with blanks and a word after them", many("}", 9000) .. many(" ", 90000) .. "z" },
    }) do
        timed(c[1], 'x { "y" z", "body": "', many('"x", "a": [', 99000) .. c[2], 200000)
    end
    for _, c in ipairs({       -- (0.2 s each; going over what was there before with every piece, 9 s and more)
        { "words", 'T", "body": "b', "words and more words" }, { "blanks after a mark", 'T", "body": "b"', " " },
        { "line breaks after a mark", 'T", "body": "b"', "\n" }, { "blanks after the brace", 'T", "body": "b" }', " " },
        { "a name never closed", 'T", "body": "b", "', "a" }, { "blanks after the title", 'T",', " " },
        { "a list before the body, never closed", 'T", "tags": [', "1, " }, { "fields before the body", 'T", "a": 1', ', "a": "b"' },
    }) do
        timed(c[1], c[2], many(c[3]), 20)
    end
end)

section("names", function()
    for _, c in ipairs({ { "none", {} }, { "not a list", "title" }, { "one with a quotation mark", { 'a"b' } }, { "an empty one", { "" } } }) do
        local ok, why = pcall(fields.reader, c[2])
        check(c[1] .. ": an error that says so", not ok and tostring(why):find("fields: a", 1, true) ~= nil, why)
    end
    local r = fields.reader({ "a", "b_2", "c" })
    check("three names, in their order", r:open() == '{ "a": "' and r:take('1", "b_2": "2", "c": "3" }\n')
        and select(2, r:finish()) == '{ "a": "1", "b_2": "2", "c": "3" }', (select(2, r:finish())))
    r = fields.reader({ "a", "b_2", "c" })
    r:take('1 "x"", "b_2": "2')
    local _, object, whole = r:finish()
    check("… the last one not reached: an empty string, and not whole", not whole and object == '{ "a": "1 \\"x\\"", "b_2": "2", "c": "" }', object)
    r = fields.reader({ "a" })
    check("one name", not r:take('say "no"" }') and same(r:finish(), { a = 'say "no"' }))
end)

-- A tokenizer with a token per byte, of the fixture's vocabulary size.
local VOCAB, END = 64, 2
local corpus = require("eval.nn.bpe_corpus")
local tokens, types, ID = corpus.byte_vocab({ "<|endoftext|>", "<|im_start|>", "<|im_end|>" }, 'abdeilnostyABT {}":,.\n\\', VOCAB)
local tok = assert(require("luamemo.nn.bpe").from_gguf(H.gguf_open(corpus.vocab_gguf({ tokens = tokens, token_type = types,
    eos_token_id = END }))))
local STOPS = { [END] = true }

section("fields.run", function()
    local function run(answer, opts)   -- of a model that writes `answer`, then its stop token
        opts = opts or {}
        opts.stops, opts.max_tokens = STOPS, opts.max_tokens or 200
        local ids = {}
        for i = 1, #answer do ids[i] = assert(ID[answer:sub(i, i)]) end
        ids[#ids + 1] = END
        local m = NT.scripted(ids, VOCAB)
        return assert(fields.run(m, tok, "<|im_start|>a\n", NAMES, opts)), m
    end
    local r, m = run('A \\"b\\" s", "body": "Be it so." }\nand on and on')
    check("an answer that is JSON: the values, the JSON, ended by the object", r.ended == "stop" and same(r.values, { title = 'A "b" s', body = "Be it so." })
        and r.text == '{ "title": "A \\"b\\" s", "body": "Be it so." }', r.text)
    check("… and nothing written after its line", #m.steps == #'A \\"b\\" s", "body": "Be it so." }\n' - 1, #m.steps)
    local asked, start = m.prompts[1], {}
    for i = #asked - #'{ "title": "' + 1, #asked do start[#start + 1] = tok:piece(asked[i]) end
    check("the model is started inside the object", table.concat(start) == '{ "title": "' and asked[1] == 1, table.concat(start))
    local BARE = 'A "b" s", "body": "Be it "so"." }\nand on and on'
    r, m = run(BARE)
    check("one with bare quotation marks: read when the model has ended it", r.ended == "stop" and #m.steps == #BARE
        and same(r.values, { title = 'A "b" s', body = 'Be it "so".' }), r.text)
    r = run(BARE, { max_tokens = #BARE - 5 })
    check("… or after the object, when it is cut short: whole", r.ended == "stop" and r.values.body == 'Be it "so".', r.text)
    r = run(BARE, { max_tokens = #BARE - 20 })
    check("… not before its end", r.ended == "length" and r.values.body == 'Be it "s', r.text)
    r = run('A "b" s", "body": "Be it "so"." }.\n' .. ("and on "):rep(40), { max_tokens = 300 })
    check("… when the model writes on after the object: stopped there, whole", r.ended == "stop" and #r.ids == 64
        and same(r.values, { title = 'A "b" s', body = 'Be it "so".' }), r.ended .. " after " .. #r.ids)
    r = run('A", "body": "Be it')
    check("stopped in the last string: whole", r.ended == "stop" and r.values.body == "Be it")
    r = run('A title')
    check("stopped before it: partial, still an object", r.ended == "partial" and same(json.decode(r.text), { title = "A title", body = "" }), r.text)
    check("an object closed without its body: partial", run('A title" }\n').ended == "partial")
    r, m = run('A", "body": { "a": "b" }, "n": "no" }\n')
    check("a body that is no string: the model is stopped where it begins, partial", r.ended == "partial"
        and #m.steps == #'A", "body": {' - 1 and same(r.values, { title = "A", body = "" }), #m.steps)
    r = run('A", "body": { "a": "b" }\n', { on_token = function() return false end })
    check("… the caller's own stop is still the caller's", r.ended == "caller" and #r.ids == 1, r.ended)
    r = run('A", "body": "Be it so." }\n', { max_tokens = 20 })
    check("cut short: how, and what there is", r.ended == "length" and same(json.decode(r.text), { title = "A", body = "Be it s" }), r.text)
    r = run('A", "body": "B" }\n', { deadline = 1 })
    check("the time over before the first token: said so, an object of empty strings", r.ended == "deadline" and #r.ids == 0
        and r.text == '{ "title": "", "body": "" }', r.ended .. " " .. r.text)
    local seen = {}
    r = run('A", "body": "B" }\n', { on_token = function(_, piece) seen[#seen + 1] = piece; return #seen < 3 end })
    check("on_token sees the model's tokens and can end the answer", r.ended == "caller" and table.concat(seen) == 'A",', table.concat(seen))
    r = run('A", "body": "B" }\n', { on_token = function() end })
    check("… nil goes on", r.ended == "stop" and r.values.body == "B")
    local n = 0
    local function count() n = n + 1 end
    local opts = { on_token = count }
    local one, two = run('A", "body": "B" }\n', opts), run('A", "body": "B" }\n', opts)
    check("the caller's options stay the caller's: one table serves two answers", one.ended == "stop" and two.ended == "stop"
        and two.values.body == "B" and opts.on_token == count and n == 2 * #'A", "body": "B" }\n', two.ended .. ", " .. n)
    local none, why = fields.run(NT.scripted({ END }, VOCAB, 5), tok, "abc", NAMES, { stops = STOPS })
    check("generate.run's refusals come through", none == nil and tostring(why):find("the context holds 5", 1, true) ~= nil, why)
end)

section("on the fixture's Llama", function()
    local base = H.project("fields")
    local g = assert(require("luamemo.nn.gguf").open(require("eval.nn.nn_fixture").write(base).llama))
    local m = assert(require("luamemo.nn.llama").load(g, { kernels = require("luamemo.nn.kernels").load({ kernels = "pure" }) }))
    local plain = assert(require("luamemo.nn.generate").run(m, tok, 'abc{ "title": "', { stops = {}, max_tokens = 24 }))
    local r = assert(fields.run(m, tok, "abc", NAMES, { stops = {}, max_tokens = 24 }))
    check("the model's own first choices, nothing masked", same(r.ids, plain.ids) and r.ended == "length", table.concat(r.ids, " "))
    check("… random weights, and still an object of two strings", type(json.decode(r.text)) == "table"
        and type(r.values.title) == "string" and type(r.values.body) == "string", r.text)
    os.execute("rm -rf " .. util.shell_quote(base))
end)

T.finish()
