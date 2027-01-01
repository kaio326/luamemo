-- luamemo.fields — a language model's answer as named strings, valid JSON by construction (plan Phase 8.2):
-- { "title": "…", "body": "…" }. The model is started inside the object, at its first string, and writes its own first
-- choices; this finds where each string ends, and writes the JSON itself. So the text always parses, whatever a small
-- model forgets, and no word is traded for a second choice that happens to fit, as masking its tokens would.
--
-- Where a string ends. When the object goes on after a string's first `"` as JSON has it, the string is read as JSON,
-- whatever the others are: it ends there, and after the last one the model is stopped. But models leave out the backslash
-- of a quotation mark, He said "no", and quote objects and code, {"a": "b"}. Such a string is read by one rule, the same
-- for each. A `"` can end it when the object goes on after it: before the next string with that one's name, after the last
-- string with its `}` (or more than one: some models write one too many). Fields nobody asked for may stand between
-- (models add them): they are gone over, and left out, when their values are JSON or nearly so (value_end) and their names
-- have no `\`. Of those places the end is
--   * the one with the fewest `{` of the text open: what a text quotes, it closes;
--   * of these, before the next string: one with a string under its name, then one with something else there;
--     after the last string: one whose `}` ends the answer (commas, braces and a closing code fence may follow); then one
--     whose `}` ends a line; then a `"` that ends the answer itself, its `}` forgotten; then one before another field,
--     whatever comes after that; then one whose `}` has more text on its line;
--   * of these, the first.
-- With a `{` still open, the last string ends only where the answer or a line does, with no field between (a text may
-- name a `{` and never close it).
--
-- An answer cut short may lack its end. A string read as JSON is finished; the last one, when a `}` that ends its line or
-- another field's name follows. Any other must have ended with no `{` open; and after the last one the model must have
-- gone on after the object: below a `}` that has no other `"` on the rest of its line; or past a whole field nobody asked
-- for, with the next one's name or the `}`. Some models go on up to their limit. So an answer is read this way while it is
-- written, too, and the model is stopped once it is whole.
--
-- Some models give the body as a list, an object, a number or null. There is no string to read then, and the answer is
-- not whole. After a title read as JSON the model is stopped where such a value begins, if no more than 256 bytes (FRAME)
-- of other fields stand between the two; else it is found at the end.
--
-- What still leads astray. A text can be read too long or too short, and count as finished all the same, for one of these
-- reasons:
--   * It has a `{` that it does not close. Every brace counts, one in quotation marks, too, but none in a field gone over.
--   * Another `"` in it can be the end: `"x", "body": "y"` before the next string, `"x"}` and `"x", "a": 5` in the last. Only
--     outside of any `{`, or at the text's first `"` without a backslash.
--   * A `"` after it can be the end: one in a field that is not gone over, say, `"note": "the "x" one"`, or in text on the
--     line of the object's `}`, or below it, `Of "x" }`.
--   * Its own `"` cannot be the end: the object does not go on after it by the rule above. A field that is not gone over
--     stands before the next string, say, or the `}` is forgotten and text follows. Or the text ends in a single `\`, which
--     makes that `"` one of the text's. Or there is none: the model stopped inside the last string, or was cut short there.
-- With none of them it is read as it was written. With one it depends on the rest: the best end is taken (when nothing can
-- be one, that of the answer), and while the answer is written, the best so far.
--
-- What is written. Raw line breaks and other control characters, a `\` that starts no escape, half a surrogate pair and
-- bytes that are not UTF-8 are written as JSON allows (such a byte, and a character cut short, as U+FFFD).
-- Whether a string says anything is not judged here (summarizers/_common.summary_of does that).
--
--   local r = fields.reader(names)        names: { "title", "body" }, in the order they are asked for
--       r:open()       → what the answer starts with: `{ "title": "`
--       r:take(piece)  → true once there is nothing more to read, and the model can be stopped. At once when every string so
--                        far was read as JSON, with no more than 256 bytes (FRAME) between two of them: the line the object
--                        ends on is there, or the name of a field after the last string, or the next one asked for is no
--                        string. Else when the answer is whole as one cut short: that is looked at when 64 bytes are
--                        there, and then each time it is an eighth longer.
--       r:finish(cut)  → { name = string }, the object as JSON, true when every string was finished. The answer is all
--                        there, or cut short (cut): then the last string holds what was written until then. "" for a
--                        string not reached.
--
--   local r = fields.run(m, tok, prompt, names, opts)     the own engine's answer, read as it is written
--       prompt: text in the model's chat format, the model's turn opened (chat.wrap) · m, tok, opts: generate.run's
--       (its on_token sees the model's tokens, not the start it was given)
--   → generate.run's result with `text` the object as JSON and `values` its strings by name. `ended` is "stop" when
--     every string was finished: the only whole answer; "partial" when one was not, though the model stopped by itself or
--     was stopped at a value that is no string; else generate.run's reason ("length", …). Any answer parses; one cut
--     short holds what was written until then.
--   → nil, why: as generate.run

local json = require("luamemo.json")
local util = require("luamemo.util")

local M = {}

-- ── Where a string ends ─────────────────────────────────────────────────────────────────────────────────────────

-- An answer s as the end of one string is looked for in it: before the string next_name, or the last one (nil). ended: the
-- answer is all there. A text can have a field's name after every `"`, and each would go over all that follows it; so what
-- was gone over is kept here, by its place, and nothing is gone over twice:
--   tail: from here on there is nothing but blanks, commas, braces and a closing code fence (false: more may come)
--   ends: where the list or the object that begins at a place ends; false: it does not
--   fields: true where the value of a field nobody asked for begins
--   braces: what goes_on says of the `}` at a place, and the place after it and those that follow it at once
local function view(s, next_name, ended)
    local tail = ended and (s:match("^.*[^%s,}`]()") or 1)
    return { s = s, next_name = next_name, tail = tail, ends = {}, fields = {}, braces = {} }
end

-- What the `}` at the place i of the view v ends: "line" or "more", as goes_on has them; nil when a `"` comes next (one
-- quoted, `"}"`) or nothing yet. And the place after it and those that follow it at once.
local function after_braces(v, i)
    local s, braces, on = v.s, v.braces, i
    while not braces[on] and s:byte(on) == 125 do on = on + 1 end
    local run = braces[on]
    if not run then
        run = { on = on }
        if s:find('^[^"]', on) then run.how = s:find("^[ \t]*[\r\n]", on) and "line" or "more" end
    end
    for k = i, on - 1 do braces[k] = run end
    return run.how, run.on
end

-- How the object goes on after the place p of the view v, and the place after that. nil: it does not, or not yet.
--   before the next string: "next", with that string · "other", with something else under its name (no place: there is no
--   string to read) · "between", with a field nobody asked for (the place where its value begins)
--   after the last string: "line", with a `}` that ends a line · "more", with a `}` and more text on the line · "field",
--   with a field nobody asked for (the same place)
--   in an answer that is all there, also: "end", with nothing but commas, braces and a closing code fence, and a `}` among
--   them · "mark", with no `}` left
local function goes_on(v, p)
    local s, next_name = v.s, v.next_name
    local i = s:match("^%s*()", p + 1)
    if next_name then
        local c, on = s:match('^,%s*"' .. next_name .. '"%s*:%s*(%S)()', i)
        if c then return c == '"' and "next" or "other", c == '"' and on or nil end
    else
        if v.tail and i >= v.tail then return s:find("}", i, true) and "end" or "mark", #s end
        local brace = s:match("^,?%s*()}", i)               -- (a comma or a brace too many: some models write them)
        if brace then return after_braces(v, brace) end
    end
    local on = s:match('^,%s*"[^"\\%c]+"%s*:%s*()', i)
    return on and (next_name and "between" or "field"), on
end

-- The last place of the JSON value that begins at the place i of the view v; nil: there is none, or not all of it. (More
-- than JSON has is let through: a number is any run of a number's characters, so 2026-12-28 is one; in a list or an object
-- a bracket closes either kind, and commas and colons can stand anywhere or be missing.)
local function value_end(v, i)
    local s, ends = v.s, v.ends
    local begun = {}                                        -- the lists and objects that i stands in, the innermost last
    while true do
        local c, last = s:sub(i, i), ends[i]
        if last == nil then
            if c == '"' then
                last = s:find('["\\]', i + 1)
                while last and s:byte(last) == 92 do last = s:find('["\\]', last + 2) end
            elseif c == "{" or c == "[" then begun[#begun + 1], last = i, i
            elseif (c == "}" or c == "]") and #begun > 0 then
                last = i
                ends[table.remove(begun)] = i
            else
                local on = s:match("^%-?%d[%d.eE+-]*()", i)
                    or s:match("^true()", i) or s:match("^false()", i) or s:match("^null()", i)
                last = on and on - 1
            end
        end
        if not last then
            for _, at in ipairs(begun) do ends[at] = false end
            return nil
        end
        if #begun == 0 then return last end
        i = s:match("^[%s,:]*()", last + 1)
    end
end

-- The same as goes_on, past the fields nobody asked for: the value of the first begins at `on`. → how, the place after
-- that, after how many fields the object goes on, and the last place of these. Still "between" or "field", and no last
-- place: what follows is not JSON, or not all there (or, after the last string, more text is on the line of the `}`), or
-- was gone over before: a `"` among fields that led nowhere is no better an end than the one before them.
local function past_fields(v, on)
    local how, fields = v.next_name and "between" or "field", 0
    while not v.fields[on] do
        v.fields[on] = true
        local last = value_end(v, on)
        local then_how, then_on
        if last then then_how, then_on = goes_on(v, last) end
        if not then_how then break end
        on, fields = then_on, fields + 1
        if then_how == "more" then break end
        if then_how ~= how then return then_how, on, fields, last end
    end
    return how, on, fields
end

-- The ends to choose from, the best first; a `{` of the text open is worse than any of it.
local RANK = { next = 0, other = 1, ["end"] = 0, line = 1, mark = 2, field = 3, more = 4 }
local OPEN = 5
-- Does the object go on as JSON has it after a string's first `"`? (With more text on its line it may be the string's own.)
local function as_json(how) return RANK[how] and how ~= "more" end

-- How good a `"` is as the end, by the rule at the top: the lowest is the best. nil: it cannot be the end. cut: the answer
-- s was cut short, or is still being written.
local function rank_of(s, how, on, fields, open, cut)
    if how ~= "next" and how ~= "other" then
        if open > 0 and (cut or how == "field" or how == "more") then return nil end
        if cut and fields > 0 then how = "line"
        elseif cut and (how == "field" or (s:match('^[^"\r\n]*()[\r\n]', on) or #s) >= #s) then return nil end
    end                                             -- (cut: no other `"` on the line of the `}`, and more below it)
    return OPEN * open + RANK[how]
end

-- Where the string that starts at `from` ends → the place of its `"`, that of the next string (nil: there is none to
-- read), and whether that is sure: it ends there as JSON has it, or with no `{` open.
local function string_end(s, from, next_name, cut)
    local open, first, i = 0, true, from
    local best, at, next_at = math.huge, nil, nil
    local v = view(s, next_name, not cut)
    while true do
        local p = s:find('["\\{}]', i)
        if not p then return at, next_at, best < OPEN end
        local c = s:sub(p, p)
        i = p + 1
        if c == "\\" then i = s:find('^["\\]', i) and i + 1 or i
        elseif c == "{" then open = open + 1
        elseif c == "}" then open = math.max(open - 1, 0)
        else
            local how, on = goes_on(v, p)
            local fields, last = 0, nil
            if how == "between" or how == "field" and open == 0 then
                how, on, fields, last = past_fields(v, on)
                if last then i = last + 1 end               -- (none of the fields' own marks is the end)
            end
            if first and as_json(how) then return p, on, true end
            first = false
            local rank = RANK[how] and rank_of(s, how, on, fields, open, cut)
            if rank and rank < best then best, at, next_at = rank, p, on end
        end
    end
end

-- The strings of an answer as they were written, and whether every one was finished. s: the answer and a line break, as
-- its last line ends, too; one still being written as it is: it may go on after a `}`.
local function strings(s, names, cut)
    local raw, from, whole = {}, 1, true
    for k = 1, #names do
        local at, next_at, sure = string_end(s, from, names[k + 1], cut)
        raw[k] = s:sub(from, (at or #s) - 1)
        whole = whole and (sure or not cut) and (next_at ~= nil or k == #names)     -- (a model that ends inside the last
        if not next_at then break end                                               -- one ends it)
        from = next_at
    end
    return raw, whole
end

-- ── What is written ─────────────────────────────────────────────────────────────────────────────────────────────

-- How many bytes the escape at the place p of s (a `\`) takes; 0 when it is none that JSON can keep as it is.
local function escape_length(s, p)
    if s:find('^["\\/bfnrt]', p + 1) then return 2 end
    local v = tonumber(s:match("^u(%x%x%x%x)", p + 1) or "0", 16)
    if v >= 0xD800 and v <= 0xDBFF then return s:find("^\\u[dD][c-fC-F]%x%x", p + 6) and 12 or 0 end
    return v > 0 and (v < 0xD800 or v > 0xDFFF) and 6 or 0
end

-- What a model wrote between the quotes → as JSON writes it. A NUL is left out, and \u0000 kept as its six characters:
-- a stored text with a NUL in it is cut there by whatever reads it as a C string. A `\` at the very end is left out, too:
-- the answer was cut before what it escapes.
local function escaped(s)
    s = s:gsub("%z", "")
    local out, i = {}, 1
    while true do
        local p = s:find('[%c"\\]', i)
        out[#out + 1] = s:sub(i, (p or 0) - 1)
        if not p then break end
        local c = s:sub(p, p)
        i = p + 1
        if c == '"' then out[#out + 1] = '\\"'
        elseif c == "\n" then out[#out + 1] = "\\n"
        elseif c ~= "\\" then out[#out + 1] = ("\\u%04x"):format(c:byte())
        elseif p < #s then
            local n = escape_length(s, p)
            out[#out + 1] = n > 0 and s:sub(p, p + n - 1) or "\\\\"
            i = p + math.max(n, 1)
        end
    end
    return util.fix_utf8(table.concat(out))
end

-- ── The reader ──────────────────────────────────────────────────────────────────────────────────────────────────

local R = {}
R.__index = R

-- How many bytes after a `"` are looked at while the answer is written. They are looked at again with every piece, so all of
-- a long run would take a time that grows with its square. An answer with more blanks or fields there is read as one cut
-- short, at the next look: the same strings, found later (a body that is no string, at the end).
local FRAME = 256

function M.reader(names)
    assert(type(names) == "table" and #names > 0, "fields: a list of names is needed")
    for _, name in ipairs(names) do
        assert(type(name) == "string" and name:match("^[%w_]+$"), "fields: a name is letters, digits and _")
    end
    -- s: the answer so far · as JSON it is read up to i, a place in the string number k · look: how long it is when it is
    -- next read as one cut short · raw: its strings, once that was enough
    return setmetatable({ names = names, s = "", i = 1, k = 1, look = 64 }, R)
end

function R:open() return '{ "' .. self.names[1] .. '": "' end

function R:take(piece)
    self.s = self.s .. piece
    while self.k <= #self.names do
        local p, next_name = self.s:find('["\\]', self.i), self.names[self.k + 1]
        if p and self.s:find("^\\.", p) then self.i = p + 2
        else
            local how, on
            if p then
                local v = view(self.s:sub(p, p + FRAME - 1), next_name, false)
                how, on = goes_on(v, 1)
                if how == "between" then how, on = past_fields(v, on) end
            end
            if not as_json(how) then
                self.i = p or #self.s + 1
                return self:_went_on()
            end
            self.i, self.k = on and p - 1 + on, how == "next" and self.k + 1 or #self.names + 1
        end
    end
    return true
end

-- Did the model go on after its object, in an answer that is not read as JSON to its end? Then its strings are kept for
-- finish. It is read as one cut short when 64 bytes are there, and then each time it has grown by an eighth: at the same
-- lengths, however it comes in pieces.
function R:_went_on()
    while #self.s >= self.look do
        local raw, whole = strings(self.s:sub(1, self.look), self.names, true)
        if whole then self.raw = raw; return true end
        self.look = math.floor(self.look * 1.125)
    end
    return false
end

function R:finish(cut)
    local raw, whole = self.raw, true
    if not raw then raw, whole = strings(self.s .. "\n", self.names, cut) end
    local parts = {}
    for k, name in ipairs(self.names) do parts[k] = ('"%s": "%s"'):format(name, escaped(raw[k] or "")) end
    local text = "{ " .. table.concat(parts, ", ") .. " }"
    return assert(json.decode(text)), text, whole
end

function M.run(m, tok, prompt, names, opts)
    local reader, on_token, done = M.reader(names), opts and opts.on_token, false
    local o = {}
    for k, v in pairs(opts or {}) do o[k] = v end
    o.on_token = function(id, piece)
        local go = on_token and on_token(id, piece)
        done = reader:take(piece)
        return not done and go
    end
    local r, why, what = require("luamemo.nn.generate").run(m, tok, prompt .. reader:open(), o)
    if not r then return nil, why, what end
    local whole
    r.values, r.text, whole = reader:finish(r.ended ~= "stop")
    if whole then r.ended = "stop" elseif done or r.ended == "stop" then r.ended = "partial" end
    return r
end

return M
