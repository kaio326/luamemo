-- luamemo.front_matter
-- The values in a rule file's front matter (luamemo.markdown takes it off the document), read as the tools they are written
-- for read them: YAML, as far as such files use it, and what is no YAML but common there: a pattern that begins with "*" or
-- "{", quoted ones with commas between them, a description with a ": " in it. Pure: text in, tables out. The text can be
-- anyone's: whatever it holds, the time grows as its length does.
--
--   read(text)        → front: for value() alone
--   value(front, key) → nil      the key is not there
--                       false, why | nil    it is there, or may be, but can't be read: nobody should go on as if it were not
--                                there. why: what is in the way, where that is not the value itself
--                       { list = true, texts … }      "[a, b]" or a block of "- " lines; an empty text is left out
--                       { block = true, text }        a text behind "|" or ">"
--                       { loose = "quotes", text }    a text in quotes with more behind it ("'a', 'b'"): all as it stands
--                       { loose = "colon", text }     holds a ": ", which YAML allows in quotes only
--                       { text }                      any other, without its quotes and comment; { } when nothing is there
--   items(text)       → the texts between its commas, not those in quotes or braces | nil: can't be read
--
-- Keys are those of the outermost level. A line there that begins with a key ends the value above it, whatever that one has
-- left open: so each line belongs to one value and is read for that one only, and a mistake costs the value it is in. (YAML
-- wants the further lines of a value indented.) A value may take more than one line: they are joined by a blank. A key named
-- in a line that is no part of a value that can be read, nor of another key's own keys, is there and can't be read. ("? key"
-- can be taken for no key's own where it is the first below it; a "?" alone on its line is looked for at the outermost level
-- only.)

local util = require("luamemo.util")

local M = {}

M.MAX_BYTES = 64 * 1024   -- of a front matter that is read (the longest of 313 in public repositories: 905)

-- ---------------------------------------------------------------------------
-- Texts and lists, read from a place in the whole text
-- ---------------------------------------------------------------------------

-- Several lines as one
local function fold(s)
    if not s:find("\n", 1, true) then return util.trim(s) end
    local out = {}
    for line in s:gmatch("[^\n]+") do
        line = util.trim(line)
        if line ~= "" then out[#out + 1] = line end
    end
    return table.concat(out, " ")
end

-- The first place from i on that is neither blank nor in a comment | nil. (Where a text could begin a "#" begins a comment,
-- whatever is in front; within one it needs a blank there.)
local function content(s, i)
    while i do
        i = s:find("%S", i)
        if not i or s:sub(i, i) ~= "#" then return i end
        i = s:find("\n", i, true)
    end
end

-- Does an anchor ("&a [x]") or a tag ("!!str x") begin at i? It is no part of the value; a single "!" is: a pattern's "not".
local function is_marked(s, i) return s:find("^&", i) ~= nil or s:find("^!!", i) ~= nil end

-- Is this text, written without quotes, an alias: "*name" for what has an "&name"? anchors: the names there are, as keys.
-- (Any other "*name" is a pattern.)
local function is_alias(text, anchors) return anchors[text:match("^%*(.+)$")] ~= nil end

-- The text in quotes that begin at i → text, the place behind it | nil: they are never closed
local function quoted(s, i)
    local quote = s:sub(i, i)
    local special = quote == '"' and '["\\\n]' or "['\n]"
    local out, from = {}, i + 1
    while true do
        local at = s:find(special, from)
        if not at then return nil end
        local c, piece, behind = s:sub(at, at), s:sub(from, at - 1), s:sub(at + 1, at + 1)
        from = at + 2
        if c == "\n" or c == "\\" and behind == "\n" then
            -- (a line's end is one blank with those around it; behind a "\" it is none)
            out[#out + 1] = c == "\\" and piece or util.trim("." .. piece):sub(2) .. " "
            from = s:find("%S", at + 1) or #s + 1
        elseif c == "\\" then
            out[#out + 1] = piece .. ((behind == "n" or behind == "t") and " " or behind:find('["\\/]') and behind or c .. behind)
        elseif quote == "'" and behind == "'" then out[#out + 1] = piece .. "'"
        else
            out[#out + 1] = piece
            return table.concat(out), at + 1
        end
    end
end

-- A text without quotes that begins at i, up to the next comma that is not in braces → text, the place behind it | nil: it
-- can't be read. listed: it is one of a "[…]" list, which a "]", if it closes no bracket of the text's own, or a comment ends
-- too, and where "key: value" is no text; else a "\" takes the next character as it is.
local function bare(s, i, listed)
    local brackets, braces, at = 0, 0, i
    while true do
        at = s:find("[,%[%]{}:#\\]", at)
        if not at then return fold(s:sub(i)), #s + 1 end
        local c = s:sub(at, at)
        if c == "{" then braces = braces + 1
        elseif c == "}" then braces = math.max(0, braces - 1)
        elseif c == "," and brackets == 0 and braces == 0 then return fold(s:sub(i, at - 1)), at
        elseif not listed then
            if c == "\\" then at = at + 1 end
        elseif c == "[" then brackets = brackets + 1
        elseif c == "]" and brackets > 0 then brackets = brackets - 1
        elseif c == "]" or c == "#" and s:find("^%s", at - 1) then return fold(s:sub(i, at - 1)), at
        elseif c == ":" and (at == #s or s:find("^%s", at + 1)) then return nil end
        at = at + 1
    end
end

-- The texts between commas from i on, up to the end of s, or, when anchors are given (as is_alias takes them), those of a
-- "[…]" list up to the "]" that closes it → texts, the place behind them | nil: they can't be read
local function texts(s, i, anchors)
    local out, listed = {}, anchors ~= nil
    local function go_on(from) if listed then return content(s, from) end return s:find("%S", from) end
    i = go_on(i)
    while i do
        local c, text = s:sub(i, i), nil
        if c == "]" and listed then return out, i + 1 end
        if c ~= "," then
            if c == '"' or c == "'" then text, i = quoted(s, i)
            elseif not listed then text, i = bare(s, i, false)
            elseif c ~= "[" and not is_marked(s, i) then   -- (a list in the list is no text)
                text, i = bare(s, i, true)
                if text and is_alias(text, anchors) then return nil end
            end
            if not text then return nil end
            if text ~= "" then out[#out + 1] = text end
            i = go_on(i)
            c = i and s:sub(i, i)
        end
        if c == "," then i = go_on(i + 1)
        elseif i and not (c == "]" and listed) then return nil end
    end
    if not listed then return out, #s + 1 end
end

function M.items(text) return (texts(text, 1)) end

-- ---------------------------------------------------------------------------
-- The block, line by line
-- ---------------------------------------------------------------------------

-- What of `line` from i on is no comment → text, was there one?
local function uncommented(line, i)
    local at = i
    while true do
        at = line:find("#", at, true)
        if not at then return util.trim(line:sub(i)), false end
        if at == 1 or line:find("^%s", at - 1) then return util.trim(line:sub(i, at - 1)), true end
        at = at + 1
    end
end

-- Does a "- " begin at i? Does the text hold a "key: value"?
local function is_item(line, i) return line:find("^%-%s", i) ~= nil or line:sub(i) == "-" end
local function has_pair(text) return (text .. " "):find(":%s") ~= nil end

-- The key a line's text begins with, at i → key, where its value may begin | nil: it begins with none
local function key_of(line, i)
    if line:find("^[\"']", i) then
        local key, behind = quoted(line, i)
        behind = key and line:match("^[ \t]*:()", behind)
        if behind and (behind > #line or line:find("^%s", behind)) then return key, behind end
    elseif not line:find("^[%[%]{},]", i) and not is_item(line, i) then
        local colon = (line .. " "):find(":%s", i)
        local key = colon and util.trim(line:sub(i, colon - 1)) or ""
        if key ~= "" and not key:find("%s#") then return key, colon + 1 end
    end
end

-- How a line begins whose key YAML takes for another than the one that stands there, or for several: "? key", a tag, an anchor
-- or an alias, a "\" in quotes, "<<" (the keys of another mapping), and a whole "{…}"
local ODD_KEYS = { "^%?%s", "^%?$", "^[!&*{]", '^"[^"]*\\', "^<<[ \t]*:" }

local function not_understood(where, line) return ("%s is not understood: %s"):format(where, util.clip(util.trim(line.text), 80)) end

-- One value's lines, `first` (its key's) to `last` → its value, the line behind it | nil: it can't be read.
-- lines: the block's; at: where the key's line goes on; s: the block
local function value_of(s, lines, first, last, at, anchors)
    local base, shift = lines[first].indent, lines[first].from - 1
    local own = s:sub(shift + 1, lines[last].from + #lines[last].text - 1)
    local function place(n) return lines[n].from - shift end   -- where line n begins in `own`
    -- The first line from n on that is no comment → the line | nil, its number
    local function line_at(n)
        while n <= last and lines[n].comment do n = n + 1 end
        return n <= last and lines[n] or nil, n
    end

    -- The value whose text begins at the place i of line n; a text goes on over the lines indented by more than `limit`
    local function one(n, i, limit)
        local line = lines[n]
        local c, rest, commented = line.text:sub(i, i), uncommented(line.text, i)
        if c == "[" or c == '"' or c == "'" then
            local value, behind
            if c == "[" then value, behind = texts(own, place(n) + i, anchors) else value, behind = quoted(own, place(n) + i - 1) end
            if not value then return nil end
            local ends = n
            while ends < last and place(ends + 1) < behind do ends = ends + 1 end
            if not content(lines[ends].text, behind - place(ends) + 1) then
                if c ~= "[" then value = { value } else value.list = true end
                return value, ends + 1
            elseif c ~= "[" and ends == n then return { loose = "quotes", rest }, n + 1 end
            return nil
        elseif is_marked(line.text, i) or is_item(line.text, i) then return nil
        elseif rest:find("^[|>][%d+-]*$") then
            local out = {}
            n = n + 1
            local indent = math.max(limit + 1, n <= last and lines[n].indent or 0)   -- (its first line's)
            while n <= last and lines[n].indent >= indent do
                out[#out + 1] = util.trim(lines[n].text)
                n = n + 1
            end
            return { block = true, table.concat(out, " ") }, n
        end
        local out, loose = { rest }, has_pair(rest) and "colon" or nil
        while true do
            local more, k = line_at(n + 1)
            if not more or more.indent <= limit then break end
            if commented or k > n + 1 then return nil end   -- (a comment ends the text)
            n = k
            rest, commented = uncommented(more.text, 1)
            if has_pair(rest) then return nil end
            out[#out + 1] = rest
        end
        local text = table.concat(out, " ")
        if is_alias(text, anchors) then return nil end
        return { loose = loose, text }, n + 1
    end

    -- The value of "- " lines, all indented alike, the first of them line n
    local function block(n)
        local indent, out = lines[n].indent, { list = true }
        while true do
            local line
            line, n = line_at(n)
            if not line or line.indent ~= indent or not is_item(line.text, indent + 1) then return out, n end
            local i = content(line.text, indent + 2)
            if not i then   -- (its text begins on the next line, if it has any)
                line, n = line_at(n + 1)
                i = line and line.indent > indent and line.indent + 1
            end
            if i then
                local value
                value, n = one(n, i, indent)
                if not value or value.list or value.block or value.loose then return nil end
                if value[1] ~= "" then out[#out + 1] = value[1] end
            end
        end
    end

    local begins = content(lines[first].text, at)
    if begins then return one(first, begins, base) end
    local below, n = line_at(first + 1)
    if below and below.indent >= base and is_item(below.text, below.indent + 1) then return block(n) end
    if not below or below.indent <= base then return {}, first + 1 end
    local value, behind = one(n, below.indent + 1, base)
    if value and not value.loose then return value, behind end   -- (else it has keys of its own)
end

-- Of the lines below the key on line `head`, up to `last`, whose value can't be read: calls lose(line) for each that is not
-- about that key's own keys. They are its own where a key begins what is below it, or the "- " item they are in, and never
-- when the value begins on the key's line (inline) or the line is further left than the key.
local function lose_below(lines, head, last, inline, lose)
    local below, items, own = nil, false, false
    for n = head + 1, last do
        local line = lines[n]
        if not line.comment then
            local from = line.indent + 1
            local item = is_item(line.text, from)
            if not below then below, items = line, item end
            if line == below or line.indent < below.indent or items and line.indent == below.indent then
                own = not inline and line.indent == below.indent and item == items and line.indent >= lines[head].indent
                    and key_of(line.text, item and content(line.text, from + 1) or from) ~= nil
            end
            if not own then lose(line) end
        end
    end
end

function M.read(text)
    -- whys: why a key's value is false, where something else is the cause; strange: the lines of no value that can be read;
    -- odd: why there may be keys that nobody can name | nil
    local front = { values = {}, whys = {}, strange = {}, odd = nil }
    if #text > M.MAX_BYTES then
        front.odd = ("the front matter is longer than %d bytes"):format(M.MAX_BYTES)
        return front
    end
    -- Its lines with something on them: { the line, where it begins in s, the blanks in front, is it a comment? }
    local s, lines, anchors = text:gsub("\r\n?", "\n"), {}, {}
    for from, line in s:gmatch("()([^\n]*)\n?") do
        local at = line:find("%S")
        if at then lines[#lines + 1] = { text = line, from = from, indent = at - 1, comment = line:sub(at, at) == "#" } end
    end
    -- (an "&" within a word, "R&D", begins none; behind a "," or ":" it is taken for one, as in "[a,&b c]": in "Q:&A" too)
    for name in ("\n" .. s):gmatch("[%s,:%[{]&([^%s,%[%]{}]+)") do anchors[name] = true end

    local keys, base = {}, nil   -- keys: { n = the line, key, at = where its value may begin }; base: the outermost indent
    for n, line in ipairs(lines) do
        if not line.comment then
            base = base or line.indent
            local key, at
            if line.indent == base then key, at = key_of(line.text, base + 1) end
            if key then keys[#keys + 1] = { n = n, key = key, at = at } end
        end
    end
    local function look_for_odd(line)
        for _, p in ipairs(front.odd and {} or ODD_KEYS) do
            if line.text:find(p, line.indent + 1) then front.odd = not_understood("it may be in a line that", line) end
        end
    end
    local function lose(line)
        front.strange[#front.strange + 1] = line
        if line.indent <= base then look_for_odd(line) end
    end

    for n = 1, keys[1] and keys[1].n - 1 or #lines do
        if not lines[n].comment then lose(lines[n]) end
    end
    for k, head in ipairs(keys) do
        local key, last, why = head.key, keys[k + 1] and keys[k + 1].n - 1 or #lines, nil
        look_for_odd(lines[head.n])
        local value, behind = value_of(s, lines, head.n, last, head.at, anchors)
        while value and behind <= last do   -- (a line that is left: the value was not what it looked like)
            if not lines[behind].comment then value, why = nil, not_understood("a line below it", lines[behind]) end
            behind = behind + 1
        end
        if not value then lose_below(lines, head.n, last, content(lines[head.n].text, head.at) ~= nil, lose) end
        if front.values[key] ~= nil then value, why = nil, "it is there twice" end   -- (which one counts?)
        front.values[key], front.whys[key] = value or false, why
    end
    return front
end

function M.value(front, key)
    local value = front.values[key]
    if value then return value end
    if value == false then return false, front.whys[key] end
    for _, line in ipairs(front.strange) do   -- ("{paths: [a]}", "paths:a", "paths: a" below a text, "? paths")
        if line.text:find("%f[%w_]" .. key .. "[\"']?[ \t]*:") or line.text:find("^%s*%?%s+[\"']?" .. key .. "[\"']?%f[%z%s]") then
            return false, not_understood("its line", line)
        end
    end
    if front.odd then return false, front.odd end
end

return M
