-- luamemo.markdown
-- A Markdown document's front matter and its sections, for what is kept as memories a section at a time: an org's
-- directives (luamemo.federation.directives), a repository's rules (luamemo.rules) and its README (memo calibrate). Pure:
-- text in, tables out. The text can be anyone's: whatever it holds, the time grows as its length does.
--
--   front_matter(text)   → the text between the leading "---" lines | nil (there is none), the document after it
--   sections(text, name, deepest) → { { key, title, heading, body }, ... }
--
-- A section is every ATX heading of level 1 to `deepest` (2: `#` / `##`) with text under it; the title of one below level 1
-- carries its document's title for context ("Security — Passwords"), heading is its own words (nil: text before the first
-- heading, titled by the file's name). Deeper headings stay inside their section, `#` lines inside fenced code are text,
-- and front matter is dropped. key is "<name>#<slug>", the same for as long as the heading keeps its words; a repeated
-- heading's gets "-2", "-3" …

local util = require("luamemo.util")
local trim = util.trim

local M = {}

local MAX_HEADING = 300   -- bytes of a heading's words: a document's title stands in the title and the key of all its sections
local BLANK, HASH = { [9] = true, [32] = true }, { [35] = true }
-- `s` without the bytes of `set` at its end (one by one: a pattern that ends in "[ \t]*$" goes over every run of blanks in
-- the line again and again, their length squared)
local function without_end(s, set)
    local to = #s
    while set[s:byte(to)] do to = to - 1 end
    return s:sub(1, to)
end

-- A line's heading → its level, its words | nil: it is none, or has no words
local function heading_of(line, deepest)
    local hashes, words = line:match("^(#+)[ \t]+(.*)$")
    if not hashes or #hashes > deepest then return nil end
    words = without_end(words, BLANK)
    -- (a closing run of "#" only when a blank stands before it: "## C#" keeps its own)
    local open = without_end(words, HASH)
    if open ~= words and (open == "" or BLANK[open:byte(-1)]) then words = without_end(open, BLANK) end
    if words ~= "" then return #hashes, util.cut_utf8(words, MAX_HEADING) end
end

M.MAX_FILE_BYTES = 1024 * 1024   -- a document read for its sections: a larger one is refused

local function slugify(s)
    local x = s:lower():gsub("[^%w]+", "-"):gsub("^%-+", ""):gsub("%-+$", "")
    return x ~= "" and x or "section"
end

-- Without a byte-order mark, lines ended by "\n" alone
local function plain(text) return (tostring(text or ""):gsub("^\239\187\191", ""):gsub("\r\n?", "\n")) end

function M.front_matter(text)
    text = plain(text)
    if not text:find("^%-%-%-[ \t]*\n") then return nil, text end
    local from = text:find("\n", 1, true)
    -- (from the newline that ends the first marker: an empty front matter closes on the next line)
    local s, e = text:find("\n%-%-%-[ \t]*\n", from)
    if not s then s, e = text:find("\n%-%-%-[ \t]*$", from) end
    if not s then return nil, text end
    return text:sub(from + 1, s), text:sub(e + 1)
end

function M.sections(text, name, deepest)
    deepest = deepest or 2
    local _
    _, text = M.front_matter(text)
    local doc_title = ((name:gsub("[/\\]+$", ""):match("[^/\\]+$")) or name):gsub("%.[^%.]+$", "")
    local out, seen = {}, {}
    local h1
    local cur = { level = 0, lines = {} }
    local function flush()
        local body = trim(table.concat(cur.lines, "\n"))
        if body == "" then return end
        local title, slug
        if cur.level == 0 then title, slug = h1 or doc_title, "_"
        elseif cur.level == 1 then title, slug = cur.heading, slugify(cur.heading)
        else
            title = h1 and (h1 .. " — " .. cur.heading) or cur.heading
            slug  = (h1 and (slugify(h1) .. "/") or "") .. slugify(cur.heading)
        end
        local n = (seen[slug] or 0) + 1
        seen[slug] = n
        if n > 1 then slug = slug .. "-" .. n end
        out[#out + 1] = { key = name .. "#" .. slug, title = title, heading = cur.heading, body = body }
    end
    local fence
    for line in (text .. "\n"):gmatch("([^\n]*)\n") do
        local f = line:match("^ ? ? ?(```+)") or line:match("^ ? ? ?(~~~+)")
        local level, heading
        if not fence and not f then level, heading = heading_of(line, deepest) end
        if f then
            if not fence then fence = f elseif f:sub(1, 1) == fence:sub(1, 1) and #f >= #fence then fence = nil end
            cur.lines[#cur.lines + 1] = line
        elseif level then
            flush()
            if level == 1 then h1 = heading end
            cur = { level = level, heading = heading, lines = {} }
        else
            cur.lines[#cur.lines + 1] = line
        end
    end
    flush()
    return out
end

return M
