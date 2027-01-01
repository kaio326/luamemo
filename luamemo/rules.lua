-- luamemo.rules
-- The rules a repository keeps for coding agents, read from the files the agents' own tools read: which files there are,
-- what each says, and which source files each one is about.
--
--   read(root, opts)     → files, problems | nil, why
--                          root: the project's directory. opts.nested: paths (relative to root) that may hold rules of a
--                          subfolder; of these the ones is_nested names are taken. Finding them takes a walk of the whole
--                          tree, which is left to who has made one. opts.known: the files of an earlier read; one that
--                          still says the same is given back as it is, the same table, unless the files before it leave
--                          more or less room for its patterns now (MAX_PATTERN_BYTES).
--                          problems: { { path, why } }, what could not be used as it is written, for a person to read.
--   is_nested(rel)       → may this file hold rules of a subfolder? (AGENTS.md, CLAUDE.md, .claude/rules/… below one)
--   covering(files, rel) → those of `files` written for the source file `rel`, a nearer folder's first. Rules for every
--                          file are not among them.
--   about(file)          → what it is about, on one line of at most ABOUT_BYTES: its patterns, or its description | nil:
--                          `when` says it all
--
-- A file: { path = relative to root, tool = "claude" | "copilot" | "cursor" | "agents" | "gemini",
--           when = "always"    for every task
--                | "paths"     for the files `covers` matches
--                | "described" when the task fits its `description` (Cursor, Copilot)
--                | "manual"    only when a person names it: it says neither (Cursor, Copilot)
--                | "none"      for some files, or it may be, but which can't be told: none of its patterns can be used, or
--                              they, or the lines they may be in, can't be read. `problems` says why,
--           covers = patterns ("paths") | nil, parts = them, ready to match | nil, description = text | nil,
--           folder = the subfolder whose rules these are | "", text = the whole file, problems = { why, … } }
--           (and unsaid, left, spent, cut: how it was read, for `read` alone)
-- `covers` is the same for every tool: relative to `folder`, braces written out, a pattern a line of the list. Between "/"s,
-- "*" is any run of characters, "?" one, "[abc]" one of these, "\" takes the next as it is; "**" is any number of folders,
-- at the end anything below. The tools' own notations differ (read in their documentation, 2026-12-31):
--   Claude Code   paths, a list or a string with commas; "*.md" without a "/" is any folder's, "/*.md" the top folder's
--   Copilot       applyTo, a string with commas; "*.md" is the top folder's; without it a person has to name the file
--   Cursor        globs, a string with commas, "*.md" the top folder's; alwaysApply: true makes them count for nothing
--   AGENTS.md     no notation: a subfolder's is about the files below it, as a subfolder's CLAUDE.md is, and a file of its
--                 .claude/rules that names none
--
-- The files come with the repository, so they are read as data: nothing in them is run, no path in them is opened, and a
-- file or folder that is a link to a place outside the project is not read (one inside it is: some keep one folder of rules
-- for all tools), nor one to a file that can hold a credential. A problem costs that file or pattern, never the rest. How
-- long a file takes grows as its length does, whatever it says, and what is kept of all their patterns has one limit.

local util         = require("luamemo.util")
local markdown     = require("luamemo.markdown")
local front_matter = require("luamemo.front_matter")
local fs           = require("luamemo.native.fs")

local M = {}

M.MAX_FILES    = 300    -- rule files read of one project
M.MAX_DEPTH    = 8      -- folders inside each other that are looked into below a rule folder
M.MAX_FOLDERS  = 300    -- and all of them together
M.MAX_PATTERNS = 1000   -- patterns one file's braces are written out to (Claude Code's own limit)
-- The length of all patterns of a project's files, written out, with those in between, whose braces are not all written out
-- yet, and PATTERN_COST for each one written out: a pattern's letters are kept one by one, and every lookup tries it, however
-- short it is.
M.MAX_PATTERN_BYTES = 256 * 1024
M.PATTERN_COST = 32
M.MAX_SAID     = 10     -- problems told of one file's patterns
M.ABOUT_BYTES  = 100    -- of about's text

-- One file each, at its place in the project
local FILES = {
    { "CLAUDE.md", "claude" }, { ".claude/CLAUDE.md", "claude" }, { "CLAUDE.local.md", "claude" },
    { "AGENTS.md", "agents" }, { "GEMINI.md", "gemini" },
    { ".github/copilot-instructions.md", "copilot" }, { ".cursorrules", "cursor" },
}
-- Folders of rule files, their subfolders too. key: what names the files a rule is about; any_folder: is a pattern without
-- a "/" any folder's?; without: what a file is that names none
local FOLDERS = {
    { dir = ".claude/rules", ext = ".md", tool = "claude", key = "paths", any_folder = true, without = "always" },
    { dir = ".github/instructions", ext = ".instructions.md", tool = "copilot", key = "applyTo", without = "manual" },
    { dir = ".cursor/rules", ext = ".mdc", tool = "cursor", key = "globs", without = "manual" },
}
local NESTED = { ["AGENTS.md"] = "agents", ["CLAUDE.md"] = "claude" }

-- ---------------------------------------------------------------------------
-- Front matter: the few keys used here
-- ---------------------------------------------------------------------------

-- key's value → a list of texts | nil (not there, or empty), and when it is there, or may be, but can't be read: the problem
-- to tell.
-- patterns: a text that is no list is cut at its commas ("a,b" in one pair of quotes too).
local function field(front, key, patterns)
    local value, why = front_matter.value(front, key)
    if value == nil then return nil end
    if value and patterns and not value.list and value[1] then
        value = not value.block and value.loose ~= "colon" and front_matter.items(value[1])
    elseif value and value.loose == "quotes" then value = false end
    if not value then
        return nil, ("its `%s` can't be read%s"):format(key, why and ": " .. why or patterns and " as a list or a text" or " as a text")
    end
    return value[1] and value or nil
end

-- ---------------------------------------------------------------------------
-- Patterns
-- ---------------------------------------------------------------------------

-- The first group of braces with a comma in it: where it begins and ends, and its alternatives | nil
-- One pass: the groups that are open lie on a stack, so a thousand of them, never closed, cost no more than their text.
local function brace_group(p)
    local open, first = {}, nil   -- a group: { from, to, commas = where its own are }
    local i = 1
    while i <= #p do
        local c = p:sub(i, i)
        if c == "\\" then i = i + 1
        elseif c == "{" then open[#open + 1] = { from = i, commas = {} }
        elseif c == "," then
            local group = open[#open]
            if group then group.commas[#group.commas + 1] = i end
        elseif c == "}" and #open > 0 then
            local group = table.remove(open)
            group.to = i
            if #group.commas > 0 and (not first or group.from < first.from) then first = group end
            if first and #open == 0 then break end   -- (none that begins before it can still end)
        end
        i = i + 1
    end
    if not first then return nil end
    local parts, from = {}, first.from + 1
    for _, comma in ipairs(first.commas) do
        parts[#parts + 1] = p:sub(from, comma - 1)
        from = comma + 1
    end
    parts[#parts + 1] = p:sub(from, first.to - 1)
    return first.from, first.to, parts
end
M._brace_group = brace_group

-- p with its braces written out → list, what it counts of MAX_PATTERN_BYTES | nil: more than `max` patterns, or `max_bytes`
local function expand(p, max, max_bytes)
    local out, todo, bytes = {}, { p }, #p
    while #todo > 0 do
        if #out + #todo > max or bytes > max_bytes then return nil end
        local q = table.remove(todo)
        local s, e, parts = brace_group(q)
        if not s then out[#out + 1], bytes = q, bytes + M.PATTERN_COST
        else
            for i = #parts, 1, -1 do
                local one = q:sub(1, s - 1) .. parts[i] .. q:sub(e + 1)
                todo[#todo + 1], bytes = one, bytes + #one
                if #out + #todo > max or bytes > max_bytes then return nil end
            end
        end
    end
    if bytes > max_bytes then return nil end
    return out, bytes
end

-- A tool's pattern as `covers` has it | nil: it names no file
local function cover_of(p, any_folder)
    p = p:gsub("^%./", "")
    local rooted = p:sub(1, 1) == "/"
    p = p:gsub("^/+", "")
    if p == "" then return nil end
    if any_folder and not rooted and p ~= "**" and not p:find("/", 1, true) then p = "**/" .. p end
    if p:sub(-1) == "/" then p = p .. "**" end
    return p
end

-- One character of UTF-8 (or a byte that begins none)
local CHAR = "[%z\1-\127\192-\255][\128-\191]*"
local function chars(s)
    local out = {}
    for c in s:gmatch(CHAR) do out[#out + 1] = c end
    return out
end

local ANY_FOLDERS, STAR, ONE = {}, {}, {}   -- "**", "*", "?"

-- "[…]" at i of the characters cs → a function (character) → is it one of these, where it ends | nil: no such thing here
local function bracket(cs, i)
    local j, negated, ranges = i + 1, false, {}
    if cs[j] == "!" or cs[j] == "^" then negated, j = true, j + 1 end
    local first = j
    while cs[j] and (cs[j] ~= "]" or j == first) do
        if cs[j] == "\\" and cs[j + 1] then j = j + 1 end
        local lo, hi = cs[j], cs[j]
        if cs[j + 1] == "-" and cs[j + 2] and cs[j + 2] ~= "]" then
            hi = cs[j + 2]
            j = j + 2
        end
        ranges[#ranges + 1] = { lo, hi }
        j = j + 1
    end
    if not cs[j] then return nil end
    return function(c)   -- (UTF-8 sorts as its characters do)
        for _, r in ipairs(ranges) do if c >= r[1] and c <= r[2] then return not negated end end
        return negated
    end, j
end

-- A pattern of `covers`, ready to match → its parts between the "/"s, each ANY_FOLDERS or a list of characters, STAR, ONE
-- and brackets | nil: a "[" that is never closed
local function compile(p)
    local parts = {}
    for part in (p .. "/"):gmatch("([^/]*)/") do
        if part == "**" then
            if parts[#parts] ~= ANY_FOLDERS then parts[#parts + 1] = ANY_FOLDERS end
        else
            local cs, items, i = chars(part), {}, 1
            while cs[i] do
                local c = cs[i]
                if c == "\\" and cs[i + 1] then i = i + 1; items[#items + 1] = cs[i]
                elseif c == "*" then if items[#items] ~= STAR then items[#items + 1] = STAR end
                elseif c == "?" then items[#items + 1] = ONE
                elseif c == "[" then
                    local set, last = bracket(cs, i)
                    if not set then return nil end
                    items[#items + 1], i = set, last
                else items[#items + 1] = c end
                i = i + 1
            end
            parts[#parts + 1] = items
        end
    end
    -- ("src/**" is what is below src, at least one name: not a file called src)
    if parts[#parts] == ANY_FOLDERS then parts[#parts + 1] = { STAR } end
    return parts
end
M._compile = compile

-- Does the wildcard sequence `pat` match the whole of `seq`? any: the item of pat that stands for any run; one(item, x):
-- does another item match the element x? Only the last run is ever tried again, longer: a run that starts further on
-- includes whatever an earlier one could still give. So no pattern takes more than #pat · #seq steps.
local function matches(pat, seq, any, one)
    local p, s, run_p, run_s = 1, 1, nil, nil
    while s <= #seq do
        if pat[p] == any then
            run_p, run_s = p, s
            p = p + 1
        elseif pat[p] ~= nil and one(pat[p], seq[s]) then
            p, s = p + 1, s + 1
        elseif run_p then
            run_s = run_s + 1
            p, s = run_p + 1, run_s
        else
            return false
        end
    end
    while pat[p] == any do p = p + 1 end
    return p > #pat
end

local function same_char(item, c)
    if item == ONE then return true end
    if type(item) == "function" then return item(c) end
    return item == c
end
local function same_part(items, cs) return matches(items, cs, STAR, same_char) end

local function path_matches(parts, path) return matches(parts, path, ANY_FOLDERS, same_part) end

local function split_path(rel)
    local out = {}
    for part in rel:gmatch("[^/]+") do out[#out + 1] = chars(part) end
    return out
end

-- Does it match every file there is ("**", "**/*")?
local function is_everything(parts)
    return #parts == 2 and parts[1] == ANY_FOLDERS and #parts[2] == 1 and parts[2][1] == STAR
end

-- ---------------------------------------------------------------------------
-- The files
-- ---------------------------------------------------------------------------

-- Why nothing is read at the real path `at`, where a link may have led | nil: it is in the project, whose real path is root
local function outside(root, at)
    if at ~= root and not util.below(root, at) then return "it is a link to a place outside the project: not read" end
end

-- Why the folder with the real path `at` is not looked into, coming from the one with the real path `from` | nil: it may be.
-- A link leads anywhere: only a folder of this project will do, and not one that `from` is in (a circle, and at the top
-- the whole project).
local function no_way(root, from, at)
    if from == at or util.below(at, from) then return "it is a link to a folder it is in: not followed" end
    return outside(root, at)
end

-- The rule files below the folder `rel` (its subfolders too), added to look.out, one more than MAX_FILES at most.
-- at: its real path; look: { root = the project's real path, ext, say, out, been = the real paths looked into,
-- folders = how many }
local function in_folder(look, rel, at, depth)
    if look.been[at] then return end   -- (two links to one folder)
    if look.folders == M.MAX_FOLDERS then
        if not look.full then look.say(rel, ("not looked into, nor any after it: %d folders are the most"):format(look.folders)) end
        look.full = true
        return
    end
    look.been[at], look.folders = true, look.folders + 1
    for _, name in ipairs(fs.names(at) or {}) do
        if #look.out > M.MAX_FILES then return end
        local here, there = rel .. "/" .. name, at .. "/" .. name
        local is_link = util.readlink(there)
        local folder = is_link and util.real_dir(there) or not is_link and fs.names(there) and there or nil
        local why = is_link and folder and no_way(look.root, at, folder)
        if not folder then
            if name:sub(-#look.ext) == look.ext then look.out[#look.out + 1] = here end
        elseif why then look.say(here, why)
        elseif depth == M.MAX_DEPTH then look.say(here, ("not looked into: more than %d folders inside each other"):format(depth))
        else in_folder(look, here, folder, depth + 1) end
    end
end

-- The rule is about everything below `folder` ("": the whole project)
local function about_folder(file, folder)
    if folder == "" then file.when = "always"; return end
    file.when, file.covers, file.parts = "paths", { "**" }, { compile("**") }
end

-- When the rule counts, from its front matter: fills file.when, .covers, .parts, .description, .problems, .unsaid (how many
-- more there are), .spent (what the patterns gone through count of file.left, whatever the file turns out to be about) and
-- .cut (was one refused?). place: a FOLDERS entry; folder: what its patterns are relative to, and what it is about at most
local function read_scope(file, place, folder)
    local function say(why)
        if #file.problems < M.MAX_SAID then file.problems[#file.problems + 1] = why else file.unsaid = file.unsaid + 1 end
    end
    local fm = markdown.front_matter(file.text)
    if place.without == "always" then about_folder(file, folder) else file.when = place.without end
    if not fm then return end
    local front = front_matter.read(fm)
    local described, no_description = field(front, "description")
    described = util.trim(util.printable(table.concat(described or {}, ", "), " "))
    file.description = described ~= "" and described or nil
    if place.tool == "cursor" then
        local always, no_always = field(front, "alwaysApply")
        if always and always[1]:lower() == "true" then file.when = "always"; return end
        if no_always then say(no_always) end
    end

    local patterns, unread = field(front, place.key, true)
    if unread then
        say(unread)
        file.when, file.covers, file.parts = "none", nil, nil
        return
    end
    if not patterns then
        if file.when == "manual" and file.description then file.when = "described"
        elseif file.when == "manual" and no_description then say(no_description) end
        return
    end
    local covers, parts = {}, {}
    for _, p in ipairs(patterns) do
        local shown = util.clip(p, 80)
        if p:sub(1, 1) == "!" then
            say(("the pattern %s leaves files out, which none of these tools documents: not used"):format(shown))
        else
            local written_out, size = expand(p, M.MAX_PATTERNS - #covers, file.left - file.spent)
            if not written_out then
                -- (Nor any after it: each could take as long to refuse. Said even after MAX_SAID others: it is about more
                -- than one pattern, and there is one at most.)
                file.problems[#file.problems + 1] = ("its patterns, with their braces written out, are more than %d, or too "
                    .. "many or too long together with those of the files before it: %s is not used, nor any after it"):format(
                    M.MAX_PATTERNS, shown)
                file.cut = true
                break
            end
            file.spent = file.spent + size
            local before, wrong = #covers, nil
            for _, q in ipairs(written_out) do
                local cover = cover_of(q, place.any_folder)
                local compiled = cover and compile(cover)
                if compiled then
                    covers[#covers + 1], parts[#parts + 1] = cover, compiled
                    if folder == "" and is_everything(compiled) then file.when = "always"; return end
                else
                    wrong = wrong or (cover and "has a [ that is never closed: it matches nothing" or "names no file")
                end
            end
            if wrong then say(("%s %s %s"):format(#covers > before and "a part of the pattern" or "the pattern", shown, wrong)) end
        end
    end
    if #covers == 0 then file.when, file.covers, file.parts = "none", nil, nil; return end
    file.when, file.covers, file.parts = "paths", covers, parts
end

-- Is what was read of the file's patterns what would be read of them now, with `left` of MAX_PATTERN_BYTES?
local function still_right(file, left)
    return file.left == left or not file.cut and file.spent <= left
end

-- The rules a file in a subfolder can hold → tool, FOLDERS entry | nil, the subfolder | nil: it holds none
local CLAUDE = FOLDERS[1]
local CLAUDE_BELOW = "^(.-)/" .. CLAUDE.dir:gsub("%p", "%%%0") .. "/."
local function nested_place(rel)
    local above = rel:match(CLAUDE_BELOW)
    if above and rel:sub(-#CLAUDE.ext) == CLAUDE.ext then return CLAUDE.tool, CLAUDE, above end
    local folder, name = rel:match("^(.+)/([^/]+)$")
    if folder and NESTED[name] then return NESTED[name], nil, folder end
end

function M.is_nested(rel) return nested_place(rel) ~= nil end

function M.read(root, opts)
    local real = util.canonical(root .. "/")
    if not real then return nil, "no such directory: " .. tostring(root) end
    local under = real == "/" and "/" or real .. "/"
    local files, problems, full = {}, {}, false
    -- (both are printed among other lines, for agents and people, and both can hold what the repository says)
    local function say(path, why) problems[#problems + 1] = { path = util.printable(path), why = util.printable(why) } end
    local seen = {}   -- [a file's real path] = { always = is it for every task, folders = { [a folder it is about] = true } }
    local known = {}
    for _, f in ipairs(opts and opts.known or {}) do known[f.path] = f end
    local left = M.MAX_PATTERN_BYTES   -- (for the patterns of the files not read yet)

    -- place: a FOLDERS entry | nil: a file that is about everything below `folder`
    local function add(rel, tool, place, folder)
        -- (the name is printed wherever the rules are)
        if util.printable(rel) ~= rel then
            return say(rel, "a line break or another control character, or a byte that is no character, in its name: not read")
        end
        -- (realpath(3) in one call; false where there is none)
        local at = util.realpath(under .. rel)
        if at == false then at = util.canonical(under .. rel) end
        if not at then return end
        local why_not = outside(real, at)
        if why_not then return say(rel, why_not) end
        if require("luamemo.index.walker").is_secret(util.below(real, at) or "") then
            return say(rel, "it is a link to a file that can hold a credential: not read")
        end
        -- (AGENTS.md is often a link to CLAUDE.md, or the other way round. A link in another folder makes the same text the
        -- rules of that folder too.)
        local was = seen[at]
        if was and (was.always or was.folders[folder]) then return end
        if #files == M.MAX_FILES then
            if not full then say(rel, ("not read, nor any after it: %d rule files are the most"):format(M.MAX_FILES)) end
            full = true
            return
        end
        local text, why = fs.read(at, markdown.MAX_FILE_BYTES)
        if not text then return say(rel, "it can't be read: " .. tostring(why)) end
        local file = known[rel]
        if not file or file.text ~= text or not still_right(file, left) then
            file = { path = rel, tool = tool, text = text, folder = folder, problems = {}, unsaid = 0, left = left, spent = 0 }
            if place then read_scope(file, place, folder) else about_folder(file, folder) end
        end
        left = left - file.spent
        was = was or { folders = {} }
        was.folders[folder], was.always = true, file.when == "always"
        seen[at] = was
        for _, w in ipairs(file.problems) do say(rel, w) end
        if file.unsaid > 0 then say(rel, ("something is wrong with %d more of its patterns"):format(file.unsaid)) end
        files[#files + 1] = file
    end

    for _, f in ipairs(FILES) do add(f[1], f[2], nil, "") end   -- (one that is not there adds nothing)
    for _, place in ipairs(FOLDERS) do
        local at = util.real_dir(under .. place.dir)
        -- (the folder, or the one above it, may be a link: from the project's own folder)
        local why = at and no_way(real, real, at)
        local look = { root = real, ext = place.ext, say = say, out = {}, been = {}, folders = 0 }
        if why then say(place.dir, why) elseif at then in_folder(look, place.dir, at, 1) end
        for _, rel in ipairs(look.out) do add(rel, place.tool, place, "") end
    end
    for _, rel in ipairs(opts and opts.nested or {}) do
        local tool, place, folder = nested_place(rel)
        if tool then add(rel, tool, place, folder) end   -- (.claude/CLAUDE.md, the project's own, has been read above)
    end
    return files, problems
end

function M.covering(files, rel)
    rel = rel:gsub("/+", "/"):gsub("^/", "")
    -- What rel is below a folder, ready to match | false: it is not below it. Most files are about the same few folders.
    local tails = { [""] = split_path(rel) }
    local function below(folder)
        if tails[folder] == nil then
            local rest = util.below(folder, rel)
            tails[folder] = rest and split_path(rest) or false
        end
        return tails[folder]
    end
    local out = {}
    for n, f in ipairs(files) do
        local path = f.when == "paths" and below(f.folder)
        if path then
            for _, parts in ipairs(f.parts) do
                if path_matches(parts, path) then out[#out + 1] = { f, n }; break end
            end
        end
    end
    table.sort(out, function(a, b)
        local da, db = #a[1].folder, #b[1].folder
        if da ~= db then return da > db end
        return a[2] < b[2]
    end)
    for i, o in ipairs(out) do out[i] = o[1] end
    return out
end

function M.about(file)
    local text = ""
    if file.when == "paths" then
        for i, cover in ipairs(file.covers) do
            text = text .. (i > 1 and ", " or "") .. (file.folder ~= "" and file.folder .. "/" or "") .. cover
            if #text > M.ABOUT_BYTES then break end
        end
    elseif file.when == "described" then text = file.description end
    text = util.trim(util.printable(text, " "))
    return text ~= "" and util.clip(text, M.ABOUT_BYTES) or nil
end

return M
