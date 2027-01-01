-- eval/tests/test_rules.lua
-- The repository's rule files (luamemo.rules, plan Phase 18), and the front matter luamemo.markdown takes off them:
--   A. which files are read, and what each is: every tool's places
--   B. which source files a rule is about: the examples in each tool's own documentation (read 2026-12-31)
--   C. the front matter as people write it: quotes, commas, lists, comments, what can't be read
--   C2. luamemo.front_matter by itself: the answers a YAML reader gives, and random lists read back
--   D. the matcher against a second one that follows the definition word for word, on random patterns and paths
--   E. a repository that means harm: links out of the project, patterns made to take forever, too many of anything
--   F. a document's front matter
--   G. read again: what did not change is not worked out twice
--   H. luamemo.native.fs, which lists and reads without a process
--
-- Run: luajit eval/tests/run.lua --only rules

package.path = "./?/init.lua;./?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("Repository rules")
local check, section = T.check, T.section
local rules, markdown = require("luamemo.rules"), require("luamemo.markdown")
local util, fs = require("luamemo.util"), require("luamemo.native.fs")
local q = util.shell_quote

-- The files read of a new project with these: { [path] = file }, problems, the list
local n = 0
local function read(files, nested)
    n = n + 1
    local root = H.project("rules-" .. n, files)
    local list, problems = rules.read(root, { nested = nested })
    assert(list, problems)
    local by = {}
    for _, f in ipairs(list) do by[f.path] = f end
    return by, problems, list, root
end
local function names(list)
    local out = {}
    for i, f in ipairs(list) do out[i] = f.path end
    return table.concat(out, " ")
end
local function said(problems)
    local out = {}
    for i, p in ipairs(problems) do out[i] = p.path .. ": " .. p.why end
    return table.concat(out, "\n")
end
-- Links and pipes, made in the project by a shell
local function make(root, script)
    assert(H.sh(("cd %s && %s && echo made"):format(q(root), script)):find("made"), "could not be made: " .. script)
end
-- Which of `paths` does a rule cover, written in the tool's folder with this front matter?
local PLACE = { claude = ".claude/rules/r.md", copilot = ".github/instructions/r.instructions.md", cursor = ".cursor/rules/r.mdc" }
local function covered(tool, front, paths)
    local by, problems, list = read({ [PLACE[tool]] = "---\n" .. front .. "\n---\n# R\nDo this.\n" })
    local out = {}
    for _, p in ipairs(paths) do if #rules.covering(list, p) > 0 then out[#out + 1] = p end end
    return table.concat(out, " "), by[PLACE[tool]], said(problems)
end

section("A. the places", function()
    local all = {
        ["CLAUDE.md"] = "a", [".claude/CLAUDE.md"] = "b", ["CLAUDE.local.md"] = "c", ["AGENTS.md"] = "d", ["GEMINI.md"] = "e",
        [".github/copilot-instructions.md"] = "f", [".cursorrules"] = "g",
        [".claude/rules/one.md"] = "h", [".claude/rules/deep/er/two.md"] = "i",
        [".github/instructions/three.instructions.md"] = "j", [".github/instructions/sub/four.instructions.md"] = "k",
        [".cursor/rules/five.mdc"] = "l", [".cursor/rules/sub/six.mdc"] = "m",
        -- none of these is one
        [".claude/rules/notes.txt"] = "x", [".github/instructions/plain.md"] = "x", [".cursor/rules/plain.md"] = "x",
        ["docs/rules/x.md"] = "x", ["README.md"] = "x", [".claude/settings.json"] = "{}",
    }
    local by, problems, list = read(all)
    check("each tool's files, and no other", #list == 13, names(list))
    check("nothing to complain about", #problems == 0, said(problems))
    local tools = { ["CLAUDE.md"] = "claude", ["AGENTS.md"] = "agents", ["GEMINI.md"] = "gemini", [".cursorrules"] = "cursor",
        [".github/copilot-instructions.md"] = "copilot", [".claude/rules/deep/er/two.md"] = "claude",
        [".github/instructions/sub/four.instructions.md"] = "copilot", [".cursor/rules/sub/six.mdc"] = "cursor" }
    for path, tool in pairs(tools) do check(path .. " is " .. tool .. "'s", by[path] and by[path].tool == tool) end
    check("the whole text is there", by[".claude/rules/one.md"].text == "h")
    check("a project's own file is for every task", by["CLAUDE.md"].when == "always" and by[".cursorrules"].when == "always")
    check("without a front matter: Claude's always, Copilot's and Cursor's by name only", by[".claude/rules/one.md"].when == "always"
        and by[".github/instructions/three.instructions.md"].when == "manual" and by[".cursor/rules/five.mdc"].when == "manual")
    check("rules for every file are not named for one", #rules.covering(list, "src/a.lua") == 0)

    local _, none, empty = read({ ["src/a.lua"] = "x" })
    check("a project without any: none, no complaint", #empty == 0 and #none == 0)
    check("no such directory is said", select(2, rules.read(H.tmp_path("not-there"))):find("no such directory", 1, true) ~= nil)

    -- a subfolder's own, found by whoever walked the tree
    local nested = { "AGENTS.md", "pkg/AGENTS.md", "pkg/web/AGENTS.md", "pkg/CLAUDE.md", "pkg/.claude/rules/w.md", "pkg/README.md",
        ".claude/CLAUDE.md", "gone/AGENTS.md", "we[ir]d/AGENTS.md" }
    local files = { ["pkg/.claude/rules/w.md"] = "---\npaths: \"*.ts\"\n---\nw" }
    for _, p in ipairs(nested) do if not p:find("^gone") and not files[p] then files[p] = "text of " .. p end end
    local _, _, found = read(files, nested)
    check("a subfolder's are read, one that is gone is not, a README never",
        names(found) == ".claude/CLAUDE.md AGENTS.md pkg/AGENTS.md pkg/web/AGENTS.md pkg/CLAUDE.md pkg/.claude/rules/w.md we[ir]d/AGENTS.md",
        names(found))
    check("… about what is below it, the nearest first", names(rules.covering(found, "pkg/web/x.ts"))
        == "pkg/web/AGENTS.md pkg/AGENTS.md pkg/CLAUDE.md pkg/.claude/rules/w.md", names(rules.covering(found, "pkg/web/x.ts")))
    check("… and about nothing beside it", names(rules.covering(found, "other/x.ts")) == "" and names(rules.covering(found, "pkgs/x.ts")) == "")
    check("a folder's name is no pattern", names(rules.covering(found, "we[ir]d/x.c")) == "we[ir]d/AGENTS.md"
        and names(rules.covering(found, "wei/x.c")) == "" and names(rules.covering(found, "weid/x.c")) == "")
    _, _, list = read({ ["we[ir]d/.claude/rules/r.md"] = "---\npaths: 'src/*.c'\n---\nr" }, { "we[ir]d/.claude/rules/r.md" })
    check("… nor in front of a rule's own patterns", #rules.covering(list, "we[ir]d/src/a.c") == 1 and #rules.covering(list, "wei/src/a.c") == 0
        and #rules.covering(list, "weid/src/a.c") == 0 and #rules.covering(list, "src/a.c") == 0, #list)
    -- one text for more than one place, by links
    local _, _, _, shared = read({ ["agents/rules/api.md"] = "---\npaths: 'src/*.c'\n---\napi", ["agents/rules/x/all.md"] = "all",
        ["AGENTS.md"] = "top", ["a/AGENTS.md"] = "both", ["b/x"] = "x" })
    make(shared, "mkdir .claude && ln -s ../agents/rules .claude/rules && ln -s ../a/AGENTS.md b/AGENTS.md && ln -s AGENTS.md a/CLAUDE.md "
        .. "&& ln -s ../AGENTS.md b/CLAUDE.md")
    local links, said_of = rules.read(shared, { nested = { "a/AGENTS.md", "a/CLAUDE.md", "b/AGENTS.md", "b/CLAUDE.md" } })
    check("a rule folder can be a link to one inside the project; a folder's rules count once, and for each folder they are linked into",
        names(links) == "AGENTS.md .claude/rules/api.md .claude/rules/x/all.md a/AGENTS.md b/AGENTS.md" and #said_of == 0, names(links) .. said(said_of))
    check("… each for its own files", names(rules.covering(links, "src/a.c")) == ".claude/rules/api.md"
        and names(rules.covering(links, "a/x")) == "a/AGENTS.md" and names(rules.covering(links, "b/x")) == "b/AGENTS.md")

    -- a subfolder's rule that names no files is about the subfolder's; the nearest first, whichever tool's
    _, _, list = read({ ["pkg/.claude/rules/all.md"] = "all", ["pkg/web/.claude/rules/ui.md"] = "---\npaths: '*.ts'\n---\nui",
        ["pkg/AGENTS.md"] = "pkg", [".claude/rules/top.md"] = "---\npaths: '*.ts'\n---\ntop" },
        { "pkg/AGENTS.md", "pkg/.claude/rules/all.md", "pkg/web/.claude/rules/ui.md" })
    check("a subfolder's rule without patterns is about the files below it", names(rules.covering(list, "pkg/a.c")) == "pkg/AGENTS.md pkg/.claude/rules/all.md"
        and names(rules.covering(list, "lib/a.c")) == "", names(rules.covering(list, "pkg/a.c")))
    check("a nearer folder's rules come first, a tool's folder too", names(rules.covering(list, "pkg/web/a.ts"))
        == "pkg/web/.claude/rules/ui.md pkg/AGENTS.md pkg/.claude/rules/all.md .claude/rules/top.md", names(rules.covering(list, "pkg/web/a.ts")))
    check("… however many \"/\" the path is written with", names(rules.covering(list, "/pkg//web///a.ts"))
        == names(rules.covering(list, "pkg/web/a.ts")), names(rules.covering(list, "/pkg//web///a.ts")))
    -- folders may be called anything
    local _, _, _, words = read({ ["always/AGENTS.md"] = "one text" })
    make(words, "mkdir web folders && ln -s ../always/AGENTS.md web/AGENTS.md && ln -s ../always/AGENTS.md folders/AGENTS.md")
    list = rules.read(words, { nested = { "always/AGENTS.md", "folders/AGENTS.md", "web/AGENTS.md" } })
    check("a folder called \"always\" is a folder", names(rules.covering(list, "web/x")) == "web/AGENTS.md"
        and names(rules.covering(list, "folders/x")) == "folders/AGENTS.md", names(list))

    -- what a rule is about, on one line
    by = read({ [".claude/rules/p.md"] = "---\npaths: ['src/*.c', 'lib/**']\n---\np", [".cursor/rules/d.mdc"] = "---\ndescription: \"for\27[2J forms\"\n---\nd",
        [".cursor/rules/m.mdc"] = "m", ["CLAUDE.md"] = "c", [".claude/rules/long.md"] = "---\npaths: 'x/{" .. ("name,"):rep(60) .. "z}'\n---\nl" })
    check("about: its patterns, or its description", rules.about(by[".claude/rules/p.md"]) == "src/*.c, lib/**"
        and rules.about(by[".cursor/rules/d.mdc"]) == "for [2J forms", rules.about(by[".cursor/rules/d.mdc"]))
    check("… nothing where it says neither, or is for every task", rules.about(by[".cursor/rules/m.mdc"]) == nil and rules.about(by["CLAUDE.md"]) == nil)
    check("… and never long", #rules.about(by[".claude/rules/long.md"]) <= rules.ABOUT_BYTES + 3)
    by = read({ [".claude/rules/p.md"] = "---\npaths: 'src/" .. ("n"):rep(500) .. "'\n---\np",
        [".cursor/rules/d.mdc"] = "---\ndescription: " .. ("word "):rep(100) .. "\n---\nd" })
    check("… nor for one long pattern, or a long description", #rules.about(by[".claude/rules/p.md"]) == rules.ABOUT_BYTES + 3
        and #rules.about(by[".cursor/rules/d.mdc"]) == rules.ABOUT_BYTES + 3, #rules.about(by[".claude/rules/p.md"]))
    by = read({ ["app/[id]/.claude/rules/r.md"] = "---\npaths: ['*.ts', '/x.c']\n---\nr", ["app/[id]/AGENTS.md"] = "a" },
        { "app/[id]/.claude/rules/r.md", "app/[id]/AGENTS.md" })
    check("a subfolder's: with the folder in front, by its name", rules.about(by["app/[id]/.claude/rules/r.md"]) == "app/[id]/**/*.ts, app/[id]/x.c"
        and rules.about(by["app/[id]/AGENTS.md"]) == "app/[id]/**", rules.about(by["app/[id]/.claude/rules/r.md"]))
end)

section("B. the documentation's own examples", function()
    -- tool, pattern, what it covers of the paths behind it (the rest it must not cover)
    local cases = {
        -- code.claude.com/docs/en/memory
        { "claude", "**/*.ts", "a.ts src/a.ts src/x/a.ts", "a.tsx src/ts" },
        { "claude", "src/**/*", "src/a src/x/y.c", "a lib/src/a src" },
        { "claude", "*.md", "README.md docs/a.md docs/x/b.md", "a.mdx md" },
        { "claude", "/*.md", "README.md", "docs/a.md docs/x/b.md" },
        { "claude", "src/components/*.tsx", "src/components/A.tsx", "src/components/x/A.tsx src/A.tsx" },
        { "claude", "src/**/*.{ts,tsx}", "src/a.ts src/x/a.tsx", "src/a.js a.ts" },
        { "claude", "{a,b}/{c,d}/*.{ts,tsx}", "a/c/x.ts b/d/x.tsx a/d/x.tsx", "a/b/x.ts a/x.ts c/a/x.ts" },
        -- docs.github.com, "Adding repository custom instructions"
        { "copilot", "app/models/**/*.rb", "app/models/a.rb app/models/x/y/a.rb", "app/a.rb" },
        { "copilot", "**/*.ts,**/*.tsx", "a.ts x/y/a.tsx", "a.js" },
        { "copilot", "*.py", "a.py", "src/a.py" },
        { "copilot", "**/*.py", "a.py src/x/a.py", "a.pyc" },
        { "copilot", "src/*.py", "src/a.py", "src/foo/bar.py a.py" },
        { "copilot", "src/**/*.py", "src/foo/bar/baz.py src/a.py", "a.py" },
        { "copilot", "**/subdir/**/*.py", "subdir/a.py parent/subdir/baz.py parent/subdir/x/y.py", "parent/a.py" },
        -- the page cursor.com sends its documentation's readers to
        { "cursor", "*.ts", "a.ts", "src/a.ts" },
        { "cursor", "**/*.ts", "a.ts src/a.ts", "a.tsx" },
        { "cursor", "src/**", "src/a src/x/y.c", "a src" },
        { "cursor", "docs/**/*.md, docs/**/*.mdx", "docs/a.md docs/x/a.mdx", "a.md" },
        { "cursor", "tailwind.config.*", "tailwind.config.js tailwind.config.ts", "tailwind.config x/tailwind.config.js" },
        -- the rest of the notation
        { "claude", "src/", "src/a src/x/b", "src a" },
        { "claude", "./src/*.c", "src/a.c", "a.c" },
        { "claude", "a/**/b/**", "a/b/c a/x/b/c a/x/y/b/c/d", "a/b a/x/b" },
        { "claude", "a/**/**/b", "a/b a/x/y/b", "a/bb" },
        { "claude", "/a?c.[ch]", "abc.c axc.h a\195\169c.c", "ac.c abbc.c abc.d" },
        { "claude", "/[!a-c]*", "d zz \195\169", "a bb" },
        { "claude", "/[]x]", "] x", "[]x]" },
        { "claude", "/\\*\\[1\\]", "*[1]", "a1 *1" },
        { "claude", "/x{a}{}y", "x{a}{}y", "xay" },
        { "claude", "/{a,{b,c}d}", "a bd cd", "b d {a" },
        { "claude", ".github/**", ".github/workflows/ci.yml", "github/x" },
    }
    for _, c in ipairs(cases) do
        local key = c[1] == "claude" and "paths" or c[1] == "copilot" and "applyTo" or "globs"
        local paths = {}
        for p in (c[3] .. " " .. c[4]):gmatch("%S+") do paths[#paths + 1] = p end
        local got, file, why = covered(c[1], ("%s: '%s'"):format(key, c[2]), paths)
        check(("%s: %s"):format(c[1], c[2]), got == c[3] and file.when == "paths" and why == "", ("covers %q %s"):format(got, why))
    end
    for tool, front in pairs({ claude = "paths: '**'", copilot = 'applyTo: "**"', cursor = "globs: '**/*'" }) do
        local got, file = covered(tool, front, { "a" })
        check(tool .. ": a pattern for every file is a rule for every task", got == "" and file.when == "always" and file.covers == nil)
    end
end)

section("C. the front matter", function()
    local paths = { "a.ts", "b.tsx", "c, d.ts", "e#f.ts", "g.lua" }
    local same = {   -- the tool, its front matter, what it covers
        { "claude", 'paths:\n  - "*.ts"\n  - "*.tsx"', "a.ts b.tsx c, d.ts e#f.ts" },
        { "claude", "paths:\n- '*.ts'   # the sources\n\n# more\n- '*.tsx'\nother: 1", "a.ts b.tsx c, d.ts e#f.ts" },
        { "claude", 'paths: ["a.ts", b.tsx]', "a.ts b.tsx" },
        { "claude", 'paths: ["a.ts"]  # one', "a.ts" },
        { "claude", 'paths: "a.ts,b.tsx"', "a.ts b.tsx" },
        { "claude", 'paths:\n  - "c, d.ts"', "c, d.ts" },
        { "claude", "paths: e#f.ts # a comment", "e#f.ts" },
        { "claude", "name: x\npaths: '*.{ts,tsx}'\ndescription: y", "a.ts b.tsx c, d.ts e#f.ts" },
        { "cursor", "description:\nglobs: *.ts,*.tsx\nalwaysApply: false", "a.ts b.tsx c, d.ts e#f.ts" },
        { "cursor", 'globs: "a.ts", "b.tsx"', "a.ts b.tsx" },
        { "cursor", 'globs: ["a.ts", "b.tsx"]', "a.ts b.tsx" },
        { "cursor", "globs: {a,g}.{ts,lua}", "a.ts g.lua" },
        { "copilot", 'applyTo: "a.ts, b.tsx"\nexcludeAgent: "code-review"', "a.ts b.tsx" },
    }
    for _, c in ipairs(same) do
        local got, _, why = covered(c[1], c[2], paths)
        check(("%s: %s"):format(c[1], (c[2]:gsub("\n", " / "))), got == c[3] and why == "", ("covers %q %s"):format(got, why))
        got = covered(c[1], (c[2]:gsub("\n", "\r\n")), paths)
        check("… the same with Windows line ends", got == c[3], got)
    end
    local function is(tool, front, when, description, problem)
        local _, f, why = covered(tool, front, {})
        check(("%s: %s → %s"):format(tool, (front:gsub("\n", " / ")), when), f.when == when and f.description == description
            and (problem and why:find(problem, 1, true) ~= nil or not problem and why == ""), f.when .. " " .. why)
    end
    is("cursor", "alwaysApply: true\nglobs: '*.ts'", "always")
    is("cursor", "description: RPC conventions\nalwaysApply: false", "described", "RPC conventions")
    is("cursor", 'description: "a: b" # why\nglobs:', "described", "a: b")
    is("cursor", "alwaysApply: false\nglobs:\ndescription:", "manual")
    is("copilot", "description: tests", "described", "tests")
    is("copilot", "excludeAgent: x", "manual")
    is("claude", "title: x", "always")
    is("claude", "description: naming", "always", "naming")
    is("claude", "paths: []", "always")
    is("cursor", "description: >-\n  RPC\n  conventions # 1\nalwaysApply: false", "described", "RPC conventions # 1")
    is("cursor", "description: RPC\n\n  conventions # why\nglobs:", "described", "RPC conventions")
    is("cursor", "description: Use it: always", "described", "Use it: always")
    is("cursor", "description: 'RPC", "manual", nil, "`description` can't be read")
    is("cursor", "description: 'RPC' x", "manual", nil, "`description` can't be read")
    is("claude", "description: 'x", "always")   -- (it does not depend on that one: nothing to say)
    is("claude", "description: 'x\ntitle: y", "always")
    -- what is in the way is named, where it is not the value itself
    is("cursor", "description: 'RPC\nglobs:\nalwaysApply: true", "always")   -- (a mistake costs the value it is in)
    is("cursor", "alwaysApply: true\nglobs", "manual", nil, "`alwaysApply` can't be read: a line below it is not understood: globs")
    is("cursor", "alwaysApply: true\nthe first\nand more", "manual", nil, "a line below it is not understood: the first")
    is("claude", "alwaysApply: true\npaths: a.ts", "paths")   -- (Cursor's key alone)
    is("cursor", "alwaysApply: true\nalwaysApply: true", "manual", nil, "`alwaysApply` can't be read: it is there twice")
    is("cursor", "description: RPC\nalwaysApply: 'true' x", "described", "RPC", "`alwaysApply` can't be read as a text")
    is("cursor", "globs: a.ts\nalwaysApply:true", "none", nil, "`globs` can't be read: a line below it is not understood: alwaysApply:true")
    is("cursor", "description: RPC\nalwaysApply:true", "manual", nil, "`description` can't be read: a line below it is not understood: alwaysApply:true")
    is("claude", "description:\n  Notes for the API\n  paths: src/**", "none", nil, "`paths` can't be read: its line is not understood: paths: src/**")
    is("claude", "!!str paths: a.ts", "none", nil, "`paths` can't be read: it may be in a line that is not understood: !!str paths: a.ts")
    is("claude", "title: x\n? owner\n: me\n? team\n: us", "none", nil, "`paths` can't be read: it may be in a line that is not understood: ? owner")
    is("claude", "  description:\npaths: src/**", "none", nil, "`paths` can't be read: its line is not understood: paths: src/**")
    local _, long_, told = covered("claude", "title: y\n  " .. ("long "):rep(2000) .. "paths: a", {})
    check("a line that is named is cut", long_.when == "none" and told:find("its line is not understood: long long", 1, true) ~= nil and #told < 300, #told)
    is("claude", "description: " .. ("x"):rep(64 * 1024), "none", nil, "`paths` can't be read: the front matter is longer than 65536 bytes")
    for _, blank in ipairs({ '" "', "''", '"\t"', "|", "# none" }) do is("cursor", "description: " .. blank, "manual") end
    -- what can't be read is said, and the rule is one about no file: it names some, so it is not one for every task
    for _, bad in ipairs({ "paths: 'a.ts", "paths: 'a.ts' x", "paths: [a.ts", "paths: ['a.ts'] x", "paths: ['a.ts\n  b.ts]",
        "paths: ['a.ts',\ndescription: ']'", "paths: |\n  a.ts", "paths:\n  first: a.ts", "paths: a.ts: b.ts" }) do
        local _, f, why = covered("claude", bad, {})
        check(("%s: not to be read, and not for everything"):format((bad:gsub("\n", " / "))), f.when == "none" and rules.about(f) == nil
            and why:find("`paths` can't be read", 1, true) ~= nil, f.when .. " " .. why)
    end
    is("cursor", "description: RPC\nglobs: ['a.ts'", "none", "RPC", "`globs` can't be read")
    -- a value may take more than one line
    is("cursor", 'description: "RPC # 1"  # why', "described", "RPC # 1")
    for _, front in ipairs({ "paths: ['a.ts', # one, two\n        'b.tsx']", "paths: [\n  a.ts,\n  b.tsx, # not, g.lua\n]",
        "paths: [don't.ts, # it, g.lua\n  a.ts, b.tsx]", "paths: [\n  a.ts, b.tsx # ]\n]", "paths: # both\n\n  ['a.ts',\n\n  # 'g.lua',\n'b.tsx'\n]\ndescription: x",
        "paths: a.ts,\n  b.tsx", "paths: \"a.ts,\n  b.tsx\"", "paths:\n# both\n- a.ts\n\n- b.tsx" }) do
        for _, text in ipairs({ front, (front:gsub("\n", "\r\n")) }) do
            local got, _, why = covered("claude", text, paths)
            check(("over several lines: %s"):format((text:gsub("\r?\n", " / "))), got == "a.ts b.tsx" and why == "", got .. " " .. why)
        end
    end
    local got, f, why = covered("claude", "paths: ['[a.ts', 'b.tsx', '!g.lua']", paths)
    check("a pattern that is wrong costs itself only, and is said", got == "b.tsx" and f.when == "paths"
        and why:find("[a.ts has a [ that is never closed", 1, true) ~= nil and why:find("!g.lua leaves files out", 1, true) ~= nil, got .. "\n" .. why)
    for front, problem in pairs({ ["paths: '[a.ts'"] = "never closed", ["paths: '!a.ts'"] = "leaves files out", ["paths: ['/', './']"] = "/ names no file" }) do
        got, f, why = covered("claude", front, paths)
        check(front .. ": without any right one the rule is about no file, not about everything", got == "" and f.when == "none"
            and rules.about(f) == nil and why:find(problem, 1, true) ~= nil, f.when .. " " .. why)
    end
    got, f, why = covered("claude", "paths: ['b.tsx', '{,/}']", paths)
    check("what is wrong with a pattern is said once", got == "b.tsx" and select(2, why:gsub("names no file", "")) == 1, why)
    got, f, why = covered("claude", "paths: [" .. ("'!x', "):rep(40) .. "b.tsx]", paths)
    check("of many wrong ones the first, and how many more", got == "b.tsx" and #f.problems == rules.MAX_SAID
        and why:find(("something is wrong with %d more of its patterns"):format(40 - rules.MAX_SAID), 1, true) ~= nil, why)
    got, f, why = covered("claude", "paths: [" .. ("'!x', "):rep(12) .. "'" .. ("{a,b}"):rep(12) .. "', b.tsx, a.ts]", paths)
    check("that none after one is used is said, however many problems came before it", got == "" and f.when == "none" and #f.problems == rules.MAX_SAID + 1
        and why:find("nor any after it", 1, true) ~= nil and why:find("wrong with 2 more", 1, true) ~= nil, why)
    for pattern, problem in pairs({ ["{b.tsx,a.ts,}"] = "a part of the pattern {b.tsx,a.ts,} names no file",
        ["{b.tsx,a.ts,[c}"] = "a part of the pattern {b.tsx,a.ts,[c} has a [ that is never closed", ["{[c,/}"] = ": the pattern {[c,/} has a [ that is never closed" }) do
        got, f, why = covered("claude", "paths: ['" .. pattern .. "', 'g.lua']", paths)
        check(pattern .. ": is all of the pattern wrong, or a part of it?", got == (pattern:find("^{b") and "a.ts b.tsx g.lua" or "g.lua")
            and why:find(problem, 1, true) ~= nil and #f.problems == 1, got .. " " .. why)
    end
end)

-- What PyYAML 6 answers to the same block, where it does ("unread": it refuses it, or it is no list of texts; in the rows of
-- "another spelling" it reads them, and this reader says that it can't)
section("C2. the values of a front matter", function()
    local front_matter = require("luamemo.front_matter")
    local function value(text, key)
        local v = front_matter.value(front_matter.read(text), key or "paths")
        if not v then return v == nil and "absent" or "unread" end
        return (v.list and "list" or v.block and "block" or v.loose or "text") .. ": " .. table.concat(v, " | ")
    end
    for _, c in ipairs({
        { "paths: 'it''s # x' # y", "text: it's # x" }, { 'paths: "say \\"hi\\" # 1"', 'text: say "hi" # 1' }, { 'paths: "a\\\\b\\[c"', "text: a\\b\\[c" },
        { "paths: ['a',\"b # c\"]", "list: a | b # c" }, { "paths: [don't, 'x'#y\n , src/[id]/{a,b}.ts]", "list: don't | x | src/[id]/{a,b}.ts" },
        { "paths: [src/a \"b.ts, # one\n  c.ts]", "list: src/a \"b.ts | c.ts" }, { "paths: [#a,\n 'b']", "list: b" },
        { "paths: \"a\n\n  b \\\n   #c\"", "text: a b #c" }, { "paths: a\n  b # c\nq: 1", "text: a b" }, { "paths:\n  # c\n  a", "text: a" },
        { "paths:\n- a\n# c\n  # d\n-\n  b\n  c\n- ''\nq: 1", "list: a | b c" }, { "paths: >-\n  a # b\n\n  c\n # d\n# e", "block: a # b c" },
        { "paths:", "text: " }, { "paths: ''", "text: " }, { "paths: []", "list: " }, { "paths: a: b", "colon: a: b" }, { "paths: 'a', 'b'", "quotes: 'a', 'b'" },
        { "paths: a:b\n  c:d", "text: a:b c:d" }, { "paths: [src/[a,b].ts, c]", "list: src/[a,b].ts | c" }, { "x: y\n  xpaths: a", "absent" },
        { "paths: [src/a\n  b.ts, c]", "list: src/a b.ts | c" }, { 'paths: "a\\nb\\tc"', "text: a b c" }, { "paths:\n-\n- a", "list: a" },
        { "x: >\npaths: ['a']", "list: a" }, { "x: |-\n\npaths:\n  - a", "list: a" }, { "paths: '&a'", "text: &a" }, { "paths: ['!!a', \"*b\"]", "list: !!a | *b" },
        { "paths: [a\n, 'b: c'\n]", "list: a | b: c" }, { "paths: !a", "text: !a" }, { "paths: *src\nx: a & b", "text: *src" },
        { "x: R &D\npaths: ['*D', *src]", "list: *D | *src" }, { "x: R &D\npaths: '*D'", "text: *D" },
        { "x: R&D\npaths: *D", "text: *D" }, { "x: R&D\npaths: [src/a, *D]", "list: src/a | *D" },
        -- the other keys, whatever they are
        { "x:\n  a: 1\n# c\n  paths: b", "absent" }, { "x:\n- 'paths': a\n  'b' c", "absent" }, { "x: 'a\n# paths: c\ny: 1", "absent" }, { "x: {\\: 1}", "absent" },
        { "paths: ['a']\nx.y: Read", "list: a" }, { "paths: ['a']\nallowed tools: Read", "list: a" }, { "paths: ['a']\n\"name\": Read", "list: a" },
        { "'paths':\n  - a", "list: a" }, { "  # c\n  paths:\n    - a\n  x: y", "list: a" }, { "x: 'a\n  paths: b'\npaths: c", "text: c" },
        { "x:\n  paths: a\ny:\n- paths: b\n  c: d", "absent" }, { "xpaths: a\npaths_: b\n# paths: c", "absent" },
        { "x:\n  - a\n  - paths: b\ny: c", "absent" }, { "x:\n- a: 1\n-\n- b: 2\n  paths: c", "absent" }, { "\"title\": x", "absent" },
        { "# paths: a\nx: y", "absent" }, { "x:\n- a: 1\n  paths: b", "absent" }, { "x: [\n  {a: b},\n  \"b\\\\c\"\n]\ny: c", "absent" },
        -- a value that is not read, or can't be, costs itself only, whatever it leaves open
        { "x: [a: b]\npaths: c", "text: c" }, { "x: ['a' b]\npaths: c", "text: c" }, { "x: [a, [b]]\npaths: c", "text: c" }, { "x: [&k a]\npaths: c", "text: c" },
        { "x: [\n  {a: b}\n]\npaths: c", "text: c" }, { "x: [\n  [a, b],\n  [c]\n]\npaths: d", "text: d" }, { "x:\n  - [a,\n     {b: c}]\npaths: d", "text: d" },
        { "x: [\npaths: a", "text: a" }, { "x: 'a\npaths:\n  - b", "list: b" }, { "x: 'a\n  b' c\npaths: d", "text: d" }, { "x:\n- [a,\n  'b' c]\npaths: d", "text: d" },
        -- there, and not to be read
        { "paths:\n['a']\nx: y", "unread" }, { "paths:\n[\n 'a'\n]", "unread" }, { "paths:\n\"a\"", "unread" }, { "paths:\na\nx: y", "unread" },
        { "paths:\n-a", "unread" }, { "paths:\n- a\n-b", "unread" }, { "paths:\n  - a\n- b", "unread" }, { "paths:\n  - a\n    - b: c", "unread" },
        { "paths:\n  - a\n - b", "unread" }, { "paths:\n  - [a]", "unread" }, { "paths:\n  - 'a' x", "unread" }, { "paths:\n  - a: b", "unread" },
        { "paths:['a']", "unread" }, { "paths:a", "unread" }, { "{paths: [a]}", "unread" }, { "x: y\n paths: a", "unread" }, { "paths:\n: a", "unread" },
        { "paths: a\n  x: y", "unread" }, { "paths: a # c\n  b", "unread" }, { "paths: 'a'\n  b", "unread" }, { "paths: - a", "unread" },
        { "paths: [a, [b]]", "unread" }, { "paths: [a: b]", "unread" }, { "paths: [a # c\n b]", "unread" }, { "paths: ['a' b]", "unread" },
        { "paths: [a", "unread" }, { "paths: 'a", "unread" }, { "paths: >\n   a\n  b", "unread" }, { "paths: a\npaths: b", "unread" }, { "paths:\n  x: y", "unread" },
        { "'paths':a", "unread" }, { "paths: a\n- b: c", "unread" }, { "paths: a\nb # c: d", "unread" }, { "paths: a\n  # c\n  b", "unread" },
        { "paths: 'a\n b' x", "unread" }, { "paths:\n  - a\nx - b", "unread" }, { "paths:\n  - |\n    a", "unread" }, { "paths: [a]\n  b", "unread" },
        { "paths:\n  'a'\n   b", "unread" }, { "paths:\n  - 'a'\n    b", "unread" },
        -- a line of the outermost level that looks like a key is one, in quotes or a list too (YAML wants those indented)
        { "paths: [a,\nb, 'c: d']", "unread" }, { "paths: 'a\nb: c'", "unread" },
        { "paths:\n- a: b", "unread" }, { "paths: |\n- a", "unread" }, { "paths: 'a\n  # b' x", "unread" },
        -- below a value that can't be read, and is no key's own
        { "x:\n    a: b\n  paths: c", "unread" }, { "x:\n  - a: 1\n paths: b", "unread" }, { "x:\n  - a: 1\n  paths: b", "unread" }, { "x: a\n  paths: b\n  c: d", "unread" },
        { "x:\n  a b\n  paths: c", "unread" }, { "x:\n- a\n  paths: b", "unread" }, { "x:\n  [a] b\n  paths:\n    - c", "unread" }, { "x:\n  'a' b\n  paths: c", "unread" },
        { "x: y\n  \"paths : a", "unread" },
        -- further left than the first key
        { "  x: y\npaths: a", "unread" }, { "  x:\npaths: a", "unread" }, { "  x:\n- paths: a", "unread" }, { "  x:\n# c\n'paths':\n  - a\nz: 1", "unread" },
        { "  x: y\n? paths\n: a", "unread" }, { "  x: y\n{\"p\\u0061ths\": a}", "unread" }, { "  # c\npaths: a", "text: a" },
        -- another spelling of the key, or of the value
        { "? paths\n: [a]", "unread" }, { "?\n  paths\n: [a]", "unread" }, { "!!str paths: a", "unread" }, { "&k paths: a", "unread" }, { "x: &k paths\n*k : a", "unread" },
        { '"p\\u0061ths": a', "unread" }, { "<<: {paths: a}", "unread" }, { '{"p\\u0061ths": a}', "unread" }, { "x:\n- a: 1\n? paths\n: b", "unread" },
        { "x: y\n  ? paths\n  : a # c", "unread" }, { "x: a # c\n  ? 'paths'\n  : b", "unread" }, { "x: a # c\n  ? paths_\n  ? paths.x\n  : b", "absent" },
        { "x: a # c\n  ?  paths # d\n  : b", "unread" }, { "x:\n  ? paths\n  : b", "unread" }, { "x:\n  a: b\n  ? paths\n  : b", "absent" },
        { "{x: &a paths, *a : [b]}", "unread" }, { "{ ? paths\n  : [a] }", "unread" }, { '{a: b,\n  c: d, "pa\\x74hs": [e]}', "unread" },
        { "paths: &x [a]", "unread" }, { "paths: &x\n  - a", "unread" }, { "paths: !!str a", "unread" }, { "paths:\n- !!str a", "unread" }, { "paths: [&x a]", "unread" },
        { "x: &src b\npaths: *src", "unread" }, { "x: &src b\npaths: [a, *src]", "unread" }, { "x: [&src b]\npaths: *src", "unread" },
        { "x: [c,&s.1 b]\npaths:\n- *s.1", "unread" }, { "x: {&k a: b}\npaths: *k", "unread" }, { "x: {\"a\":&k b}\npaths: *k", "unread" }, { "&k x: b\npaths: *k", "unread" },
    }) do
        check((c[1]:gsub("\n", " / ")), value(c[1]) == c[2], value(c[1]))
    end
    check("a pattern may hold a \": \" in quotes, and one that never closes its [ costs itself only", table.concat(front_matter.items("a: b, [c, d#e , \"f,g\""), "|")
        == "a: b|[c|d#e|f,g" and table.concat(front_matter.items("a}, b\\,c, {d,e}"), "|") == "a}|b\\,c|{d,e}" and front_matter.items("a, 'b") == nil and front_matter.items("'a' b") == nil)
    -- valid ones, made at random from texts that are known
    math.randomseed(18)
    local function any(t) return t[math.random(#t)] end
    local plain, quoted = { "a.ts", "src/x", "it's", "e#f", "a b/c" }, { "c, d", "k: v", "x #1", "]", "- a", "it's", "" }
    local wrong
    for _ = 1, 3000 do
        local want, items, list = {}, {}, math.random(2) == 1
        local function gap() return any({ "", " ", " ", " # a, 'b' ]\n  ", "\n\n    ", "\n# x: \"y\n " }) end
        for i = 1, math.random(3) do
            local text, as_is = any(plain), math.random(2) == 1
            if not as_is then text = any(quoted) end
            if text ~= "" then want[#want + 1] = text end
            items[i] = as_is and text or math.random(2) == 1 and "'" .. text:gsub("'", "''") .. "'" or '"' .. text .. '"'
            items[i] = list and gap() .. items[i] .. gap() or "- " .. items[i] .. any({ "", " # c", "\n", "\n # 'x" })
        end
        local dash = any({ "\n", "\n  " })
        local text = any({ "", "x: [a,\n b]\n", "x:\n  paths: z\n" }) .. any({ "paths:", '"paths" :' }) .. (list and " [" .. table.concat(items, ",") .. "]" or dash .. table.concat(items, dash))
            .. any({ "", "\ny: 1", "\n# c", " # c\nx.z: 'a'" })
        if value(text) ~= "list: " .. table.concat(want, " | ") then wrong = wrong or text .. "\n=> " .. value(text) end
    end
    check("3,000 random lists are read back as they were made", wrong == nil, wrong)

    -- No text makes it go over the same characters again and again: units made at random, four times as many of them, and the
    -- characters looked at are counted, not the time. (A reader that began again behind each value it could not read took 15
    -- times as many for about one unit in 1,000.)
    local looked, find, sub = 0, string.find, string.sub
    local function count(name, cost)
        local real = string[name]
        return function(...) looked = looked + 1 + cost(...); return real(...) end
    end
    local pieces = { '"', "'", ",", ",", "]", "#", " #", "a", "\n", "\n- ", "\nk: [", "\nk:\n" }
    local function read_times(head, pad, unit, n)
        local text = head .. pad:rep(n) .. unit:rep(n)   -- (pad: one long line above many)
        looked = 0
        front_matter.value(front_matter.read(text), "paths")
        return looked
    end
    local slow, most = nil, 0
    local function search()
        for _ = 1, 3000 do
            local unit, head, pad = "", any({ "", "k: ", "k: [", "k:\n- " }), any({ "", "", "    ", "a ", "#" })
            for _ = 1, math.random(12) do unit = unit .. any(pieces) end
            local times = read_times(head, pad, unit, 64) / (read_times(head, pad, unit, 16) + 200)
            most = math.max(most, times)
            if times > 6 then slow = slow or ("%q, %q and %q: %.1f times"):format(head, pad, unit, times) end
        end
    end
    local function rest_of(s, _, i) return math.max(0, #s - (i or 1) + 1) end
    H.with(string, "find", function(s, p, i, plain)
        local from, to, a, b = find(s, p, i, plain)
        -- (one that is tied to its place, and of a fixed length, looks at that place only)
        local there = not plain and sub(p, 1, 1) == "^" and not find(p, "[*+]")
        looked = looked + 1 + (there and 0 or to and to - (i or 1) + 1 or rest_of(s, p, i))
        return from, to, a, b
    end, H.with, string, "gsub", count("gsub", function(s) return #s end), H.with, string, "match", count("match", rest_of),
        H.with, string, "sub", function(s, i, j) local r = sub(s, i, j); looked = looked + 1 + #r; return r end, search)
    check("four times the text is at most about four times the work, whatever it holds", slow == nil and most > 3, slow or most)
end)

section("D. the matcher follows the definition", function()
    -- The definition, tried out in every way there is: slow, and nothing to go wrong in
    local function text_matches(p, s)
        if p == "" then return s == "" end
        local c = p:sub(1, 1)
        if c == "*" then
            for i = 0, #s do if text_matches(p:sub(2), s:sub(i + 1)) then return true end end
            return false
        end
        if s == "" then return false end
        if c == "[" then
            local set, rest = p:match("^%[(%w+)%](.*)$")
            return set:find(s:sub(1, 1), 1, true) ~= nil and text_matches(rest, s:sub(2))
        end
        return (c == "?" or c == s:sub(1, 1)) and text_matches(p:sub(2), s:sub(2))
    end
    local function path_matches(ps, i, names_, j)
        if i > #ps then return j > #names_ end
        if ps[i] == "**" then
            if i == #ps then return j <= #names_ end   -- (anything below: at least one name)
            for k = j, #names_ + 1 do if path_matches(ps, i + 1, names_, k) then return true end end
            return false
        end
        return j <= #names_ and text_matches(ps[i], names_[j]) and path_matches(ps, i + 1, names_, j + 1)
    end
    local rnd = require("eval.lib").rng(1812)
    local function pick(list) return list[rnd(#list)] end
    local function some(max, make, sep)
        local out = {}
        for i = 1, rnd(max) do out[i] = make() end
        return out, table.concat(out, sep)
    end
    local function pattern_part()
        if rnd(3) == 1 then return "**" end
        local _, s = some(4, function() return pick({ "a", "b", "a", "b", "*", "?", "[ab]", "[b]" }) end, "")
        return s == "**" and "*" or s:find("**", 1, true) and "a*" or s
    end
    local function name() return (select(2, some(4, function() return pick({ "a", "b" }) end, ""))) end
    local wrong, hits, tried
    wrong, hits, tried = nil, 0, 0
    for _ = 1, 1500 do
        local ps, p = some(5, pattern_part, "/")
        local list = { { path = "r", when = "paths", covers = { p }, parts = { rules._compile(p) }, folder = "" } }
        for _ = 1, 12 do
            local ns, path = some(5, name, "/")
            local want = path_matches(ps, 1, ns, 1)
            tried, hits = tried + 1, hits + (want and 1 or 0)
            if (#rules.covering(list, path) > 0) ~= want then wrong = wrong or (p .. " and " .. path) end
        end
    end
    check(("%d random patterns and paths, %d of them matches: the same answer"):format(tried, hits), not wrong and hits > 2000
        and hits < tried - 2000, wrong or hits)
end)

section("E. a repository that means harm", function()
    local outside = H.project("rules-outside", { ["secret.md"] = "a secret", ["dir/x.md"] = "a secret" })
    local _, _, _, root = read({ ["CLAUDE.md"] = "mine", [".claude/rules/ok.md"] = "ok", ["docs/shared.md"] = "shared",
        ["docs/more/x.md"] = "x" })
    local function link(to, rel) make(root, ("ln -s %s %s"):format(q(to), q(rel))) end
    link(outside .. "/secret.md", "AGENTS.md")
    link(outside .. "/secret.md", ".claude/rules/out.md")
    link(outside .. "/dir", ".claude/rules/folder")
    link("../../docs/more", ".claude/rules/inside")
    link("../../docs/shared.md", ".claude/rules/shared.md")
    link("CLAUDE.md", "GEMINI.md")
    link("nowhere", ".claude/rules/dangling.md")
    local list, problems = rules.read(root)
    check("a link inside the project is read, one to a file read already is not read twice",
        names(list) == "CLAUDE.md .claude/rules/inside/x.md .claude/rules/ok.md .claude/rules/shared.md", names(list))
    local why = said(problems)
    check("links out of it are not, and are named", why:find("AGENTS.md: it is a link to a place outside", 1, true) ~= nil
        and why:find("out.md: it is a link to a place outside", 1, true) ~= nil and not why:find("a secret", 1, true), why)
    check("nor a linked folder; one inside the project is read like any other", why:find("rules/folder: it is a link to a place outside", 1, true) ~= nil
        and why:find("rules/inside", 1, true) == nil, why)
    for _, f in ipairs(list) do check(f.path .. " says nothing from outside", not f.text:find("secret", 1, true)) end

    -- a link inside the project, to what no memory may hold
    local _, _, _, keys = read({ [".env"] = "SMTP_PASS=hunter2", [".git/config"] = "url = https://u:hunter2@h/x", ["deploy.pem"] = "hunter2",
        [".env.example"] = "SMTP_PASS=", [".claude/rules/ok.md"] = "ok" })
    make(keys, "ln -s .env CLAUDE.md && ln -s .git/config AGENTS.md && ln -s ../../deploy.pem .claude/rules/k.md && ln -s .env.example GEMINI.md")
    list, problems = rules.read(keys)
    check("a link to a file that can hold a credential is not read, and is named", names(list) == "GEMINI.md .claude/rules/ok.md"
        and #problems == 3 and said(problems):find("CLAUDE.md: it is a link to a file that can hold a credential", 1, true) ~= nil
        and not said(problems):find("hunter2", 1, true), names(list) .. " " .. said(problems))

    -- the rule folder, or the one above it, is itself a link: nothing behind it is listed
    local _, _, _, bare = read({ ["a"] = "x" })
    H.put(outside, "claude/rules/theirs.md", "a secret")
    make(bare, ("ln -s %s .claude && mkdir .cursor && ln -s %s .cursor/rules"):format(q(outside .. "/claude"), q(outside .. "/dir")))
    local t0
    list, problems = rules.read(bare)
    check("a rule folder that is a link out of the project, or lies behind one, is not listed", #list == 0 and said(problems)
        == ".claude/rules: it is a link to a place outside the project: not read\n.cursor/rules: it is a link to a place outside the project: not read",
        said(problems))

    -- links that go round: every folder is looked into once, and none stands for the whole project
    local _, _, _, round = read({ ["other.md"] = "not a rule", [".claude/rules/a.md"] = "a", [".claude/rules/deep/b.md"] = "b" })
    make(round, "ln -s . .claude/rules/self && ln -s ../.. .claude/rules/up && ln -s ../../rules .claude/rules/deep/back && "
        .. "ln -s deep .claude/rules/twin && ln -s .. .github && mkdir .cursor && ln -s .. .cursor/rules")
    list, problems = rules.read(round)
    check("a circle of links ends, a folder linked twice is read once", names(list) == ".claude/rules/a.md .claude/rules/deep/b.md", names(list))
    why = said(problems)
    check("… and what leads back is named", why:find("rules/self: it is a link to a folder it is in", 1, true) ~= nil
        and why:find("rules/up: it is a link to a folder it is in", 1, true) ~= nil and why:find("deep/back: it is a link to a folder it is in", 1, true) ~= nil
        and why:find(".cursor/rules: it is a link to a folder it is in", 1, true) ~= nil, why)
    local _, _, _, pair = read({ [".claude/rules/a/x.md"] = "a", [".claude/rules/b/x.md"] = "b" })
    make(pair, "cd .claude/rules && ln -s ../b a/l && ln -s ../a b/l")
    list, problems = rules.read(pair)
    check("two folders that link to each other are looked into once each", names(list) == ".claude/rules/a/l/x.md .claude/rules/a/x.md"
        and #problems == 0, names(list) .. " " .. said(problems))
    H.with(rules, "MAX_FOLDERS", 3, function()   -- (the rule folder itself is the first)
        local _, many, got = read({ [".claude/rules/a/x.md"] = "x", [".claude/rules/b/x.md"] = "x", [".claude/rules/c/x.md"] = "x",
            [".claude/rules/d/x.md"] = "x" })
        check("no more folders than MAX_FOLDERS, said once", names(got) == ".claude/rules/a/x.md .claude/rules/b/x.md"
            and said(many) == ".claude/rules/c: not looked into, nor any after it: 3 folders are the most", names(got) .. " " .. said(many))
    end)

    -- names a shell or a line reader could trip over
    local odd = { [".claude/rules/it's $(touch x) `id`.md"] = "odd", [".claude/rules/- a .md"] = "dash", [".claude/rules/é.md"] = "accent",
        [".claude/rules/two\nlines.md"] = "cut", [".claude/rules/x\194\1552J.md"] = "an escape sequence" }
    local by
    by, problems, list = read(odd)
    check("odd names are names", by[".claude/rules/it's $(touch x) `id`.md"] ~= nil and by[".claude/rules/- a .md"] ~= nil
        and by[".claude/rules/é.md"] ~= nil and #list == 3, names(list))
    why = said(problems)
    check("one with a line break or an escape sequence is not read, and is named on one line", #problems == 2
        and why:find(".claude/rules/two?lines.md: a line break or another control character", 1, true) ~= nil
        and why:find(".claude/rules/x?2J.md: a line break or another control character", 1, true) ~= nil, why)
    -- a name says nothing about what it names: opening a FIFO waits until someone writes to it
    local _, _, _, pipes = read({ [".claude/rules/a.md"] = "a", [".claude/rules/deep/b.md"] = "b" })
    make(pipes, "mkfifo CLAUDE.md .claude/rules/p.md")
    t0 = os.time()
    list, problems = rules.read(pipes)
    check("a pipe under a rule file's name is not waited for, and is named", names(list) == ".claude/rules/a.md .claude/rules/deep/b.md"
        and #problems == 2 and said(problems):find("CLAUDE.md: it can't be read: it is not a regular file", 1, true) ~= nil and os.time() - t0 < 5,
        said(problems))
    local deep = ".claude/rules/" .. ("d/"):rep(rules.MAX_DEPTH - 1)
    by, problems = read({ [deep .. "in.md"] = "in", [deep .. "d/out.md"] = "out" })
    check("folders inside each other: MAX_DEPTH of them, then said", by[deep .. "in.md"] ~= nil and by[deep .. "d/out.md"] == nil
        and #problems == 1 and problems[1].path == deep .. "d", said(problems))

    -- patterns made to take long: the time of a matcher that tries every way would double with each star
    local stars, folders = ("*a"):rep(40) .. "b", ("**/a/"):rep(40) .. "b"
    t0 = os.clock()
    local got = covered("claude", ("paths: ['%s', '%s']"):format(stars, folders), { ("a"):rep(200), ("a/"):rep(200) .. "a" })
    check("a pattern of 40 stars answers at once", got == "" and os.clock() - t0 < 2, os.clock() - t0)
    local _, f, said_ = covered("claude", "paths: '" .. ("{a,b}"):rep(40) .. "'", {})
    check("braces for a million million patterns are refused", f.when == "none" and f.covers == nil and said_:find("more than 1000", 1, true) ~= nil, said_)
    _, f = covered("claude", "paths: '" .. ("{"):rep(5000) .. "'", {})
    check("five thousand open braces are text", #f.covers == 1)
    _, f = covered("claude", "paths: '" .. ("{a,"):rep(300) .. "'", {})
    check("… and so are groups that are never closed", f.when == "paths" and #f.covers == 1)
    _, f, said_ = covered("claude", "paths: ['a/*.c', '{" .. ("x"):rep(3000) .. "," .. ("y"):rep(3000) .. "}" .. ("{a,b}"):rep(5) .. "', 'b/*.c']", {})
    check("a few patterns that are long written out are refused too, and what stands after them", #f.covers == 1
        and f.covers[1] == "a/*.c", table.concat(f.covers, " "):sub(1, 200))
    check("… and said in few words", said_:find("nor any after it", 1, true) ~= nil and #said_ < 400, #said_)

    -- A project's patterns have one limit together, and a folder is kept once, however many patterns are relative to it.
    -- held(fn) → what fn gives, the memory in use because of it, in KB
    local function held(fn)
        collectgarbage(); collectgarbage()
        local before = collectgarbage("count")
        local got_ = fn()
        collectgarbage(); collectgarbage()
        return got_, collectgarbage("count") - before
    end
    -- (600 characters of folder: macOS opens no path of more than 1,024. In front of each pattern they'd be 5 MB.)
    local far, thousand = ("d"):rep(200) .. ("/" .. ("d"):rep(200)):rep(2), "---\npaths: '" .. ("{0,1,2,3,4,5,6,7,8,9}"):rep(3) .. "'\n---\nx"
    local kept, kb_ = held(function() return (read({ [far .. "/.claude/rules/r.md"] = thousand }, { far .. "/.claude/rules/r.md" })) end)
    f = kept[far .. "/.claude/rules/r.md"]
    check("a thousand patterns far below the top: little is kept", #f.covers == 1000 and #rules.covering({ f }, far .. "/x/123") == 1 and kb_ < 1000, kb_)
    -- (each of the files needs this much: there is room for six and a part)
    H.with(rules, "MAX_PATTERN_BYTES", math.floor(6.35 * 900 * (#"a/b/001" + rules.PATTERN_COST)), function()
        local function path(i) return (".claude/rules/r%02d.md"):format(i) end
        local lots = {}
        for i = 1, 12 do lots[path(i)] = "---\npaths:\n" .. (("  - 'a/b/%03d'\n"):format(i)):rep(900) .. "---\nx" end
        local function counts(list_)
            local out = {}
            for i, one in ipairs(list_) do out[i] = one.when == "none" and "-" or #one.covers == 900 and "all" or "some" end
            return table.concat(out, " ")
        end
        local _, many_said, all, dir_ = read(lots)
        check("files that name very many: the first are read, the others are named", counts(all) == "all all all all all all some - - - - -"
            and #many_said == 6, counts(all) .. "\n" .. said(many_said))
        local again, same_ = rules.read(dir_, { known = all }), 0
        for i, one in ipairs(again) do if one == all[i] then same_ = same_ + 1 end end
        check("… and unchanged they are not gone over again", same_ == 12, same_)
        for i = 1, 7 do H.put(dir_, path(i), "---\npaths: 'z'\n---\nx") end
        again = rules.read(dir_, { known = all })
        check("room is there again: the ones after it are read", counts(again) == "some some some some some some some all all all all all"
            and #rules.covering(again, "a/b/012") == 1, counts(again))
        for i = 1, 7 do H.put(dir_, path(i), lots[path(i)]) end
        again = rules.read(dir_, { known = again })
        check("room is gone again: no more is kept than the limit", counts(again) == counts(all), counts(again))
    end)
    H.with(rules, "MAX_PATTERN_BYTES", 10000, function()
        local function path(i) return (".claude/rules/r%d.md"):format(i) end
        local short, kept_ = {}, 0
        for i = 1, 3 do short[path(i)] = "---\npaths: '" .. ("a,"):rep(200) .. "'\n---\nx" end
        local _, _, some = read(short)
        for _, one in ipairs(some) do kept_ = kept_ + #(one.covers or {}) end
        check("patterns count, however short they are", kept_ == math.floor(10000 / (1 + rules.PATTERN_COST)), kept_)
        -- what a file is about does not depend on who read it before: a server that knows it, or a new process
        local last = "---\npaths:\n" .. ("  - 'a/b'\n"):rep(200) .. "  - '**'\n---\nx"
        local _, _, before_, dir_ = read({ [path(1)] = "---\npaths: 'a'\n---\nx", [path(2)] = last })
        H.put(dir_, path(1), "---\npaths: '" .. ("a,"):rep(200) .. "'\n---\nx")
        local knowing, new = rules.read(dir_, { known = before_ }), rules.read(dir_)
        check("a file known as one for everything is read again too when there is less room", before_[2].when == "always"
            and new[2].when == "paths" and knowing[2].when == "paths" and #knowing[2].covers == #new[2].covers, knowing[2].when)
    end)

    -- Whatever a file says, twice the text takes about twice the time: each of these took its length squared, or worse (a heading of
    -- 32,000 blanks 12.9 s, a rule file of 70 KB 18 s and 1 GB).
    local size = 60000
    for what, text in pairs({
        ["blanks in a heading"]         = "# a" .. (" "):rep(size) .. "b\ntext",
        ["a heading of # and blanks"]   = "# a" .. (" #"):rep(size / 2) .. "\ntext",
        ["blanks in a text"]            = "a" .. (" "):rep(size) .. "b",
        ["open braces"]                 = "---\npaths: '" .. ("{"):rep(size) .. "'\n---\nx",
        ["open groups"]                 = "---\npaths: '" .. ("{a,"):rep(size / 3) .. "'\n---\nx",
        ["groups in groups"]            = "---\npaths: '" .. ("{a,"):rep(size / 4) .. ("}"):rep(size / 4) .. "'\n---\nx",
        ["patterns that are refused"]   = "---\npaths:\n" .. ("  - '" .. ("{a,b}"):rep(20) .. "'\n"):rep(size / 107) .. "---\nx",
        ["patterns with a long tail"]   = "---\npaths: '{" .. ("a,"):rep(900) .. "b}" .. ("x"):rep(size) .. "'\n---\nx",
        ["blanks before a quote"]       = "---\npaths: a" .. (" "):rep(size) .. "\"b\"\n---\nx",
        ["quotes behind blanks"]        = "---\npaths: a" .. (" \""):rep(size / 2) .. "\n---\nx",
        ["a list of many lines"]        = "---\npaths: [\n" .. ("a, # b\n"):rep(size / 7) .. "]\n---\nx",
        ["a text of many lines"]        = "---\npaths: a\n" .. ("  b\n"):rep(size / 4) .. "---\nx",
        ["a list that is not closed"]   = "---\npaths: [\n" .. ("\"a\n"):rep(size / 3) .. "---\nx",
        ["open lists, key after key"]   = "---\n" .. ("a: [b\n"):rep(size / 6) .. "---\nx",
        ["open quotes, key after key"]  = "---\n" .. ("a: [\"\nb: ['\n"):rep(size / 12) .. "---\nx",
        ["lists that go on through the keys"]  = "---\n" .. ("k: [\na\",\"\n"):rep(size / 10) .. "---\nx",
        ["items that go on through the keys"]  = "---\n" .. ("k:\n# \"\n- \"\n"):rep(size / 11) .. "---\nx",
        ["quotes that go on through the keys"] = "---\n" .. ("k: [x','\n"):rep(size / 9) .. "---\nx",
        ["a long line above many"]      = "---\nx: [" .. (" "):rep(size / 2) .. "\n" .. ("a\n"):rep(size / 4) .. "---\nx",
        ["a text that ends as no text"] = "---\n" .. ("a: b\n" .. (" c\n"):rep(100) .. " d: e\n"):rep(size / 311) .. "---\nx",
        ["comments between items"]      = "---\npaths:\n" .. ("- a\n # b\n"):rep(size / 10) .. "---\nx",
        ["lines that are nothing"]      = "---\n" .. ("paths \n"):rep(size / 7) .. "---\nx",
        ["empty lines behind a key"]   = "---\npaths:\n" .. (" \n"):rep(size / 2) .. "---\nx",
        ["brackets never closed"]       = "---\npaths: '" .. ("["):rep(size) .. "'\n---\nx",
        ["a front matter that never ends"] = "---\n" .. ("a: \n---x\n"):rep(size / 9),
        ["sections under one long title"] = "# " .. ("t"):rep(size / 2) .. "\nx\n" .. ("## s\nx\n"):rep(size / 14),
    }) do
        t0 = os.clock()
        local file, kb = held(function() return read({ [".claude/rules/r.md"] = text })[".claude/rules/r.md"] end)
        local bytes = 0
        for _, s in ipairs(markdown.sections(text, "r.md")) do bytes = bytes + #s.title + #s.key end
        check(what .. ": 60 KB in no time", file ~= nil and os.clock() - t0 < 1.5, os.clock() - t0)
        check("… its sections' titles are bounded", bytes < 50 * size, bytes)   -- (30,000 bytes of title in each: 2,000 times)
        check("… nothing large is kept of it", kb < 4000 and #file.text >= size * 0.9, kb)
    end

    -- what a repository says is printed among other lines, for agents and people
    _, _, said_ = covered("claude", "paths: \"!a\27[2J\194\155b\"", {})
    check("a problem names a pattern without its control characters", said_:find("!a?[2J?b", 1, true) ~= nil and not said_:find("%c"), said_)

    local many = {}
    for i = 1, rules.MAX_FILES + 5 do many[(".claude/rules/r%04d.md"):format(i)] = "r" end
    local readlink, looked = util.readlink, 0
    H.with(util, "readlink", function(p) if p:find("/r%d+%.md$") then looked = looked + 1 end return readlink(p) end, function()
        _, problems, list = read(many)
    end)
    check("a folder of more files than that is not gone through to its end", looked == rules.MAX_FILES + 1, looked)
    check("no more files than MAX_FILES, said once", #list == rules.MAX_FILES and #problems == 1
        and problems[1].path == (".claude/rules/r%04d.md"):format(rules.MAX_FILES + 1), said(problems))
    H.with(markdown, "MAX_FILE_BYTES", 100, function()
        by, problems = read({ ["CLAUDE.md"] = ("x"):rep(101), ["AGENTS.md"] = ("x"):rep(100), ["GEMINI.md"] = "" })
        check("a file that is too large is named, one just as large is read, an empty one too", not by["CLAUDE.md"] and by["AGENTS.md"]
            and by["GEMINI.md"].text == "" and said(problems):find("CLAUDE.md: it can't be read: larger than 100 bytes", 1, true) ~= nil, said(problems))
    end)
    local _, _, _, dir = read({ ["a"] = "x" })
    make(dir, "mkdir AGENTS.md")
    list, problems = rules.read(dir)
    check("a folder called AGENTS.md is no file, and is named", #list == 0 and #problems == 1
        and said(problems):find("AGENTS.md: it can't be read: ", 1, true) == 1, said(problems))
end)

section("F. a document's front matter (its sections: test_federation_aggregate, A)", function()
    local fm, rest = markdown.front_matter("\239\187\191---\r\na: 1\r\n---\r\n# T\r\nx")
    check("a front matter, with a byte-order mark and Windows line ends", fm == "a: 1\n" and rest == "# T\nx", fm)
    fm, rest = markdown.front_matter("---\n---\nx")
    check("an empty one", fm == "" and rest == "x")
    fm, rest = markdown.front_matter("---\na: 1\n---")
    check("one that ends the file", fm == "a: 1\n" and rest == "")
    for _, text in ipairs({ "# T\n---\na: 1\n---\n", "---\nno end\n", "----\na: 1\n----\n", "" }) do
        fm, rest = markdown.front_matter(text)
        check(("%q has none"):format(text), fm == nil and rest == text)
    end
end)

section("G. read again before every search: what did not change is not worked out twice, and no process is started", function()
    local NESTED = { "pkg/AGENTS.md" }
    local _, _, first, root = read({ ["CLAUDE.md"] = "one", ["pkg/AGENTS.md"] = "nested",
        [".claude/rules/a.md"] = "---\npaths: ['x/*.c', '[a']\n---\na" }, NESTED)
    local started, again, problems = H.processes(rules.read, root, { nested = NESTED, known = first })
    check("an unchanged file is the same table", #first == 3 and #again == 3 and again[1] == first[1] and again[2] == first[2] and again[3] == first[3])
    check("… and what is wrong with it is said again", said(problems):find("the pattern [a has a [ that is never closed", 1, true) ~= nil, said(problems))
    if fs.native then check("no process was started", started == 0, started)
    else T.skip("no process is started", "this system's directory entries are not known to luamemo.native.fs") end
    H.put(root, ".claude/rules/a.md", "---\npaths: ['y/*.c']\n---\na")
    H.put(root, ".claude/rules/new.md", "new")
    os.remove(root .. "/CLAUDE.md")
    again, problems = rules.read(root, { nested = NESTED, known = first })
    check("a changed, a new and a deleted file", names(again) == ".claude/rules/a.md .claude/rules/new.md pkg/AGENTS.md" and #problems == 0
        and #rules.covering(again, "y/a.c") == 1 and #rules.covering(again, "x/a.c") == 0 and again[3] == first[3], names(again))
end)

section("H. luamemo.native.fs: a folder's names and a file's text, the shell's way and without one", function()
    local root = H.project("rules-fs", { ["text"] = "a\0b\r\n", ["empty"] = "", ["it's $(x)"] = "odd", ["two\nlines"] = "nl", [".hidden"] = "h", ["sub/below"] = "b" })
    make(root, "ln -s text link && ln -s nowhere dangling && mkfifo pipe && mkdir none")
    local ways = { { "the one in use", fs.names, fs.read }, { "the shell's", fs._shell.names, fs._shell.read } }
    for _, w in ipairs(ways) do
        local what, list, get = w[1], w[2], w[3]
        local got = list(root)
        table.sort(got)
        check(what .. ": the names, hidden ones and odd ones too", table.concat(got, "|") == ".hidden|dangling|empty|it's $(x)|link|none|pipe|sub|text|two\nlines",
            table.concat(got, "|"))
        check(what .. ": an empty folder, a file, nothing at all", #list(root .. "/none") == 0 and list(root .. "/text") == nil and list(root .. "/gone") == nil)
        check(what .. ": a file's bytes as they are", get(root .. "/text") == "a\0b\r\n" and get(root .. "/link") == "a\0b\r\n" and get(root .. "/empty") == ""
            and get(root .. "/it's $(x)") == "odd" and get(root .. "/two\nlines") == "nl")
        check(what .. ": as many as allowed", get(root .. "/text", 5) == "a\0b\r\n" and get(root .. "/empty", 5) == "" and select(2, get(root .. "/text", 4)) == "larger than 4 bytes")
        for _, no in ipairs({ "pipe", "sub", "dangling", "gone" }) do
            local text, why = get(root .. "/" .. no, 100)
            check(what .. ": no text of " .. no, text == nil and type(why) == "string", why)
        end
        check(what .. ": nor of a device without an end", get("/dev/zero", 100) == nil)
    end
    H.put(root, "large", ("0123456789"):rep(30000))
    check("a file larger than one read", fs.read(root .. "/large") == ("0123456789"):rep(30000))
    local before = #fs.names("/dev/fd")   -- (Linux and macOS: a name for each of this process's open files)
    for _ = 1, 20 do
        for _, name in ipairs({ "text", "pipe", "sub", "gone" }) do
            fs.names(root .. "/" .. name)
            fs.read(root .. "/" .. name)
            fs.read(root .. "/" .. name, 1)
        end
    end
    check("nothing is left open", #fs.names("/dev/fd") == before, ("%d open, %d before"):format(#fs.names("/dev/fd"), before))
end)

T.finish()
