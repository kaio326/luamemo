-- eval/tests/test_index_walker.lua
-- Walker safety + scoping (pure, no DB except test 6):
--   1. walker.is_secret classifies credential files and leaves normal files alone
--   2. A walk never returns credential files, even with an empty exclude list
--   3. Exclude patterns match as prefix / substring / glob — never as a subsequence
--   4. Inside a git work tree gitignored files are skipped; tracked (even if
--      ignored), untracked-unignored and submodule files are kept; a root that is
--      itself gitignored is walked unfiltered; respect_gitignore=false restores
--      ignored files (credentials are skipped in every case)
--   5. Outside a git work tree nothing is filtered by .gitignore
--   5b. Stamps: a known, unchanged file is not opened; a change shows, one too recent to tell gives no stamp; a
--       listing that did not run to its end is an error, not a short list; excluded directories are not entered
--   6. CLI: --exclude ADDS to the defaults (needs MEMO_DB; skipped otherwise)
--
-- Run: luajit eval/tests/run.lua --only index_walker

package.path = "./?/init.lua;./?.lua;" .. package.path
require("eval.tests._isolated")   -- (only through eval/tests/run.lua: never the real settings or data)

local walker = require("luamemo.index.walker")
local H = require("eval.tests._harness")

local PASS, FAIL = 0, 0
local function pass(m) PASS = PASS + 1; io.write("[PASS] " .. m .. "\n") end
local function fail(m) FAIL = FAIL + 1; io.write("[FAIL] " .. m .. "\n") end
local function info(m) io.write("[INFO] " .. m .. "\n") end

local function sh(cmd)
    local p = assert(io.popen(cmd .. " 2>&1"))
    local out = p:read("*a") or ""
    p:close()
    return out
end
local q = require("luamemo.util").shell_quote

local function write(root, rel, body)
    sh("mkdir -p " .. q((root .. "/" .. rel):match("^(.*)/[^/]*$")))
    local f = assert(io.open(root .. "/" .. rel, "w"))
    f:write(body or "x = 1\n")
    f:close()
end

local function relset(files)
    local s = {}
    for _, f in ipairs(files or {}) do s[(f.rel:gsub("\\", "/"))] = true end
    return s
end

-- expect(set, rel, want, label): want=true → rel must be walked, false → skipped.
local function expect(set, rel, want, label)
    if (set[rel] == true) == want then pass(label .. ": " .. rel)
    else fail(label .. ": " .. rel .. (want and " was skipped" or " was walked")) end
end

local tmp_dirs = {}
local function tmpdir()
    local d = sh("mktemp -d"):gsub("%s+$", "")
    tmp_dirs[#tmp_dirs + 1] = d
    return d
end

-- ---------------------------------------------------------------------------
io.write("\n--- Test 1: is_secret classification ---\n")
-- ---------------------------------------------------------------------------
for _, rel in ipairs({
    ".env", "app/.env", ".env.local", ".env.production", ".envrc", ".luamemorc",
    "sub/.memorc", ".pgpass", ".netrc", ".npmrc", ".pypirc", ".htpasswd",
    ".git-credentials", "certs/server.pem", "tls/private.KEY", "keystore.jks",
    "id_rsa", "home/id_ed25519", ".ssh/config", "deploy/.aws/credentials",
    ".gnupg/pubring.kbx", "secrets/lm_master_key.txt", ".git/config", "sub/.git/HEAD", "worktree/.git",
}) do
    if walker.is_secret(rel) then pass("secret: " .. rel) else fail("NOT flagged as secret: " .. rel) end
end
for _, rel in ipairs({
    ".env.example", ".env.sample", ".env.template", "config/.env.dist", "src/env.lua",
    "environment.lua", "src/.environment", "id_rsa.pub", "keys.lua", "docs/ssh.md",
    "monkey.lua", "README.md", "luamemo/secrets.lua", ".github/workflows/ci.yml", ".gitignore", ".gitattributes",
}) do
    if not walker.is_secret(rel) then pass("not secret: " .. rel) else fail("wrongly flagged as secret: " .. rel) end
end

-- ---------------------------------------------------------------------------
io.write("\n--- Test 2: credential files are never walked ---\n")
-- ---------------------------------------------------------------------------
local plain = tmpdir()   -- NOT a git work tree
write(plain, "src/app.lua", "local M = {}\nreturn M\n")
write(plain, "README.md", "# demo\n")
write(plain, ".env", "OPENAI_API_KEY=sk-FAKE\n")
write(plain, ".env.example", "OPENAI_API_KEY=\n")
write(plain, ".luamemorc", "MEMO_DB='app'\nMEMO_MASTER_KEY='0000000000000000000000000000000000000000000000000000000000000000'\n")
write(plain, "config/.env.production", "DB_PASSWORD=pw\n")
write(plain, "certs/server.pem", "-----BEGIN PRIVATE KEY-----\n")
write(plain, ".ssh/id_ed25519", "-----BEGIN OPENSSH PRIVATE KEY-----\n")
write(plain, ".gitignore", "build/\n")
write(plain, "build/out.lua", "return 1\n")

local s2 = relset(walker.walk(plain, { extensions = "*", exclude_patterns = {} }))
expect(s2, "src/app.lua",            true,  "normal file kept")
expect(s2, "README.md",              true,  "normal file kept")
expect(s2, ".env.example",           true,  "env template kept")
expect(s2, ".env",                   false, "credential skipped")
expect(s2, ".luamemorc",             false, "credential skipped")
expect(s2, "config/.env.production", false, "credential skipped")
expect(s2, "certs/server.pem",       false, "credential skipped")
expect(s2, ".ssh/id_ed25519",        false, "credential dir skipped")

-- ---------------------------------------------------------------------------
io.write("\n--- Test 3: exclude patterns are prefix/substring/glob, not subsequence ---\n")
-- ---------------------------------------------------------------------------
write(plain, "lib/sensing/init.lua")
write(plain, "lib/vendor/dep.lua")
write(plain, "lib/vendored_notes.lua")
write(plain, "web/app.min.js", "a()\n")
write(plain, "web/app.js", "a()\n")
write(plain, "a/b/generated/x.lua")
write(plain, "a/generated/sub/y.lua")

local s3 = relset(walker.walk(plain, { extensions = "*",
    exclude_patterns = { ".git", "vendor/", "*.min.js", "**/generated/*.lua" } }))
expect(s3, "lib/sensing/init.lua",   true,  "'.git' is not a g…i…t subsequence")
expect(s3, "lib/vendor/dep.lua",     false, "'vendor/' substring excludes")
expect(s3, "lib/vendored_notes.lua", true,  "'vendor/' needs the slash")
expect(s3, "web/app.min.js",         false, "'*.min.js' glob excludes")
expect(s3, "web/app.js",             true,  "'*.min.js' glob is specific")
expect(s3, "a/b/generated/x.lua",    false, "'**/generated/*.lua' excludes a direct child")
expect(s3, "a/generated/sub/y.lua",  true,  "'*' does not cross '/'")

-- ---------------------------------------------------------------------------
io.write("\n--- Test 4: gitignore inside a git work tree ---\n")
-- ---------------------------------------------------------------------------
local have_git = sh("git --version"):match("^git version") ~= nil
local repo
if not have_git then
    info("git not available — skipping gitignore tests")
else
    repo = tmpdir()
    local git = "git -C " .. q(repo) .. " -c user.name=t -c user.email=t@t "
    sh(git .. "init -q")
    write(repo, ".gitignore", "build/\n*.log\nlocal.cfg\n")
    write(repo, "src/main.lua", "return 1\n")
    write(repo, "notes.txt", "todo\n")
    write(repo, "build/out.lua", "return 2\n")
    write(repo, "debug.log", "trace\n")
    write(repo, "local.cfg", "tracked_but_ignored = true\n")
    write(repo, ".env", "SECRET=1\n")
    -- embedded repo registered as a gitlink (how a submodule appears to ls-files)
    write(repo, "sub/lib.lua", "return 3\n")
    sh("git -C " .. q(repo .. "/sub") .. " init -q")
    sh("git -C " .. q(repo .. "/sub") .. " -c user.name=t -c user.email=t@t add -A")
    sh("git -C " .. q(repo .. "/sub") .. " -c user.name=t -c user.email=t@t commit -qm init")
    sh(git .. "add src/main.lua sub")
    sh(git .. "add -f local.cfg")

    local walk_opts = { extensions = "*", exclude_patterns = { ".git" } }
    local s4 = relset(walker.walk(repo, walk_opts))
    expect(s4, "src/main.lua",  true,  "tracked file kept")
    expect(s4, "notes.txt",     true,  "untracked, not ignored → kept")
    expect(s4, "local.cfg",     true,  "tracked file kept even though it matches .gitignore")
    expect(s4, "sub/lib.lua",   true,  "submodule file kept")
    expect(s4, "build/out.lua", false, "gitignored dir skipped")
    expect(s4, "debug.log",     false, "gitignored file skipped")
    expect(s4, ".env",          false, "credential skipped")

    local s4b = relset(walker.walk(repo .. "/src", walk_opts))
    expect(s4b, "main.lua", true, "walking a repo subdirectory keeps its tracked file")

    write(repo, "build/.env", "SECRET=2\n")
    local s4d = relset(walker.walk(repo .. "/build", walk_opts))
    expect(s4d, "out.lua", true,  "root itself gitignored → explicit choice, not filtered")
    expect(s4d, ".env",    false, "root itself gitignored → credentials still skipped")

    local s4c = relset(walker.walk(repo, { extensions = "*", exclude_patterns = { ".git" },
                                           respect_gitignore = false }))
    expect(s4c, "build/out.lua", true,  "respect_gitignore=false restores ignored files")
    expect(s4c, "debug.log",     true,  "respect_gitignore=false restores ignored files")
    expect(s4c, ".env",          false, "credential still skipped with respect_gitignore=false")
end

-- ---------------------------------------------------------------------------
io.write("\n--- Test 5: outside a git work tree .gitignore is not applied ---\n")
-- ---------------------------------------------------------------------------
expect(s2, "build/out.lua", true, "no git → .gitignore ignored, file kept")

-- ---------------------------------------------------------------------------
io.write("\n--- Test 5b: stamps, and a listing that is cut short ---\n")
-- ---------------------------------------------------------------------------
do
    local util = require("luamemo.util")
    local function check(ok, label, detail)
        if ok then pass(label) else fail(label .. " — got " .. tostring(detail)) end
    end
    local dir = tmpdir() .. "/a [b]* dir"       -- (characters find's -path would read as a pattern)
    write(dir, "one.lua", "return 1\n")
    write(dir, "sub/two.lua", "return 22\n")
    write(dir, "pic.dat", ("\1\2\3"):rep(50))
    write(dir, "vendor/dep.lua")
    write(dir, "vendored.lua")

    -- A walk with the clock moved on by `ahead` seconds → its files by path, the ones it opened, its info.
    local function walk(ahead, opts)
        opts = opts or {}
        opts.extensions = "*"
        local opened, files, err, info = H.opened_under(dir, ahead, walker.walk, dir, opts)
        local by = {}
        for _, f in ipairs(files or {}) do by[f.rel] = f end
        return by, opened, info, err
    end
    local function stamps(by) local k = {}; for rel, f in pairs(by) do k[rel] = f.stamp end; return k end

    local fresh = walk(0)
    check(fresh["one.lua"] and fresh["one.lua"].stamp == nil, "a file changed a moment ago has no stamp",
        fresh["one.lua"] and fresh["one.lua"].stamp)
    local first, opened, info = walk(10)
    check(first["one.lua"].stamp and first["one.lua"].size == 9, "a settled one has its size and stamp", first["one.lua"].size)
    check(not first["pic.dat"] and #opened == 5, "a binary file is left out; without known stamps each file is opened", #opened)
    local again, reopened = walk(10, { known = stamps(first) })
    check(table.concat(reopened, " ") == "pic.dat" and again["one.lua"].unchanged and again["sub/two.lua"].unchanged,
        "a known, unchanged file is not opened", table.concat(reopened, " "))
    local third, opened3, info3 = walk(10, { known = stamps(first), binaries = info.binaries })
    check(#opened3 == 0 and not third["pic.dat"] and info3.binaries["pic.dat"] == info.binaries["pic.dat"],
        "nor is one known to be binary: left out, and still known", table.concat(opened3, " "))
    write(dir, "pic.dat", "now it is text\n")
    local text = walk(10, { known = stamps(first), binaries = info.binaries })
    check(text["pic.dat"], "… until it changes", "left out")
    write(dir, "pic.dat", ("\1\2\3"):rep(50))
    -- A same-size edit whose modification time is set back: the change time tells.
    sh(("touch -r %s %s"):format(q(dir .. "/one.lua"), q(dir .. "/ref")))
    write(dir, "one.lua", "return 7\n")
    sh(("touch -r %s %s; rm %s"):format(q(dir .. "/ref"), q(dir .. "/one.lua"), q(dir .. "/ref")))
    local edited = walk(10, { known = stamps(first) })
    check(not edited["one.lua"].unchanged and edited["one.lua"].stamp ~= first["one.lua"].stamp
        and edited["sub/two.lua"].unchanged, "a same-size edit with its old modification time shows in the stamp",
        edited["one.lua"].stamp)
    local recent = walk(0, { known = { ["one.lua"] = edited["one.lua"].stamp } })
    check(not recent["one.lua"].unchanged, "changed a moment ago: not taken as unchanged, whatever is known", "unchanged")

    -- Excludes: such a directory is not entered, at any depth; what only looks like one stays. Each set gives the files a
    -- walk without excludes would leave after matching the names alone (find's pruning only saves listing them).
    write(dir, "packages/app/vendor/deep.lua")
    write(dir, "packages/app/main.lua")
    write(dir, "a.b/c/d.lua")
    write(dir, "100%/x.lua")
    local popen = io.popen
    -- fn's results, with each `find` of the walker's put through change(its command) first.
    local function with_find(change, fn, ...)
        return H.with(io, "popen", function(c, ...)
            return popen(c:find("; then find ", 1, true) and change(c) or c, ...)
        end, fn, ...)
    end
    local find_cmd
    local function noted(c) find_cmd = c; return c end
    local pruned = with_find(noted, walk, 10, { exclude_patterns = { "vendor/" } })
    check(not pruned["vendor/dep.lua"] and not pruned["packages/app/vendor/deep.lua"] and pruned["vendored.lua"]
        and pruned["packages/app/main.lua"], "an excluded directory is left out at any depth, its sibling kept",
        pruned["vendored.lua"])
    local listed = find_cmd and sh(find_cmd) or ""
    check(listed:find("vendored.lua", 1, true) and not listed:find("vendor/dep.lua", 1, true)
        and not listed:find("deep.lua", 1, true), "find does not go into it, in a root with pattern characters", listed)
    for _, set in ipairs({ { "vendor/" }, { "vendor" }, { "a.b/c/" }, { "p*s/" }, { "**/deep.lua" }, { "100%/" }, { "/app/" },
                           { "app/vendor" }, { "e//" }, { "sub/", ".dat" } }) do
        local with, without = walk(10, { exclude_patterns = set }), nil
        without = with_find(function(c) return (c:gsub("%-type d .- %-prune %-o", "")) end, walk, 10, { exclude_patterns = set })
        local a, b = {}, {}
        for rel in pairs(with) do a[#a + 1] = rel end
        for rel in pairs(without) do b[#b + 1] = rel end
        table.sort(a); table.sort(b)
        check(table.concat(a, " ") == table.concat(b, " ") and #a > 0,
            "excluding " .. table.concat(set, ", ") .. ": the same files with and without the pruning",
            table.concat(a, " ") .. " / " .. table.concat(b, " "))
    end
    check(not walk(10, { exclude_patterns = { "100%/" } })["100%/x.lua"], "a % in an exclude is a %", "kept")

    -- No directory, or a listing cut short: an error, never fewer files.
    local _, _, gone = (function() local f, e = walker.walk(dir .. "/none", {}); return f, f, e end)()
    check(gone and gone:find("cannot list", 1, true), "a root that is no directory is an error", gone)
    local cut, cut_err = with_find(function(c) return "(" .. c .. ") | head -n 1" end, walker.walk, dir, { extensions = "*" })
    check(cut == nil and cut_err, "a listing cut short is an error", cut and #cut)
    -- `find` itself cut short: a stand-in that lists one file (one.lua) and ends with `status`, at its first `times` calls.
    local bin, calls = tmpdir(), nil
    local function cut_find(status, times, opts)
        calls = bin .. "/calls"
        write(bin, "calls", "")
        write(bin, "find", ("#!/bin/sh\necho x >> %s\n[ $(wc -l < %s) -gt %d ] && exec /usr/bin/env PATH=%s find \"$@\"\n"
            .. "PATH=%s find \"$@\" | grep '/one[.]lua$'\n%s\n"):format(q(calls), q(calls), times, q(os.getenv("PATH")),
            q(os.getenv("PATH")), status))
        sh("chmod +x " .. q(bin .. "/find"))
        return with_find(function(c) return "PATH=" .. q(bin) .. ":\"$PATH\"; " .. c end, walker.walk, dir, opts)
    end
    local all = walker.walk(dir, { extensions = "*" })
    local known = {}
    for _, f in ipairs(all) do known[f.rel] = false end
    local killed, kerr = cut_find("kill -9 $$", 9, { extensions = "*", known = known })
    check(killed == nil and tostring(kerr):find("cut short", 1, true), "find was killed: an error", kerr or #killed)
    local again2 = cut_find("exit 1", 1, { extensions = "*", known = known })
    check(again2 and #again2 == #all, "it could not read something, and known files are missing: listed once more",
        again2 and #again2)
    local still = cut_find("exit 1", 9, { extensions = "*", known = known })
    check(still and #still == 1 and select(2, H.slurp(calls):gsub("x", "")) == 2, "… once: then they are gone", still and #still)
    cut_find("exit 1", 9, { extensions = "*" })
    check(select(2, H.slurp(calls):gsub("x", "")) == 1, "… and not when nothing known is missing", H.slurp(calls))

    -- A root that is a link is followed; a link in the tree is not. A name holding a newline is not listed: it can't name a
    -- file outside the root, by its path or through a link in the tree.
    local outside, link = tmpdir(), tmpdir() .. "/link"
    sh(("ln -s %s %s"):format(q(dir), q(link)))
    local linked = walker.walk(link, { extensions = "*" })
    check(linked and #linked == #all and linked[1].path:sub(1, #link + 1) == link .. "/", "a root that is a link", linked and #linked)
    write(outside, "private.txt", "not in the project\n")
    sh(("ln -s %s %s"):format(q(outside), q(dir .. "/link")))
    write(dir, "x\n9 1.0 1.0 " .. outside:sub(2) .. "/private.txt", "a\n")
    write(dir, "x\n9 1.0 1.0 /" .. outside:sub(2) .. "/private.txt", "a\n")
    write(dir, "x\n9 1.0 1.0 " .. dir .. "/link/private.txt", "a\n")
    local tricked = walker.walk(dir, { extensions = "*" })
    check(#tricked == #all, "a name with a newline brings in no file, from outside the root or not", #tricked)

    -- Git can't list a git project: an error, not a walk that takes in what git ignores.
    local broken = tmpdir()
    write(broken, "a.lua"); write(broken, "ignored/x.lua"); write(broken, ".gitignore", "ignored/\n"); write(broken, "sub/b.lua")
    if sh("git -C " .. q(broken) .. " init -q && echo ok"):find("ok") then
        local good = walker.walk(broken, { extensions = "*" })
        write(broken, ".git/index", "garbage")
        for label, at in pairs({ ["a damaged index"] = broken, ["… seen from a subdirectory"] = broken .. "/sub" }) do
            local none, why = walker.walk(at, { extensions = "*" })
            check(good and none == nil and tostring(why):find("git cannot list", 1, true), label .. " is an error", why or #none)
        end
        -- (as an ordinary user sees another user's `.git` of mode 0700; root may open it, hence the stand-in)
        local none, why = H.with(io, "open", (function(open)
            return function(p, ...)
                if tostring(p):find("/.git", 1, true) then return nil, p .. ": Permission denied", 13 end
                return open(p, ...)
            end
        end)(io.open), walker.walk, broken, { extensions = "*" })
        check(none == nil and tostring(why):find("git cannot list", 1, true), "a .git that can't be opened is an error", why or #none)
        -- (a map is walked at every read of it)
        local run, started = os.execute, 0
        local plain_files = H.with(os, "execute", function(...) started = started + 1; return run(...) end,
            walker.walk, bin, { extensions = "*" })
        check(plain_files and #plain_files > 0 and started == 0, "looking for a .git above a directory without git starts no process",
            started)
        -- (a FIFO no one writes to; after 5 s it is opened for writing, so that a walk that waits for it ends)
        local piped = tmpdir()
        write(piped, "p/a.lua")
        local fifo = q(piped .. "/.git")
        os.execute(("mkfifo %s; (sleep 5; [ -p %s ] && : <> %s) >/dev/null 2>&1 &"):format(fifo, fifo, fifo))
        local t = util.now_us()
        none, why = walker.walk(piped .. "/p", { extensions = "*" })
        local took = (util.now_us() - t) / 1e6
        os.remove(piped .. "/.git")
        check(none == nil and tostring(why):find("git cannot list", 1, true) and took < 3, "a FIFO named .git is not waited for",
            took .. " s, " .. tostring(why))
        local all_in = walker.walk(broken, { extensions = "*", respect_gitignore = false })
        check(all_in and relset(all_in)["ignored/x.lua"], "… without git's filter it is walked", "no")
    end

    -- `stat` without decimals (busybox): whole seconds, the same files.
    if jit.os == "Linux" then
        local real_sh, real_now = util.sh, util.now_us
        package.loaded["luamemo.index.walker"] = nil
        util.sh = function(c) if c:find("%.9Y", 1, true) then return "%.9Y" end return real_sh(c) end
        local coarse = require("luamemo.index.walker")
        util.now_us = function() return real_now() + 10000000 end
        local ok, files = pcall(coarse.walk, dir, { extensions = "*" })
        util.sh, util.now_us, package.loaded["luamemo.index.walker"] = real_sh, real_now, walker
        local s = ok and files and relset(files) or {}
        check(s["one.lua"] and s["sub/two.lua"] and files[1].stamp:match("^%d+ %d+ %d+$"),
            "stat without decimals: the same files, stamps in whole seconds", ok and files and files[1].stamp or files)
    end
end

-- ---------------------------------------------------------------------------
io.write("\n--- Test 6: CLI --exclude adds to the defaults ---\n")
-- ---------------------------------------------------------------------------
if not os.getenv("MEMO_DB") then
    io.write("[SKIP] MEMO_DB not set — CLI test skipped\n")
elseif not repo then
    info("no git repo fixture — skipping CLI test")
else
    write(repo, "vendor/dep.lua", "return 1\n")
    write(repo, ".github/AGENTS.md", "Pin every action.\n")
    local out = sh("./cli/memo index ingest --root " .. q(repo)
        .. " --scope codeindex:walkertest --no-gitignore --exclude build/ --dry-run")
    local listed = {}
    for rel in out:gmatch("%] (%S+) →") do listed[rel] = true end
    local git_internals = 0
    for rel in pairs(listed) do
        if rel:match("^%.git/") or rel:match("/%.git/") then git_internals = git_internals + 1 end
    end
    if next(listed) == nil then
        fail("CLI dry-run listed no files — output: " .. out:sub(1, 300))
    else
        if git_internals == 0 then pass("git's own files are not walked")
        else fail(git_internals .. " .git/ files walked") end
        expect(listed, "vendor/dep.lua",    false, "--exclude kept the default excludes")
        expect(listed, ".github/AGENTS.md", true,  "'.git/' leaves .github in")
        expect(listed, ".gitignore",        true,  "'.git/' leaves .gitignore in")
        expect(listed, "build/out.lua", false, "--exclude pattern applied")
        expect(listed, "debug.log",     true,  "--no-gitignore passed through")
    end
end

-- ---------------------------------------------------------------------------
for _, d in ipairs(tmp_dirs) do sh("rm -rf " .. q(d)) end
io.write(("\n=== Walker results: %d passed, %d failed ===\n"):format(PASS, FAIL))
os.exit(FAIL > 0 and 1 or 0)
