-- eval/tests/test_index_refresh.lua
-- The code map is brought up to date before it is read (luamemo.index.refresh, plan 17.4):
--   A. through a real MCP server: every index_* tool answers from the files as they are now
--   B. more work than the budget: the answer says so, a process of its own does the rest
--   C. one process at a time: a read does not wait for another one's update, an update does; two updates at once write
--      no row twice
--   D. a map is refreshed from the directory and with the options it was made with, or not at all
--   E. a refresh never empties a map: a directory that is gone, empty, or no longer git's
--   F. the budget: work done counts, an embedder that never answers is cut off, a failed embedding is said
--   G. MEMO_INDEX_REFRESH=false; memo index refresh / outline / search / explore / status
--   H. files at rest are not opened, and a read writes nothing
--
-- Run: luajit eval/tests/run.lua --only index_refresh

package.path = "./?/init.lua;./?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("Index refresh")
local check, section = T.check, T.section

-- The time a read may take to bring the map up to date, where that is not what is tested: a busy machine needs more than
-- the setting's 2 s, and the answer would then carry a note.
local AMPLE_MS = 60000
local function setup(extra) H.setup(extra, { index_refresh_budget_ms = AMPLE_MS }) end
setup()
local index = require("luamemo").index
local db, embed, util = require("luamemo.db"), require("luamemo.embed"), require("luamemo.util")
local socket = require("socket")

local SCOPE = "codeindex:fresh"
local LOCK = os.getenv("MEMO_DB") .. ".index.lock"
local root

local function put(rel, text) H.put(root, rel, text) end
local function project(name, files)
    index.invalidate(SCOPE)
    root = H.project("refresh-" .. name, files)
end
local function fn_file(...)
    local out = { "local M = {}" }
    for _, name in ipairs({ ... }) do out[#out + 1] = "function M." .. name .. "() end" end
    out[#out + 1] = "return M"
    return table.concat(out, "\n") .. "\n"
end
local function has(text, needle) return type(text) == "string" and text:find(needle, 1, true) ~= nil end
local function rows(where, ...) return H.count("SELECT count(*) FROM lm_memories WHERE scope = ? " .. (where or ""), SCOPE, ...) end
local function refresh(opts)
    opts = opts or {}; opts.scope = SCOPE
    return index.refresh(opts)
end
-- Does the note count at least n files left, and say `where` they go on? (At least: a file written under 2 s before counts
-- until it has been compared, so how many more there are is the clock's.)
local function left(note, n, where)
    local got = tonumber(tostring(note):match("%(code map: (%d+) files? that may have changed"))
    return got ~= nil and got >= n and has(note, where)
end

local LUA = H.lua_bin()
local function env(extra)
    return ("MEMO_SCOPE=repo:fresh MEMO_EMBEDDER=hash MEMO_INDEX_REFRESH_BUDGET_MS=%d MEMO_LUA=%q %s"):format(AMPLE_MS, LUA,
        extra or "")
end
local function server(extra, opts)
    opts = opts or {}
    opts.cmd = ("%q mcp"):format(H.sh("pwd") .. "/cli/memo")
    return H.mcp_session(env(extra), opts)
end
local function memo(args, extra) return H.sh(env(extra) .. " ./cli/memo index " .. args .. " 2>&1") end

-- ---------------------------------------------------------------------------
section("A. through a real MCP server", function()
    project("mcp", { ["a.lua"] = fn_file("alpha"), ["b.lua"] = 'local a = require("a")\n' .. fn_file("beta"), ["gone.lua"] = fn_file("doomed") })
    assert(index.ingest(root, { scope = SCOPE }))
    local s = server()
    local out = s.text("index_outline", { path = "a.lua" })
    check("(control) the file as it was indexed, and no note", has(out, "a.lua:2  a.alpha") and not has(out, "(code map:"), out)
    put("a.lua", "-- a line on top\n\n" .. fn_file("alpha"))
    out = s.text("index_outline", { path = "a.lua" })
    check("index_outline: a function that moved is on its new line at once", has(out, "a.lua:4  a.alpha") and not has(out, "(code map:"), out)
    put("new.lua", fn_file("zirconium"))
    out = s.text("index_search", { query = "zirconium" })
    check("index_search finds a new file's function", has(out, "new.lua:2  new.zirconium"), out)
    os.remove(root .. "/gone.lua")
    out = s.text("index_search", { query = "doomed" })
    check("… and a deleted file's is not in the answer", out ~= nil and not has(out, "gone"), out)
    put("b.lua", fn_file("beta"))
    put("new.lua", 'local a = require("a")\n' .. fn_file("zirconium"))
    out = s.text("index_explore", { query = "alpha", limit = 1 })
    check("index_explore: the callers are the files that import it now", has(out, "new.zirconium") and not has(out, "b.beta"), out)
    put("one_more.lua", fn_file("one"))
    out = s.text("index_status", {})
    check("index_status counts the files there are, and says the map is current", has(out, "files=4")
        and has(out, "(code map: up to date with " .. root .. ")"), out)
    s.close()
end)

-- ---------------------------------------------------------------------------
section("B. past the budget the rest is done in the background", function()
    project("budget", { ["a.lua"] = fn_file("alpha") })
    assert(index.ingest(root, { scope = SCOPE }))
    for i = 1, 5 do put(("many%d.lua"):format(i), fn_file("name" .. i)) end
    -- (a file written under 2 s ago counts as changed until it has been compared again, so each search below would start
    -- one more process, and on a busy machine the last of them ran after later.lua was written: 12 started, not one)
    os.execute("sleep 2.1")
    local s = server("MEMO_NO_MAINTENANCE= MEMO_INDEX_REFRESH_BUDGET_MS=0")
    local out = s.text("index_search", { query = "name3" })
    check("the answer says how many files are still out of date, and that they are being indexed",
        left(out, 5, "being indexed in the background"), out)
    local done = false
    for _ = 1, 100 do
        if rows("AND kind = 'file'") == 6 then done = true; break end
        os.execute("sleep 0.1")
    end
    check("a process of its own indexed them", done, rows("AND kind = 'file'"))
    for _ = 1, 50 do   -- (that process may still be holding the lock for a moment)
        out = s.text("index_search", { query = "name3" })
        if not has(out, "(code map:") then break end
        os.execute("sleep 0.1")
    end
    check("… and the next answer has them, without a note", has(out, "many3.lua:2") and not has(out, "(code map:"), out)
    s.close()

    put("later.lua", fn_file("later"))
    s = server("MEMO_NO_MAINTENANCE= MEMO_MAINTENANCE_BACKGROUND=false MEMO_INDEX_REFRESH_BUDGET_MS=0")
    for tool, args in pairs({ index_search = { query = "later" }, index_outline = { path = "a.lua" },
                              index_explore = { query = "alpha" }, index_status = {} }) do
        out = s.text(tool, args)
        check(tool .. " says it too; with MEMO_MAINTENANCE_BACKGROUND=false, that it goes on at the next search",
            left(out, 1, "left for the next search"), out)
    end
    s.close()
    for _, args in ipairs({ "search later", "outline a.lua", "explore alpha", "status" }) do
        out = memo(args, "MEMO_INDEX_REFRESH_BUDGET_MS=0")
        check("… and so does memo index " .. args, left(out, 1, "left for the next search"), out)
    end
    os.execute("sleep 0.5")
    check("… no process was started", rows("AND title = 'later.lua'") == 0)
    assert(refresh() == nil)

    -- The file an outline is asked for goes first, through both callers.
    for i = 1, 30 do put(("first%02d.lua"):format(i), fn_file("f" .. i)) end
    local seen, real = {}, index.refresh
    local cli = require("luamemo.cli.index")
    H.with(index, "refresh", function(o) seen[#seen + 1] = o.first; return real(o) end, function()
        -- (all it prints goes through printable_text: here nothing)
        H.with(require("luamemo.util"), "printable_text", function() return "" end, cli.run, { "outline", "first17.lua", "--scope", SCOPE })
    end)
    check("memo index outline: the file asked about first", seen[1] == "first17.lua", tostring(seen[1]))
    -- (the server's own process: each file takes it 50 ms to compare, so the budget is enough for a few of the 30)
    for i = 1, 30 do put(("first%02d.lua"):format(i), fn_file("g" .. i)) end
    local init = H.tmp_path("slow-compare.lua")
    H.write_file(init, [[
        local real, slow = require, false
        function require(name)
            local m = real(name)
            if name == "luamemo.index.checksum" and not slow then
                slow = true
                local source = m.source
                m.source = function(s) real("socket").sleep(0.05); return source(s) end
            end
            return m
        end]])
    s = server(("LUA_INIT=@%s MEMO_MAINTENANCE_BACKGROUND=false MEMO_INDEX_REFRESH_BUDGET_MS=300"):format(init))
    out = s.text("index_outline", { path = "first23.lua" })
    s.close()
    check("index_outline: the file asked about first", has(out, "first23.lua:2  first23.g23")
        and left(out, 5, "left for the next search"), out)
end)

-- ---------------------------------------------------------------------------
section("C. one process at a time", function()
    project("lock", { ["a.lua"] = fn_file("alpha") })
    assert(index.ingest(root, { scope = SCOPE }))
    put("a.lua", fn_file("renamed"))
    local release, held = H.hold_flock(LOCK, 60)
    local t = socket.gettime()
    local note = refresh()
    local took = socket.gettime() - t
    check("a read does not wait for another process's update: it says the map may be behind",
        held and has(note, "another process is updating the code map") and took < 1, tostring(note) .. " " .. took)
    check("… and changes nothing", rows("AND title = 'a.renamed'") == 0)
    local waited, spoke, sleep = 0, 0, socket.sleep
    local res = H.with(socket, "sleep", function() waited = waited + 1; sleep(0.1); if waited == 3 then release() end end, function()
        return index.update(root, { scope = SCOPE, on_wait = function() spoke = spoke + 1 end })
    end)
    check("an update waits until it is free, says so once, and then does its work",
        res and waited >= 3 and spoke == 1 and rows("AND title = 'a.renamed'") == 1, waited .. " " .. spoke)
    check("the lock is free again after a run", refresh() == nil)
    local ok = H.with(index.walker, "walk", function() error("boom") end, pcall, index.update, root, { scope = SCOPE })
    check("… and after one that raised", ok == false and refresh() == nil)

    -- The rest of a refresh, in the background: it waits for its turn (one lock for all of a database's maps).
    put("queued.lua", fn_file("queued"))
    release = H.hold_flock(LOCK, 60)
    local quiet, ended = H.tmp_path("quiet.out"), H.tmp_path("quiet.code")
    os.execute(("(%s ./cli/memo index refresh --quiet --scope %s >%q 2>&1; echo $? >%q) &"):format(env(), SCOPE, quiet, ended))
    os.execute("sleep 1")
    local early = rows("AND title = 'queued.lua'") + (H.slurp(ended) and 1 or 0)
    release()
    for _ = 1, 100 do   -- (until the process has ended: it holds the lock for a moment after the row is there)
        if has(H.slurp(ended), "\n") then break end
        os.execute("sleep 0.1")
    end
    check("memo index refresh --quiet waits for the lock, then does its work, silently", early == 0
        and H.slurp(ended) == "0\n" and rows("AND title = 'queued.lua'") == 1 and H.slurp(quiet) == "", H.slurp(quiet))
    for _, args in ipairs({ "refresh", "invalidate queued.lua" }) do
        release = H.hold_flock(LOCK, 2)
        local said = memo(args .. " --scope " .. SCOPE)
        release()
        check("memo index " .. args:match("%S+") .. " says that it waits", has(said, "waiting for it"), said)
    end

    -- Removing a map: all of it, or nothing and an error.
    os.remove(root .. "/queued.lua")
    assert(refresh() == nil)
    local store, before = require("luamemo.store"), rows()
    local function record() return db.value("SELECT count(*) FROM lm_meta WHERE key LIKE 'index_%' AND key LIKE ?", "%:" .. SCOPE) end
    check("(control) a map and what is kept about it", before > 0 and record() >= 2, record())
    for _, sql in ipairs({ "DELETE FROM lm_kg_facts", "DELETE FROM lm_meta" }) do
        local gone, gerr = H.on_sql(db, "run", sql, function() return nil, "boom" end, index.invalidate, SCOPE)
        check("a removal that fails is an error, and removes nothing (" .. sql .. ")", gone == nil and has(gerr, "boom")
            and rows() == before and refresh() == nil and record() >= 2, tostring(gone) .. " " .. tostring(gerr) .. " " .. rows())
    end
    local gone, gerr = H.with(store, "delete_where", function() return nil, "database is locked" end, index.invalidate, SCOPE)
    check("… (the rows)", gone == nil and has(gerr, "locked") and record() >= 2, gerr)
    gone, gerr = H.on_sql(db, "run", "DELETE FROM lm_kg_facts", function() return nil, "boom" end, index.invalidate, "a.lua", { scope = SCOPE })
    check("… of one file too", gone == nil and has(gerr, "boom") and rows() == before, tostring(gerr) .. " " .. rows())

    os.execute(("rm -f %q; ln -s /nonexistent-luamemo-dir/lock %q"):format(LOCK, LOCK))
    local none, why = index.update(root, { scope = SCOPE })
    check("a lock that cannot be made is an error with a reason, not a wait", none == nil and has(why, "cannot be created or opened"), why)
    os.execute(("rm -f %q"):format(LOCK))

    for i = 1, 40 do put(("m%d.lua"):format(i), fn_file("f" .. i, "g" .. i)) end
    local one = ("%s ./cli/memo index update --root %q --scope %s >/dev/null 2>&1 & "):format(env(), root, SCOPE)
    H.sh(one:rep(4) .. "wait")
    check("four updates at once write every row once", rows("AND kind = 'symbol'") == 81 and rows("AND kind = 'file'") == 41,
        rows("AND kind = 'symbol'") .. " " .. rows("AND kind = 'file'"))
end)

-- ---------------------------------------------------------------------------
section("D. refreshed as it was made, or not at all", function()
    project("made", { ["a.lua"] = fn_file("alpha"), ["b.py"] = "def beta():\n    pass\n", ["skip/c.lua"] = fn_file("gamma") })
    local made = { scope = SCOPE, extensions = { lua = true }, exclude_patterns = { "skip/" }, symbols = false }
    assert(index.ingest(root, made))
    put("d.lua", fn_file("delta"))
    -- (the server runs in another project's directory, one with files of its own)
    local other = H.tmp_path("refresh-elsewhere")
    os.execute(("mkdir -p %q"):format(other))
    H.write_file(other .. "/foreign.lua", fn_file("foreign"))
    local s = server(("MEMO_PROJECT=%q"):format(other), { cwd = other })
    local out = s.text("index_status", {})
    s.close()
    check("from another project's directory: the map's own files, by the options it was made with",
        has(out, "files=2 symbols=0") and rows("AND title IN ('a.lua', 'd.lua')") == 2, out)

    assert(index.update(root, { scope = SCOPE }))
    put("e.py", "def epsilon():\n    pass\n")
    check("the last update's options are the ones that count", refresh() == nil and rows("AND title = 'e.py'") == 1
        and rows("AND title = 'skip/c.lua'") == 1)

    -- Two projects that share a MEMO_SCOPE: the second one's update would drop the first one's files.
    local before = rows()
    for _, what in ipairs({ "ingest", "update" }) do
        local out, code = memo(("%s --root %q"):format(what, other))
        check("memo index " .. what .. " from another directory is refused, with the two ways out", code == 1
            and has(out, "is the map of " .. root .. ", not of " .. other) and has(out, "--scope codeindex:refresh-elsewhere")
            and has(out, "memo index update --replace --scope " .. SCOPE) and rows() == before and refresh() == nil, out)
    end
    for _, dir in ipairs({ "clone/fresh", "with space", "semi;colon" }) do   -- (SCOPE is codeindex:fresh)
        local twin = H.project("refresh-" .. dir, { ["foreign.lua"] = fn_file("foreign") })
        local _, why = index.update(twin, { scope = SCOPE })
        check("… no name that was refused, nor one a shell would take apart: " .. dir, has(why, "--scope codeindex:NAME;"), why)
    end
    check("… under a name of its own it is made, and the first is as it was", index.update(other, { scope = "codeindex:other" })
        and H.count("SELECT count(*) FROM lm_memories WHERE scope = 'codeindex:other' AND title = 'foreign.lua'") == 1
        and rows() == before)
    index.invalidate("codeindex:other")
    local link = H.tmp_path("refresh-link")
    os.execute(("ln -s %q %q"):format(root, link))
    check("(the same directory by another path is the same one)", index.update(link, { scope = SCOPE }))
    local out, code = memo(("update --replace --root %q"):format(other))
    check("--replace: the map is the other directory's now", code == 0 and rows("AND title = 'foreign.lua'") == 1
        and rows("AND kind = 'file'") == 1 and refresh() == nil and rows("AND kind = 'file'") == 1, out)
    os.execute(("mv %q %q"):format(other, other .. "-gone"))
    check("a project that moved: its old directory is gone, so an update from the new one is not refused",
        index.update(root, { scope = SCOPE }) and rows("AND kind = 'file'") == 5 and rows("AND title = 'foreign.lua'") == 0, rows())
    os.execute(("mv %q %q; ln -s %q %q"):format(root, root .. "-moved", root .. "-moved", root))
    put("linked.lua", fn_file("linked"))
    check("one that moved and left a link behind: still refreshed", refresh() == nil and rows("AND title = 'linked.linked'") == 1)
    check("… and updated from the new path", index.update(root .. "-moved", { scope = SCOPE }))
    os.execute(("rm %q; mv %q %q; mv %q %q"):format(root, root .. "-moved", root, other .. "-gone", other))
    os.remove(root .. "/linked.lua")
    assert(index.update(root, { scope = SCOPE }))
    before = rows()

    assert(index.ingest(root, { scope = SCOPE, extensions = { py = true } }))
    local note = refresh()
    check("a map of two ingests with other options has no one to be refreshed by: said, and nothing lost",
        has(note, "memo index update") and rows() == before and rows("AND title = 'a.lua'") == 1, note)
    local taken, why = index.update(other, { scope = SCOPE })
    check("… and still belongs to its directory", taken == nil and has(why, "is the map of " .. root) and rows() == before, why)

    -- a map of an earlier luamemo: whose it is, is not known, and an ingest does not make it its own directory's
    assert(db.run("DELETE FROM lm_meta WHERE key = ?", "index_run:" .. SCOPE))
    assert(index.ingest(other, { scope = SCOPE }))
    local own, refused = index.update(root, { scope = SCOPE })
    check("a map without a record, after an ingest from another directory: its own project's update is not refused",
        own and rows("AND title = 'foreign.lua'") == 0 and rows("AND title = 'a.lua'") == 1, refused)

    index.invalidate(SCOPE)
    assert(index.ingest(root, { scope = SCOPE }))
    os.remove(root .. "/d.lua")
    assert(index.ingest(root, { scope = SCOPE }))
    check("the same ingest once more, a file gone since: still refreshed, and the file goes",
        refresh() == nil and rows("AND title = 'd.lua'") == 0)

    db.run("DELETE FROM lm_meta WHERE key = ?", "index_run:" .. SCOPE)
    put("a.lua", fn_file("changed"))
    note = refresh()
    check("a map from before this record: the answer says what to run, and since when it stands",
        has(note, "last updated 20") and has(note, "`memo index update`") and rows("AND title = 'a.changed'") == 0, note)
    assert(index.update(root, { scope = SCOPE }))
    put("a.lua", fn_file("again"))
    check("… and after that it refreshes itself", refresh() == nil and rows("AND title = 'a.again'") == 1)

    -- "last updated": when an update last found the map right, not when a file last changed
    db.run("UPDATE lm_memories SET metadata = json_set(metadata, '$.last_indexed', 1700000000) WHERE scope = ?", SCOPE)
    db.run("DELETE FROM lm_meta WHERE key = ?", "index_updated:" .. SCOPE)
    H.setup({ index_refresh = false })
    check("(control) no update since: the files' own time", has(index.currency({ scope = SCOPE }), "last updated 2023-11-1"),
        index.currency({ scope = SCOPE }))
    assert(index.update(root, { scope = SCOPE }))
    check("an update that found nothing to do counts as one", has(index.currency({ scope = SCOPE }), "last updated " .. os.date("%Y-")),
        index.currency({ scope = SCOPE }))
    setup({ index_refresh = true })

    index.invalidate(SCOPE)
    assert(index.ingest(root, { scope = SCOPE, select_files = function(files) return { files[1] } end }))
    before, note = rows(), refresh()
    check("a sample of a tree is not refreshed into the whole of it", has(note, "can't refresh itself") and rows() == before, note)

    -- A map made with --exclude by luamemo up to 0.5.4: the ".git" it wrote down left .github out as well.
    project("old_exclude", { ["a.lua"] = fn_file("alpha"), [".github/AGENTS.md"] = "Pin every action.\n", ["dist/x.lua"] = fn_file("x") })
    assert(index.ingest(root, { scope = SCOPE, exclude_patterns = { ".git", "dist/" } }))
    check("(the old exclude left it out)", rows("AND title = '.github/AGENTS.md'") == 0)
    put("b.lua", fn_file("beta"))
    check("its next refresh takes .github in, and still leaves out what was asked", refresh() == nil
        and rows("AND title = '.github/AGENTS.md'") == 1 and rows("AND title = 'dist/x.lua'") == 0 and rows("AND title = 'b.lua'") == 1)

    -- Every option a map is made with, one map each: after a change, the refreshed map is what a new ingest with the option
    -- gives, and not what one without it gives.
    local function kinds()   -- the map as it can differ by an option: paths, kinds, vectors, titles
        return db.value("SELECT group_concat(kind || ' ' || title || ' ' || (embedding IS NOT NULL) || coalesce("
            .. "json_extract(metadata, '$.module'), ''), char(10)) FROM (SELECT * FROM lm_memories WHERE scope = ? "
            .. "ORDER BY kind, title)", SCOPE) or ""
    end
    local options = { extensions = { lua = true }, exclude_patterns = { "skip/" }, respect_gitignore = false, max_file_bytes = 200,
                      symbols = false, file_row_embeddings = true, use_ctags = false, project = "named" }
    for name, value in pairs(options) do
        project("option", { ["a.lua"] = fn_file("alpha"), ["b.py"] = "def beta():\n    pass\n", ["skip/c.lua"] = fn_file("gamma"),
            ["ignored/i.lua"] = fn_file("hidden"), [".gitignore"] = "ignored/\n", ["big.txt"] = ("words "):rep(100),
            ["d.go"] = "package d\nfunc Delta() {}\n" })
        H.sh(("cd %q && git init -q ."):format(root))
        local opts = { scope = SCOPE, [name] = value }
        assert(index.ingest(root, opts))
        put("a.lua", fn_file("changed")); put("d.go", "package d\nfunc Epsilon() {}\n")
        put("2.lua", fn_file("new"))   -- (no module name begins with a digit: its functions go by the project's)
        local said = refresh()
        local refreshed = kinds()
        index.invalidate(SCOPE); assert(index.ingest(root, opts))
        local fresh = kinds()
        index.invalidate(SCOPE); assert(index.ingest(root, { scope = SCOPE }))
        local plain = kinds()
        check("a refresh goes by the map's " .. name, said == nil and refreshed == fresh
            and (fresh ~= plain or (name == "use_ctags" and not index.ctags.available())), refreshed .. "\n--\n" .. fresh)
        assert(index.update(root, opts))
        local updated, again = kinds(), index.update(root, opts)
        assert(index.update(root, { scope = SCOPE }))
        check("… an update with it changes the files that did not change too, once, and one without it changes them back",
            updated == fresh and again.skipped == again.files and kinds() == plain, updated .. "\n--\n" .. kinds())
    end

    index.invalidate(SCOPE)
    check("a map that was removed does not come back", refresh() == nil and rows() == 0)
    assert(index.ingest(root, { scope = SCOPE, dry_run = true }))
    check("a dry run records nothing", refresh() == nil and rows() == 0
        and db.value("SELECT count(*) FROM lm_meta WHERE key = ?", "index_run:" .. SCOPE) == 0)
end)

-- ---------------------------------------------------------------------------
section("E. a refresh never empties a map", function()
    project("gone", { ["a.lua"] = fn_file("alpha"), ["ignored/x.lua"] = fn_file("hidden"), [".gitignore"] = "ignored/\n" })
    H.sh(("cd %q && git init -q ."):format(root))
    assert(index.ingest(root, { scope = SCOPE }))
    local before = rows()
    check("(control) what git ignores is not in it", rows("AND title = 'ignored/x.lua'") == 0 and before > 0)
    os.execute(("mv %q %q"):format(root .. "/.git", root .. ".git-away"))
    local note = refresh()
    check("git no longer answers: the ignored files do not come in", has(note, "git cannot list") and rows() == before, note)
    os.execute(("mv %q %q"):format(root .. ".git-away", root .. "/.git"))
    H.sh(("cd %q && git add a.lua && cp .git/index ../index-kept && echo garbage > .git/index"):format(root))
    for _, how in ipairs({ "update", "ingest" }) do
        local none, why = index[how](root, { scope = SCOPE })
        check("git fails in its own work tree: an " .. how .. " is refused, too", none == nil and has(why, "git cannot list")
            and has(why, "--no-gitignore") and rows() == before, why)
    end
    H.sh(("cd %q && mv ../index-kept .git/index"):format(root))
    check("… and it goes on once git does", refresh() == nil)
    os.execute(("mv %q %q"):format(root, root .. "-away"))
    note = refresh()
    check("the directory is gone: said, nothing removed", has(note, "could not be refreshed") and rows() == before, note)
    os.execute(("mkdir %q"):format(root))
    db.run("UPDATE lm_meta SET value = json_remove(value, '$.needs_git') WHERE key = ?", "index_run:" .. SCOPE)
    note = refresh()
    check("an empty directory (a disk not mounted): the same", has(note, "no files found") and rows() == before, note)
    os.execute(("rmdir %q; mv %q %q"):format(root, root .. "-away", root))
end)

-- ---------------------------------------------------------------------------
section("F. the budget", function()
    project("slow", { ["a.lua"] = fn_file("alpha"), ["z.lua"] = fn_file("omega") })
    assert(index.ingest(root, { scope = SCOPE }))
    local names = {}
    for i = 1, 12 do names[i] = "slow" .. i end
    put("a.lua", fn_file(unpack(names)))
    put("z.lua", fn_file("asked_for"))
    -- (an embedder on a clock of its own: every text takes 0.3 s of a budget of 1 s)
    local clock, real_embed, embedded = util.now_us(), embed.embed, 0
    local function slowly(fn, ...)
        local args = { ... }
        return H.with(util, "now_us", function() return clock end, function()
            return H.with(embed, "embed", function(...) clock = clock + 300000; embedded = embedded + 1; return real_embed(...) end,
                function() return fn(unpack(args)) end)
        end)
    end
    H.setup({ index_refresh_budget_ms = 1000 })
    local note = slowly(refresh, { first = "z.lua" })
    check("the file asked about comes first", rows("AND title = 'z.asked_for'") == 1, note)
    check("the work stops at the budget: 4 texts of 0.3 s in 1 s", embedded == 4, embedded)
    check("… and the note counts the file left", has(note, "(code map: 1 file that may have changed left for the next search"), note)
    check("what was embedded is kept, and the old rows until the file is whole", rows("AND title LIKE 'a.slow%'") == 3
        and rows("AND title = 'a.alpha'") == 1)
    local rounds = 1
    while note and rounds < 10 do note = slowly(refresh); rounds = rounds + 1 end
    check("later reads finish it, and no text is embedded twice", note == nil and embedded == 13 and rounds == 4
        and rows("AND title LIKE 'a.slow%'") == 12 and rows("AND title = 'a.alpha'") == 0, embedded .. " in " .. rounds)

    for i = 1, 3 do put(("gone%d.lua"):format(i), fn_file("g" .. i)) end
    assert(refresh() == nil)
    for i = 1, 3 do os.remove(root .. ("/gone%d.lua"):format(i)) end
    H.setup({ index_refresh_budget_ms = 0 })
    note = refresh()
    check("deleted files count in the budget too", left(note, 3, "left for the next search")
        and rows("AND title = 'gone1.lua'") == 1, note)
    setup()
    check("… and go at the next read", refresh() == nil and rows("AND title LIKE 'gone%'") == 0)
    put("z.lua", "-- moved\n" .. fn_file("asked_for"))
    H.setup({ index_refresh_budget_ms = 0 })
    note = refresh()
    check("… and so do files that need no embedding", left(note, 1, "left for the next search")
        and rows("AND title = 'z.asked_for' AND json_extract(metadata, '$.line') = 2") == 1, note)
    setup()
    assert(refresh() == nil)

    -- an embedder that takes the connection and never answers
    local silent = assert(socket.bind("127.0.0.1", 0))
    local _, port = silent:getsockname()
    local lm = require("luamemo")
    H.setup({ embedder_url = ("http://127.0.0.1:%d/"):format(port), embedder_adapter = "generic", index_refresh_budget_ms = 700 })
    lm.config.embedder_local = nil
    embed.configure(lm.config)
    for n, file in ipairs({ { "h.lua", "one_text" }, { "i.lua", "two", "texts" } }) do
        put(file[1], fn_file(unpack(file, 2)))
        local t = socket.gettime()
        note = refresh({ first = file[1] })
        local took = socket.gettime() - t
        check("an embedder that never answers is cut off at the budget, " .. n .. " text(s) in the file",
            took >= 0.6 and took < 2 and left(note, n, "left for the next search"), ("%.2f s %s"):format(took, tostring(note)))
    end
    silent:close()
    -- (over https a request blocks, so there its own timeout is what ends it)
    local timeouts = {}
    H.with(require("luamemo.http"), "request_async", function(_, req)
        timeouts[#timeouts + 1] = req.timeout_ms
        return nil, nil, "timeout"
    end, refresh)
    check("… and no request may take longer than what is left of it", #timeouts > 0 and math.max(unpack(timeouts)) <= 700,
        table.concat(timeouts, " "))
    setup({ embedder_local = "hash" })
    embed.configure(lm.config)

    note = H.with(embed, "embed", function() return nil, "the embedder is down" end, refresh)
    check("an embedding that fails is said, with the reason", has(note, "2 files could not be indexed")
        and has(note, "the embedder is down"), note)
    check("… and made up for by the next read", refresh() == nil and rows("AND title = 'i.texts'") == 1)
    note = H.with(index.walker, "walk", function() error("boom") end, refresh)
    check("a refresh that raises does not stop the read", has(note, "could not be refreshed") and has(note, "boom"), note)
end)

-- ---------------------------------------------------------------------------
section("G. the setting, and memo", function()
    project("cli", { ["a.lua"] = fn_file("alpha") })
    assert(index.ingest(root, { scope = SCOPE }))
    put("a.lua", fn_file("cadmium"))
    local out = memo("search cadmium", "MEMO_INDEX_REFRESH=false")
    check("MEMO_INDEX_REFRESH=false: the map is read as it is", has(out, "a.alpha") or has(out, "(no results)"), out)
    out = memo("status", "MEMO_INDEX_REFRESH=false")
    check("… and memo index status says so, and since when it stands", has(out, "last updated 20") and has(out, "MEMO_INDEX_REFRESH is off")
        and rows("AND title = 'a.cadmium'") == 0, out)
    out = memo("outline a.lua")
    check("memo index outline refreshes first", has(out, "a.lua:2  a.cadmium"), out)
    put("a.lua", fn_file("tellurium"))
    check("… and memo index search", has(memo("search tellurium"), "a.tellurium"))
    put("a.lua", fn_file("yttrium"))
    check("… and memo index explore", has(memo("explore yttrium"), "a.yttrium"))
    -- what a repository holds, names too, is never an escape sequence to the terminal
    local hostile = "h\27[2J\194\1552J.lua"
    put(hostile, "-- clears\27[2J it\n" .. fn_file("osmium"))
    for _, c in ipairs({ "search osmium", "explore osmium", "outline " .. require("luamemo.util").shell_quote(hostile),
                         ("update --root %q"):format(root), ("ingest --root %q --scope codeindex:hostile"):format(root) }) do
        out = memo(c)
        check(("memo index %s: no control character"):format(c:match("^%a+")), not out:gsub("[\n\t]", ""):find("%c")
            and not out:find("\194[\128-\159]") and has(out, "h?[2J?2J"), out)
    end
    os.remove(root .. "/" .. hostile)
    put("b.lua", fn_file("beta"))
    out = memo("status")
    check("… and memo index status", out:find("file%s+2") ~= nil and has(out, "up to date with " .. root), out)
    put("c.lua", fn_file("gamma"))
    local code
    out, code = memo("refresh", "MEMO_INDEX_REFRESH=false MEMO_INDEX_REFRESH_BUDGET_MS=0")
    check("memo index refresh: asked for, so whatever the setting, and without a budget",
        code == 0 and has(out, "files=3") and rows("AND title = 'c.gamma'") == 1, out)
    put("dry.lua", fn_file("dry"))
    local was = rows()
    out, code = memo(("update --dry-run --root %q"):format(root))
    check("memo index update --dry-run writes nothing", code == 0 and has(out, "dry_run=true") and has(out, "dry.lua")
        and rows() == was, out)
    out, code = memo("refresh --scope codeindex:none")
    check("… of a map that does not exist: an error", code == 1 and has(out, "no code map for codeindex:none"), out)
    os.execute(("mv %q %q"):format(root, root .. "-away"))
    out, code = memo("refresh --quiet")
    local log = H.slurp(require("luamemo.fold").log_path()) or ""
    check("… --quiet prints nothing; what went wrong is in the maintenance log", code == 0 and out == ""
        and has(log, '"run":"index refresh"') and has(log, "could not be refreshed"), out)
    out, code = memo("refresh")
    check("… by hand it is said, and the exit code is 1", code == 1 and has(out, "could not be refreshed"), out)
end)

-- ---------------------------------------------------------------------------
section("H. a read of a map whose files are at rest", function()
    setup()
    project("rest", { ["a.lua"] = 'local b = require("b")\n' .. fn_file("alpha"), ["c.lua"] = fn_file("gamma"),
                      ["blob.bin"] = ("\1\2\3\4"):rep(100) })
    assert(index.update(root, { scope = SCOPE }))
    -- (10 s ahead: past the walker's SETTLE_S, so every file has a stamp)
    local function at_rest()
        local before = db.value("SELECT total_changes()")
        local opened, note = H.opened_under(root, 10, refresh)
        return table.concat(opened, " "), db.value("SELECT total_changes()") - before, note
    end
    local opened = at_rest()
    check("(control) without stamps every file is opened, the binary one too", opened == "a.lua blob.bin c.lua", opened)
    local again, changes, note = at_rest()
    check("then none is, and nothing is written", again == "" and changes == 0 and note == nil,
        again .. " / " .. tostring(changes) .. " / " .. tostring(note))
    put("b.lua", fn_file("beta"))
    opened, changes, note = at_rest()
    check("a new file: it is read, and the one that imports it", opened == "a.lua b.lua" and note == nil, opened)
    check("… whose import now leads to it", rows("AND kind = 'dependency' AND json_extract(metadata, '$.path') = 'a.lua' "
        .. "AND json_extract(metadata, '$.resolved_path') = 'b.lua'") == 1)
    put("blob.bin", "words now, not bytes\n")
    opened = at_rest()
    check("a binary file that became text is read and gets its row", has(opened, "blob.bin") and rows("AND title = 'blob.bin'") == 1, opened)
end)

index.invalidate(SCOPE)
T.finish()
