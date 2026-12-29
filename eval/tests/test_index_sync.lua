-- eval/tests/test_index_sync.lua
-- A changed file rewrites only what changed (store.sync_where, index.update):
--   A. what an edit embeds: code that moved nothing, a renamed function one text, a new docstring one text; imports and
--      file rows none; a second ingest nothing
--   B. any series of edits leaves the map a fresh ingest of the same tree builds, row for row (vectors and knowledge
--      graph facts too)
--   C. imports follow the files they name: one that appears, one that goes — also when the update is cut short
--   D. a map from an older luamemo: its import rows (no `path`, embedded, left behind by updates) go, nothing else is
--      embedded again
--   E. failures: an embedding that fails is reported, loses nothing and is made up for by the next update; a new file
--      that failed and is deleted leaves nothing
--   F. store.sync_where itself: what counts as the same row, what it writes, whom it never touches
--   G. index_search's line for an import; memo index update says what went wrong
--
-- Run: luajit eval/tests/run.lua --only index_sync

package.path = "./?/init.lua;./?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("Index sync")
local check, section = T.check, T.section

H.setup()
local luamemo = require("luamemo")
local index, store = luamemo.index, luamemo.store
local db, embed = require("luamemo.db"), require("luamemo.embed")
local eval_lib = require("eval.lib")

local SCOPE = "codeindex:sync"
local root

-- A new, empty project; its map goes too.
local function project(name, files)
    index.invalidate(SCOPE)
    root = H.project("sync-" .. name, files)
end
local function put(rel, text) H.put(root, rel, text) end

-- fn's results, and the texts it embedded.
local function embedding(fn, ...)
    local texts, real = {}, embed.embed
    local args = { ... }
    local res, err = H.with(embed, "embed", function(text, ...)
        texts[#texts + 1] = text
        return real(text, ...)
    end, function() return fn(unpack(args)) end)
    return texts, res, err
end
local function update() return index.update(root, { scope = SCOPE }) end

-- A scope's rows and facts as sorted lines, without what differs between two maps of one tree: ids, times, stamps, and the
-- form (it says that the second map's project is not its scope's).
local function map_of(scope)
    local out = {}
    for _, r in ipairs(assert(db.query("SELECT kind, title, body, tags, json_remove(metadata, '$.last_indexed', '$.stamp', '$.form') "
        .. "AS m, importance, tier, was_truncated, hex(embedding) AS vec FROM lm_memories WHERE scope = ?", scope))) do
        local keys = {}
        local m = type(r.m) == "table" and r.m or require("luamemo.json").decode(r.m)
        for k, v in pairs(m) do keys[#keys + 1] = k .. "=" .. tostring(v) end
        table.sort(keys)
        out[#out + 1] = table.concat({ r.kind, r.title, r.body, table.concat(r.tags or {}, ","), table.concat(keys, ","),
            tostring(r.importance), tostring(r.tier), tostring(r.was_truncated), tostring(r.vec) }, " | ")
    end
    for _, f in ipairs(assert(db.query("SELECT subject, predicate, object FROM lm_kg_facts WHERE scope = ?", scope))) do
        out[#out + 1] = "fact | " .. f.subject .. " | " .. f.predicate .. " | " .. f.object
    end
    table.sort(out)
    return out
end
-- The first line two lists differ in, or nil.
local function difference(a, b)
    for i = 1, math.max(#a, #b) do
        if a[i] ~= b[i] then return ("line %d: %s  <>  %s"):format(i, tostring(a[i]):sub(1, 300), tostring(b[i]):sub(1, 300)) end
    end
end
-- How the map differs from one built from nothing for the same tree, or nil.
local function off_fresh()
    index.invalidate("codeindex:fresh")
    assert(index.ingest(root, { scope = "codeindex:fresh", project = "sync" }))
    return difference(map_of(SCOPE), map_of("codeindex:fresh"))
end
local function ids(kind)
    return db.value("SELECT group_concat(id) FROM (SELECT id FROM lm_memories WHERE scope = ? AND kind = ? ORDER BY id)",
        SCOPE, kind)
end

local LIB = [[
local M = {}
local util = require("app.util")
local json = require("lpeg")

-- Adds two numbers.
function M.add(a, b)
    return a + b
end

function M.sub(a, b)
    return a - b
end

return M
]]

section("A", function()
    io.write("\n--- A. what an edit embeds ---\n")
    project("a", { ["app/lib.lua"] = LIB, ["app/util.lua"] = "local M = {}\nfunction M.id(x) return x end\nreturn M\n",
        ["notes.md"] = "# notes\n" })
    local texts, res = embedding(index.ingest, root, { scope = SCOPE })
    check("a first ingest embeds the symbols only: no import, no file row", #texts == 3 and res.symbols == 3
        and res.requires == 2, #texts)

    local symbols, imports, files = ids("symbol"), ids("dependency"), ids("file")
    put("app/lib.lua", "-- a new first line\n" .. LIB)
    texts, res = embedding(update)
    check("a line added at the top embeds nothing", #texts == 0 and res.files - res.skipped == 1, table.concat(texts, "; "))
    check("… every row stays the same row", ids("symbol") == symbols and ids("dependency") == imports and ids("file") == files)
    local line = db.value("SELECT json_extract(metadata, '$.line') FROM lm_memories WHERE scope = ? AND title = 'app.lib.add'", SCOPE)
    local iline = db.value("SELECT json_extract(metadata, '$.line') FROM lm_memories WHERE scope = ? AND kind = 'dependency' "
        .. "AND json_extract(metadata, '$.to_module') = 'lpeg'", SCOPE)
    check("… with its new line number", line == 7 and iline == 4, tostring(line) .. " " .. tostring(iline))
    check("… and the map is a fresh one's", off_fresh() == nil, off_fresh())

    put("app/lib.lua", (LIB:gsub("M%.sub", "M.minus")))
    texts = embedding(update)
    check("a renamed function embeds one text", #texts == 1 and texts[1]:find("app.lib.minus", 1, true), table.concat(texts, "; "))
    check("… its old row is gone", H.count("SELECT count(*) FROM lm_memories WHERE scope = ? AND title = 'app.lib.sub'", SCOPE) == 0
        and off_fresh() == nil, off_fresh())

    put("app/lib.lua", (LIB:gsub("M%.sub", "M.minus"):gsub("Adds two numbers", "The sum of two numbers")))
    texts = embedding(update)
    check("a changed docstring embeds one text", #texts == 1 and texts[1]:find("The sum of", 1, true), table.concat(texts, "; "))

    texts = embedding(index.ingest, root, { scope = SCOPE })
    check("a second ingest embeds nothing", #texts == 0, #texts)
    texts = embedding(index.ingest, root, { scope = SCOPE, file_row_embeddings = true })
    check("file_row_embeddings gives the file rows vectors, and only them", #texts == 3, #texts)
    texts = embedding(index.ingest, root, { scope = SCOPE })
    check("… and without it they are words only again", #texts == 0 and off_fresh() == nil, off_fresh())
end)

section("B", function()
    io.write("\n--- B. any series of edits = a fresh ingest ---\n")
    project("b")
    local pick = eval_lib.rng(17)   -- pick(n) → 1 … n
    local NAMES = { "m1.lua", "m2.lua", "pkg/init.lua", "pkg/a.lua", "pkg.lua", "tool.py", "read me.md", "it's.js" }
    local MODULES = { "m1", "m2", "pkg", "pkg.a", "pkg.init", "lpeg" }
    local function text(rel)
        if rel:find("%.md$") then return ("# title %d\n"):format(pick(3)) end
        local out = {}
        if rel:find("%.lua$") then out[1] = "local M = {}" end
        for _ = 1, pick(3) - 1 do
            if rel:find("%.lua$") then out[#out + 1] = ('local x = require("%s")'):format(MODULES[pick(#MODULES)])
            elseif rel:find("%.py$") then out[#out + 1] = "import " .. MODULES[pick(#MODULES)] end
        end
        for _ = 1, pick(5) - 1 do      -- (few names: the same function twice in a file is common)
            if pick(3) == 1 then out[#out + 1] = "" end
            local name, args = "f" .. pick(3), ({ "", "a", "a, b" })[pick(3)]
            if rel:find("%.lua$") then
                if pick(2) == 1 then out[#out + 1] = "-- does " .. pick(2) end
                out[#out + 1] = ("function M.%s(%s) end"):format(name, args)
            elseif rel:find("%.py$") then out[#out + 1] = ("def %s(%s):\n    pass"):format(name, args)
            else out[#out + 1] = ("function %s(%s) {}"):format(name, args) end
        end
        return table.concat(out, "\n") .. "\n"
    end
    local wrong, edits, there, embedded, rows = nil, 0, {}, 0, 0
    for step = 1, 60 do
        for _ = 1, pick(3) do
            local rel = NAMES[pick(#NAMES)]
            if there[rel] and pick(4) == 1 then os.remove(root .. "/" .. rel); there[rel] = nil
            else put(rel, text(rel)); there[rel] = true end
            edits = edits + 1
        end
        local texts, res, err = embedding(update)
        if not res then wrong = "update: " .. tostring(err) break end
        embedded, rows = embedded + #texts, rows + H.count("SELECT count(*) FROM lm_memories WHERE scope = ? AND kind = 'symbol'", SCOPE)
        local d = off_fresh()
        if d or #res.errors > 0 then wrong = ("step %d: %s"):format(step, d or res.errors[1]) break end
    end
    check(("60 updates over %d edits: every map is the fresh one"):format(edits), wrong == nil, wrong)
    check("… and most symbols kept their vectors", embedded > 0 and embedded < rows / 2, embedded .. " of " .. rows)
end)

section("C", function()
    io.write("\n--- C. imports follow the files they name ---\n")
    local USER = 'local a = require("lib.a")\nlocal p = require("lib")\nreturn a\n'
    project("c", { ["user.lua"] = USER, ["other.lua"] = "return 1\n" })
    assert(index.ingest(root, { scope = SCOPE }))
    local function resolved(module)
        return db.value("SELECT json_extract(metadata, '$.resolved_path') FROM lm_memories WHERE scope = ? "
            .. "AND kind = 'dependency' AND json_extract(metadata, '$.to_module') = ?", SCOPE, module)
    end
    local function facts() return H.count("SELECT count(*) FROM lm_kg_facts WHERE scope = ?", SCOPE) end
    check("imports of files that aren't there: no target, no fact", resolved("lib.a") == nil and facts() == 0)

    put("lib/a.lua", "return {}\n"); put("lib/init.lua", "return {}\n")
    local _, res = embedding(update)
    check("the files appear: the unchanged importer's rows and facts name them", resolved("lib.a") == "lib/a.lua"
        and resolved("lib") == "lib/init.lua" and facts() == 4, tostring(resolved("lib")) .. " " .. facts())
    check("… and only it was gone over again (with the two new files)", res.files - res.skipped == 3 and off_fresh() == nil,
        (res.files - res.skipped) .. " " .. tostring((off_fresh())))

    -- A new file that can't be indexed stays new: its importers go round once, not at every update.
    put("lib/b.lua", "local M = {}\nfunction M.stuck() end\nreturn M\n"); put("uses_b.lua", 'local b = require("lib.b")\nreturn b\n')
    local again = {}
    for i = 1, 2 do
        res = H.with(embed, "embed", function() return nil, "the embedder is down" end, update)
        again[i] = res.files - res.skipped
        if i == 1 then os.remove(root .. "/uses_b.lua"); put("uses_b.lua", 'local b = require("lib.b")\nreturn b\n') end
    end
    check("a new file that can't be indexed: only it is tried again, not its importers", again[2] == 1 and #res.errors == 1
        and resolved("lib.b") == "lib/b.lua", table.concat(again, " "))
    os.remove(root .. "/lib/b.lua"); os.remove(root .. "/uses_b.lua")
    update()

    -- lib.lua comes to stand before lib/init.lua (the order `require` looks in), and goes again.
    put("lib.lua", "return {}\n")
    update()
    check("a file that takes another's place as the module: the importer names it", resolved("lib") == "lib.lua" and off_fresh() == nil,
        off_fresh())
    os.remove(root .. "/lib.lua")
    update()
    check("… and the other one again when it goes", resolved("lib") == "lib/init.lua" and off_fresh() == nil, off_fresh())
    local plan = {}
    H.with(db, "run", function(sql, ...)
        if sql:find("DELETE FROM lm_kg_facts", 1, true) then
            for _, r in ipairs(assert(db.query("EXPLAIN QUERY PLAN " .. sql, ...))) do plan[#plan + 1] = r.detail end
        end
        return true
    end, function() put("user.lua", USER .. "-- x\n"); update() end)
    check("a file's facts are found by index, not by going through the project's", #plan > 0
        and not table.concat(plan, "\n"):find("lm_kg_facts_scope_idx", 1, true) and not table.concat(plan, "\n"):find("SCAN lm_kg", 1, true),
        table.concat(plan, "\n"))
    update()
    plan = {}
    H.on_sql(db, "query", "json_remove(metadata, '$.checksum'", function(real, sql, ...)
        for _, r in ipairs(assert(real("EXPLAIN QUERY PLAN " .. sql, ...))) do plan[#plan + 1] = r.detail end
        return real(sql, ...)
    end, function() put("come.lua", "return 1\n"); update() end)
    check("the importers of new files are found by index, not by going through the new files for each import",
        table.concat(plan, "\n"):find("SEARCH [%w ]*now USING AUTOMATIC"), table.concat(plan, "\n"))
    os.remove(root .. "/come.lua")
    update()

    -- Cut short: the deletion is done, the importer not reached.
    os.remove(root .. "/lib/a.lua")
    local ok = pcall(H.with, require("luamemo.index.checksum"), "source", function() error("killed") end, update)
    check("an update is cut short after a file's deletion", not ok
        and H.count("SELECT count(*) FROM lm_memories WHERE scope = ? AND json_extract(metadata, '$.path') = 'lib/a.lua'", SCOPE) == 0)
    update()
    check("… the next one still goes over its importer", resolved("lib.a") == nil and facts() == 2 and off_fresh() == nil, off_fresh())

    index.invalidate("user.lua", { scope = SCOPE })
    check("invalidate(file) takes its imports and facts too", ids("dependency") == nil and facts() == 0, ids("dependency"))
end)

section("D", function()
    io.write("\n--- D. a map from an older luamemo ---\n")
    project("d", { ["app/lib.lua"] = LIB, ["app/util.lua"] = "local M = {}\nfunction M.id(x) return x end\nreturn M\n" })
    assert(index.ingest(root, { scope = SCOPE }))
    -- As 0.5.4 wrote it: no map version, imports embedded, by from_path, with leftovers of edits and of a deleted file.
    assert(db.run("UPDATE lm_memories SET metadata = json_remove(metadata, '$.map') WHERE scope = ? AND kind = 'file'", SCOPE))
    assert(db.run("DELETE FROM lm_memories WHERE scope = ? AND kind = 'dependency'", SCOPE))
    local old = {}
    for i, f in ipairs({ "app/lib.lua", "app/lib.lua", "app/lib.lua", "gone.lua" }) do
        old[i] = { scope = SCOPE, kind = "dependency", title = f .. " → app.util", tier = 0, importance = 0.2,
            body = ('require("app.util") in %s at line %d'):format(f, i), metadata = { from_path = f, to_module = "app.util", line = i } }
    end
    assert(store.write_many(old))
    local symbols = ids("symbol")
    local texts, res = embedding(update)
    check("the next update goes over every file and embeds nothing", #texts == 0 and res.skipped == 0 and #res.errors == 0, #texts)
    check("… the old import rows are gone, symbols are the same rows, the map is a fresh one's", ids("symbol") == symbols
        and off_fresh() == nil, off_fresh())
    _, res = embedding(update)
    check("… and that was once", res.skipped == res.files, res.skipped)
end)

section("E", function()
    io.write("\n--- E. failures ---\n")
    project("e", { ["app/lib.lua"] = LIB })
    assert(index.ingest(root, { scope = SCOPE }))
    local before = map_of(SCOPE)
    put("app/lib.lua", (LIB:gsub("M%.sub", "M.minus"):gsub("M%.add", "M.plus")))
    local real = embed.embed
    local function failing(text, ...)
        if text:find("minus", 1, true) then return nil, "embedder down" end
        return real(text, ...)
    end
    local res = H.with(embed, "embed", failing, update)
    check("an embedding that fails is reported", #res.errors == 1 and res.errors[1]:find("embedder down", 1, true)
        and res.errors[1]:find("app/lib.lua", 1, true), res.errors[1])
    local now, still = map_of(SCOPE), {}
    for _, l in ipairs(now) do still[l] = true end
    local lost = 0
    for _, l in ipairs(before) do if not still[l] then lost = lost + 1 end end
    check("… nothing the map had is lost", lost == 0, lost)
    local texts = embedding(update)
    check("… and the next update makes up for it, embedding only what is missing", #texts == 1 and off_fresh() == nil, #texts)

    put("new.lua", "local M = {}\nfunction M.good() end\nfunction M.minus() end\nreturn M\n")
    H.with(embed, "embed", failing, update)
    check("(a new file failed half-way: a symbol, no file row)", H.count("SELECT count(*) FROM lm_memories WHERE scope = ? "
        .. "AND json_extract(metadata, '$.path') = 'new.lua'", SCOPE) == 1)
    os.remove(root .. "/new.lua")
    update()
    check("… and deleted before it was made up for: nothing stays", off_fresh() == nil, off_fresh())
end)

section("F", function()
    io.write("\n--- F. store.sync_where ---\n")
    local S = "codeindex:sw"
    local W = { scope = S, kind = "symbol", metadata_filter = { path = "a" } }
    local function row(title, line, extra)
        local r = { scope = S, kind = "symbol", title = title, body = "body of " .. title, importance = 1.5, tags = { "t" },
            metadata = { path = "a", line = line } }
        for k, v in pairs(extra or {}) do r[k] = v end
        return r
    end
    local function is(r, i, u, d, k) return r and r.inserted == i and r.updated == u and r.deleted == d and r.kept == k end
    local function show(r, e) return r and ("%d %d %d %d"):format(r.inserted, r.updated, r.deleted, r.kept) or tostring(e) end
    local r, e = store.sync_where(W, { row("x", 1), row("x", 5), row("y", 9) })
    check("new rows are written, two of the same text too", is(r, 3, 0, 0, 0), show(r, e))
    r, e = store.sync_where(W, { row("x", 1), row("x", 5), row("y", 9) })
    check("the same again: nothing is written", is(r, 0, 0, 0, 3), show(r, e))
    r, e = store.sync_where(W, { row("x", 5), row("y", 9, { importance = 0.8 }), row("z", 1, { tags = { "u" } }) })
    check("one of the two goes, a changed line and importance are written, a new text is inserted", is(r, 1, 2, 1, 0), show(r, e))
    r = db.first("SELECT importance, metadata FROM lm_memories WHERE scope = ? AND title = 'y'", S)
    check("… importance as given", r.importance == 0.8 and r.metadata.line == 9, r.importance)
    local plan = {}
    r, e = H.on_sql(db, "run", "SET tags = j.tags", function(real, sql, ...)
        for _, p in ipairs(db.query("EXPLAIN QUERY PLAN " .. sql, ...)) do plan[#plan + 1] = p.detail end
        return real(sql, ...)
    end, store.sync_where, W, { row("x", 5, { tags = { "w" } }), row("y", 9, { importance = 0.8 }), row("z", 1, { tags = { "u" } }) })
    check("a changed tag is written", is(r, 0, 1, 0, 2), show(r, e))
    plan = table.concat(plan, " | ")
    check("… by the row's id, not by reading the scope", plan:find("lm_memories USING INTEGER PRIMARY KEY", 1, true), plan)
    r, e = store.sync_where(W, { row("x", 5, { tags = { "w" }, no_embed = true }), row("y", 9, { importance = 0.8 }),
        row("z", 1, { tags = { "u" } }) })
    check("a row now wanted without a vector is written anew", is(r, 1, 0, 1, 2)
        and H.count("SELECT count(*) FROM lm_memories WHERE scope = ? AND embedding IS NULL", S) == 1, show(r, e))

    -- A text the embedder has no vector for is stored without one: that is its row, not one to write each time.
    for _, why in ipairs({ "too_long", "no_vector" }) do
        local without = { row(why, 1) }
        H.with(embed, "embed", function() return nil, "no vector", false, why end, store.sync_where, W, without)
        r, e = store.sync_where(W, without)
        check("a row without a vector is kept: " .. why, is(r, 0, 0, 0, 1), show(r, e))
    end

    -- A secret in a text is stored redacted; the row is still found again.
    local secret = { row("key ghp_" .. ("a1B2"):rep(9), 1) }
    store.sync_where(W, secret)
    r, e = store.sync_where(W, secret)
    check("a redacted text is recognised", is(r, 0, 0, 0, 1), show(r, e))

    -- What the filter does not match is not its business.
    local other = assert(store.write({ scope = S, kind = "symbol", title = "other", body = "b", metadata = { path = "b" } }))
    store.sync_where(W, {})
    check("no rows wanted: the filter's go, another file's stay", H.count("SELECT count(*) FROM lm_memories WHERE scope = ?", S) == 1
        and store.get(other.id) ~= nil)
    check("a row of another scope is refused", store.sync_where(W, { row("x", 1, { scope = "repo:z" }) }) == nil)
    check("a filter without a scope is refused", store.sync_where({ kind = "symbol" }, {}) == nil)

    -- An id read, then deleted and given to another row while the new rows were embedded: case = what must not happen to
    -- that row, the rows wanted, the other row's scope, title and body.
    for _, case in ipairs({
        { "deleted", { row("new", 2) }, "repo:mine", "mine", "my own memory" },
        { "updated (scope)", { row("top", 7), row("new", 2) }, "repo:mine", "top", "body of top" },
        { "updated (title)", { row("top", 7), row("new", 2) }, S, "another", "body of top" },
        { "updated (body)", { row("top", 7), row("new", 2) }, S, "top", "another" },
    }) do
        store.sync_where(W, {})
        store.sync_where(W, { row("top", 1) })
        local id = db.value("SELECT max(id) FROM lm_memories")
        local swapped
        local real = embed.embed
        H.with(embed, "embed", function(...)
            if not swapped then
                swapped = true
                db.run("DELETE FROM lm_memories WHERE id = ?", id)
                assert(db.run("INSERT INTO lm_memories (id, scope, kind, title, body, metadata, created_at, updated_at) "
                    .. "VALUES (?, ?, 'fact', ?, ?, '{}', 1, 1)", id, case[3], case[4], case[5]))
            end
            return real(...)
        end, store.sync_where, W, case[2])
        local mine = store.get(id)
        check(("an id taken by another row meanwhile: that row is not %s"):format(case[1]), swapped and mine
            and mine.title == case[4] and next(mine.metadata) == nil, mine and mine.title)
        db.run("DELETE FROM lm_memories WHERE id = ?", id)
    end
    db.run("DELETE FROM lm_memories WHERE scope = ?", S)
end)

section("G", function()
    io.write("\n--- G. what is shown ---\n")
    project("g", { ["app/lib.lua"] = LIB })
    assert(index.ingest(root, { scope = SCOPE }))
    local found = assert(index.search("which files require lpeg", { scope = SCOPE, kind = "dependency" }))
    local text = index.format.results(found)
    check("an import is found by its words and shown as path:line  requires module",
        text:find("app/lib.lua:3  requires lpeg", 1, true) ~= nil, text)
    found = assert(index.search("who uses lpeg", { scope = SCOPE }))
    check("… among all kinds too", found[1] and found[1].kind == "dependency", found[1] and found[1].title)

    -- memo index update, on this database, which takes no symbol row.
    local home = H.project("sync-home")
    local env = H.memo_env(home, root) .. (" MEMO_SCOPE=repo:sync MEMO_EMBEDDER=hash MEMO_DB=%q"):format(os.getenv("MEMO_DB"))
    put("app/more.lua", "local M = {}\nfunction M.more() end\nreturn M\n")
    local out = H.with_trigger("no_symbols", "BEFORE INSERT ON lm_memories WHEN NEW.kind = 'symbol' BEGIN "
        .. "SELECT RAISE(ABORT, 'no symbols today'); END", H.memo_in, true, env, root, "index update")
    check("memo index update names the file that failed and why", out:find("errors=1", 1, true)
        and out:find("Errors:\n  app/more.lua: [^\n]*no symbols today"), out:sub(-600))
    os.execute(("rm -rf %q"):format(home))
end)

index.invalidate(SCOPE); index.invalidate("codeindex:fresh")
T.finish()
