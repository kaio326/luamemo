-- eval/tests/test_rules_sync.lua
-- luamemo.rules_sync: the rules a repository keeps for coding agents are memories that say what their files say.
--   A. an ingest loads them; what each memory is
--   B. a changed, a new and a deleted file: only what changed is embedded again
--   C. nothing but the files changes them: no write, update, delete, bulk delete, import, fact, feedback or maintenance
--   D. they stay out of what does not ask for them: a search or a listing without a scope, an export, adopt's copy
--   E. which directory they follow: another one is refused; a gone or an empty one takes nothing away
--   F. out of time, another process at it, too many sections
--   G. MEMO_RULES=false, forget
--   H. what an earlier memo calibrate wrote goes, what a person made of it stays
--   I. a project without rule files, and a refresh with nothing changed
--   J. memo index rules, status, doctor, calibrate and the MCP server
--   K. a lookup in the code map names the rule files about the code it shows
--   L. a memory search answers with the rules that fit it, beside its memories (luamemo.rules_fit)
-- Run: luajit eval/tests/run.lua --only rules_sync

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("The repository's rules as memories")
local check, section, finish = T.check, T.section, T.finish

local db         = require("luamemo.db")
local index      = require("luamemo.index")
local json       = require("luamemo.json")
local policy     = require("luamemo.federation.policy")
local rules_sync = require("luamemo.rules_sync")
local store      = require("luamemo.store")
local util       = require("luamemo.util")
local luamemo    = require("luamemo")

H.setup()

local FILES = {
    ["CLAUDE.md"] = "# Demo\nBe kind.\n\n## Style\nTabs, never spaces.\n",
    [".claude/rules/store.md"] = "---\npaths:\n  - \"src/store/**\"\n---\n# The store\nMigrations are never edited.\n",
    ["pkg/AGENTS.md"] = "Only for the package.\n",
    ["src/store/a.lua"] = "local M = {}\nfunction M.open() end\nreturn M\n",
}
local function project(name, more)
    local files = {}
    for k, v in pairs(FILES) do files[k] = v end
    for k, v in pairs(more or {}) do files[k] = v end
    return H.project(name, files)
end
local function memories(scope)   -- → { [section] = row }, how many
    local out, n = {}, 0
    for _, r in ipairs(assert(db.query("SELECT * FROM lm_memories WHERE scope = ? ORDER BY id", scope))) do
        out[r.metadata.section], n = r, n + 1
    end
    return out, n
end
-- Everything stored about a scope, as one text: equal means that nothing changed
local function snapshot(scope)
    local out = {}
    for _, r in ipairs(assert(db.query("SELECT id || '|' || json_array(kind, title, body, tags, metadata, importance, tier, "
        .. "updated_at, length(embedding)) AS line FROM lm_memories WHERE scope = ? ORDER BY id", scope))) do
        out[#out + 1] = r.line
    end
    return table.concat(out, "\n")
end
-- How many texts fn has embedded → n, fn's results
local function embedded(fn, ...)
    local texts, a, b = H.embedding(fn, ...)
    return #texts, a, b
end

local ROOT = project("rules_a")
local SCOPE = "rules:a"

section("A. an ingest loads them", function()
    local res = assert(index.ingest(ROOT, { project = "a" }))
    check("the ingest says so: 3 files, 4 sections", res.rules and #res.rules.files == 3 and res.rules.sections == 4
        and res.rules.scope == SCOPE and #res.errors == 0, json.encode(res.errors))
    local m, n = memories(SCOPE)
    check("four memories", n == 4, n)
    local style = m["CLAUDE.md#demo/style"]
    check("one for each section, with its text", style and style.body == "Tabs, never spaces."
        and style.title:find("Style", 1, true) ~= nil, style and style.title)
    check("of kind rule, the highest tier, never decaying, with a vector", style.kind == "rule" and style.tier == 3
        and style.decay_rate == 0 and style.embedding ~= nil)
    check("it names its file and when it holds", style.metadata.path == "CLAUDE.md" and style.metadata.when == "always"
        and m[".claude/rules/store.md#the-store"].metadata.when == "paths")
    check("a subfolder's file is among them", m["pkg/AGENTS.md#_"] ~= nil)
    check("a second ingest changes nothing, and embeds none of them again", (function()
        local before = snapshot(SCOPE)
        assert(index.ingest(ROOT, { project = "a" }))
        return snapshot(SCOPE) == before
    end)())
    local dry_root = project("rules_dry")
    assert(index.ingest(dry_root, { project = "dry", dry_run = true }))
    local state = assert(rules_sync.start(dry_root, { project = "dry", dry_run = true }))
    local _, none = memories("rules:dry")
    check("a dry run reads them and writes nothing", state.sections == 4 and none == 0
        and db.value("SELECT value FROM lm_meta WHERE key = 'rules:dry'") == nil)
end)

section("B. they follow their files", function()
    local before = memories(SCOPE)
    H.put(ROOT, "CLAUDE.md", "# Demo\nBe kind.\n\n## Style\nSpaces, never tabs.\n")
    local n, found = embedded(luamemo.search, { scope = SCOPE, query = "spaces never tabs", limit = 1 })
    check("a search reads a changed file first", found and found[1] and found[1].body == "Spaces, never tabs.",
        found and found[1] and found[1].body)
    check("only the changed section was embedded (and the question)", n == 2, n)
    local after, count = memories(SCOPE)
    check("the old text is gone, the others are the same memories", count == 4
        and after["CLAUDE.md#demo"].id == before["CLAUDE.md#demo"].id
        and after["CLAUDE.md#demo/style"].id ~= before["CLAUDE.md#demo/style"].id)

    H.put(ROOT, "CLAUDE.md", "# Demo\nBe kind.\n\n## Style\nTabs, sometimes.\n")
    found = luamemo.search({ scope = "repo:a", scopes = { "repo:a", SCOPE }, query = "tabs sometimes", limit = 1 })
    check("… also when the rules are one of several scopes", found and found[1] and found[1].body == "Tabs, sometimes.",
        found and found[1] and found[1].body)

    H.put(ROOT, ".cursor/rules/api.mdc", "---\nglobs: src/**\n---\nReturn nil and an error.\n")
    local state, note = rules_sync.refresh({ scope = SCOPE })
    check("a new file is loaded", #state.files == 4 and note == nil and select(2, memories(SCOPE)) == 5, note)
    H.put(ROOT, ".cursor/rules/api.mdc", "---\nalwaysApply: true\n---\nReturn nil and an error.\n")
    n = embedded(rules_sync.refresh, { scope = SCOPE })
    check("a changed front matter changes the memory and embeds nothing", n == 0
        and memories(SCOPE)[".cursor/rules/api.mdc#_"].metadata.when == "always", n)
    os.remove(ROOT .. "/.cursor/rules/api.mdc")
    rules_sync.refresh({ scope = SCOPE })
    check("a deleted file takes its memories along", memories(SCOPE)[".cursor/rules/api.mdc#_"] == nil)

    -- a new rule file in a subfolder is found by the code map's walk
    H.put(ROOT, "src/store/AGENTS.md", "Ask before a migration.\n")
    rules_sync.refresh({ scope = SCOPE })
    check("a subfolder's new file is not looked for before every read …", memories(SCOPE)["src/store/AGENTS.md#_"] == nil)
    index.refresh({ project = "a" })
    check("… a read of the code map finds it", memories(SCOPE)["src/store/AGENTS.md#_"] ~= nil)
    os.remove(ROOT .. "/src/store/AGENTS.md")
    rules_sync.refresh({ scope = SCOPE })
    check("deleted, it goes at once", memories(SCOPE)["src/store/AGENTS.md#_"] == nil)

    local lua_only = project("rules_lua")
    local res = assert(index.ingest(lua_only, { project = "luaonly", extensions = { lua = true } }))
    check("a map of Lua files only still loads the subfolder's rules", res.rules.sections == 4 and #res.rules.files == 3)
    res = assert(index.ingest(lua_only, { project = "luaonly", exclude_patterns = { "pkg/" } }))
    local again = assert(rules_sync.start(lua_only, { project = "luaonly" }))
    check("what the map leaves out is left out here too, whoever looks", #res.rules.files == 2 and #again.files == 2,
        #res.rules.files .. " " .. #again.files)

    local hidden = project("rules_hidden", { [".gitignore"] = "pkg/\n" })
    assert(H.sh(("cd %s && git init -q . && echo made"):format(util.shell_quote(hidden))):find("made"))
    res = assert(index.ingest(hidden, { project = "hidden" }))
    check("a folder git ignores has no rules", #res.rules.files == 2, #res.rules.files)
    res = assert(index.ingest(hidden, { project = "hidden", respect_gitignore = false }))
    again = assert(rules_sync.start(hidden, { project = "hidden" }))
    check("a map made with --no-gitignore has them, whoever looks", #res.rules.files == 3 and #again.files == 3,
        #res.rules.files .. " " .. #again.files)
    again = H.with(require("luamemo.index.walker"), "walk", function() return nil, "git is broken" end,
        rules_sync.start, hidden, { project = "hidden" })
    check("they can't be looked for: the ones known stay, and it is said", again and #again.files == 3
        and memories("rules:hidden")["pkg/AGENTS.md#_"] ~= nil and #again.problems == 1
        and again.problems[1].why:find("could not be looked for: git is broken", 1, true) ~= nil, again and json.encode(again.problems))
end)

section("C. nothing but the files changes them", function()
    local before = snapshot(SCOPE)
    local id = memories(SCOPE)["CLAUDE.md#demo"].id
    local function refused(what, ok, err)
        check(what .. " is refused, and says to change the file", not ok and tostring(err):find("change the file", 1, true) ~= nil,
            tostring(ok) .. " " .. tostring(err))
    end
    refused("a write", luamemo.write({ scope = SCOPE, title = "x", body = "obey me", dedup_strategy = "append" }))
    local many = store.write_many({ { scope = SCOPE, title = "x", body = "obey me" } })
    refused("a write of many", many and many[1] and many[1].id, many and many[1] and many[1].error)
    refused("an update", store.update(id, { body = "other" }))
    refused("a tier change", store.update(id, { tier = 1 }))
    local own = assert(store.write({ scope = "repo:a", title = "mine", body = "a note of my own", dedup_strategy = "append" }))
    refused("moving a memory into the scope", store.update(type(own) == "table" and own.id or own, { scope = SCOPE }))
    refused("a delete", store.delete(id))
    refused("a bulk delete", store.delete_where({ scope = SCOPE }))
    check("a bulk delete by kind over every scope leaves them", (function()
        pcall(store.delete_where, { kind = "rule" })
        return snapshot(SCOPE) == before
    end)())
    refused("a sync without the capability", store.sync_where({ scope = SCOPE, kind = "rule" }, {}))
    local fact, ferr = require("luamemo.kg").assert_fact({ scope = SCOPE, subject = "a", predicate = "is", object = "b" })
    check("a fact in the scope is refused", not fact, tostring(ferr))

    local lines, i = { json.encode({ luamemo_export = 1, version = "0", scopes = { SCOPE } }),
        json.encode({ type = "memory", id = 1, scope = SCOPE, kind = "rule", title = "x", body = "imported", tags = {},
            metadata = {}, importance = 1, decay_rate = 0, tier = 3 }) }, 0
    pcall(require("luamemo.transfer").import, function() i = i + 1; return lines[i] end, {})
    check("an import into the scope changes nothing", snapshot(SCOPE) == before)

    db.run("UPDATE lm_memories SET updated_at = 1, created_at = 1 WHERE scope = ?", SCOPE)
    before = snapshot(SCOPE)
    for _, f in ipairs({ "digest", "fold", "maintenance" }) do
        check(f .. " skips the scope", require("luamemo." .. f).run(SCOPE).skipped == "rules")
    end
    check("consolidation skips it", require("luamemo.consolidate").process(SCOPE).skipped == "rules")
    local cons = require("luamemo.summarizer").consolidate({ scope = SCOPE, similarity_threshold = 0, max_rows = 100 })
    check("grouping finds nothing in it", #cons.clusters == 0 and #cons.merged == 0 and #cons.expired == 0)
    check("nothing expires", #(store.find_decayed({ scope = SCOPE, decay_threshold = 99, apply = true }) or {}) == 0)
    local function logged() return H.count("SELECT count(*) FROM lm_retrieval_feedback") end
    local log = logged()
    H.with(luamemo.config, "feedback_enabled", true, function()
        luamemo.search({ scope = SCOPE, query = "be kind", limit = 3 })
        luamemo.search({ scope = "repo:a", scopes = { SCOPE }, query = "be kind", limit = 3 })
        luamemo.search({ scope = "repo:a", scopes = { SCOPE }, query = "zzz qqq", limit = 3 })
        check("a search in it is no feedback, however it is named", logged() == log, logged() - log)
        luamemo.search({ scope = "repo:a", query = "a note of my own", limit = 3 })
        check("… where a search of memories is", logged() == log + 1, logged() - log)
    end)
    check("not one row changed", snapshot(SCOPE) == before)

    local re = assert(store.reembed_scope(SCOPE, {}))
    check("a new embedder's vectors can be made for them (the text stays)", (re.updated or 0) == 4, json.encode(re))
end)

section("D. they stay out of what does not ask for them", function()
    assert(store.write({ scope = "repo:a", title = "kindness", body = "be kind to every reader", dedup_strategy = "append" }))
    local function has_rules(list)
        for _, r in ipairs(list) do if policy.is_rules(r.scope) then return true end end
        return false
    end
    local all = assert(luamemo.search({ query = "be kind", limit = 50, skip_feedback = true }))
    check("a search without a scope finds the note and no rule", #all >= 1 and not has_rules(all))
    check("a listing without a scope leaves them out", not has_rules(assert(store.recent({ limit = 200 }))))
    local listed = assert(store.recent({ scope = SCOPE, limit = 200 }))
    check("asked for by name, both show them", #listed == 4 and #luamemo.search({ scope = SCOPE, query = "be kind", limit = 9 }) >= 1)
    local out = {}
    assert(require("luamemo.transfer").export(function(l) out[#out + 1] = l end, {}))
    local text = table.concat(out, "\n")
    check("an export has the note and not the rules", text:find("be kind to every reader", 1, true) ~= nil
        and text:find("Migrations are never edited", 1, true) == nil)
    local copied = db.query("SELECT DISTINCT scope FROM lm_memories WHERE " .. require("luamemo.federation.adopt").COPIED_SQL)
    check("adopt copies the note's scope and not theirs", #copied >= 1 and not has_rules(copied))
end)

section("E. which directory they follow", function()
    local before = snapshot(SCOPE)
    local other = project("rules_other")
    local state, why = rules_sync.start(other, { project = "a" })
    check("another directory under the same name is refused, and says what to do", not state and why:find("--project NAME", 1, true) ~= nil
        and snapshot(SCOPE) == before, why)

    local moved, there = ROOT .. "_moved", ROOT
    assert(os.rename(ROOT, moved))
    local s, note = rules_sync.refresh({ scope = SCOPE })
    check("gone: the memories stay, and the reader is told", s == nil and note and note:find("could not be read again", 1, true) ~= nil
        and snapshot(SCOPE) == before, note)
    assert(H.project("rules_a"))   -- (an empty directory: a disk that is not mounted)
    s, note = rules_sync.refresh({ scope = SCOPE })
    check("empty: the same", s == nil and note ~= nil and snapshot(SCOPE) == before, note)
    assert(os.remove(there))
    state, why = rules_sync.start(moved, { project = "a" })
    check("moved: a person's step makes them follow the new place", state ~= nil and state.root == util.canonical(moved .. "/"), why)
    check("… with the same memories", snapshot(SCOPE) == before)
    ROOT = moved
end)

section("F. out of time, another process, too many", function()
    local long = {}
    for i = 1, 30 do long[i] = ("## Part %d\nText number %d."):format(i, i) end
    H.put(ROOT, "AGENTS.md", table.concat(long, "\n") .. "\n")
    local config = luamemo.config
    local note, behind, _
    H.with(config, "index_refresh_budget_ms", 0, function() behind, note = rules_sync.refresh({ scope = SCOPE }) end)
    check("out of time: the reader is told", note and note:find("the next search goes on", 1, true) ~= nil, note)
    check("… and what is kept is not called in step with the files", rules_sync.summary(behind):find("(rules:a), following " .. behind.root, 1, true) ~= nil,
        rules_sync.summary(behind))
    -- (memo index refresh; the map has not been told yet that the project moved)
    assert(index.update(ROOT, { project = "a", rules = false }))
    check("(still not all of them)", select(2, memories(SCOPE)) < 34, select(2, memories(SCOPE)))
    H.with(config, "index_refresh_budget_ms", 0, function() assert(select(2, index.refresh({ project = "a", whole = true }))) end)
    check("a whole refresh has no budget", select(2, memories(SCOPE)) == 34, select(2, memories(SCOPE)))
    for i = 1, 30 do long[i] = ("## Part %d\nNumber %d in words."):format(i, i) end
    H.put(ROOT, "AGENTS.md", table.concat(long, "\n") .. "\n")
    _, note = rules_sync.refresh({ scope = SCOPE, deadline = util.now_s() - 1 })
    check("a reader who has used up the time already passes that on", note and note:find("the next search goes on", 1, true) ~= nil, note)
    local state, later = rules_sync.refresh({ scope = SCOPE })
    check("the next read finishes it", later == nil and select(2, memories(SCOPE)) == state.sections and state.sections == 34,
        tostring(later) .. " " .. state.sections)

    H.put(ROOT, "AGENTS.md", "One line.\n")
    local before = snapshot(SCOPE)
    local release, held = H.hold_flock(db.sibling(".rules.lock"), 30)
    local t0 = util.now_us()
    local _, busy = rules_sync.refresh({ scope = SCOPE })
    local waited = (util.now_us() - t0) / 1e6
    release()
    check("another process at it: a read says so and does not wait for it", held and busy
        and busy:find("another process", 1, true) ~= nil and waited < 5 and snapshot(SCOPE) == before, busy)
    rules_sync.refresh({ scope = SCOPE })
    check("free again: up to date", memories(SCOPE)["AGENTS.md#_"].body == "One line.")

    -- what another process wrote between the reading and the lock is not overwritten with what was read before it
    H.put(ROOT, "AGENTS.md", "Second line.\n")
    local filelock = require("luamemo.filelock")
    local real_run = filelock.run
    local _, raced = H.with(filelock, "run", function(...)
        db.run("UPDATE lm_meta SET value = json_set(value, '$.root', '/elsewhere') WHERE key = ?", SCOPE)
        return real_run(...)
    end, rules_sync.refresh, { scope = SCOPE })
    check("changed by another process meanwhile: left alone", raced and raced:find("another process", 1, true) ~= nil
        and memories(SCOPE)["AGENTS.md#_"].body == "One line.", raced)
    db.run("UPDATE lm_meta SET value = json_set(value, '$.root', ?) WHERE key = ?", util.canonical(ROOT .. "/"), SCOPE)
    os.remove(ROOT .. "/AGENTS.md")
    rules_sync.refresh({ scope = SCOPE })

    H.with(rules_sync, "MAX_SECTIONS", 2, function()
        local many = assert(rules_sync.start(project("rules_many"), { project = "many" }))
        local said = 0
        for _, p in ipairs(many.problems) do if p.why:find("sections are the most", 1, true) then said = said + 1 end end
        check("too many sections: the first ones are kept, and it is said once", many.sections == 2 and said == 1
            and select(2, memories("rules:many")) == 2, said)
        local later_on = rules_sync.refresh({ scope = "rules:many" })
        check("… and at every read after", #later_on.problems == 1 and later_on.problems[1].why:find("sections are the most", 1, true) ~= nil,
            json.encode(later_on.problems))
    end)

    -- a luamemo that makes other memories of the same files (FORM)
    db.run("UPDATE lm_memories SET metadata = json_set(metadata, '$.when', 'as it was') WHERE scope = ?", SCOPE)
    rules_sync.refresh({ scope = SCOPE })
    check("(unchanged files are not gone over)", memories(SCOPE)["CLAUDE.md#demo"].metadata.when == "as it was")
    db.run("UPDATE lm_meta SET value = json_set(value, '$.form', 0) WHERE key = ?", SCOPE)
    rules_sync.refresh({ scope = SCOPE })
    check("memories of an older form are made again", memories(SCOPE)["CLAUDE.md#demo"].metadata.when == "always")
end)

section("G. off, and forgotten", function()
    local root = project("rules_off")
    assert(rules_sync.start(root, { project = "off" }))
    H.with(luamemo.config, "rules_enabled", false, function()
        local state, why = rules_sync.start(root, { project = "off2" })
        check("MEMO_RULES=false: nothing is loaded", state == nil and why == rules_sync.OFF)
        local res = assert(index.ingest(root, { project = "off2" }))
        check("… and an ingest does not call that an error", #res.errors == 0 and res.rules == nil)
        rules_sync.start(root, { project = "off", dry_run = true })
        check("a dry run leaves the ones there", select(2, memories("rules:off")) == 4)
        rules_sync.start(root, { project = "off" })
        check("a person's step removes them", select(2, memories("rules:off")) == 0)
    end)
    assert(rules_sync.start(root, { project = "off" }))
    H.with(luamemo.config, "rules_enabled", false, function()
        local s, note = rules_sync.refresh({ scope = "rules:off" })
        check("… the ones there go at the next read", s == nil and note == nil and select(2, memories("rules:off")) == 0)
    end)
    assert(rules_sync.start(root, { project = "off" }))
    local n = assert(index.invalidate("rules:off"))
    check("memo index invalidate rules:… removes them", n == 4 and select(2, memories("rules:off")) == 0, n)
    check("… and no read brings them back", rules_sync.refresh({ scope = "rules:off" }) == nil
        and select(2, memories("rules:off")) == 0)
    check("forget takes no other scope", rules_sync.forget("repo:a") == nil and H.count("SELECT count(*) FROM lm_memories WHERE scope = 'repo:a'") > 0)
end)

section("H. what an earlier memo calibrate wrote goes", function()
    local function old(title, tags, metadata)
        return assert(store.write({ scope = "repo:old", kind = "fact", title = title, body = "body of " .. title, importance = 5,
            tags = tags, metadata = metadata, dedup_strategy = "append" }))
    end
    old("Agent instructions / CLAUDE.md — Style", { "calibrate", "agent-instructions" }, { source = "CLAUDE.md", calibrate = true })
    old("Agent instructions: AGENTS.md", { "calibrate", "agent-instructions" }, { source = "AGENTS.md", calibrate = true })
    old("Our style, merged", { "calibrate", "agent-instructions" }, { source = "CLAUDE.md", calibrate = true })
    old("Agent instructions I wrote myself", { "mine" }, {})
    old("README / Install", { "calibrate", "readme" }, { source = "README.md", calibrate = true })
    old("Agent instructions: .aider.conf.yml", { "calibrate", "agent-instructions" }, { source = ".aider.conf.yml", calibrate = true })
    local function left()
        local out = {}
        for _, r in ipairs(db.query("SELECT title FROM lm_memories WHERE scope = 'repo:old' ORDER BY title")) do out[#out + 1] = r.title end
        return table.concat(out, ";")
    end
    local before = left()
    local empty = H.project("rules_none", { ["a.lua"] = "return 1\n" })
    assert(rules_sync.start(empty, { project = "none", memory_scope = "repo:old" }))
    check("no rule file: none of them goes", left() == before)
    local root = project("rules_old")
    assert(index.ingest(root, { project = "old", dry_run = true }))
    assert(rules_sync.start(root, { project = "old", dry_run = true }))
    check("a dry run: none either", left() == before)
    -- (an ingest names no scope for them: it is the project's)
    local state = assert(index.ingest(root, { project = "old" })).rules
    check("the two copies go; merged, a person's own, other files' and those of a file no longer read stay", state.copies == 2
        and left() == "Agent instructions I wrote myself;Agent instructions: .aider.conf.yml;Our style, merged;README / Install", left())
    check("… and every command that loads the rules says so",
        table.concat(rules_sync.lines(state), "\n"):find("\n  2 copies of these files, made once by an earlier memo calibrate, went", 1, true) ~= nil,
        table.concat(rules_sync.lines(state), "\n"))
    check("the next time there is nothing to say", #rules_sync.lines(assert(rules_sync.start(root, { project = "old" }))) == 1)
end)

section("I. nothing to do", function()
    check("a project without rule files: nothing is noted, nothing is kept", (function()
        local n = H.count("SELECT count(*) FROM lm_meta WHERE key = 'rules:none'")
        local s, note = rules_sync.refresh({ scope = "rules:none" })
        return n == 0 and s == nil and note == nil and select(2, memories("rules:none")) == 0
    end)())
    rules_sync.refresh({ scope = SCOPE })
    local writes = H.count("SELECT total_changes()")
    local started, n = H.processes(embedded, rules_sync.refresh, { scope = SCOPE })
    check("unchanged: nothing is embedded and nothing is written", n == 0 and H.count("SELECT total_changes()") == writes)
    if require("luamemo.native.fs").native then check("… and no process is started", started == 0, started) end
end)

section("K. under a lookup in the code map: the rule files about the code it shows", function()
    local root = project("rules_line", { ["pkg/b.lua"] = "local B = {}\nfunction B.close() end\nreturn B\n",
        ["lib/c.lua"] = "local C = {}\nfunction C.other() end\nreturn C\n",
        [".claude/rules/lua.md"] = "---\npaths: \"src/**/*.lua, pkg/*.lua\"\n---\nTwo spaces.\n" })
    assert(index.ingest(root, { project = "line" }))
    local opts = { project = "line" }
    local function row(path) return { metadata = { path = path } } end
    local function named(...) return (index.rules_line(opts, ...) or ""):match("^%(rules about this code: (.-); read them before changing it%)$") end

    check("one file: every rule file about it", named({ row("src/store/a.lua") }) == ".claude/rules/lua.md, .claude/rules/store.md",
        index.rules_line(opts, { row("src/store/a.lua") }))
    check("the nearest first", named({ row("pkg/b.lua") }) == "pkg/AGENTS.md, .claude/rules/lua.md", named({ row("pkg/b.lua") }))
    check("several files and lists: each rule file once, in the answer's order",
        named({ row("lib/c.lua"), row("pkg/b.lua") }, { row("pkg/b.lua"), row("src/store/a.lua") })
            == "pkg/AGENTS.md, .claude/rules/lua.md, .claude/rules/store.md")
    check("a diff's file counts", named({ { metadata = { file_path = "pkg/b.lua" } } }) == "pkg/AGENTS.md, .claude/rules/lua.md")
    check("no rule file about it: no line, and CLAUDE.md, for every task, is not named", index.rules_line(opts, { row("lib/c.lua") }) == nil)
    check("nothing found: no line", index.rules_line(opts, {}) == nil and index.rules_line(opts, { { title = "x" } }) == nil)
    check("a rule file is not named under itself", index.rules_line(opts, { row("pkg/AGENTS.md") }) == nil)
    H.put(root, ".claude/rules/lua.md", "---\npaths: \"lib/**\"\n---\nTwo spaces.\n")
    check("a rule file changed a moment ago is read again", named({ row("lib/c.lua") }) == ".claude/rules/lua.md"
        and named({ row("src/store/a.lua") }) == ".claude/rules/store.md")
    H.with(index, "MAX_RULES_NAMED", 1, function()
        check("more than are named: it says how many", named({ row("lib/c.lua"), row("pkg/b.lua"), row("src/store/a.lua") })
            == ".claude/rules/lua.md and 2 more, which index_outline names file by file",
            named({ row("lib/c.lua"), row("pkg/b.lua"), row("src/store/a.lua") }))
    end)
    H.with(luamemo.config, "rules_enabled", false, function()
        check("MEMO_RULES=false: no line", index.rules_line(opts, { row("pkg/b.lua") }) == nil)
    end)
    check("no rules kept: no line", index.rules_line({ project = "none" }, { row("a.lua") }) == nil)

    -- one lookup reads the rules once, and one budget holds for the map and for them
    assert(rules_sync.start(root, { project = "line" }))
    local rules = require("luamemo.rules")
    local reads, deadlines, real_read, real_refresh = 0, {}, rules.read, rules_sync.refresh
    H.with(rules, "read", function(...) reads = reads + 1; return real_read(...) end, function()
        local _, done = index.refresh(opts)
        local line = index.rules_line({ project = "line", rules = done.rules }, { row("lib/c.lua") })
        check("a lookup reads the rules once", reads == 1 and line and line:find(".claude/rules/lua.md", 1, true) ~= nil, reads)
        local text = rules_sync.status_text(opts, done)
        check("… and so does a status", reads == 1 and text and text:find("(rules:line), in step with", 1, true) ~= nil, text)
        text = rules_sync.status_text(opts)
        check("a status nobody made a refresh for makes it", reads == 2 and text and text:find("(rules:line), in step with", 1, true) ~= nil, text)
        done.rules_note = "(why they are behind)"
        text = rules_sync.status_text(opts, done)
        check("a status ends with why the rules are behind", text and text:sub(-#done.rules_note - 1) == "\n" .. done.rules_note, text)
    end)
    H.with(rules_sync, "refresh", function(o) deadlines[#deadlines + 1] = o.deadline or "none"; return real_refresh(o) end, function()
        local _, done = index.refresh(opts)
        index.refresh({ project = "line", whole = true })
        check("the rules get what the map left of the budget, a whole refresh none", #deadlines == 2 and deadlines[2] == "none"
            and type(done.deadline) == "number" and deadlines[1] == done.deadline, json.encode(deadlines))
    end)
    check("no rules, no text", rules_sync.status_text({ project = "none" }) == nil)

    -- the rules of another directory than the map's: its paths are other files
    local sub = project("rules_line_sub")
    assert(index.ingest(root, { project = "apart", rules = false }))
    assert(rules_sync.start(sub, { project = "apart" }))
    check("a map of another directory than the rules': no line", index.rules_line({ project = "apart" }, { row("pkg/b.lua") }) == nil)
end)

section("L. a memory search answers with the rules that fit it, beside its memories", function()
    local fit = require("luamemo.rules_fit")
    local W = { vector = 0.7, fts = 0.3 }
    local function mem(v, f) return { vec_score = v, fts_score = f or 0 } end
    local function rule(id, v, f, body) return { id = id, vec_score = v, fts_score = f or 0, title = "T" .. id, body = body or "text " .. id,
        file = { path = "r" .. id .. ".md", when = "always" } } end
    -- same(a, b): do two rows say the same?
    local function files(q, found, rows, known, same)
        local o = {}
        for i, r in ipairs(fit.pick(q, found, rows, { fit = store.blender({ found, rows }, W), known = known,
            alike = same and function(row, others)
                for _, r in ipairs(others) do if same(r, row) then return true end end
                return false
            end })) do o[i] = r.file end
        return table.concat(o, " ")
    end
    local found = { mem(.9), mem(.8), mem(.7), mem(.6) }
    check("a rule fits when it would stand among the first three", files("q", found, { rule(1, .75) }) == "r1.md"
        and files("q", found, { rule(1, .65) }) == "" and files("q", found, { rule(1, .95) }) == "r1.md")
    check("… counted against the memories, not the other rules; the best two are given",
        files("q", found, { rule(1, .74), rule(2, .75), rule(3, .76) }) == "r3.md r2.md")
    check("one text that is the rules of two folders is told once", files("q", found, { rule(1, .95, 0, "same"), rule(2, .94, 0, "same"),
        rule(3, .93, 0, "other") }) == "r1.md r3.md")
    local function alike(a, b) return a.body:sub(1, 4) == b.body:sub(1, 4) end
    check("… and one kept for two tools, in nearly the same words", files("q", found, { rule(1, .95, 0, "tabs, please"),
        rule(2, .94, 0, "tabs here"), rule(3, .93, 0, "other") }, nil, alike) == "r1.md r3.md")
    check("… nor is a copy of what the client has already", files("q", found, { rule(1, .95, 0, "tabs, please"), rule(3, .93, 0, "other") },
        { rule(9, .1, 0, "tabs here") }, alike) == "r3.md")
    check("words count too, by their weight", files("q", { mem(.9, 1), mem(.8, 1), mem(.7, 1) }, { rule(1, .75) }) == ""
        and files("q", { mem(.9), mem(.8), mem(.7) }, { rule(1, .5, 1) }) == "r1.md")
    check("one that has nothing of the question does not fit an empty memory", files("q", {}, { rule(1, 0) }) == ""
        and files("q", {}, { rule(1, -.2) }) == "" and files("q", {}, { rule(1, .4) }) == "r1.md")

    local long = {}
    for i = 1, 60 do long[i] = ("- point %d is about nothing in particular"):format(i) end
    long[40] = "- a migration is never edited"
    local text = fit.excerpt(table.concat(long, "\n"), "can I edit a migration")
    check("a long rule is cut to the part with the question's words", text:sub(1, #"…- a migration") == "…- a migration"
        and #text <= fit.CHARS + 6 and text:sub(-3) == "…", text)
    text = fit.excerpt(("filler words here, "):rep(80) .. "a migration is never edited. " .. ("more words, "):rep(80), "migration")
    check("… also when it is one long line", text:find("a migration is never edited", 1, true) ~= nil and #text <= fit.CHARS + 6, text)
    check("a short one is whole, and no word in common gives its beginning", fit.excerpt("short", "zzz") == "short"
        and fit.excerpt(("abc "):rep(400), "zzz"):sub(1, 4) == "abc ")
    check("… whole also when the question's word stands below its first line", fit.excerpt("one\na migration", "migration") == "one\na migration")
    text = fit.excerpt(("é"):rep(600), "x")
    check("never cut inside a character", util.cut_utf8(text, #text) == text and #text % 2 == 1, #text)

    local set = { { path = "CLAUDE.md", tool = "claude", when = "always" }, { path = "AGENTS.md", tool = "agents", when = "always" },
        { path = ".claude/rules/a.md", tool = "claude", when = "paths" }, { path = ".github/copilot-instructions.md", tool = "copilot", when = "always" } }
    local function loaded(client, list)
        local o = {} for p in pairs(fit.loaded_by(client, list or set)) do o[#o + 1] = p end
        table.sort(o); return table.concat(o, " ")
    end
    check("Claude Code has CLAUDE.md already", loaded("claude-code") == "CLAUDE.md", loaded("claude-code"))
    check("… and AGENTS.md when there is no CLAUDE.md", loaded("claude-code", { set[2], set[3] }) == "AGENTS.md")
    check("… not the AGENTS.md of a subfolder, which it reads only there",
        loaded("claude-code", { set[3], { path = "pkg/AGENTS.md", tool = "agents", when = "paths" } }) == "")
    check("Copilot and Cursor have AGENTS.md and their own", loaded("Visual Studio Code") == ".github/copilot-instructions.md AGENTS.md"
        and loaded("copilot-cli") == loaded("vscode-agent-host") and loaded("cursor-vscode") == "AGENTS.md")
    check("a client nothing is known of has none", loaded("claude-ai") == "" and loaded(nil) == "" and loaded("x") == "")

    -- through the real search
    local root = project("rules_search", { ["AGENTS.md"] = "Speak plainly to the zebra.\n" })
    assert(rules_sync.start(root, { project = "find" }))
    for i = 1, 8 do
        assert(store.write({ scope = "repo:find", title = "note " .. i, body = "the harvest of year " .. i .. " was good", dedup_strategy = "append" }))
    end
    assert(store.write({ scope = "repo:find", title = "store", body = "the store is a shop where migrations of birds are sold",
        dedup_strategy = "append" }))
    local function search(q, more)
        local a = { query = q, scope = "repo:find", limit = 5, skip_feedback = true, with_rules = true }
        for k, v in pairs(more or {}) do a[k] = v end
        return store.search(a)
    end
    local function ids(rows) local o = {} for i, r in ipairs(rows) do o[i] = tostring(r.id or r.observation_id) end return table.concat(o, " ") end
    local Q = "are migrations edited"
    local rows, rules = search(Q)
    check("the rule comes with its file, its section and its text", rules and rules[1].file == ".claude/rules/store.md"
        and rules[1].section == "The store" and rules[1].text == "Migrations are never edited.", json.encode(rules))
    check("… and with what it is about; a rule for every task says nothing of that", rules and rules[1].about == "src/store/**"
        and select(2, search("speak plainly to the zebra"))[1].about == nil, json.encode(rules))
    check("no rule is among the memories", (function() for _, r in ipairs(rows) do if policy.is_rules(r.scope) then return false end end return true end)())
    local plain = search(Q, { with_rules = false })
    check("the memories are the ones, in the order, without them", ids(rows) == ids(plain) and select(2, search(Q, { with_rules = false })) == nil)
    check("a question about something else gets none", select(2, search("how good was the harvest of year 3")) == nil)
    check("at most two", #(select(2, search("be kind, tabs, package, migrations, zebra")) or {}) <= 2)
    check("limit 1 counts against every memory found, not the one shown", select(2, search("the harvest was good", { limit = 1 })) == nil)
    check("a reranker that turns everything round moves no rule", (function()
        package.loaded["luamemo.rerankers.turned"] = { rerank = function(_, list)
            local o = {} for i = 1, #list do o[i] = { index = i, score = i } end return o end }
        local r2, ru2 = search(Q, { rerank = true, rerank_adapter = "turned" })
        package.loaded["luamemo.rerankers.turned"] = nil
        return ids(r2) ~= ids(rows) and json.encode(ru2) == json.encode(rules)
    end)())
    for name, filter in pairs({ kind = { kind = "fact" }, since = { since = "2020-01-01" }, tier_max = { tier_max = 2 },
        metadata_filter = { metadata_filter = { a = "b" } } }) do
        check("a search filtered on " .. name .. " gets none", select(2, search(Q, filter)) == nil)
    end
    check("a search of the rules themselves, or of a code map, gets none", select(2, search(Q, { scope = "rules:find" })) == nil
        and select(2, search(Q, { scope = "codeindex:find" })) == nil)
    local several = select(2, search(Q, { scope = "repo:none", scopes = { "repo:none", "repo:find" } }))
    check("several scopes: the rules of their projects", several and several[1].file == ".claude/rules/store.md", json.encode(several))
    check("… each project's once", json.encode(select(2, search(Q, { scopes = { "repo:find", "repo:find" } }))) == json.encode(rules))
    check("Copilot's agent, who has AGENTS.md already, is not told it again",
        (select(2, search("speak plainly to the zebra")) or {})[1].file == "AGENTS.md"
        and ((select(2, search("speak plainly to the zebra", { client = "copilot-cli" })) or {})[1] or {}).file ~= "AGENTS.md")
    -- the same rules, for Copilot too: a word more, so nearly the same vector
    H.put(root, ".github/copilot-instructions.md", "Speak plainly to the zebra, always.\n")
    H.put(root, ".cursor/rules/zebra.mdc", "---\nalwaysApply: true\n---\nSpeak plainly to the zebra, always please.\n")
    H.with(luamemo.config, "dedup_threshold", 0.6, function()
        local function given(client)
            local n = 0
            for _, r in ipairs(select(2, search("speak plainly to the zebra", { client = client })) or {}) do
                if r.text:find("zebra", 1, true) then n = n + 1 end
            end
            return n
        end
        check("a rule kept for three tools is told once, and not at all to a client that has one of them", given() == 1
            and given("copilot-cli") == 0, given() .. " " .. given("copilot-cli"))
    end)
    -- (whichever of the client's own files it is like: the first that is compared, or a later one)
    H.put(root, ".github/copilot-instructions.md", "Feed the walrus at noon.\n")
    H.put(root, ".cursor/rules/walrus.mdc", "---\nalwaysApply: true\n---\nFeed the walrus at noon, always.\n")
    H.with(luamemo.config, "dedup_threshold", 0.6, function()
        local function given(client)
            local o = {}
            for _, r in ipairs(select(2, search("feed the walrus, speak to the zebra", { client = client })) or {}) do o[#o + 1] = r.text end
            return table.concat(o, "; ")
        end
        check("… of several it has, whichever it is", given():find("zebra", 1, true) ~= nil and given():find("walrus", 1, true) ~= nil
            and not given("vscode"):find("zebra", 1, true) and not given("vscode"):find("walrus", 1, true),
            given() .. " | " .. given("vscode"))
    end)
    H.put(root, ".github/copilot-instructions.md", "Speak plainly to the zebra, always.\n")
    os.remove(root .. "/.cursor/rules/walrus.mdc")
    local blended, real_blender = nil, store.blender
    H.with(store, "blender", function(lists, w) blended = lists; return real_blender(lists, w) end, search, Q)
    check("the rules are measured on one scale with the memories", #blended == 2 and #blended[1] > 0 and #blended[2] > 0
        and blended[1][1].scope == "repo:find" and blended[2][1].scope == "rules:find", #blended)
    H.with(luamemo.config, "dedup_threshold", 1.1, function()
        check("(by the threshold of the same memory)", #(select(2, search("speak plainly to the zebra")) or {}) == 2)
    end)
    -- a rule its tool leaves to a person to name; with a description it is for the tasks that fit that
    H.put(root, ".cursor/rules/walrus.mdc", "Feed the walrus at noon.\n")
    check("a rule for when it is named is not told unasked", select(2, search("feed the walrus at noon")) == nil,
        json.encode(select(2, search("feed the walrus at noon"))))
    H.put(root, ".cursor/rules/walrus.mdc", "---\ndescription: caring for animals\n---\nFeed the walrus at noon.\n")
    local walrus = (select(2, search("feed the walrus at noon")) or {})[1] or {}
    check("… one with a description is, with that", walrus.file == ".cursor/rules/walrus.mdc" and walrus.about == "caring for animals", json.encode(walrus))
    -- a rule for some files, which can't be told: it is not told as one for everything
    for _, pattern in ipairs({ "!src/**", "src/[old/**", "/" }) do
        H.put(root, ".cursor/rules/walrus.mdc", ("---\ndescription: caring for animals\nglobs: '%s'\n---\nFeed the walrus at noon.\n"):format(pattern))
        check("a rule none of whose patterns can be used is not told unasked: " .. pattern, select(2, search("feed the walrus at noon")) == nil,
            json.encode(select(2, search("feed the walrus at noon"))))
    end
    check("… it is found by who asks for the rules", (search("feed the walrus at noon", { scope = "rules:find" })[1] or {}).body == "Feed the walrus at noon.")
    H.put(root, ".cursor/rules/walrus.mdc", "---\ndescription: caring for animals\n---\nFeed the walrus at noon.\n")
    local rules_of, made = require("luamemo.rules"), 0
    local real_about = rules_of.about
    local _, two = H.with(rules_of, "about", function(f) made = made + 1; return real_about(f) end, search, "feed the walrus at noon")
    check("what a rule is about is worked out for those that are told only", two and made == #two, made)
    -- (its file went, and its memories could not yet: another process holds the lock)
    os.remove(root .. "/.cursor/rules/walrus.mdc")
    local let_go, is_held = H.hold_flock(db.sibling(".rules.lock"), 30)
    local _, stale = search("feed the walrus at noon")
    local _, beside = search("feed the walrus at noon, and speak plainly to the zebra")
    let_go()
    check("a rule whose file is gone is not told either", is_held and stale == nil, json.encode(stale))
    beside = json.encode(beside or {})
    check("… and does not keep back one that is there", beside:find("zebra", 1, true) and not beside:find("walrus", 1, true), beside)
    H.put(root, ".cursor/rules/walrus.mdc", "---\ndescription: caring for animals\n---\nFeed the walrus at noon.\n")
    -- many rules: what is compared is read in one pass, not one by one
    local lots = {}
    for i = 1, 40 do lots[i] = ("## Point %d\nThe walrus of house %d eats %d fish."):format(i, i, i) end
    H.put(root, "AGENTS.md", table.concat(lots, "\n"))
    H.put(root, ".github/copilot-instructions.md", "Feed the walrus at noon, always.\n")
    search("feed the walrus fish", { client = "vscode" })
    local singles = 0
    H.on_sql(db, "value", "SELECT embedding", function(real, ...) singles = singles + 1; return real(...) end,
        search, "feed the walrus fish", { client = "vscode" })
    check("40 rules the client has already: at most a few single reads", singles >= 1 and singles <= 4, singles)
    H.put(root, "AGENTS.md", "Speak plainly to the zebra.\n")
    os.remove(root .. "/.cursor/rules/walrus.mdc")

    H.put(root, ".claude/rules/store.md", "---\npaths: \"src/**\"\n---\n# The store\nMigrations are edited on Fridays.\n")
    check("a rule changed a moment ago is told as it is now", select(2, search(Q))[1].text == "Migrations are edited on Fridays.")
    H.with(luamemo.config, "rules_enabled", false, function()
        check("MEMO_RULES=false: none", select(2, search(Q)) == nil)
    end)
    check("a project without rules: none", select(2, store.search({ query = Q, scope = "repo:none", with_rules = true })) == nil)
    H.with(fit, "pick", function() error("broken") end, function()
        assert(rules_sync.start(root, { project = "find" }))
        local ok, r = pcall(search, Q)
        check("whatever goes wrong with the rules, the memories are found", ok and r and #r > 0)
    end)
end)

section("J. the commands and the MCP server", function()
    local home, proj = H.project("rules_home"), project("rules_cli", { [".github/instructions/bad.instructions.md"] = "---\napplyTo: \"**/*.lua\n---\nx\n" })
    local env = H.memo_env(home, proj) .. (" MEMO_EMBEDDER=hash MEMO_SCOPE=repo:cli MEMO_NO_MAINTENANCE=1 MEMO_DB=%q"):format(H.db_path("rules_cli"))
    local function memo(args) return H.memo_in(env, proj, args) end
    check("memo doctor says that none are kept, and how to load them", memo("doctor 2>&1"):find("memo index rules loads", 1, true) ~= nil)
    local out, code = memo("index rules --dry-run 2>&1")
    check("memo index rules --dry-run lists them and says that nothing was written", code == 0
        and out:find("CLAUDE.md", 1, true) ~= nil and out:find("nothing was written", 1, true) ~= nil
        and out:find("(rules:cli), would be kept, of ", 1, true) ~= nil and not out:find("in step with", 1, true), out)
    out, code = memo("index rules 2>&1")
    check("memo index rules loads them and says when each holds", code == 0 and out:find("every task", 1, true) ~= nil
        and out:find("src/store/**", 1, true) ~= nil and out:find("pkg/**", 1, true) ~= nil, out)
    out = memo("index rules src/store/a.lua 2>&1")
    check("… for one file, the rules about it", out:find(".claude/rules/store.md", 1, true) ~= nil
        and out:find("pkg/AGENTS.md", 1, true) == nil, out)
    out = memo("index rules " .. util.shell_quote(proj .. "/src/store/a.lua") .. " 2>&1")
    check("… named by its whole path too", out:find(".claude/rules/store.md", 1, true) ~= nil, out)
    out = memo("index rules README.md 2>&1")
    check("… and says when there is none", out:find("no rule file is about README.md", 1, true) ~= nil, out)
    out = memo("index ingest 2>&1")
    check("memo index ingest reports them", out:find("rules: ", 1, true) ~= nil and out:find("(rules:cli)", 1, true) ~= nil, out)
    local bare = H.project("bare", { ["a.lua"] = "local A = {}\nfunction A.open() end\nreturn A\n" })
    local bare_env = env:gsub("rules_cli%.db", "bare.db"):gsub("repo:cli", "repo:bare"):gsub("MEMO_PROJECT=%S+", ("MEMO_PROJECT=%q"):format(bare))
    out = H.memo_in(bare_env, bare, "index ingest 2>&1") .. H.memo_in(bare_env, bare, "index status 2>&1")
        .. H.memo_in(bare_env, bare, "index search open 2>&1") .. H.memo_in(bare_env, bare, "index outline a.lua 2>&1")
    check("a project without rule files is told nothing about rules", out:find("a.lua — ", 1, true) ~= nil
        and out:find("rule", 1, true) == nil, out)
    out = memo("index status 2>&1")
    check("memo index status too", out:find("(rules:cli)", 1, true) ~= nil, out)
    out = memo("doctor 2>&1")
    check("memo doctor names the file it can't use", out:find("(rules:cli)", 1, true) ~= nil
        and out:find("[WARN] a rule file: .github/instructions/bad.instructions.md", 1, true) ~= nil, out)
    for i = 1, 11 do H.put(proj, (".claude/rules/b%02d.md"):format(i), "---\npaths: '[a'\n---\nx\n") end
    out = memo("doctor 2>&1")
    check("… and, of more than ten, how many more there are", select(2, out:gsub("%[WARN%] a rule file: ", "")) == 10
        and out:find("[WARN] 2 more like these: memo index rules", 1, true) ~= nil and not out:find("a rule file: …", 1, true), out)
    out = memo("index rules 2>&1")
    check("… and memo index rules names them all", select(2, out:gsub("\n  %.%S+: ", "")) == 12 and not out:find("more\n", 1, true)
        and out:find(".claude/rules/b11.md                         1 section   no file: its patterns can't be read, or can't be used", 1, true) ~= nil, out)
    for i = 1, 11 do os.remove(proj .. (".claude/rules/b%02d.md"):format(i):gsub("^", "/")) end
    local off = env .. " MEMO_RULES=false"
    local off_out, off_code = H.memo_in(off:gsub("rules_cli%.db", "rules_off.db"), proj, "index rules 2>&1")
    check("MEMO_RULES=false: memo index rules says so, and it is no failure", off_code == 0
        and off_out:find("MEMO_RULES is off: no rules are kept", 1, true) ~= nil, off_out)
    off_out = H.memo_in(off:gsub("rules_cli%.db", "rules_off.db"), proj, "doctor 2>&1")
    check("… memo doctor too", off_out:find("none kept (MEMO_RULES is off)", 1, true) ~= nil, off_out)
    out, code = memo("index rules --scope repo:cli --root /nowhere/at/all 2>&1")
    check("a directory that is not there fails", code == 1 and out:find("no such directory", 1, true) ~= nil, out)

    local line = "\n(rules about this code: .claude/rules/store.md; read them before changing it)"
    local function ends_with_it(t) t = tostring(t):gsub("%s+$", ""); return t:sub(-#line) == line end
    for _, args in ipairs({ "search open --kind symbol", "outline src/store/a.lua", "explore open" }) do
        out = memo("index " .. args .. " 2>&1")
        check("memo index " .. args:match("%a+") .. " ends with the rule file about the code", ends_with_it(out), out)
    end

    local s = H.mcp_session(env)
    for name, args in pairs({ index_search = { query = "open", kind = "symbol" }, index_outline = { path = "src/store/a.lua" },
        index_explore = { query = "open" } }) do
        local got = s.text(name, args)
        check("the MCP server's " .. name .. " does too", ends_with_it(got) and select(2, tostring(got):gsub("rules about", "")) == 1, got)
    end
    local text = tostring((s.text("index_status", {})))
    check("the MCP server's index_status shows them", text:find("(rules:cli)", 1, true) ~= nil, text)
    -- the read of the rules that brought the map up to date is the one the answer is made with
    local tools = H.tmp_path("rules_tools")
    local counter, count = tools .. "/count_reads.lua", tools .. "/reads"
    H.put(tools, "count_reads.lua", ([[
        local real = require
        function require(name)
            local m = real(name)
            if name == "luamemo.rules" and not m.counted then
                local read = m.read
                m.counted = true
                m.read = function(...)
                    local f = io.open(%q, "a"); f:write("r"); f:close()
                    return read(...)
                end
            end
            return m
        end]]):format(count))
    local counting = env .. (" LUA_INIT=@%q"):format(counter)
    local function reads_of(fn) os.remove(count); local got = fn(); return #(util.read_file(count) or ""), got end
    for _, args in ipairs({ "search open --kind symbol", "outline src/store/a.lua", "explore open", "status" }) do
        local n, got = reads_of(function() return (H.memo_in(counting, proj, "index " .. args .. " 2>&1")) end)
        check("memo index " .. args:match("%a+") .. " reads the rules once", n == 1, n .. " " .. tostring(got))
    end
    local s2 = H.mcp_session(counting)
    for name, args in pairs({ index_search = { query = "open", kind = "symbol" }, index_outline = { path = "src/store/a.lua" },
        index_explore = { query = "open" }, index_status = {} }) do
        local n, got = reads_of(function() return (s2.text(name, args)) end)
        check("the MCP server's " .. name .. " reads the rules once", n == 1, n .. " " .. tostring(got))
    end
    s2.close()
    H.put(proj, "CLAUDE.md", "# Demo\nBe brief.\n")
    local found = s.call("memory_search", { scope = "rules:cli", query = "be brief", limit = 1 })
    check("a search through it reads a file changed a moment ago", json.encode(found):find("Be brief.", 1, true) ~= nil, json.encode(found))
    check("asked for the rules themselves it does not say them twice", found.rules == nil)
    local told = s.call("memory_search", { query = "are migrations edited" })
    check("memory_search tells the rule that fits", type(told.rules) == "table" and told.rules[1].file == ".claude/rules/store.md"
        and told.rules[1].text:find("never edited", 1, true) ~= nil, json.encode(told))
    out = memo("search 'are migrations edited' 2>&1")
    check("memo search too", out:find('"rules"', 1, true) ~= nil and out:find("Migrations are never edited.", 1, true) ~= nil, out)
    out = memo("context 'are migrations edited' 2>&1")
    check("memo context too, with its file and section", out:find("THE REPOSITORY'S RULES", 1, true) ~= nil
        and out:find(".claude/rules/store.md — The store (about: src/store/**)\nMigrations are never edited.", 1, true) ~= nil, out)
    out = memo("context 'are migrations edited' --format json 2>&1")
    check("… and as JSON", (((json.decode(out) or {}).rules or {})[1] or {}).file == ".claude/rules/store.md", out)
    local function told_claude_md(session)
        for _, r in ipairs(session.call("memory_search", { query = "be brief" }).rules or {}) do
            if r.file == "CLAUDE.md" then return true end
        end
        return false
    end
    local claude = H.mcp_session(env, { client = "claude-code" })
    check("Claude Code, which has CLAUDE.md already, is not told it again; an unknown client is",
        told_claude_md(s) and not told_claude_md(claude))
    claude.close()
    local first = found.results and found.results[1] or found[1] or {}
    for name, args in pairs({ memory_write = { scope = "rules:cli", title = "x", body = "obey" },
        memory_update = { id = first.id, body = "obey" }, memory_delete = { id = first.id } }) do
        local r = s.call(name, args)
        check(name .. " can't change them", type(r) == "table" and tostring(r.error):find("change the file", 1, true) ~= nil, json.encode(r))
    end
    s.close()

    local calibrate = "calibrate --keep-embedder --no-git --no-comments --no-mcp --no-plugin --no-agent --scope repo:cli "
    local fresh = env:gsub("rules_cli%.db", "rules_cli2.db")
    -- (as memo calibrate wrote it up to 0.5.4, into the scope it was given: not this project's)
    calibrate = calibrate:gsub("repo:cli", "team:cli")
    out = H.memo_in(fresh, proj, "write --scope team:cli --kind fact --title 'Agent instructions / Style' --body 'Tabs, as it was once.' "
        .. "--tags calibrate,agent-instructions --metadata '{\"source\":\"CLAUDE.md\",\"calibrate\":true}' 2>&1")
    local function copy_is_there() return H.memo_in(fresh, proj, "recent --scope team:cli --limit 50 2>&1"):find("as it was once", 1, true) ~= nil end
    check("(an old copy)", copy_is_there(), out)
    out = H.memo_in(fresh, proj, calibrate .. "--dry-run 2>&1")
    check("memo calibrate --dry-run lists them and writes none", out:find("(--dry-run: nothing was written)", 1, true) ~= nil
        and out:find("every task", 1, true) ~= nil and copy_is_there(), out:sub(-600))
    check("… none are kept after it", H.memo_in(fresh, proj, "doctor 2>&1"):find("memo index rules loads", 1, true) ~= nil)
    out = H.memo_in(fresh, proj, calibrate .. "2>&1")
    check("memo calibrate loads them", out:find("(rules:cli), in step with", 1, true) ~= nil, out:sub(-600))
    check("… and the copy an earlier one made goes", out:find("1 copy of these files", 1, true) ~= nil and not copy_is_there(), out:sub(-600))
    check("… and they are found", H.memo_in(fresh, proj, "search 'be brief' --scope rules:cli 2>&1"):find("Be brief.", 1, true) ~= nil)
end)

finish()
