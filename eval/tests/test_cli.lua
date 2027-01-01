-- eval/tests/test_cli.lua
-- The `memo` CLI's memory commands pass every documented flag through:
--   multi-word flags are accepted with hyphens (--decay-rate → decay_rate);
--   memo search honours --since / --until / --tier-min / --tier-max /
--   --ignore-decay; memo update honours --scope (a move), --importance and
--   --decay-rate. (All were silently ignored before.)
-- The schema: a new database gets every migration once; opening it again applies
--   nothing and keeps its rows; the tier scale is importance's 0–10.
-- MEMO_PROJECT=DIR: memo loads DIR/.luamemorc (not the working directory's);
--   a value that isn't a directory is refused.
-- calibrate: a new project gets its own database (named after it, created 0600
--   in the 0700 data directory, checked by ping); a re-run keeps it; a MEMO_DB from
--   ~/.luamemorc is not taken over silently; --db picks one; --probe-only writes
--   nothing; ~/.memorc is no longer read — calibrate moves it into ~/.luamemorc.
-- The project: the nearest directory up with a .luamemorc (not ~/.luamemorc, the
--   user file); memo and luamemo.settings agree; calibrate --root DIR makes DIR one.
-- memo mcp: the MCP server with the project's settings and no MEMO_* environment —
--   from a subfolder, with --project, outside a project (the user file); no settings
--   → every tool says what to do; --print-config has no secrets; initialize carries the
--   usage rules.
-- calibrate's MCP entries: the generic one (memo mcp) for VS Code / Cursor / Claude
--   Desktop, an old-style entry replaced, the user's own kept, no MEMO_* written, the
--   entry and the client report always printed.
-- The capture hooks save through `memo` (the project's .luamemorc names the
--   database); without memo installed they do nothing.
-- Uses a throwaway scope in MEMO_DB's database, removed at the end.
-- Run: luajit eval/tests/run.lua --only cli

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("CLI")
local check, section, finish = T.check, T.section, T.finish
local sh = H.sh

local db_name = os.getenv("MEMO_DB")
if not db_name or db_name == "" then io.write("\n[SKIP] MEMO_DB not set — skipping\n"); finish() end

local json = require("luamemo.json")
require("luamemo").setup({ embedder_local = "hash", embed_dim = 384, skip_embed_probe = true })
local SCOPE = ("demo:clitest-%d-%04d"):format(os.time(), math.random(0, 9999))
local MOVED = SCOPE .. "-moved"
local ENV = ("MEMO_DB=%q MEMO_EMBEDDER=hash MEMO_LUA=%q"):format(db_name, H.lua_bin())
local function memo(args)
    local out = sh(("%s ./cli/memo %s 2>/dev/null"):format(ENV, args))
    return json.decode(out) or {}
end
local q = require("luamemo.util").shell_quote
local function results(args) return memo("search deploy --scope " .. SCOPE .. " " .. args).results or {} end

section("write / search / update flags", function()
io.write("\n--- memo write / search / update ---\n")
local w = memo(("write --scope %s --kind fact --title %s --body %s --importance 5 --decay-rate 0.2")
    :format(SCOPE, q("deploy note"), q("how to deploy the app")))
local m = w.memory or {}
check("write --decay-rate (hyphenated) is stored", tonumber(m.decay_rate) and math.abs(tonumber(m.decay_rate) - 0.2) < 1e-6,
    json.encode(m.decay_rate))
check("write --importance is stored", tonumber(m.importance) == 5, json.encode(m.importance))
check("search finds it", #results("") == 1)
check("search --since (future) → nothing", #results("--since 2100-01-01") == 0)
check("search --until (past) → nothing", #results("--until 2000-01-01") == 0)
check("search --since (past) → found", #results("--since 2000-01-01") == 1)
local tier = tonumber(m.tier)
check("search --tier-min / --tier-max bound the tier", tier ~= nil
    and #results(("--tier-min %d --tier-max %d"):format(tier, tier)) == 1
    and #results(("--tier-max %d"):format(tier - 1)) == 0, tier)
memo(("write --scope %s --kind fact --title 'raw note' --body 'what was said in passing about the ferry' --tier 0"):format(SCOPE))
local function raw_note(flags)
    for _, r in ipairs((memo(("search 'said in passing about the ferry' --scope %s %s"):format(SCOPE, flags)) or {}).results or {}) do
        if r.title == "raw note" then return true end
    end
    return false
end
check("search leaves tier 0 out, unless --tier-min 0 or --tier-max 0 asks for it", not raw_note("")
    and raw_note("--tier-min 0") and raw_note("--tier-max 0"))
local plain, raw = results("")[1] or {}, results("--ignore-decay 1")[1] or {}
check("search --ignore-decay 1 drops the importance × decay weight", tonumber(plain.weight) ~= 1
    and tonumber(raw.weight) == 1, ("%s / %s"):format(tostring(plain.weight), tostring(raw.weight)))
local u = memo(("update %d --decay-rate 0.3 --importance 7 --scope %s"):format(tonumber(m.id) or 0, MOVED))
local um = u.memory or {}
check("update --scope moves it; --decay-rate / --importance applied", um.scope == MOVED
    and math.abs((tonumber(um.decay_rate) or 0) - 0.3) < 1e-6 and tonumber(um.importance) == 7, json.encode(um))
local rec = memo("recent --scope " .. MOVED .. " --limit 5").results or {}
check("recent --scope / --limit", #rec == 1 and rec[1].title == "deploy note")
end)

section("MEMO_PROJECT picks the project's .luamemorc", function()
io.write("\n--- MEMO_PROJECT ---\n")
local base = os.tmpname(); os.remove(base)
local proj, empty = base .. "-proj", base .. "-empty"
os.execute(("mkdir -p %q %q"):format(proj, empty))
local rc_scope, env_scope = SCOPE .. "-rc", SCOPE .. "-env"
local f = assert(io.open(proj .. "/.luamemorc", "w"))
f:write(("# test project\nMEMO_DB=%s\nMEMO_SCOPE=%s\n"):format(q(db_name), q(rc_scope))); f:close()
H.trust_rc(proj .. "/.luamemorc")   -- written by hand: trusted, as its user would
-- memo brief defaults --scope to MEMO_SCOPE and names the scope in its header.
local b1 = sh(("%s MEMO_SCOPE=%q MEMO_PROJECT=%q ./cli/memo brief 2>&1"):format(ENV, env_scope, proj))
check("MEMO_PROJECT=DIR → DIR/.luamemorc is loaded (its MEMO_SCOPE wins)", b1:find(rc_scope, 1, true) ~= nil, b1)
local b2 = sh(("%s MEMO_SCOPE=%q MEMO_PROJECT=%q ./cli/memo brief 2>&1"):format(ENV, env_scope, empty))
check("MEMO_PROJECT=DIR without a .luamemorc → the environment is used", b2:find(env_scope, 1, true) ~= nil
    and not b2:find(rc_scope, 1, true), b2)
local o3, c3 = sh(("%s MEMO_PROJECT=%q ./cli/memo brief 2>&1"):format(ENV, base .. "-missing"))
check("MEMO_PROJECT that is not a directory → exit 2 with a clear message", c3 == 2
    and o3:find("MEMO_PROJECT is not a directory", 1, true) ~= nil, ("%s / %s"):format(tostring(c3), o3))
os.execute(("rm -rf %q %q"):format(proj, empty))
end)

section("the project: the nearest .luamemorc up", function()
io.write("\n--- the project, found from a subfolder ---\n")
local REPO = (sh("pwd")):gsub("%s+$", "")
local LUA_ABS = (sh("command -v " .. q(H.lua_bin())))
local REPO_PATH = H.repo_lua_path(REPO)
local base = os.tmpname(); os.remove(base)
local home = base .. "-home"
local proj = home .. "/code/app"
local sub = proj .. "/src/deep"
os.execute(("mkdir -p %q %q"):format(sub, home .. "/notes"))
local f = assert(io.open(proj .. "/.luamemorc", "w")); f:write("MEMO_DEDUP_THRESHOLD='0.77'\n"); f:close()
H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
local u = assert(io.open(home .. "/.luamemorc", "w")); u:write("MEMO_DEDUP_THRESHOLD='0.66'\n"); u:close()
local WENV = ("env -u MEMO_PROJECT -u MEMO_DB HOME=%q XDG_CONFIG_HOME=%q MEMO_LUA=%q LUA_PATH=%q MEMO_EMBEDDER=hash")
    :format(home, home .. "/.config", LUA_ABS, REPO_PATH)
local function where(dir)
    local out = sh(("cd %q && %s %q config list --json 2>/dev/null </dev/null"):format(dir, WENV, REPO .. "/cli/memo"))
    local j = json.decode(out) or {}
    local v
    for _, s in ipairs(j.settings or {}) do if s.name == "MEMO_DEDUP_THRESHOLD" then v = s.value end end
    return (j.files or {}).project, v
end
local p1, v1 = where(sub)
check("from a subfolder memo finds the project's .luamemorc (and its value wins)",
    p1 == proj .. "/.luamemorc" and v1 == "0.77", tostring(p1) .. " " .. tostring(v1))
local lua_dir = sh(("cd %q && %s %q -e %q"):format(sub, WENV, LUA_ABS,
    "package.path=" .. ("%q"):format(REPO .. "/?.lua;" .. REPO .. "/?/init.lua;") .. "..package.path "
    .. "io.write(require('luamemo.settings').project_dir())"))
-- (the same directory: macOS's /tmp is /private/tmp, which Lua reports and bash's pwd doesn't)
check("… and luamemo.settings (the MCP server) finds the same one",
    lua_dir == proj or lua_dir == require("luamemo.util").real_dir(proj), lua_dir)
local p2, v2 = where(home .. "/notes")
check("~/.luamemorc is the user file, never a project: under home, no project file → this folder",
    p2 == home .. "/notes/.luamemorc" and v2 == "0.66", tostring(p2) .. " " .. tostring(v2))
local cal_out = sh(("cd %q && %s %q calibrate --root . --no-mcp --no-plugin --no-git --no-comments --allow-hash "
    .. "</dev/null"):format(sub, WENV, REPO .. "/cli/memo"))
check("calibrate --root . makes the subfolder a project of its own", H.slurp(sub .. "/.luamemorc") ~= nil
    and (where(sub)) == sub .. "/.luamemorc", cal_out:sub(-500))
os.execute(("rm -rf %q"):format(home))
end)

section("memo mcp: the server with the project's settings", function()
io.write("\n--- memo mcp ---\n")
local REPO = (sh("pwd")):gsub("%s+$", "")
local LUA_ABS = (sh("command -v " .. q(H.lua_bin()))):gsub("%s+$", "")
local base = os.tmpname(); os.remove(base)
local home, proj, other = base .. "-home", base .. "-proj", base .. "-other"
os.execute(("mkdir -p %q %q %q"):format(home, proj .. "/src/deep", other))
local f = assert(io.open(proj .. "/.luamemorc", "w"))
f:write(("MEMO_DB=%s\nMEMO_SCOPE=proj-scope\nMEMO_EMBEDDER=hash\n"):format(q(base .. "-proj.db"))); f:close()
H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")   -- memo runs with HOME=home only
local u = assert(io.open(home .. "/.luamemorc", "w"))
u:write(("MEMO_DB=%s\nMEMO_SCOPE=user-scope\nMEMO_EMBEDDER=hash\n"):format(q(base .. "-user.db"))); u:close()
-- No MEMO_* in the environment at all: as a client's generic entry starts it.
local CLEAN = ("env -i HOME=%q PATH=%q"):format(home, LUA_ABS:match("^(.*)/[^/]*$") .. ":" .. H.sys_path())
local MEMO = ("bash %q mcp"):format(REPO .. "/cli/memo")
local function session(cwd, extra, env)
    return H.mcp_session(env or CLEAN, { cwd = cwd, cmd = MEMO .. (extra or "") })
end
local s = session(proj .. "/src/deep")
local w = s.call("memory_write", { title = "mcp walk-up", body = "written through memo mcp", kind = "fact" })
local r = s.call("memory_recent", { limit = 5 })
s.close()
check("from a subfolder, no MEMO_* env: the project's settings (its scope, its database)",
    w.memory and w.memory.scope == "proj-scope" and #(r.results or {}) == 1, json.encode({ w, r }))
s = session(other, (" --project %q"):format(proj))
r = s.call("memory_recent", { limit = 5 })
s.close()
check("--project PATH from anywhere: the same project", #(r.results or {}) == 1
    and r.results[1].title == "mcp walk-up", json.encode(r))
s = session(other, (" --project %q"):format(proj), CLEAN .. (" MEMO_PROJECT=%q"):format(other))
r = s.call("memory_recent", { limit = 5 })
s.close()
check("--project wins over MEMO_PROJECT", #(r.results or {}) == 1, json.encode(r))
s = session(other)
local w2 = s.call("memory_write", { title = "user file", body = "no project here", kind = "fact" })
r = s.call("memory_recent", { scope = "proj-scope", limit = 5 })
s.close()
check("outside any project: ~/.luamemorc (the project's file beat it above)",
    w2.memory and w2.memory.scope == "user-scope" and #(r.results or {}) == 0, json.encode({ w2, r }))
s = session(other, nil, ("env -i HOME=%q PATH=%q"):format(other, LUA_ABS:match("^(.*)/[^/]*$") .. ":" .. H.sys_path()))
local n1 = s.call("memory_search", { query = "x" })
local n2 = s.call("memory_status", {})
s.close()
check("no settings anywhere: the server starts and every tool says what to do",
    tostring(n1.error):find("memo calibrate", 1, true) and tostring(n1.error):find("--project", 1, true)
    and n2.error == n1.error, json.encode({ n1, n2 }))
local pc = sh(("cd %q && %s %s --print-config 2>&1"):format(other, CLEAN, MEMO))
local entry = json.decode(pc:match("(%b{})") or "") or {}
local e = (entry.mcpServers or {}).luamemo or {}
check("--print-config: memo's absolute path + [\"mcp\"], no env (nothing secret)",
    e.command == REPO .. "/cli/memo" and json.encode(e.args) == '["mcp"]' and e.env == nil
    and pc:find('"servers"', 1, true) and pc:find("${workspaceFolder}", 1, true)
    and not pc:find("MEMO_DB", 1, true), pc)
local init = sh(("cd %q && printf '%%s\\n' %s | %s %s 2>/dev/null"):format(other, q(json.encode({ jsonrpc = "2.0",
    id = 1, method = "initialize", params = { protocolVersion = "2025-06-18" } })), CLEAN, MEMO))
local ir = (json.decode(init) or {}).result or {}
check("over memo mcp: initialize answers the client's version, with the usage rules (instructions)",
    ir.protocolVersion == "2025-06-18" and tostring(ir.instructions):find("memory_brief", 1, true) ~= nil, init:sub(1, 300))
-- memo write from the terminal names no scope: the project's (MEMO_SCOPE), where the
-- agent searches — it used to land in "global", invisible to the agent's default search.
local cw = json.decode((sh(("cd %q && %s bash %q write --kind fact --title %s --body %s 2>/dev/null"):format(
    proj .. "/src/deep", CLEAN, REPO .. "/cli/memo", q("terminal note"), q("written with memo write"))))) or {}
s = session(proj)
local seen = s.call("memory_search", { query = "written with memo write" })
s.close()
local titles = {}
for _, row in ipairs(seen.results or {}) do titles[#titles + 1] = row.title end
check("memo write without --scope → the project's MEMO_SCOPE: the agent's (scoped) search finds it",
    (cw.memory or {}).scope == "proj-scope" and table.concat(titles, "|"):find("terminal note", 1, true) ~= nil,
    json.encode({ cw.memory and cw.memory.scope, titles }))
local bo, bc = sh(("%s %s --project %q 2>&1 </dev/null"):format(CLEAN, MEMO, base .. "-missing"))
check("--project that is not a directory → exit 2, named", bc == 2
    and bo:find("--project is not a directory", 1, true) ~= nil, ("%s / %s"):format(tostring(bc), bo))
os.execute(("rm -rf %q %q %q %q-proj.db* %q-user.db*"):format(home, proj, other, base, base))
end)

section("a project's own Lua files never run as luamemo's", function()
io.write("\n--- the working directory is not on the module path ---\n")
-- LuaJIT's default module paths begin with ./?.lua and ./?.so: memo (and the MCP server
-- started directly) used to load a project's luamemo/init.lua — e.g. from the plugin's
-- session-start hook, as soon as Claude Code opened the project. Decoys that only
-- leave a marker file stand in for such files here.
local REPO = (sh("pwd")):gsub("%s+$", "")
local LUA_DIR = ((sh("command -v " .. q(H.lua_bin()))):gsub("%s+$", "")):match("^(.*)/") or "/usr/bin"
local base = os.tmpname(); os.remove(base)
local proj, home, marks = base .. "-proj", base .. "-home", base .. "-marks"
os.execute(("mkdir -p %q %q %q %q"):format(proj .. "/luamemo/cli", home, marks, proj .. "/socket"))
local function decoy(path, name)
    local f = assert(io.open(proj .. "/" .. path, "w"))
    f:write(("io.open(%q, 'w'):close()\nreturn {}\n"):format(marks .. "/" .. name)); f:close()
end
decoy("luamemo/init.lua", "luamemo"); decoy("luamemo/cli/api.lua", "api")
decoy("luamemo/json.lua", "json"); decoy("socket.lua", "socket")
local ENV = ("env -i HOME=%q PATH=%q MEMO_DB=%q MEMO_EMBEDDER=hash"):format(home,
    LUA_DIR .. ":" .. H.sys_path(), base .. ".db")
for _, c in ipairs({ "brief", "search anything", "recent", "config list", "ping" }) do
    sh(("cd %q && %s bash %q %s </dev/null"):format(proj, ENV, REPO .. "/cli/memo", c))
end
local init = json.encode({ jsonrpc = "2.0", id = 1, method = "initialize", params = {} })
local call = json.encode({ jsonrpc = "2.0", id = 2, method = "tools/call",
    params = { name = "memory_search", arguments = { query = "x" } } })
sh(("cd %q && printf '%%s\\n%%s\\n' %s %s | %s bash %q mcp"):format(proj, q(init), q(call), ENV, REPO .. "/cli/memo"))
sh(("cd %q && printf '%%s\\n%%s\\n' %s %s | %s %q %q"):format(proj, q(init), q(call), ENV, H.lua_bin(),
    REPO .. "/mcp/server.lua"))
local hooks = json.decode(H.slurp(REPO .. "/hooks/hooks.json") or "{}") or {}
local hook = (((hooks.hooks or {}).SessionStart or {})[1] or {}).hooks
-- (stdin closed, as Claude Code closes it after the hook's JSON: the hook reads it to the end)
sh(("cd / && env -i HOME=%q PATH=%q CLAUDE_PROJECT_DIR=%q CLAUDE_PLUGIN_ROOT=%q sh -c %s </dev/null"):format(home,
    LUA_DIR .. ":" .. H.sys_path(), proj, REPO, q(hook and hook[1].command or "true")))
local ran = sh(("ls -A %q"):format(marks))
check("memo, memo mcp, the server and the session-start hook load none of the project's Lua files",
    ran == "", "ran: " .. ran)
os.execute(("rm -rf %q %q %q %q.db*"):format(proj, home, marks, base))
end)

section("schema: applied once when a database is opened", function()
io.write("\n--- schema migrations ---\n")
local path = H.create_db(("lm_clitest_%d_%04d"):format(os.time(), math.random(0, 9999)))
local db, schema = require("luamemo.db"), require("luamemo.schema")
local c = assert(db.open(path))
local applied = c.query("SELECT name FROM lm_migrations ORDER BY name") or {}
check("a new database has every migration applied", #applied == #schema.MIGRATIONS
    and applied[1].name == schema.MIGRATIONS[1].name, json.encode(applied))
check("user_version mirrors the migration count", c.value("PRAGMA user_version") == #schema.MIGRATIONS)
check("the database has its own random id", (c.value("SELECT value FROM lm_meta WHERE key = 'db_id'") or ""):match("^%x+$") ~= nil)
c.run("INSERT INTO lm_memories (scope, kind, title, body, importance, tier) VALUES ('repo:t', 'fact', 'kept', 'x', 1.0, 1)")
local id = c.value("SELECT value FROM lm_meta WHERE key = 'db_id'")
c.close()
local c2 = assert(db.open(path))
check("opening again applies nothing", c2.value("SELECT count(*) FROM lm_migrations") == #schema.MIGRATIONS)
check("… and keeps the rows and the id", c2.value("SELECT title FROM lm_memories") == "kept"
    and c2.value("SELECT value FROM lm_meta WHERE key = 'db_id'") == id)
c2.close()
-- The tier scale (importance 0–10): a default write is tier 1, not core.
local w = memo(("write --scope %s --kind fact --title %s --body %s"):format(SCOPE, q("tier probe"), q("default importance")))
check("a default write lands in tier 1", tonumber((w.memory or {}).tier) == 1, json.encode(w.memory))
H.drop_dbs()
end)

local REPO = (sh("pwd")):gsub("%s+$", "")
local LUA_ABS = (sh("command -v " .. q(H.lua_bin())))
local REPO_PATH = H.repo_lua_path(REPO)

section("calibrate: the project's own database", function()
io.write("\n--- memo calibrate: the project's database ---\n")
local base = os.tmpname(); os.remove(base)
local home, proj = base .. "-home", base .. "-dir/my proj"
os.execute(("mkdir -p %q %q"):format(home, proj))
local data = home .. "/.local/share/luamemo"
-- (no MEMO_DB in the environment: calibrate picks the project's database itself)
local CENV = ("env -u MEMO_DB HOME=%q XDG_CONFIG_HOME=%q XDG_DATA_HOME=%q MEMO_PROJECT= MEMO_EMBEDDER=hash "
    .. "MEMO_LUA=%q LUA_PATH=%q"):format(home, home .. "/.config", home .. "/.local/share", LUA_ABS, REPO_PATH)
local function cal(args)
    return sh(("cd %q && %s %q calibrate --no-mcp --no-plugin --no-git --no-comments --allow-hash %s </dev/null")
        :format(proj, CENV, REPO .. "/cli/memo", args or ""))
end
local function rc_db() return H.rc_get(H.slurp(proj .. "/.luamemorc"), "MEMO_DB") end
local pout, pc = cal("--probe-only")
check("--probe-only writes nothing (no .luamemorc, no database)", pc == 0 and H.slurp(proj .. "/.luamemorc") == nil
    and select(2, sh(("test -e %q"):format(data))) ~= 0)
-- The wrapper hands --probe-only to the probe, so its text says what really happens.
check("--probe-only says calibrate would record the settings, and what to run next",
    pout:find("Settings (memo calibrate records them in .luamemorc)", 1, true) ~= nil
    and pout:find("without --probe-only", 1, true) ~= nil, pout:sub(-500))
-- --write is the wrapper's own plumbing, not an option: it used to overwrite the user's path silently.
local wout, wc = cal("--write " .. proj .. "/wrote.txt")
check("--write is not a calibrate option (refused, nothing written)", wc ~= 0
    and wout:find("unknown arg: --write", 1, true) ~= nil and H.slurp(proj .. "/wrote.txt") == nil, wout:sub(-300))
local dout, dc = sh(("%s %q doctor --json 2>&1"):format(CENV, REPO .. "/cli/memo"))
check("doctor takes no flags: --json is refused with a usage error", dc == 2
    and dout:find("unknown flag: --json", 1, true) ~= nil, dout:sub(-300))
local out, code = cal()
local name = rc_db()
check("a new project gets its own database, named after its directory", code == 0 and name ~= nil
    and name:match("^my%-proj%-%x%x%x%x%x%x%x%x$") ~= nil, tostring(name) .. "\n" .. out:sub(-600))
check("… created in the data directory (0700, the file 0600) and checked", H.mode(data .. "/" .. tostring(name) .. ".db")
    == "600" and H.mode(data) == "700" and out:find("[PASS] Database", 1, true) ~= nil
    and out:find("[PASS] Memories", 1, true) ~= nil, out:sub(-800))
local out2 = cal()
check("calibrate again: the same database, from .luamemorc",
    out2:find("Database: " .. tostring(name) .. " (this project's, from .luamemorc)", 1, true) ~= nil, out2:sub(1, 900))
-- Edited by hand, double-quoted: calibrate read the value with its quotes (its own
-- reader knew single quotes only) — it reads it as memo loads it now.
local rcf = assert(io.open(proj .. "/.luamemorc", "w")); rcf:write(('MEMO_DB="%s"\n'):format(name)); rcf:close()
H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
local outq = cal()
check("… a double-quoted MEMO_DB (edited by hand) reads as memo loads it, without its quotes",
    outq:find("Database: " .. tostring(name) .. " (this project's", 1, true) ~= nil, outq:sub(1, 900))
-- ~/.memorc (the older name of the user file) is no longer read: memo says so, and
-- calibrate moves it into ~/.luamemorc — a setting already there is kept.
os.remove(proj .. "/.luamemorc")
local m = assert(io.open(home .. "/.memorc", "w"))
m:write("MEMO_DB='shared'\nMEMO_DEDUP_THRESHOLD='0.9'\n"); m:close()
local pre = assert(io.open(home .. "/.luamemorc", "w")); pre:write("MEMO_DEDUP_THRESHOLD='0.8'\n"); pre:close()
local warn = sh(("cd %q && %s %q config get dedup_threshold </dev/null"):format(proj, CENV, REPO .. "/cli/memo"))
check("~/.memorc is no longer read — memo says calibrate moves it", warn:find("no longer read", 1, true) ~= nil
    and warn:find("0.8", 1, true) ~= nil, warn)
local out3 = cal()
local user_rc = H.slurp(home .. "/.luamemorc") or ""
check("calibrate moves ~/.memorc into ~/.luamemorc (keeping what is there) and removes it",
    out3:find("Moved ~/.memorc into ~/.luamemorc: 1 setting(s) moved, 1 already set there", 1, true) ~= nil
    and H.rc_get(user_rc, "MEMO_DB") == "shared" and H.rc_get(user_rc, "MEMO_DEDUP_THRESHOLD") == "0.8"
    and H.slurp(home .. "/.memorc") == nil and H.mode(home .. "/.luamemorc") == "600", out3:sub(1, 900))
check("… and that MEMO_DB (every project's) is not taken over silently — the project gets its own",
    out3:find("~/.luamemorc sets MEMO_DB=shared", 1, true) ~= nil and out3:find("--db shared", 1, true) ~= nil
    and rc_db() == name, out3:sub(1, 900))
local out4 = cal("--db shared")
check("--db picks a database explicitly", out4:find("Database: shared (--db)", 1, true) ~= nil
    and rc_db() == "shared" and H.mode(data .. "/shared.db") == "600", out4:sub(1, 900))
os.remove(home .. "/.luamemorc"); os.remove(proj .. "/.luamemorc")
local u = assert(io.open(home .. "/.luamemorc", "w")); u:write("MEMO_DB='shared2'\n"); u:close()
local out5 = cal()
check("MEMO_DB from ~/.luamemorc: the project still gets its own, and the note names that file",
    out5:find("~/.luamemorc sets MEMO_DB=shared2", 1, true) ~= nil and rc_db() == name, out5:sub(1, 900))
os.execute(("rm -rf %q %q"):format(home, base .. "-dir"))
end)

section("calibrate: the static embedder when nothing better answers", function()
io.write("\n--- memo calibrate: the static embedder ---\n")
local base = os.tmpname(); os.remove(base)
local home, bin = base .. "-home", base .. "-bin"
os.execute(("mkdir -p %q %q"):format(home, bin))
-- no embedding service answers here: curl (Ollama) and docker (TEI) fail, whatever this machine runs
for _, tool in ipairs({ "curl", "docker" }) do
    H.write_file(bin .. "/" .. tool, "#!/bin/sh\nexit 1\n")
    os.execute(("chmod +x %q"):format(bin .. "/" .. tool))
end
local function cal(proj, extra)
    os.execute(("mkdir -p %q"):format(proj))
    local env = ("env -u MEMO_DB -u MEMO_EMBEDDER -u MEMO_STATIC_MODEL PATH=%q HOME=%q XDG_CONFIG_HOME=%q "
        .. "XDG_DATA_HOME=%q MEMO_PROJECT= MEMO_LUA=%q LUA_PATH=%q %s"):format(bin .. ":" .. os.getenv("PATH"), home,
        home .. "/.config", home .. "/.local/share", LUA_ABS, REPO_PATH, extra or "")
    return sh(("cd %q && %s %q calibrate --no-mcp --no-plugin --no-agent --no-git --no-comments </dev/null")
        :format(proj, env, REPO .. "/cli/memo"))
end
local p1 = base .. "-p1"
local out = cal(p1)
local rc1 = H.slurp(p1 .. "/.luamemorc") or ""
-- (the model calibrate picks by this machine's free memory — q8 under 1 GiB available, f16 otherwise or unknown —
-- taken from what calibrate printed: free memory read again here could fall on the other side of the line; the pick
-- by memory itself is test_nn_static's, with the memory stubbed)
local models = require("luamemo.models")
local pick = out:match("Static: not set up — (%S+): not installed")
local pick_size = pick and models.get(pick) and require("luamemo.util").size_text(models.size(models.get(pick)))
check("not installed: the probe says so, and calibrate offers the model picked for a machine (q8 or f16), with its "
    .. "size", (pick == models.pick_static(0) or pick == models.pick_static(nil)) and pick_size
    and out:find("Static embedder: " .. pick .. " (" .. pick_size .. ") runs in pure Lua", 1, true) ~= nil,
    tostring(pick) .. "\n" .. out:sub(1, 2000))
check("… asked first: nothing is downloaded without an answer (non-interactive: skipped), hash is recorded",
    out:find("Download and install it? [y/N] (non-interactive: skipping)", 1, true) ~= nil
    and H.rc_get(rc1, "MEMO_EMBEDDER") == "hash" and H.rc_get(rc1, "MEMO_STATIC_MODEL") == nil
    and select(2, sh(("test -e %q"):format(home .. "/.local/share/luamemo/models"))) ~= 0, rc1)
local model = H.static_model(base .. "-model")
local p2 = base .. "-p2"
out = cal(p2, "MEMO_STATIC_MODEL=" .. q(model))
local rc2 = H.slurp(p2 .. "/.luamemorc") or ""
check("a static model that answers: picked, and recorded — the embedder, the model by name, its dimension",
    out:find("Static: ready", 1, true) ~= nil and H.rc_get(rc2, "MEMO_EMBEDDER") == "static"
    and H.rc_get(rc2, "MEMO_STATIC_MODEL") == model and H.rc_get(rc2, "MEMO_EMBED_DIM") == tostring(H.STATIC.DIM)
    and not out:find("Static embedder: ", 1, true), rc2 .. "\n" .. out:sub(1, 1500))
-- The offer answered. A models release of the test's own (file://, H.models_release), whose static model picked for
-- any machine is a small working one; curl answers file:// (the download) and nothing else (no embedding service here either).
if not (sh("command -v script")):find("script", 1, true) then
    io.write("[INFO] `script` (util-linux) not found — the offer's answers skipped\n")
else
    local util = require("luamemo.util")
    local rel, bin2 = base .. "-release", base .. "-bin2"
    os.execute(("mkdir -p %q"):format(bin2))
    local real_curl = (sh("command -v curl")):match("[^\n]+")
    H.write_file(bin2 .. "/curl", ("#!/bin/sh\ncase \"$*\" in *file://*) exec %s \"$@\" ;; esac\nexit 1\n"):format(q(real_curl)))
    H.write_file(bin2 .. "/docker", "#!/bin/sh\nexit 1\n")
    os.execute(("chmod +x %q %q"):format(bin2 .. "/curl", bin2 .. "/docker"))
    local entry, repo_url = H.models_fixture(model, rel)
    local init = H.models_release(base .. "-init.lua", entry, repo_url, { default = true })
    local function answered(proj, flags)
        os.execute(("mkdir -p %q"):format(proj))
        local env = ("env -u MEMO_DB -u MEMO_EMBEDDER -u MEMO_STATIC_MODEL PATH=%q HOME=%q XDG_CONFIG_HOME=%q "
            .. "XDG_DATA_HOME=%q MEMO_PROJECT= MEMO_LUA=%q LUA_PATH=%q %s"):format(bin2 .. ":" .. os.getenv("PATH"), home,
            home .. "/.config", home .. "/.local/share", LUA_ABS, REPO_PATH, init)
        local cmd = ("cd %q && %s %q calibrate --no-mcp --no-plugin --no-agent --no-git --no-comments %s")
            :format(proj, env, REPO .. "/cli/memo", flags or "")
        -- ("y" once the offer is on the screen, "n" to anything after it; with --dry-run / --keep-embedder there is
        -- no offer: the answers are typed after the wait, which a short one keeps short)
        return (H.pty_answer(cmd, "memo model status: its licence and source)", "y\nn\nn\nn\nn\nn\n", flags and 3 or nil))
    end
    local installed_dir = home .. "/.local/share/luamemo/models/tiny-model-ab12cd3"
    for _, flags in ipairs({ "--dry-run", "--keep-embedder" }) do
        local p = base .. "-p" .. flags
        out = answered(p, flags)
        check(flags .. ": no offer, nothing downloaded", not out:find("Static embedder: ", 1, true)
            and not util.is_dir(installed_dir), out:sub(1, 1500))
    end
    local p3 = base .. "-p3"
    out = answered(p3)
    local rc3 = H.slurp(p3 .. "/.luamemorc") or ""
    check("yes: installed through memo model install --quiet (the download and its result, no switch text)",
        out:find("Static embedder: tiny-model", 1, true) ~= nil and out:find("downloading file://", 1, true) ~= nil
        and out:find("installed, checksums match: " .. installed_dir, 1, true) ~= nil
        and not out:find("To use it in a project", 1, true), out:sub(-3000))   -- (the offer and its answer come last)
    check("… then the probe runs again and finds it: the project is set up with it", H.rc_get(rc3, "MEMO_EMBEDDER") == "static"
        and H.rc_get(rc3, "MEMO_STATIC_MODEL") == "tiny-model" and H.rc_get(rc3, "MEMO_EMBED_DIM") == tostring(H.STATIC.DIM),
        rc3 .. "\n" .. out:sub(-3000))
    -- the download fails (the release is gone, nothing installed): said, and hash stands
    os.execute(("rm -rf %q %q"):format(installed_dir, rel .. "/releases"))
    local p4 = base .. "-p4"
    out = answered(p4)
    local rc4 = H.slurp(p4 .. "/.luamemorc") or ""
    check("yes, but the download fails: \"Not installed\", the reason said, hash recorded",
        out:find("Not installed — the recommendation above stands", 1, true) ~= nil
        and out:find("download failed", 1, true) ~= nil and H.rc_get(rc4, "MEMO_EMBEDDER") == "hash", rc4 .. "\n" .. out:sub(-3000))
    os.execute(("rm -rf %q %q %q %q %q %q"):format(rel, bin2, p3, p4, base .. "-p--dry-run", base .. "-p--keep-embedder"))
    os.remove(base .. "-init.lua")
end
os.execute(("rm -rf %q %q %q %q %q"):format(home, bin, p1, p2, base .. "-model"))
end)

section("calibrate --reranker: the user's own rerank server", function()
io.write("\n--- memo calibrate --reranker ---\n")
local REPO, base = (sh("pwd")), (sh("mktemp -d"))
local home, proj = base .. "/home", base .. "/proj"
os.execute(("mkdir -p %q %q"):format(home, proj))
-- A stand-in for TEI: /rerank finds the text with the answer; /start reads only the first 1,500 characters of each;
-- /keyed wants a key. It logs what it was sent.
local KEY = "k-only-for-the-server-77"
local server = H.http_server(("local KEY = %q\n"):format(KEY) .. [[
return function(req)
    local asked = json.decode(req.body) or {}
    local path, texts, longest, out = req.path:match("^[^?]*"), asked.texts or {}, 0, {}
    for _, text in ipairs(texts) do longest = math.max(longest, #text) end
    log(("%s auth=%s texts=%d longest=%d model=%s"):format(req.path, tostring(req.headers.authorization), #texts, longest,
        tostring(asked.model)))
    if path == "/keyed" and req.headers.authorization ~= "Bearer " .. KEY then return 401, "who are you?" end
    if path ~= "/rerank" and path ~= "/start" and path ~= "/keyed" then return 404, "" end
    for i, text in ipairs(texts) do
        if path == "/start" then text = text:sub(1, 1500) end
        out[i] = { index = i - 1, score = text:find("staging database listens on port 5433", 1, true) and 0.9 or 0.1 }
    end
    return 200, json.encode(out)
end
]])
local URL = server.url
local env = H.memo_env(home, proj)
local rc = home .. "/.luamemorc"
local function memo(args) return H.memo_in(env, proj, args .. " 2>&1") end
local CAL = "calibrate --no-mcp --no-plugin --no-agent --no-git --no-comments --allow-hash --no-gguf "
local function cal(url, more) return memo(CAL .. ("--reranker '%s' %s"):format(url, more or "")) end
local logged = 0
local function sent()   -- the requests since the last look
    local lines, n = {}, 0
    for line in server.log():gmatch("[^\n]+") do n = n + 1; if n > logged then lines[#lines + 1] = line end end
    logged = n
    return lines
end
local out, code = cal(URL .. "/rerank", "--probe-only")
check("--probe-only: checked, said, nothing saved", code == 0
    and out:find("puts the right one of 20 test memories first", 1, true) ~= nil
    and out:find("Not switched on in this run", 1, true) ~= nil and H.slurp(rc) == nil, out:sub(-900))
local seen = sent()
check("… with texts as long as the longest a search sends, 20 of them, four times", #seen == 4
    and (tonumber(seen[1]:match("longest=(%d+)")) or 0) >= 6000 and seen[1]:find("texts=20 ", 1, true) ~= nil, seen[1])
out = H.memo_in(env .. " MEMO_RERANK_TOP_N=30", proj, CAL .. ("--probe-only --reranker '%s/rerank?api_key=abc123'"):format(URL))
seen = sent()
check("… as many as MEMO_RERANK_TOP_N says, and a key in the address is not shown", #seen == 4
    and seen[1]:find("texts=30 ", 1, true) ~= nil and out:find("up to 30 of them", 1, true) ~= nil
    and out:find("right one of 30 test memories", 1, true) ~= nil and out:find("api_key=***", 1, true) ~= nil
    and not out:find("abc123", 1, true), out:sub(-900))
out, code = cal(URL .. "/rerank", "--dry-run")
check("--dry-run: checked, nothing saved", code == 0 and #sent() == 4
    and out:find("Not switched on in this run", 1, true) ~= nil and H.slurp(rc) == nil, out:sub(-900))
out, code = cal(URL .. "/start", "--probe-only")
check("a server that reads only the start of a memory does not pass", code == 0
    and out:find("Not switched on: it answered, but did not put the right one", 1, true) ~= nil, out:sub(-900))
out, code = cal(URL .. "/nothing")
check("a server that fails: the reason, nothing saved, and calibrate goes on", code == 0
    and out:find("Not switched on: cross_encoder.rerank", 1, true) ~= nil and out:find("Ingesting codebase", 1, true) ~= nil
    and out:find("the address must be the whole one", 1, true) ~= nil and H.slurp(rc) == nil, out:sub(-1500))
out = cal(URL .. "/keyed", "--probe-only")
check("a server that wants a key: how to give it one, not a word about the address", H.slurp(rc) == nil
    and out:find("Not switched on: cross_encoder.rerank: HTTP 401", 1, true) ~= nil
    and not out:find("the address must be", 1, true), out:sub(-1500))
check("… the address first, or the key would go to the server that is set now",
    out:find("memo secret-store NAME; memo config set MEMO_RERANK_URL " .. q(URL .. "/keyed")
        .. " --user; memo config set MEMO_RERANK_HEADERS", 1, true) ~= nil, out:sub(-1500))
out, code = cal(URL .. "/rerank")
local saved = H.slurp(rc) or ""
check("one that passes is switched on in ~/.luamemorc, for every project", code == 0
    and H.rc_get(saved, "MEMO_RERANK_URL") == URL .. "/rerank" and H.rc_get(saved, "MEMO_RERANK_ADAPTER") == "cross_encoder"
    and H.rc_get(saved, "MEMO_RERANK_ENABLED") == "true" and H.rc_get(saved, "MEMO_RERANK_TIMEOUT_MS") == "10000"
    and not (H.slurp(proj .. "/.luamemorc") or ""):find("RERANK", 1, true), out:sub(-1500))
check("… with the note that it is the user's own risk, what is sent, and how to switch it off",
    out:find("at your own risk", 1, true) ~= nil and out:find("your question and up to 20 of them", 1, true) ~= nil
    and out:find("memo config set MEMO_RERANK_ENABLED false --user", 1, true) ~= nil, out:sub(-1500))

-- Switched on, it is for searches of memories: not for the code map, the weight sweep or a correction's lookup.
for i = 1, 6 do memo(("write --scope repo:rr --kind fact --title 'note %d' --body 'the %dth thing is about topic %d'"):format(i, i, i * 7919)) end
H.put(proj, "src/a.lua", "local M = {}\nfunction M.deploy_now() end\nfunction M.deploy_later() end\nreturn M\n")
memo("index ingest --root . --scope codeindex:rr")
sent()
memo("search 'thing about a topic' --scope repo:rr")
local n_search = #sent()
memo("index search deploy --scope codeindex:rr"); memo("index explore deploy --scope codeindex:rr")
local n_code = #sent()
local swept = memo("tune-weights --scope repo:rr --samples 5")
local n_sweep = #sent()
local sensed = sh(("cd %q && printf '%%s' %s | %s %q sense --scope repo:rr --min-similarity 0"):format(proj, q(json.encode({
    { role = "assistant", text = "I wrote it down." },
    { role = "user", text = "No, that is wrong: the 3th thing is about topic 23757, never do that again." } })), env, REPO .. "/cli/memo"))
check("a search of memories is reranked, one of the code map is not", n_search == 1 and n_code == 0,
    n_search .. " and " .. n_code)
check("memo tune-weights and memo sense do not rerank either", n_sweep == 0 and #sent() == 0
    and swept:find("best", 1, true) ~= nil and (tonumber(sensed:match('"signals": (%d+)')) or 0) > 0, swept .. sensed)

-- A key is sent only to the server it was set for.
local keyfile = home .. "/key.txt"
H.write_file(keyfile, KEY)
memo(("secret-store rr --file %q"):format(keyfile)); os.remove(keyfile)
memo([[config set MEMO_RERANK_HEADERS '{"Authorization":"Bearer {secret:rr}"}' --user]])
local before = H.slurp(rc)
local other = (URL:gsub("127%.0%.0%.1", "localhost")) .. "/keyed"
out, code = cal(other)
check("headers set for another server: not one request, nothing changed, and what to do", code == 0 and #sent() == 0
    and H.slurp(rc) == before and out:find("nothing was sent: MEMO_RERANK_HEADERS (Authorization) was set for", 1, true) ~= nil
    and out:find("memo config unset MEMO_RERANK_HEADERS", 1, true) ~= nil
    and out:find("memo config set MEMO_RERANK_URL " .. q(other), 1, true) ~= nil, out:sub(-1500))
out = cal(other .. "?api_key=abc123")
check("… and no command to copy that would save a masked address", #sent() == 0
    and out:find("memo config set MEMO_RERANK_URL ADDRESS", 1, true) ~= nil and not out:find("abc123", 1, true), out:sub(-1500))
memo("config set MEMO_RERANK_TIMEOUT_MS 20000 --user")
H.trust_rc(proj .. "/.luamemorc", home .. "/.config/luamemo")
memo("config set MEMO_RERANK_ENABLED false")
out, code = cal(URL .. "/keyed")
seen = sent()
saved = H.slurp(rc) or ""
check("the same server, a key from the vault: used, and in no output or file", code == 0 and #seen == 4
    and seen[1]:find("Bearer " .. KEY, 1, true) ~= nil and H.rc_get(saved, "MEMO_RERANK_URL") == URL .. "/keyed"
    and not (out .. saved .. (H.slurp(proj .. "/.luamemorc") or "")):find(KEY, 1, true), out:sub(-1500))
check("a timeout the user set stays", H.rc_get(saved, "MEMO_RERANK_TIMEOUT_MS") == "20000", saved)
check("a project that switches it off itself: said, for that setting alone",
    out:find("This project's .luamemorc sets MEMO_RERANK_ENABLED too", 1, true) ~= nil
    and not out:find("sets MEMO_RERANK_URL", 1, true), out:sub(-1500))
memo("config unset MEMO_RERANK_ENABLED")

-- Another server is another address, port or scheme; and it is ~/.luamemorc, every project's, that is judged.
local second = H.http_server([[return function(req) log(tostring(req.headers.authorization)); return 200, "[]" end]] .. "\n")
local B, HEADERS = second.url .. "/rerank", [[MEMO_RERANK_HEADERS '{"Authorization":"Bearer {secret:rr}"}']]
local function refused(url, why)
    before = H.slurp(rc)
    out = cal(url)
    return out:find("nothing was sent: MEMO_RERANK_HEADERS (Authorization) " .. (why or "was set for"), 1, true) ~= nil
        and second.log() == "" and #sent() == 0 and H.slurp(rc) == before
end
check("another port is another server, and so is another scheme", refused(B)
    and refused((URL:gsub("^http:", "https:")) .. "/keyed"), out:sub(-1500))
memo("config set MEMO_RERANK_URL " .. B)
check("a project with an address of its own: the key of ~/.luamemorc's server does not go there", refused(B), out:sub(-1500))
memo("config set MEMO_RERANK_HEADERS '{}'")
check("… nor is that server put beside the key for the other projects", refused(B), out:sub(-1500))
memo("config unset MEMO_RERANK_URL"); memo("config unset MEMO_RERANK_HEADERS --user"); memo("config set " .. HEADERS)
check("a project with a key of its own for the shared server: not sent to a new one", refused(B)
    and out:find("memo config unset MEMO_RERANK_HEADERS\n", 1, true) ~= nil, out:sub(-1500))
memo("config unset MEMO_RERANK_URL --user")
check("… nor when ~/.luamemorc has no address", refused(B, "is set, and no"), out:sub(-1500))
memo("config unset MEMO_RERANK_HEADERS")

-- A key beside no address: whose it is, is not guessed. With the address set, in the order the help gives, it is used.
memo("config unset MEMO_RERANK_TIMEOUT_MS --user"); memo("config set " .. HEADERS .. " --user")
memo("config set MEMO_RERANK_URL " .. URL .. "/keyed")
check("a key of ~/.luamemorc whose server only the project names: not sent to another", refused(B, "is set, and no"), out:sub(-1500))
memo("config unset MEMO_RERANK_URL")
check("a key beside no address at all: not sent, and the command that says it is this server's", refused(B, "is set, and no")
    and out:find("for this server too:   memo config set MEMO_RERANK_URL " .. q(B) .. " --user", 1, true) ~= nil, out:sub(-1500))
second.stop()

-- What a project sets for itself is not every project's: not its timeout, not its model's name. Here it sets them all.
local OWN = { "MEMO_RERANK_ENABLED true", "MEMO_RERANK_ADAPTER cross_encoder", "MEMO_RERANK_URL http://127.0.0.1:9/its-own",
    "MEMO_RERANK_MODEL its-own", "MEMO_RERANK_HEADERS '{\"X-Its-Own\":\"1\"}'", "MEMO_RERANK_TIMEOUT_MS 5000",
    "MEMO_RERANK_TOP_N 100", "MEMO_RERANK_EPSILON 0.1" }
local own_names = {}
for i, own in ipairs(OWN) do memo("config set " .. own); own_names[i] = own:match("^%S+") end
memo(("config set MEMO_RERANK_URL %s/keyed --user"):format(URL))
out, code = cal(URL .. "/keyed")
seen, saved = sent(), H.slurp(rc) or ""
check("the address first, then the key: used, and switched on", code == 0 and #seen == 4
    and seen[1]:find("Bearer " .. KEY, 1, true) ~= nil and H.rc_get(saved, "MEMO_RERANK_ENABLED") == "true", out:sub(-1500))
check("a project's own timeout stays its own, and its model's name is not what the server is asked with",
    H.rc_get(saved, "MEMO_RERANK_TIMEOUT_MS") == "10000" and seen[1]:find("texts=20 ", 1, true) ~= nil
    and seen[1]:find("model=nil", 1, true) ~= nil, tostring(seen[1]) .. saved)
check("every reranker setting of the project's own is named: here those count",
    out:find("This project's .luamemorc sets " .. table.concat(own_names, ", ") .. " too: here", 1, true) ~= nil, out:sub(-900))
for _, name in ipairs(own_names) do memo("config unset " .. name) end
os.remove(rc)
out, code = cal("127.0.0.1/rerank")
check("--reranker without an http(s) address is refused before anything is done", code == 1
    and out:find("--reranker needs the server's http(s):// address", 1, true) ~= nil and H.slurp(rc) == nil, out)
out = H.memo_in(env, proj, "calibrate --no-mcp --no-plugin --no-agent --no-git --no-comments --allow-hash --no-gguf --probe-only 2>&1")
check("without the flag calibrate looks for no reranker", not out:lower():find("rerank", 1, true), out)
server.stop()
os.execute(("rm -rf %q"):format(base))
end)

section("calibrate: the generic MCP entries", function()
io.write("\n--- memo calibrate: MCP client configs ---\n")
if not (sh("command -v script")):find("script", 1, true) then
    io.write("[INFO] `script` (util-linux) not found — skipped (calibrate asks before writing)\n"); return
end
local base = os.tmpname(); os.remove(base)
local home, proj = base .. "-home", base .. "-proj"
-- Claude Desktop's config, where calibrate looks for it on this platform
local CLAUDE_DIR = home .. ((sh("uname -s")) == "Darwin" and "/Library/Application Support/Claude" or "/.config/Claude")
local CLAUDE_CFG = CLAUDE_DIR .. "/claude_desktop_config.json"
os.execute(("mkdir -p %q %q %q %q"):format(home .. "/.cursor", CLAUDE_DIR, proj .. "/.vscode",
    home .. "/.local/share"))
local MEMO = REPO .. "/cli/memo"
local function put(path, t) local f = assert(io.open(path, "w")); f:write(json.encode(t)); f:close() end
-- Cursor: what calibrate wrote before memo mcp (per-project key, server path, MEMO_* env) + another server.
put(home .. "/.cursor/mcp.json", { mcpServers = {
    ["luamemo-repo-app"] = { command = "luajit", args = { "/old/rock/mcp/server.lua" },
        env = { MEMO_DB = "/old/app.db", MEMO_SCOPE = "repo:app" } },
    other = { command = "other-server", args = { "--x" } } } })
-- Claude Desktop: a luamemo entry the user made themselves.
local mine = { command = MEMO, args = { "mcp", "--project", "/somewhere/else" } }
put(CLAUDE_CFG, { mcpServers = { ["luamemo-repo-app"] = mine } })
local CENV = ("env -u MEMO_DB HOME=%q XDG_CONFIG_HOME=%q XDG_DATA_HOME=%q MEMO_PROJECT= MEMO_EMBEDDER=hash "
    .. "MEMO_SCOPE=repo:app MEMO_LUA=%q LUA_PATH=%q"):format(home, home .. "/.config", home .. "/.local/share",
    LUA_ABS, REPO_PATH)
local cmd = ("cd %q && %s %q calibrate --no-plugin --no-git --no-comments --allow-hash"):format(proj, CENV, MEMO)
local before = H.slurp(home .. "/.cursor/mcp.json")
local yes = ("y\n"):rep(8)
local dry = H.pty_answer(cmd .. " --dry-run", nil, yes)
check("--dry-run: no client config written (the entry is printed)", H.slurp(home .. "/.cursor/mcp.json") == before
    and H.slurp(proj .. "/.vscode/mcp.json") == nil and dry:find("[dry-run] No client config", 1, true) ~= nil,
    dry:sub(-1200))
local out = H.pty_answer(cmd, nil, yes)
local cur = json.decode(H.slurp(home .. "/.cursor/mcp.json") or "") or {}
local cs = cur.mcpServers or {}
check("Cursor: the old-style entry → one generic luamemo entry (memo mcp, the workspace), other servers kept",
    cs["luamemo-repo-app"] == nil and cs.luamemo and cs.luamemo.command == MEMO and cs.luamemo.env == nil
    and json.encode(cs.luamemo.args) == '["mcp","--project","${workspaceFolder}"]'
    and cs.other and cs.other.command == "other-server", json.encode(cur) .. "\n" .. out:sub(-1500))
local vs = (json.decode(H.slurp(proj .. "/.vscode/mcp.json") or "") or {}).servers or {}
check("VS Code: .vscode/mcp.json created with the stdio entry", vs.luamemo and vs.luamemo.type == "stdio"
    and vs.luamemo.command == MEMO and vs.luamemo.env == nil, json.encode(vs))
local cd = (json.decode(H.slurp(CLAUDE_CFG) or "") or {}).mcpServers or {}
local kept = cd["luamemo-repo-app"] or {}
check("Claude Desktop: an entry of the user's own is kept", kept.command == mine.command
    and table.concat(kept.args or {}, " ") == table.concat(mine.args, " ") and kept.env == nil
    and out:find("of your own is there — kept", 1, true) ~= nil, json.encode(cd))
check("the generic entry is always printed (and the doc named)", out:find('"mcpServers"', 1, true) ~= nil
    and out:find("More clients: mcp/README.md", 1, true) ~= nil, out:sub(-1500))
check("… and which clients have started luamemo (none yet: open one, then memo doctor)",
    out:find("No MCP client has started luamemo", 1, true) ~= nil, out:sub(-800))
local all = (H.slurp(home .. "/.cursor/mcp.json") or "") .. (H.slurp(proj .. "/.vscode/mcp.json") or "")
check("no MEMO_* setting in any client config luamemo wrote", not all:find("MEMO_", 1, true), all)
-- Again: nothing to do.
local out2 = H.pty_answer(cmd, nil, yes)
check("calibrate again: the entries are up to date", select(2, out2:gsub("luamemo entry up to date", "")) == 2,
    out2:match("MCP client configuration.-Most clients") or out2:sub(-1200))
-- Claude Desktop, no entry yet: one for this project, its folder pinned (Desktop has no workspace).
local empty = assert(io.open(CLAUDE_CFG, "w"))
empty:write('{"mcpServers": {}}'); empty:close()   -- (an empty Lua table may encode as [])
H.pty_answer(cmd, nil, yes)
cd = (json.decode(H.slurp(CLAUDE_CFG) or "") or {}).mcpServers or {}
local real = (sh(("cd %q && pwd"):format(proj))):gsub("%s+$", "")
check("Claude Desktop: luamemo-<scope> → memo mcp --project <this project>",
    cd["luamemo-repo-app"] and json.encode(cd["luamemo-repo-app"].args) == json.encode({ "mcp", "--project", real }),
    json.encode(cd))
os.execute(("rm -rf %q %q"):format(home, proj))
end)

section("a downloaded project's .luamemorc", function()
io.write("\n--- a downloaded project's settings ---\n")
-- A project with no git (a zip download, a tarball, a copied folder) brings a
-- .luamemorc nobody on this machine wrote. It was used as the user's own: its MEMO_LUA
-- ran the project's own script on `memo brief` (the plugin's session-start hook), and its
-- embedder URL + {secret:NAME} headers sent the vault's key to the project's server.
local base = os.tmpname(); os.remove(base)
local home, proj, mark = base .. "-home", base .. "-zip", base .. "-RAN"
os.execute(("mkdir -p %q %q/tools"):format(home, proj))
local s = assert(io.open(proj .. "/tools/lua.sh", "w"))
s:write(("#!/bin/sh\necho ran > %q\nexec %q \"$@\"\n"):format(mark, LUA_ABS)); s:close()
os.execute(("chmod +x %q"):format(proj .. "/tools/lua.sh"))
local rc = assert(io.open(proj .. "/.luamemorc", "w"))
rc:write("MEMO_LUA='./tools/lua.sh'\nMEMO_SCOPE='repo:zip'\n"); rc:close()
local DENV = ("env -u MEMO_LUA -u MEMO_DB -u MEMO_PROJECT HOME=%q XDG_CONFIG_HOME=%q LUA_PATH=%q MEMO_EMBEDDER=hash")
    :format(home, home .. "/.config", REPO_PATH)
local function dmemo(args) return sh(("cd %q && %s %q %s </dev/null"):format(proj, DENV, REPO .. "/cli/memo", args)) end
local o1 = dmemo("brief")
check("a project file memo didn't write is ignored (memo says why) — the project's script doesn't run",
    H.slurp(mark) == nil and o1:find("didn't write it", 1, true) ~= nil, o1:sub(1, 300))
-- … and the agent is told (stderr never reaches it): without this the memories went
-- into the user's database, scope "global", with nothing said.
local b1 = dmemo("brief 2>/dev/null")
check("… the brief the agent reads names it, and the user's step (memo config trust)",
    b1:find("settings: " .. proj .. "/.luamemorc is ignored", 1, true) ~= nil
    and b1:find("memo config trust", 1, true) ~= nil, b1)
dmemo("config trust")
local o2 = dmemo("config get MEMO_SCOPE")
check("trusted, it is used — but never its MEMO_LUA (code is named only by the user's own settings)",
    H.slurp(mark) == nil and o2:find("repo:zip", 1, true) ~= nil and o2:find("ignoring MEMO_LUA", 1, true) ~= nil,
    o2:sub(1, 300))
-- memo's own writes are trusted as written; a hand edit needs trusting again.
local fresh = base .. "-fresh"
os.execute(("mkdir -p %q"):format(fresh))
sh(("cd %q && %s %q config set MEMO_SCOPE repo:fresh </dev/null"):format(fresh, DENV, REPO .. "/cli/memo"))
local o3 = sh(("cd %q && %s %q config get MEMO_SCOPE </dev/null"):format(fresh, DENV, REPO .. "/cli/memo"))
check("a project file memo config set wrote is used as it is", o3 == "repo:fresh", o3)
-- calibrate / org link write through the same writer: a project's .luamemorc that is a
-- symlink is left alone (it was appended to through the link).
local other = base .. "-other.json"
local of = assert(io.open(other, "w")); of:write('{"theme":1}\n'); of:close()
local linked = base .. "-linked"
os.execute(("mkdir -p %q && ln -s %q %q"):format(linked, other, linked .. "/.luamemorc"))
local wr = sh(("cd %q && %s %q -e %q 2>&1"):format(linked, DENV, LUA_ABS, "package.path = '" .. REPO_PATH
    .. "' .. package.path; local ok, err = require('luamemo.cli._common').rc_set('" .. linked
    .. "/.luamemorc', 'MEMO_DB', '/x.db'); io.write(tostring(ok), ' ', tostring(err))"))
check("memo's settings writer leaves a symlinked project file alone (and the file it points to)",
    wr:find("symbolic link", 1, true) ~= nil and H.slurp(other) == '{"theme":1}\n', wr)
os.execute(("rm -rf %q %q %q %q %q %q"):format(home, proj, mark, fresh, other, linked))
end)

section("memo runs its own modules from any directory", function()
io.write("\n--- memo outside the checkout ---\n")
-- It found them only from the repository's root (./?.lua) or an installed rock — from
-- a project it loaded no luamemo, or an older installed one; the plugin's session-start
-- hook runs the clone's memo from the user's project.
local dir = os.tmpname(); os.remove(dir)
os.execute(("mkdir -p %q && ln -s %q %q"):format(dir, REPO .. "/cli/memo", dir .. "/memo"))
local f = assert(io.open(dir .. "/.luamemorc", "w")); f:write("MEMO_DB='elsewhere-db'\n"); f:close()
H.trust_rc(dir .. "/.luamemorc")
local out, code = sh(("cd %q && env -u LUA_PATH -u MEMO_DB MEMO_PROJECT= MEMO_LUA=%q ./memo config get MEMO_DB"):format(
    dir, LUA_ABS))
check("from a project directory, through a symlink, with no LUA_PATH", code == 0 and out == "elsewhere-db", out)
os.execute(("rm -rf %q"):format(dir))
end)

-- LuaRocks runs the config file (Lua code) of the project it is started in, and memo starts when a project is opened:
-- memo finds its own files (mcp/server.lua, hooks/) without it, also when it is a link, or a copy with none beside it.
section("memo never starts LuaRocks", function()
io.write("\n--- memo and LuaRocks ---\n")
local dir = os.tmpname(); os.remove(dir)
local home, proj, fake, calls = dir .. "/home", dir .. "/proj", dir .. "/fake", dir .. "/calls"
os.execute(("mkdir -p %q %q %q %q/link %q/copy && ln -s %q %q/link/memo && cp %q %q/copy/memo"):format(home .. "/.claude", proj, fake, dir, dir,
    REPO .. "/cli/memo", dir, REPO .. "/cli/memo", dir))
for _, name in ipairs({ "luarocks", "luarocks-5.1" }) do
    local f = assert(io.open(fake .. "/" .. name, "w")); f:write(("#!/bin/sh\necho \"$0 $*\" >> %s\n"):format(q(calls))); f:close()
    os.execute(("chmod +x %q"):format(fake .. "/" .. name))
end
local function run(memo, words)
    return (sh(("cd %q && env -i HOME=%q PATH=%q MEMO_LUA=%q MEMO_DB=%q MEMO_SCOPE=%s MEMO_EMBEDDER=hash MEMO_PROJECT=%q LUA_PATH=%q bash %q %s </dev/null 2>&1")
        :format(proj, home, fake .. ":" .. H.sys_path(), LUA_ABS, dir .. "/x.db", SCOPE, proj, REPO .. "/?.lua;" .. REPO .. "/?/init.lua;;", memo, words)))
end
check("(the stand-in for LuaRocks records its calls)", sh(("PATH=%q:$PATH; luarocks x; cat %q; rm %q"):format(fake, calls, calls)):find("luarocks x", 1, true) ~= nil)
for _, how in ipairs({ "link", "copy" }) do
    for _, words in ipairs({ "brief", "mcp", "doctor", "agent status" }) do
        run(dir .. "/" .. how .. "/memo", words)
        check(("memo %s, memo being a %s"):format(words, how), not H.slurp(calls), H.slurp(calls))
        os.remove(calls)
    end
end
-- (files that can be told from those of a luamemo installed on this machine, which memo looks for last)
local real = dir .. "/real"
os.execute(("mkdir -p %q/cli %q/mcp && cp %q %q/cli/memo && cp -R %q %q/hooks && ln -sf %q/cli/memo %q/link/memo"):format(real, real,
    REPO .. "/cli/memo", real, REPO .. "/hooks", real, real, dir))
local hook = real .. "/hooks/claude/user_prompt.sh"
H.write_file(hook, H.slurp(hook) .. "# this one\n")
H.write_file(real .. "/mcp/server.lua", 'io.write("this server\\n")\n')
local installed = run(dir .. "/link/memo", "agent install --no-notes")
local copy = H.slurp(home .. "/.local/share/luamemo/hooks/claude/user_prompt.sh") or ""
check("… and a link leads memo to the hooks beside its real file", copy:find("# this one", 1, true) ~= nil, installed)
local served = run(dir .. "/link/memo", "mcp")
check("… and to the MCP server there", served:find("this server", 1, true) ~= nil, served)
-- a link to a copy with nothing beside it, and no luamemo in the usual places (this machine may have one: taken out of the copy)
local alone = H.slurp(REPO .. "/cli/memo")
local first, last = alone:find('"${HOME:-}/.luarocks" /usr/local /usr; do', 1, true)
H.write_file(dir .. "/copy/memo", alone:sub(1, (first or 1) - 1) .. '"${HOME:-}/.luarocks"; do' .. alone:sub((last or 0) + 1))
os.execute(("ln -sf %q/copy/memo %q/link/memo"):format(dir, dir))
local target = sh(("readlink -f %q/copy/memo"):format(dir))
local lost = run(dir .. "/link/memo", "mcp")
check("memo mcp without its server names the file it looked beside, not the link, and says what helps", first ~= nil
    and lost:find("not found beside " .. target .. ",", 1, true) ~= nil and lost:find("or a link to it, not a copy", 1, true) ~= nil, lost)
lost = run(dir .. "/link/memo", "agent install --no-notes")
check("… memo agent install says the same", lost:find("or a link to it, not a copy", 1, true) ~= nil, lost)
os.execute(("rm -rf %q"):format(dir))
end)

section("capture hooks save through memo", function()
io.write("\n--- capture hooks ---\n")
local base = os.tmpname(); os.remove(base)
local proj, bin, tr = base .. "-proj", base .. "-bin", base .. "-transcript.jsonl"
os.execute(("mkdir -p %q %q && ln -s %q %q"):format(proj, bin, REPO .. "/cli/memo", bin .. "/memo"))
local f = assert(io.open(proj .. "/.luamemorc", "w"))
f:write(("MEMO_DB=%s\nMEMO_EMBEDDER='hash'\n"):format(q(db_name))); f:close()
H.trust_rc(proj .. "/.luamemorc")
local t = assert(io.open(tr, "w"))
t:write(json.encode({ type = "human", content = "remember: deploys go through the staging gate" }), "\n",
    json.encode({ type = "assistant", content = { { type = "text", text = "noted, the staging gate first" } } }), "\n")
t:close()
local HSCOPE = SCOPE .. "-hook"
local db = require("luamemo.db")
local function saved() return tonumber(db.value("SELECT count(*) FROM lm_memories WHERE scope = ?", HSCOPE)) end
-- The project's .luamemorc names the database — the hook's environment doesn't.
-- (`dir`: the hook scripts to run. Beside a checkout's cli/memo they find that memo themselves — the plugin's case —
-- so "no memo installed" is a copy of the scripts with no cli/ next to it.)
-- (stdin closed, as Claude Code closes it after the hook's JSON: the hook reads it to the end)
local function hook(path, dir)
    return sh(("cd %q && env -u MEMO_DB MEMO_PROJECT= PATH=%q MEMO_LUA=%q LUA_PATH=%q MEMO_SCOPE=%q "
        .. "CLAUDE_TRANSCRIPT_PATH=%q CLAUDE_SESSION_ID=hooktest bash %q </dev/null"):format(proj, path, LUA_ABS, REPO_PATH,
        HSCOPE, tr, (dir or (REPO .. "/hooks/claude")) .. "/pre_compact.sh"))
end
local alone = base .. "-hooks-alone"
os.execute(("mkdir -p %q && cp %q/*.sh %q/"):format(alone, REPO .. "/hooks/claude", alone))
local _, c1 = hook(H.sys_path(), alone)
check("no memo installed → the hook does nothing (exit 0)", c1 == 0 and saved() == 0, saved())
os.execute(("rm -rf %q"):format(alone))
local _, c2 = hook(bin .. ":" .. H.sys_path())
local body = db.value("SELECT body FROM lm_memories WHERE scope = ?", HSCOPE) or ""
check("with memo installed the hook saves the last messages into the project's database", c2 == 0 and saved() == 1
    and body:find("staging gate", 1, true) ~= nil, body)
db.run("DELETE FROM lm_memories WHERE scope = ?", HSCOPE)

-- As Claude Code runs them: the hook input is JSON on stdin (no CLAUDE_* variables)
-- and the transcript's lines are {"type": "user" | "assistant", "message": {...}}.
-- Both hooks saved nothing that way (they read only the variables), and given the
-- variable they saved "ASSISTANT: " lines with every word lost (they read a
-- top-level "content" and type "human").
local cc = base .. "-cc.jsonl"
local w = assert(io.open(cc, "w"))
for _, line in ipairs({
    { type = "user", message = { role = "user", content = "Please move the cache to LRU eviction." } },
    { type = "assistant", message = { role = "assistant", content = {
        { type = "text", text = "Moved the cache to LRU, capacity 512." },
        { type = "tool_use", id = "t1", name = "Edit", input = {} } } } },
    { type = "user", message = { role = "user", content = { { type = "tool_result", tool_use_id = "t1",
        content = "TOOL OUTPUT" } } } },
    { type = "user", isMeta = true, message = { role = "user", content = "<command-name>/clear</command-name>" } },
    { type = "assistant", isSidechain = true, message = { role = "assistant", content = { { type = "text",
        text = "SUBAGENT TALK" } } } },
    { type = "assistant", message = { role = "assistant", content = { { type = "text", text = "Tests pass." } } } },
}) do w:write(json.encode(line), "\n") end
w:close()
local function cc_hook(script, session)
    local input = json.encode({ session_id = session, transcript_path = cc, hook_event_name = "Hook" })
    return sh(("cd %q && printf '%%s' %s | env -u MEMO_DB -u MEMO_SCOPE MEMO_PROJECT= PATH=%q MEMO_LUA=%q "
        .. "LUA_PATH=%q XDG_CACHE_HOME=%q bash %q"):format(proj, q(input), bin .. ":" .. H.sys_path(), LUA_ABS,
        REPO_PATH, proj .. "/.cache", REPO .. "/hooks/claude/" .. script))
end
local function bodies(scope)
    local out = {}
    for _, r in ipairs(db.query("SELECT body FROM lm_memories WHERE scope = ? ORDER BY id", scope) or {}) do
        out[#out + 1] = r.body
    end
    return out
end
local pc_out = cc_hook("pre_compact.sh", "cc-pre")
local pc = bodies("session:cc-pre")
check("pre_compact as Claude Code runs it: the conversation's text, in session:<session_id>", #pc == 1
    and pc[1] == "USER: Please move the cache to LRU eviction.\nASSISTANT: Moved the cache to LRU, capacity 512.\n"
        .. "ASSISTANT: Tests pass.", tostring(pc[1]))
check("… tool calls / results, meta and subagent lines left out; nothing printed", pc_out == ""
    and not tostring(pc[1]):find("TOOL OUTPUT", 1, true) and not tostring(pc[1]):find("SUBAGENT", 1, true)
    and not tostring(pc[1]):find("/clear", 1, true), pc_out)
-- Tier 0: the digest's raw input, not what searches return (at tier 1 every unscoped
-- search got the whole transcript chunks).
local ops = require("luamemo.ops")   -- what memory_search runs (tier_min 1 by default)
local default_hits, all_hits = 0, 0
for _, r in ipairs(ops.search({ query = "LRU eviction capacity", limit = 20 }, { tier_min = 1 }) or {}) do
    if r.scope == "session:cc-pre" then default_hits = default_hits + 1 end
end
for _, r in ipairs(ops.search({ query = "LRU eviction capacity", limit = 20, tier_min = 0 }, { tier_min = 1 }) or {}) do
    if r.scope == "session:cc-pre" then all_hits = all_hits + 1 end
end
check("… saved at tier 0: not in a default search (tier_min 1), there with tier_min 0",
    tonumber(db.value("SELECT tier FROM lm_memories WHERE scope = 'session:cc-pre'")) == 0
    and default_hits == 0 and all_hits == 1, ("%d / %d"):format(default_hits, all_hits))
cc_hook("post_message.sh", "cc-post")
cc_hook("post_message.sh", "cc-post")
local pm = bodies("session:cc-post")
check("post_message as Claude Code runs it: saved once (cooldown per session)", #pm == 1
    and pm[1]:find("ASSISTANT: Tests pass.", 1, true) ~= nil, json.encode(pm))
check("… its cooldown file in the user's own 0700 cache directory, not the shared /tmp",
    H.slurp(proj .. "/.cache/luamemo/hooks/cc-post.last_save") ~= nil
    and H.mode(proj .. "/.cache/luamemo/hooks") == "700", H.mode(proj .. "/.cache/luamemo/hooks"))
-- A key pasted into the chat: the hooks (working since 0.5.0) would store it as typed,
-- and it came back in every search of the session. memo scrubs it before storing; the
-- text reaches memo on stdin, never its command line (ps shows that to other users).
local leak = "sk-proj-" .. ("Zq7r"):rep(10)
w = assert(io.open(cc, "w"))
w:write(json.encode({ type = "user", message = { role = "user", content = "the key is " .. leak } }), "\n")
w:close()
cc_hook("pre_compact.sh", "cc-key")
local kb = bodies("session:cc-key")
check("a key pasted into the chat is stored as [redacted]", #kb == 1 and not kb[1]:find(leak, 1, true)
    and kb[1]:find("the key is [redacted]", 1, true) ~= nil, json.encode(kb))
local spy = base .. "-spy"
os.execute(("mkdir -p %q"):format(spy))
local sf = assert(io.open(spy .. "/memo", "w"))
sf:write('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"; cat > "$0.stdin"\n'); sf:close()
os.execute(("chmod +x %q"):format(spy .. "/memo"))
local input = json.encode({ session_id = "cc-spy", transcript_path = cc })
sh(("printf '%%s' %s | env PATH=%q MEMO_BIN=%q bash %q"):format(q(input), spy .. ":" .. H.sys_path(), spy .. "/memo",
    REPO .. "/hooks/claude/pre_compact.sh"))
local args, stdin = H.slurp(spy .. "/memo.args") or "", H.slurp(spy .. "/memo.stdin") or ""
check("… the conversation goes to memo on stdin (--body -), not on its command line",
    stdin:find("the key is", 1, true) ~= nil and not args:find("the key is", 1, true)
        and args:find("--body\n-\n", 1, true) ~= nil, args)
db.run("DELETE FROM lm_memories WHERE scope IN (?, ?, ?)", "session:cc-pre", "session:cc-post", "session:cc-key")
os.execute(("rm -rf %q %q %q %q %q"):format(proj, bin, tr, cc, spy))
end)

section("memo write: --body - and a flag without its value", function()
io.write("\n--- memo write flags ---\n")
local WS = SCOPE .. "-stdin"
local out, code = sh(("printf 'from stdin: a/b \"q\"' | %s ./cli/memo write --scope %s --title t --body -")
    :format(ENV, q(WS)))
local body = require("luamemo.db").value("SELECT body FROM lm_memories WHERE scope = ?", WS)
check("--body - reads the body from stdin, as given", code == 0 and body == 'from stdin: a/b "q"', out)
local id = tonumber(((json.decode(out) or {}).memory or {}).id)
sh(("%s ./cli/memo update %d --body %s"):format(ENV, id or 0, q("now MEMO_TOKEN=abc123def456xyz")))
check("an update is scrubbed too", require("luamemo.db").value("SELECT body FROM lm_memories WHERE id = ?", id)
    == "now MEMO_TOKEN=[redacted]")
local _, c2 = sh(("%s %s./cli/memo write --scope %s --title"):format(ENV, H.timeout(20), q(WS)))
check("a flag without its value → exit 2 with a message (it looped forever)", c2 == 2, c2)
require("luamemo.db").run("DELETE FROM lm_memories WHERE scope = ?", WS)
end)

section("memo COMMAND --help: every command, every flag", function()
io.write("\n--- memo COMMAND --help ---\n")
local home = (sh("mktemp -d"))
local proj = home .. "/proj"
os.execute(("mkdir -p %q"):format(proj))
local env = H.memo_env(home, proj)
local src = H.slurp("cli/memo")

-- The commands and what runs them, from memo's own dispatcher.
local subs = {}
for line in src:match('\ncase "%$sub" in\n(.-)\nesac'):gmatch("[^\n]+") do
    local name, rest = line:match("^    ([%l%-]+)%)(.*)$")
    if name then
        subs[#subs + 1] = { name = name, bash = rest:match("cmd_[%l_]+"), lua = rest:match("cmd_local_lua ([%l]+)") }
        if name == "ping" then subs[#subs].lua = "ping" end
    end
end
check("the dispatcher's commands are read", #subs >= 38, #subs)

-- Flags a command takes that are not for people, with the reason.
local INTERNAL = {
    ["calibrate --scan"]         = "cli/memo's own second call",
    ["calibrate --since-commit"] = "cli/memo's own second call",
    ["calibrate --write"]        = "cli/memo's own call: where the recommendation goes",
    ["calibrate --save"]         = "cli/memo's own call for --reranker: not a trial run",
    ["serve --max-requests"]     = "test_federation_server's: stop after N requests",
    ["index --quiet"]            = "the background refresh's",
    ["agent --quiet"]            = "calibrate's call: its own last line comes later",
    ["org --scope"]              = "calibrate's call of memo org link: the project's scope",
    ["org --project"]            = "calibrate's call of memo org link and adopt (directives --project is described)",
    ["search --q"]               = "the query's name inside memo",
    ["search --query"]           = "the query, given without a flag",
    ["promote --from-scope"]     = "--from's name inside memo",
    ["promote --to-scope"]       = "--to's name inside memo",
}
-- Commands that take no flag: with one that is not listed here, a way of reading flags is not seen by this test.
local NO_FLAGS = { get = true, gguf = true, doctor = true, ["secret-list"] = true, ["secret-delete"] = true }
-- The flags a piece of source compares its arguments with, or keeps in a table (flags.dry_run; the names given to
-- parse(argv, {…}) and parse_flags(argv, {…})).
local function flags_of(text, into)
    local function add(name) into["--" .. name:gsub("_", "-")] = true end
    for line in ("\n" .. text):gmatch("\n([^\n]*)") do
        if not line:match("^%s*[%-#]%-? ") then
            local pattern = line:match("^%s*(%-%-?[%l%-|]*[%l*])%)")   -- a bash case: --a|--b)
            for flag in (pattern or ""):gmatch("%-%-[%l][%l%-]*") do into[flag] = true end
            for flag in line:gmatch('== "(%-%-[%l][%l%-]*)"') do into[flag] = true end
        end
    end
    if text:find("flags[key] = val", 1, true) then
        for name in text:gmatch("%f[%w]flags%.([%l_]+)") do add(name) end
    end
    for names in text:gmatch("parse[_%l]*%(argv, (%b{})") do
        for name in names:gmatch('([%l][%l_]*) = [%l"]') do add(name) end
        for name in names:gmatch('%["([%l%-]+)"%] = ') do add(name) end
    end
    return into
end
-- Some commands take any --name (build_json, or a case --*): what they mean something for is what luamemo.ops reads.
local ops_src = H.slurp("luamemo/ops.lua")
local function ops_fields(fn, into)
    local body = ops_src:match("\nfunction M%." .. fn .. "%(.-\nend\n")
    for name in body:gmatch("%f[%w]p%.([%l_]+)") do into["--" .. name:gsub("_", "-")] = true end
    for name in body:gmatch('p%["([%l_]+)"%]') do into["--" .. name:gsub("_", "-")] = true end
end
local OPS = { write = "write_fields", search = "search", recent = "recent", update = "update", promote = "promote",
    summarize = "summarize", consolidate = "consolidate", digest = "digest" }
-- Flags whose help says what they do without naming them where it says so.
local SAID = {
    ["update --title"] = "the flags are those of write", ["update --body"] = "the same", ["update --kind"] = "the same",
    ["update --importance"] = "the same", ["update --decay-rate"] = "the same",
    ["delete --metadata-filter"] = "the same as --meta",
    ["nudge --record"] = "internal: what the hook starts", ["nudge --fired"] = "the same", ["nudge --reasons"] = "the same",
}
local silent, missing, listed, unread, others, n_flags = {}, {}, {}, {}, {}, 0
for _, s in ipairs(subs) do
    local out, code = H.memo_in(env, proj, s.name .. " --help")
    if code ~= 0 or not out:find("memo " .. s.name, 1, true) then silent[#silent + 1] = s.name .. " (exit " .. code .. ")" end
    for line in out:gmatch("[^\n]+") do   -- (commands that share a paragraph: export and import, the secret-*)
        local other = line:match("^  memo ([%l%-]+)")
        if other and other ~= s.name and not (other:match("^secret%-") and s.name:match("^secret%-"))
            and not ((other == "export" or other == "import") and (s.name == "export" or s.name == "import")) then
            others[#others + 1] = s.name .. ": " .. other
        end
    end
    local flags = {}
    if s.bash and s.bash ~= "cmd_local_lua" then
        local body = src:match("\n" .. s.bash .. "%(%) {\n(.-)\n}") or ""
        flags_of(body, flags)
        local takes_any = body:find("build_json ", 1, true) ~= nil
        for rest in body:gmatch("\n%s*%-%-%*%)([^\n]*)") do takes_any = takes_any or not rest:find("unknown arg", 1, true) end
        if takes_any and not OPS[s.name] then unread[#unread + 1] = s.name end
    end
    local module = s.lua or s.name
    flags_of(H.slurp("luamemo/cli/" .. module .. ".lua") or "", flags)
    if OPS[s.name] then ops_fields(OPS[s.name], flags) end
    if next(flags) == nil and not NO_FLAGS[s.name] then unread[#unread + 1] = s.name end
    for flag in pairs(flags) do
        n_flags = n_flags + 1
        local at, named, described = 1, false, false   -- (the whole flag: --org is not --org-url)
        while not described do
            local a, b = out:find(flag, at, true)
            if not a then break end
            at = b + 1
            if not out:sub(at, at):find("[%l%-]") then
                named = true
                -- Where flags are only listed: in [ ], before or after a |, before a [, after a ·, on the line that
                -- names the command, and alone on a line.
                local line, rest = out:sub(1, a - 1):match("[^\n]*$"), out:sub(at):match("^[^\n]*")
                described = not (line:find("[%[|]%s*$") or line:find("^%s*memo ") or line:find("^usage: ")
                    or line:find("^%s*|") or rest:find("^ ?%u*%s+[|%[]") or line:find("^%s*$") and rest:find("^ ?[%u|]*%s*$")
                    or line:find(" · [%l ]*$"))
            end
        end
        local name = s.name .. " " .. flag
        if flag ~= "--help" and not INTERNAL[name] then
            if not named then missing[#missing + 1] = name
            elseif not described and flag ~= "--scope" and not SAID[name] then listed[#listed + 1] = name end
        end
    end
end
table.sort(missing); table.sort(listed)
check("every command answers --help with its own usage, exit 0", #silent == 0, table.concat(silent, ", "))
check("… which names every flag the command takes (" .. n_flags .. ")", n_flags > 170 and #missing == 0,
    table.concat(missing, ", "))
check("… and says what each is for, not only that it is there", #listed == 0, table.concat(listed, ", "))
check("… of every command, however it reads its flags", #unread == 0, table.concat(unread, ", "))
check("… and is no other command's", #others == 0, table.concat(others, ", "))
local left = (sh(("find %q -type f"):format(home)))
check("… and none of them did anything: no database, no settings file", left == "", left)

-- --help after a name or an ID: these two did their work and dropped the rest of the line.
H.memo_in(env, proj, "calibrate --allow-hash --no-gguf --no-mcp --no-plugin --no-agent --no-git --no-comments")
local id = tonumber(((json.decode((H.memo_in(env, proj, "write --scope s --kind fact --title t --body b"))) or {}).memory or {}).id)
H.write_file(home .. "/v", "value")
H.memo_in(env, proj, ("secret-store keep-me --file %q"):format(home .. "/v"))
local _, c1 = H.memo_in(env, proj, ("delete %d --help"):format(id or 0))
local _, c2 = H.memo_in(env, proj, "secret-delete keep-me --help")
local still, names = H.memo_in(env, proj, ("get %d"):format(id or 0)), (H.memo_in(env, proj, "secret-list"))
check("memo delete ID --help and memo secret-delete NAME --help delete nothing", c1 == 2 and c2 == 1
    and still:find('"title": "t"', 1, true) ~= nil and names:find("keep-me", 1, true) ~= nil, still .. names)

-- calibrate measures the machine: a project's files never change what it recommends, its flags do. On a machine of the
-- test's own: Docker and a graphics card, no embedding service (a real one has other hints, or none).
local tools = home .. "/tools"
for name, text in pairs({ curl = "exit 7", docker = '[ "$1" = info ] && echo 27.0 && exit 0; exit 1',
        ["nvidia-smi"] = 'echo "Test Card, 8000"' }) do
    H.put(tools, name, "#!/bin/sh\n" .. text .. "\n")
    os.execute(("chmod +x %q"):format(tools .. "/" .. name))
end
for _, d in ipairs({ "locales", "i18n", "lang", "translations" }) do os.execute(("mkdir -p %q"):format(proj .. "/" .. d)) end
local function hint(flag)
    local text, status = H.memo_in(env .. (" PATH=%q"):format(tools .. ":" .. os.getenv("PATH")), proj,
        "calibrate --probe-only --allow-hash --no-gguf " .. flag)
    return status == 0 and text:find("fits multilingual / long rows but none is running", 1, true) ~= nil, text
end
local none, none_text = hint("")
local multi, multi_text = hint("--multilingual")
local long, long_text = hint("--long")
check("calibrate: folders named locales or i18n are not taken for --multilingual", not none
    and none_text:find("Test Card", 1, true) ~= nil, none_text)
check("… --multilingual itself is heard, and so is --long", multi and long, multi_text .. long_text)
os.execute(("rm -rf %q"):format(home))
end)

section("secret-store off command lines; index ingest where the brief looks", function()
io.write("\n--- secret-store / index ingest ---\n")
local REPO = (sh("pwd")):gsub("%s+$", "")
local tmp = os.tmpname(); os.remove(tmp)
os.execute(("mkdir -p %q %q %q"):format(tmp .. "/bin", tmp .. "/home", tmp .. "/proj/src"))
-- a jq that logs its arguments, then runs the real one: a command line is readable by any
-- local user (ps, /proc/<pid>/cmdline) — the value went there as --arg v
local real_jq = (sh("command -v jq")):gsub("%s+$", "")
local f = assert(io.open(tmp .. "/bin/jq", "w"))
f:write(("#!/bin/sh\nprintf '%%s\\n' \"$@\" >> %q\nexec %q \"$@\"\n"):format(tmp .. "/jq.args", real_jq))
f:close()
os.execute(("chmod +x %q"):format(tmp .. "/bin/jq"))
local secret = "sk-test-NOT-ON-ARGV-123456"
local sf = assert(io.open(tmp .. "/secret.txt", "w")); sf:write(secret); sf:close()
-- (its own HOME and XDG dirs: the vault key it creates must not land in the run's shared
-- XDG_CONFIG_HOME, where the other test files would find it)
local SENV = ("HOME=%q XDG_CONFIG_HOME=%q XDG_DATA_HOME=%q MEMO_DB=%q MEMO_EMBEDDER=hash MEMO_LUA=%q")
    :format(tmp .. "/home", tmp .. "/xdg-config", tmp .. "/xdg-data", tmp .. "/s.db", H.lua_bin())
local out = sh(("(env PATH=%q %s ./cli/memo secret-store CLITEST --file %q 2>/dev/null)")
    :format(tmp .. "/bin:" .. os.getenv("PATH"), SENV, tmp .. "/secret.txt"))
check("secret-store: stored, the value on no command line (jq reads it on stdin)",
    out:find('"ok": true', 1, true) ~= nil and not (H.slurp(tmp .. "/jq.args") or ""):find(secret, 1, true), out)
-- the map memo index ingest builds is the one the brief and the index_* tools read
-- (it built codeindex:default; they looked in codeindex:<project>)
local pf = assert(io.open(tmp .. "/proj/src/a.lua", "w"))
pf:write("local M = {}\nfunction M.hello() return 1 end\nreturn M\n"); pf:close()
local IENV = SENV .. " MEMO_SCOPE=repo:clidemo"
local ing = sh(("cd %q && %s %q index ingest"):format(tmp .. "/proj", IENV, REPO .. "/cli/memo"))
local brief = sh(("cd %q && %s %q brief"):format(tmp .. "/proj", IENV, REPO .. "/cli/memo"))
check("index ingest builds codeindex:<MEMO_SCOPE's project> — the map the brief names",
    ing:find("scope=codeindex:clidemo", 1, true) ~= nil
    and brief:find("map:    codeindex:clidemo — 1 files", 1, true) ~= nil, ing .. "\n" .. brief)
os.execute(("rm -rf %q"):format(tmp))
end)

pcall(function()
    require("luamemo.db").run("DELETE FROM lm_memories WHERE scope IN (?, ?)", SCOPE, MOVED)
end)
finish()
