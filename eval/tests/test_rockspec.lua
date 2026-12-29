-- eval/tests/test_rockspec.lua
-- The rock carries every module: the rockspec of the current version (luamemo.VERSION)
-- is what eval/release/rockspec.lua generates — every luamemo/**/*.lua listed, each path
-- there, nothing listed that isn't — its dependencies install with the LuaRocks most
-- systems package (Lua 5.1: not "luajit"), the directories it copies exist, and the
-- CHANGELOG has the version's section. (0.4.1's hand-kept list missed 16 modules.)
-- Run: luajit eval/tests/run.lua --only rockspec

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("rockspec")
local check, section, finish = T.check, T.section, T.finish

local gen = dofile("eval/release/rockspec.lua")
local version = require("luamemo").VERSION

section("the current version's rockspec", function()
io.write("\n--- rockspec ---\n")
local path = gen.file(version)
local text = H.slurp(path)
check(path .. " exists (luamemo.VERSION " .. version .. ")", text ~= nil)
if not text then return end
check("… and is what eval/release/rockspec.lua generates (run it after adding a module)",
    text == gen.render(version), "luajit eval/release/rockspec.lua " .. version)
local env = {}
local chunk = assert(loadstring(text, path))
setfenv(chunk, env); chunk()
check("version and tag follow luamemo.VERSION", env.version == version .. "-1"
    and env.source and env.source.tag == "v" .. version, tostring(env.version))
local listed, missing, stray = {}, {}, {}
for name, file in pairs(env.build.modules) do
    listed[file] = name
    if not H.slurp(file) then stray[#stray + 1] = name .. " → " .. file end
end
for _, m in ipairs(gen.modules()) do
    if listed[m.path] ~= m.name then missing[#missing + 1] = m.name end
end
check(("every luamemo module is in the rock (%d)"):format(#gen.modules()), #missing == 0, table.concat(missing, ", "))
check("every listed file exists", #stray == 0, table.concat(stray, ", "))
local deps = table.concat(env.dependencies, " | ")
check("installs with a Lua 5.1 LuaRocks: depends on lua ~> 5.1, not luajit", deps:find("lua ~> 5.1", 1, true)
    and not deps:find("luajit", 1, true), deps)
local absent = {}
for _, d in ipairs(env.build.copy_directories) do
    local ok = os.execute(("test -d %q"):format(d))
    if ok ~= 0 and ok ~= true then absent[#absent + 1] = d end
end
check("the directories it copies exist (mcp/ with instructions.md)", #absent == 0
    and H.slurp("mcp/instructions.md") ~= nil, table.concat(absent, ", "))
check("bin: memo", env.build.install.bin.memo == "cli/memo")
end)

section("one JSON reader and writer", function()
-- Another library reads other texts than luamemo.json does (that once lost and changed data), and it is not installed
-- everywhere (0.5.0's clean-machine CI run found the trainers loading lua-cjson).
local quote = require("luamemo.util").shell_quote
local function loads(modules) return [[require[ (,]*["'](]] .. modules .. ")" end   -- (also pcall(require, "…"))
local function files_that_load(modules)
    local out, seen = H.sh("git ls-files -co --exclude-standard -z -- '*.lua' cli mcp hooks | xargs -0 grep -slE " .. quote(loads(modules))), {}
    for f in out:gmatch("[^\n]+") do seen[#seen + 1] = f; seen[f] = true end
    return seen
end
local OTHERS = "(luamemo\\.vendor\\.)?(cjson|dkjson)"
local missed = {}
for _, form in ipairs({ 'require("%s")', 'pcall(require, "%s")', "require '%s'", "pcall(require,'%s')" }) do
    for _, module in ipairs({ "cjson", "cjson.safe", "dkjson", "luamemo.vendor.dkjson" }) do
        local line = form:format(module)
        if H.sh("printf '%s\\n' " .. quote(line) .. " | grep -cE " .. quote(loads(OTHERS))):sub(1, 1) ~= "1" then missed[#missed + 1] = line end
    end
end
check("the search knows every way a module is loaded here", #missed == 0, table.concat(missed, "; "))
local ours = files_that_load("luamemo\\.json")
check("… and goes over the library, the server and the tests", ours["mcp/server.lua"] and ours["luamemo/transfer.lua"]
    and ours["eval/tests/test_json.lua"], table.concat(ours, ", "):sub(1, 300))
local hits = files_that_load(OTHERS)
check("nothing loads lua-cjson or dkjson: luamemo.json is the only one", #hits == 0, table.concat(hits, ", "))
end)

section("the CHANGELOG", function()
local log = H.slurp("CHANGELOG.md") or ""
check("has a section for " .. version, log:find("\n## %[" .. version:gsub("%.", "%%.") .. "%]") ~= nil)
end)

finish()
