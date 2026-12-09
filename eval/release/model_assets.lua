-- eval/release/model_assets.lua — stage a listed model's files as the assets of luamemo's models release (plan Phase
-- 5.4; D7), checked against luamemo/models.lua first: the copy uploaded is exactly what `memo model install` accepts.
--
--   luajit eval/release/model_assets.lua NAME SRC_DIR OUT_DIR
--     NAME     a model luamemo lists (luamemo.models.LIST)
--     SRC_DIR  a folder with its files, downloaded from the model's source at the listed revision
--     OUT_DIR  where the assets are written: <name>-<revision, 7 hex>-<file> (created; must not hold them already)
--   Then prints the commands that publish them (gh): nothing is uploaded here. Exit: 0 staged · 1 a file is missing
--   or differs from the listed one (nothing staged) · 2 usage.

package.path = "./?.lua;./?/init.lua;" .. package.path
local models = require("luamemo.models")
local util = require("luamemo.util")

local name, src, out = arg[1], arg[2], arg[3]
if not (name and src and out) then
    io.stderr:write("usage: luajit eval/release/model_assets.lua NAME SRC_DIR OUT_DIR\n")
    os.exit(2)
end
local e = models.get(name)
if not e then
    io.stderr:write(("%s is not a model luamemo lists (%s)\n"):format(name, models.names()))
    os.exit(2)
end

local function refuse(why) io.stderr:write(why, "; nothing staged\n"); os.exit(1) end

-- every check before the first copy: each file as listed (size and SHA-256), no asset there already
local ok, why = models.check(e, src, { verify = true })
if not ok then refuse(why) end
local plan = {}
for _, f in ipairs(e.files) do
    local asset = models.asset_name(e, f)
    local dest = out .. "/" .. asset
    if util.exists(dest) then refuse(dest .. " is there already") end
    plan[#plan + 1] = { f = f, asset = asset, dest = dest }
end

assert(util.exec_ok(os.execute("mkdir -p " .. util.shell_quote(out))), "couldn't create " .. out)
local assets = {}
for _, p in ipairs(plan) do
    local copied = os.execute(("cp %s %s"):format(util.shell_quote(src .. "/" .. p.f.name), util.shell_quote(p.dest)))
    assert(util.exec_ok(copied), "copying " .. p.f.name .. " failed")
    assets[#assets + 1] = util.shell_quote(p.dest)
    io.write(("staged %s (%s, SHA-256 %s)\n"):format(p.asset, util.size_text(p.f.size), p.f.sha256))
end
local notes = out .. "/" .. e.name .. "-NOTICE.txt"
local nf = assert(io.open(notes, "wb"))
nf:write(e.notice)
nf:close()

io.write("\nPublish (the owner's step; the release is created once, a later model is added with gh release upload):\n")
io.write(("  gh release create %s --title %s --notes-file %s %s\n"):format(models.RELEASE,
    util.shell_quote("Models for luamemo"), util.shell_quote(notes), table.concat(assets, " ")))
io.write(("  gh release upload %s %s      (when %s exists already)\n"):format(models.RELEASE, table.concat(assets, " "),
    models.RELEASE))
