-- luamemo.native.prebuilt
-- What a luamemo release holds ready-built, so that nobody needs a compiler: the GGUF runtime (kind "gguf":
-- luamemo.embedders.native.bundle) and the own engine's kernels (kind "nnkern": luamemo.nn.install). One archive a kind
-- and platform, on the release's page on GitHub; its SHA-256 comes with the rock (prebuilt_sums.lua), and a download that
-- is another file is refused. A checkout has no checksums: there both are built from source, whose scripts the package
-- has too (shipped()).
--
--   platform()               → "linux-x86_64", "macos-arm64", … | nil, why
--   url(version, asset)      → where a release's file is
--   entry(kind[, version])   the archive for this machine in this release → { asset, sha256, url, name = the folder inside
--                            it, platform } | nil, why (none: a checkout, a platform without one)
--   unpacked(e, into, say, use)   an archive of this release (of entry's fields, all but platform; the eval kit's too):
--                            downloaded, checked, unpacked into a private folder of its own in `into` — the data
--                            directory or one in it, private too when it is made here → what use(<that folder>/<name>)
--                            returns | nil, why, "download" (use was not called). use puts what it needs in place by a
--                            rename, which works under `into` alone (that may be on a disk of its own): the folder is
--                            gone after it, whatever happened. say(line): what is being done, or nil
--   shipped(rel)             a file of this luamemo that is no module ("gguf/build.sh") → its path | nil, the file and
--                            where to get it: beside luamemo/ in a checkout or the plugin, in this version's rock
--                            directory in a LuaRocks tree

local util = require("luamemo.util")
local shq, sh = util.shell_quote, util.sh

local M = {}

M.REPO_URL = "https://github.com/kaio326/luamemo"   -- (a test points it at a file:// directory)

function M.platform()
    local os_name = ({ Linux = "linux", Darwin = "macos" })[sh("uname -s")]
    local arch = ({ x86_64 = "x86_64", amd64 = "x86_64", arm64 = "arm64", aarch64 = "arm64" })[sh("uname -m")]
    if not (os_name and arch) then return nil, "nothing prebuilt for " .. sh("uname -sm") end
    return os_name .. "-" .. arch
end

function M.url(version, asset) return ("%s/releases/download/v%s/%s"):format(M.REPO_URL, version, asset) end

function M.entry(kind, version)
    version = version or require("luamemo").VERSION
    local platform, why = M.platform()
    if not platform then return nil, why end
    local sums = require("luamemo.native.prebuilt_sums")
    local e = sums.version == version and sums[kind] and sums[kind][platform]
    if not e then
        return nil, ("nothing prebuilt for %s in luamemo %s (a checkout, or not built for it)"):format(platform, version)
    end
    return { platform = platform, asset = e.asset, sha256 = e.sha256:lower(), name = (e.asset:gsub("%.tar%.gz$", "")),
        url = M.url(version, e.asset) }
end

-- The archive's folder, unpacked in `dir` → its path | nil, why
local function unpack(e, dir, say)
    local archive = dir .. "/" .. e.asset
    if say then say("downloading " .. e.url) end
    local ok, why = require("luamemo.fetch").get_release(e.url, archive, e.sha256)   -- (HTTPS only; checked before kept)
    if not ok then return nil, why end
    -- (-o: the files are this user's. Root would else give them the owner they had where the archive was packed)
    if not util.exec_ok(os.execute(("tar -xzof %s -C %s"):format(shq(archive), shq(dir)))) then
        return nil, "unpacking " .. e.asset .. " failed"
    end
    return dir .. "/" .. e.name
end

function M.unpacked(e, into, say, use)
    if sh("command -v tar") == "" then return nil, "tar is needed to unpack " .. e.asset, "download" end
    local tmp = into .. "/.unpack-" .. util.random_hex(4)
    -- (each by itself: private_dir leaves the parents it makes open to others)
    util.private_dir(util.data_dir())
    util.private_dir(into)
    util.private_dir(tmp)
    -- (pcall: Ctrl-C arrives as an error, and the folder goes then too)
    local ran, a, b, c = pcall(function()
        local dir, why = unpack(e, tmp, say)
        if not dir then return nil, why, "download" end
        return use(dir)
    end)
    util.remove_under(into, tmp)
    if not ran then error(a, 0) end
    return a, b, c
end

function M.shipped(rel)
    local where = rel .. " (from luamemo's source, " .. M.REPO_URL .. ")"
    local dir = debug.getinfo(1, "S").source:gsub("^@", ""):gsub("[/\\]?prebuilt%.lua$", "")
    local root = dir:match("^(.*)[/\\]luamemo[/\\]native$") or (dir:match("^luamemo[/\\]native$") and ".")
    if not root then return nil, where end
    local path = root .. "/" .. rel
    if util.exists(path) then return path end
    local tree, lua_ver = root:match("^(.*)/share/lua/([%d%.]+)$")
    path = tree and ("%s/lib/luarocks/rocks-%s/luamemo/%s-1/%s"):format(tree, lua_ver, require("luamemo").VERSION, rel)
    if util.exists(path) then return path end
    return nil, where
end

return M
