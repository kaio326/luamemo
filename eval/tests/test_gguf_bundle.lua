-- eval/tests/test_gguf_bundle.lua
-- The prebuilt GGUF runtime (luamemo.embedders.native.bundle, `memo gguf`): with no
-- checksum shipped (a checkout) nothing is offered and build.sh is named; a download
-- that doesn't match the shipped checksum is refused and leaves nothing; one that
-- matches but doesn't load is refused; memo gguf status reports. With a real bundle
-- (MEMO_LIVE_GGUF_BUNDLE=path/to/luamemo-gguf-<v>-<platform>.tar.gz, as
-- eval/release/gguf_bundle.sh builds it) and a model (MEMO_GGUF_MODEL): it installs and
-- the embedder runs on it. Downloads go to a local file:// "release" here.
-- Run: luajit eval/tests/run.lua --only gguf_bundle

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("gguf bundle")
local check, section, finish = T.check, T.section, T.finish
local sh = H.sh

local bundle = require("luamemo.embedders.native.bundle")
local prebuilt = require("luamemo.native.prebuilt")
local VERSION = require("luamemo").VERSION
local platform = prebuilt.platform()
local base = os.tmpname(); os.remove(base)
local data = base .. "-data"
local releases = base .. "-releases"
os.execute(("mkdir -p %q %q"):format(data, releases .. "/releases/download/v" .. VERSION))
local function setenv(k, v)
    local ffi = require("ffi"); pcall(ffi.cdef, "int setenv(const char*, const char*, int);")
    ffi.C.setenv(k, v, 1)
end
setenv("XDG_DATA_HOME", data)
local function sha(path) return (sh(("sha256sum %q"):format(path))):match("^(%x+)") end
local function ship(sums, version)   -- what a release's prebuilt_sums.lua would hold
    package.loaded["luamemo.native.prebuilt_sums"] = next(sums) and { version = version or VERSION, gguf = sums } or {}
end
local ASSET = ("luamemo-gguf-%s-%s.tar.gz"):format(VERSION, tostring(platform))
local DL = releases .. "/releases/download/v" .. VERSION .. "/" .. ASSET

section("no checksum shipped (a checkout)", function()
io.write("\n--- a checkout ---\n")
ship({})
local b, why = bundle.available()
check("nothing offered; build.sh named", b == nil and tostring(why):find("build.sh", 1, true) ~= nil, why)
local checkout = H.prebuilt_release(base .. "-checkout.lua")
local out = sh(checkout .. " ./cli/memo gguf status 2>&1")
check("memo gguf status says so", out:find("prebuilt:  none", 1, true) ~= nil and out:find("model:", 1, true) ~= nil, out)
local _, code = sh(checkout .. " ./cli/memo gguf install 2>&1")
os.remove(base .. "-checkout.lua")
check("memo gguf install: exit 1, nothing to install", code == 1)
if platform then
    ship({ [platform] = { sha256 = ("a"):rep(64), asset = "x.tar.gz" } }, "0.0.1")
    check("checksums of another version are never used", bundle.available() == nil)
end
end)

if not platform then io.write("[SKIP] no prebuilt platform here\n"); finish() end
prebuilt.REPO_URL = "file://" .. releases

-- what is in the data directory, a line each (-L: its native/ may be a link)
local function in_data() return (sh(("cd %q/luamemo && find -L . -mindepth 1 | LC_ALL=C sort"):format(data))) end

section("a download that doesn't match, or doesn't load, leaves nothing; one that loads is put in place", function()
io.write("\n--- checksum ---\n")
local stage = base .. "-fake/" .. ASSET:gsub("%.tar%.gz$", "")
local function pack() os.execute(("tar -czf %q -C %q %q"):format(DL, base .. "-fake", (ASSET:gsub("%.tar%.gz$", "")))) end
os.execute(("mkdir -p %q && printf 'not a library' > %q"):format(stage, stage .. "/gguf_shim.so"))
pack()
ship({ [platform] = { sha256 = ("0"):rep(64), asset = ASSET } })
local b = bundle.available()
local ok_cpu = bundle.cpu_ok(platform)
if not b then io.write("[SKIP] ", select(2, bundle.available()) or "", "\n"); return end
local shim, why = bundle.install()
check("mismatch → refused, named as against the checksum this release ships (fetch.get_release)", shim == nil
    and tostring(why):find("doesn't match the checksum", 1, true) ~= nil
    and tostring(why):find("the checksum this release ships; not installed", 1, true) ~= nil, why)
check("… and nothing unpacked, no partial file", in_data() == "./native", in_data())
ship({ [platform] = { sha256 = sha(DL), asset = ASSET } })
local shim2, why2 = bundle.install()
check("matches but doesn't load → refused", shim2 == nil and tostring(why2):find("doesn't load", 1, true) ~= nil, why2)
check("… and nothing of it is left", in_data() == "./native", in_data())
check("(this CPU suits the bundle)", ok_cpu == true)

if (sh("command -v cc")) == "" then io.write("[SKIP] no C compiler for a stand-in runtime\n"); return end
-- a runtime that loads (a stand-in), over one that no longer does; its folder is on another disk than the data directory
-- where this machine has one
local disk = H.other_disk()
if disk then
    os.execute(("rmdir %q && ln -s %q %q"):format(data .. "/luamemo/native", disk, data .. "/luamemo/native"))
else io.write("[INFO] no second filesystem here to load a library from: everything is on one\n") end
local stub = H.stub_shim(stage .. "/gguf_shim.so")
H.write_file(stage .. "/libllama.so", "its library")
pack()
ship({ [platform] = { sha256 = sha(DL), asset = ASSET } })
os.execute(("mkdir -p %q"):format(b.shim:match("^(.*)/")))
H.write_file(b.shim, "broken")
H.write_file(b.shim:gsub("gguf_shim%.so$", "old.so"), "of the one before")
local said = {}
local shim3, why3 = bundle.install(nil, { say = function(l) said[#said + 1] = l end })
local home = "./native/" .. VERSION .. "-" .. platform
local top = home .. "/" .. ASSET:gsub("%.tar%.gz$", "")
check("one that loads: put in place whole, nothing else left", stub and shim3 == b.shim and bundle.loads(b.shim)
    and in_data() == table.concat({ "./native", home, top, top .. "/gguf_shim.so", top .. "/libllama.so" }, "\n"),
    tostring(why3) .. " | " .. in_data())
check("… and the download is said", #said == 1 and said[1]:find("^downloading file://") ~= nil, table.concat(said, "; "))
-- what is installed stays when its replacement can't be put there, or had
H.write_file(b.shim, "broken again")
local before, rename = in_data(), os.rename
os.rename = function(from, to)   -- luacheck: ignore (the last step alone fails: the unpacked folder to its place)
    if to == b.shim:match("^(.*)/") and not from:find("%.old$") then return nil, "no room" end
    return rename(from, to)
end
local shim5, why5 = bundle.install()
os.rename = rename   -- luacheck: ignore
check("one that can't be put in place: said, and what was there is as it was", shim5 == nil
    and tostring(why5):find("no room", 1, true) ~= nil and in_data() == before and H.slurp(b.shim) == "broken again",
    tostring(why5) .. " | " .. in_data())
check("(it can be, now)", bundle.install() == b.shim and bundle.loads(b.shim))
os.remove(DL)
check("installing again reuses it: nothing is downloaded", bundle.install() == b.shim)
H.write_file(b.shim, "broken again")
local shim4, why4 = bundle.install()
check("a failed download: what was there is as it was", shim4 == nil and tostring(why4):find("download failed", 1, true) ~= nil
    and in_data() == before and H.slurp(b.shim) == "broken again", why4)
os.execute(("rm -rf %q %q"):format(b.dir, base .. "-fake"))
if disk then os.execute(("rm %q && rm -rf %q"):format(data .. "/luamemo/native", disk)) end
end)

section("a real bundle installs and runs the embedder", function()
io.write("\n--- the real runtime ---\n")
local real, model = os.getenv("MEMO_LIVE_GGUF_BUNDLE"), os.getenv("MEMO_GGUF_MODEL")
if not (real and H.slurp(real) and model and H.slurp(model)) then
    io.write("[SKIP] MEMO_LIVE_GGUF_BUNDLE (a built bundle) and MEMO_GGUF_MODEL needed\n"); return
end
if not tostring(real):find(platform, 1, true) then io.write("[SKIP] the bundle is for another platform\n"); return end
os.execute(("cp %q %q"):format(real, DL))
ship({ [platform] = { sha256 = sha(DL), asset = ASSET } })
local shim, why = bundle.install(nil, { say = function(l) io.write("  ", l, "\n") end })
check("installs: checksum matches, unpacked, loads", shim ~= nil and bundle.loads(shim), why)
if not shim then return end
check("… into the data directory, per version and platform", shim:find(data .. "/luamemo/native/" .. VERSION
    .. "-" .. platform, 1, true) == 1, shim)
local code = 'package.path="./?.lua;./?/init.lua;"..package.path local e = require("luamemo.embedders.gguf_ffi") '
    .. 'local ok, err = e.selftest({}) io.write(ok and ("OK " .. tostring(e.dim({}))) or ("ERR " .. tostring(err)))'
-- (llama.cpp logs to stderr; H.sh folds stderr in — the subshell keeps it out.)
local out = sh(("(MEMO_GGUF_SHIM=%q MEMO_GGUF_MODEL=%q %q -e %q 2>/dev/null)"):format(shim, model, H.lua_bin(), code))
check("the GGUF embedder runs on the prebuilt runtime (selftest)", out:match("^OK %d+") ~= nil, out)
local again = bundle.install()
check("installing again reuses it (no download)", again == shim)
end)

section("a shim built before 0.5.0 is recognised", function()
io.write("\n--- a stale shim ---\n")
-- Before 0.5.0 the shim had no lmembed_last_truncated and failed on any text longer than
-- the context; an upgrade keeps one built in the data directory.
local ffi_shim = require("luamemo.embedders.native.ffi_shim")
local old = setmetatable({}, { __index = function(_, k) error("undefined symbol: " .. k) end })
check("stale(): a library without lmembed_last_truncated", ffi_shim.stale(old)
    and not ffi_shim.stale({ lmembed_last_truncated = function() return 0 end }))
check("… its message names the fix", ffi_shim.STALE:find("build.sh", 1, true)
    and ffi_shim.STALE:find("memo gguf install", 1, true))
if (sh("command -v cc")) == "" then T.pass("SKIP: no C compiler for a stand-in shim"); return end
local src, so = base .. "-old.c", base .. "-old.so"
local f = assert(io.open(src, "w"))
f:write("int lmembed_dim(void *h) { (void) h; return 768; }\n"); f:close()
local _, cc = sh(("cc -shared -fPIC -o %q %q"):format(so, src))
local loads, stale = bundle.loads(so)
check("loads(): a pre-0.5.0 shim loads, and is reported stale", cc == 0 and loads and stale)
local here = os.getenv("LUAMEMO_TEST_GGUF_SHIM") or require("luamemo.embedders.native.ffi_shim").shim_path()
if require("luamemo.util").exists(here) then
    local l2, s2 = bundle.loads(here)
    check("loads(): this checkout's shim is current", l2 and not s2)
end
local out = sh(("MEMO_GGUF_SHIM=%q ./cli/memo gguf status 2>&1"):format(so))
check("memo gguf status says it was built before 0.5.0 and how to fix it",
    out:find("built before luamemo 0.5.0", 1, true) ~= nil, out)
os.remove(src); os.remove(so)
end)

os.execute(("rm -rf %q %q"):format(data, releases))
finish()
