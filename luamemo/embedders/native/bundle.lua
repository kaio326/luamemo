-- luamemo/embedders/native/bundle.lua — the prebuilt GGUF runtime (gguf_shim.so with the
-- llama.cpp libraries it needs), downloaded from this release's GitHub assets instead of
-- built (owner, 2026-10-15). The checksums come with the rock (bundles.lua): a download
-- that doesn't match is refused. Installed into ~/.local/share/luamemo/native/<version>-
-- <platform>/; MEMO_GGUF_SHIM points luamemo at it. Without a checksum for this machine
-- (a checkout, another platform) the shim is built from source (gguf/build.sh) as before.

local M = {}

local util = require("luamemo.util")
local shq, sh = util.shell_quote, util.sh

M.REPO_URL = "https://github.com/kaio326/luamemo"
-- The llama.cpp release the shim is built and tested against (eval/release/gguf_bundle.sh
-- builds the prebuilt runtime from it; memo calibrate's build-from-source steps name it).
M.LLAMA_TAG = "b11829"

--- "<os>-<arch>" of this machine (linux-x86_64, macos-arm64, …), or nil, why.
function M.platform()
    local os_name = ({ Linux = "linux", Darwin = "macos" })[sh("uname -s")]
    local arch = ({ x86_64 = "x86_64", amd64 = "x86_64", arm64 = "arm64", aarch64 = "arm64" })[sh("uname -m")]
    if not (os_name and arch) then return nil, "no prebuilt runtime for " .. sh("uname -sm") end
    return os_name .. "-" .. arch
end

--- Can this CPU run the bundle? (Linux x86_64 is built for AVX2 / FMA / F16C.)
function M.cpu_ok(platform)
    if platform ~= "linux-x86_64" then return true end
    local f = io.open("/proc/cpuinfo", "r")
    if not f then return true end
    local info = f:read("*a"); f:close()
    local flags = info:match("\nflags%s*:([^\n]*)") or info:match("^flags%s*:([^\n]*)") or ""
    for _, need in ipairs({ "avx2", "fma", "f16c" }) do
        if not (" " .. flags .. " "):find(" " .. need .. " ", 1, true) then
            return false, "this CPU lacks " .. need .. " (the prebuilt runtime needs AVX2 / FMA / F16C)"
        end
    end
    return true
end

--- The bundle for this machine and release: { platform, asset, sha256, url, dir, shim } or
--- nil, why (no checksum shipped — a checkout or another platform; an unsuited CPU).
function M.available(version)
    version = version or require("luamemo").VERSION
    local platform, perr = M.platform()
    if not platform then return nil, perr end
    local ok_sums, sums = pcall(require, "luamemo.embedders.native.bundles")
    local entry = ok_sums and type(sums) == "table" and sums.version == version and sums[platform]
    if not (entry and entry.sha256 and entry.asset) then
        return nil, ("no prebuilt runtime for %s in luamemo %s (a checkout, or not built for it) — "
            .. "build it from source: %s"):format(platform, version,
            require("luamemo.embedders.native.ffi_shim").build_hint())
    end
    local cok, cerr = M.cpu_ok(platform)
    if not cok then return nil, cerr end
    -- (never installed into, or loaded from, a place that depends on the working directory)
    local refusal = require("luamemo.embedders.native.ffi_shim").data_dir_refusal()
    if refusal then return nil, "no place to install it: " .. refusal .. " — fix that first" end
    local dir = ("%s/native/%s-%s"):format(util.data_dir(), version, platform)
    return {
        platform = platform, asset = entry.asset, sha256 = entry.sha256:lower(),
        url = ("%s/releases/download/v%s/%s"):format(M.REPO_URL, version, entry.asset),
        dir = dir, shim = dir .. "/" .. entry.asset:gsub("%.tar%.gz$", "") .. "/gguf_shim.so",
    }
end

--- Download, check and unpack the bundle. → the shim's path, or nil, why. Nothing is
--- left behind on a failure; an installed bundle that loads is reused.
function M.install(version, opts)
    opts = opts or {}
    local b, why = M.available(version)
    if not b then return nil, why end
    local say = opts.say or function(_) end
    if util.exists(b.shim) and M.loads(b.shim) then return b.shim end
    if sh("command -v tar") == "" then return nil, "tar is needed to unpack the prebuilt runtime" end
    util.private_dir(b.dir, true)
    local tmp = b.dir .. "/." .. b.asset
    say("downloading " .. b.url)
    local ok, ferr = require("luamemo.fetch").get_release(b.url, tmp, b.sha256)   -- (HTTPS only; checked before kept)
    if not ok then return nil, ferr end
    local tok = util.exec_ok(os.execute(("tar -xzf %s -C %s"):format(shq(tmp), shq(b.dir))))
    os.remove(tmp)
    if not tok then return nil, "unpacking failed" end
    if not M.loads(b.shim) then return nil, "the prebuilt runtime doesn't load on this machine: " .. b.shim end
    return b.shim
end

--- Does the shim load here (in a separate luajit, so a crash can't take memo down)?
--- → loads, stale (it loads but was built before luamemo 0.5.0: ffi_shim.stale).
function M.loads(path)
    local code = ("local ffi = require('ffi'); local ok, lib = pcall(ffi.load, %q); "
        .. "if not ok then io.write('NO') return end; "
        .. "ffi.cdef('int lmembed_last_truncated(void * handle);'); "
        .. "io.write(pcall(function() return lib.lmembed_last_truncated end) and 'OK' or 'OLD')"):format(path)
    local out = sh(("%s -e %s"):format(shq(os.getenv("MEMO_LUA") or "luajit"), shq(code)))
    return out == "OK" or out == "OLD", out == "OLD"
end

return M
