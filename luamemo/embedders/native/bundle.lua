-- luamemo/embedders/native/bundle.lua — the prebuilt GGUF runtime (gguf_shim.so with the
-- llama.cpp libraries it needs), downloaded from this release's GitHub assets instead of
-- built (owner, 2026-10-15; luamemo.native.prebuilt downloads and checks it). Installed into
-- ~/.local/share/luamemo/native/<version>-<platform>/; MEMO_GGUF_SHIM points luamemo at it.
-- Without one for this machine (a checkout, another platform) the shim is built from source
-- (gguf/build.sh) as before.

local M = {}

local util = require("luamemo.util")
local prebuilt = require("luamemo.native.prebuilt")

-- The llama.cpp release the shim is built and tested against (eval/release/gguf_bundle.sh
-- builds the prebuilt runtime from it; memo calibrate's build-from-source steps name it).
M.LLAMA_TAG = "b11829"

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

--- The bundle for this machine and release: prebuilt.entry's, with its dir and shim, or
--- nil, why (no checksum shipped — a checkout or another platform; an unsuited CPU).
function M.available(version)
    version = version or require("luamemo").VERSION
    local b, why = prebuilt.entry("gguf", version)
    if not b then
        return nil, ("%s — build it from source: %s"):format(why, require("luamemo.embedders.native.ffi_shim").build_hint())
    end
    local cok, cerr = M.cpu_ok(b.platform)
    if not cok then return nil, cerr end
    local refusal = util.no_place_to_install()
    if refusal then return nil, refusal end
    b.dir = ("%s/native/%s-%s"):format(util.data_dir(), version, b.platform)
    b.shim = b.dir .. "/" .. b.name .. "/gguf_shim.so"
    return b
end

--- Download, check and unpack the bundle, and put it in place when it loads. → the shim's path, or
--- nil, why: then nothing of it is left, and what was installed is as it was. An installed bundle
--- that loads is reused.
function M.install(version, opts)
    local b, why = M.available(version)
    if not b then return nil, why end
    if util.exists(b.shim) and M.loads(b.shim) then return b.shim end
    return prebuilt.unpacked(b, util.data_dir() .. "/native", opts and opts.say, function(dir)
        if not M.loads(dir .. "/gguf_shim.so") then
            return nil, "the prebuilt runtime doesn't load on this machine: " .. b.asset
        end
        local home, old = b.dir .. "/" .. b.name, dir .. ".old"
        util.private_dir(b.dir)
        os.rename(home, old)   -- (one that doesn't load any more, if any: it goes with the temporary folder)
        local ok, rerr = os.rename(dir, home)
        if not ok then
            os.rename(old, home)
            return nil, ("couldn't put it at %s: %s"):format(home, tostring(rerr))
        end
        return b.shim
    end)
end

--- Does the shim load here (in a separate luajit, so a crash can't take memo down)?
--- → loads, stale (it loads but was built before luamemo 0.5.0: ffi_shim.stale).
function M.loads(path)
    local code = ("local ffi = require('ffi'); local ok, lib = pcall(ffi.load, %q); "
        .. "if not ok then io.write('NO') return end; "
        .. "ffi.cdef('int lmembed_last_truncated(void * handle);'); "
        .. "io.write(pcall(function() return lib.lmembed_last_truncated end) and 'OK' or 'OLD')"):format(path)
    local out = util.sh(("%s -e %s"):format(util.shell_quote(os.getenv("MEMO_LUA") or "luajit"), util.shell_quote(code)))
    return out == "OK" or out == "OLD", out == "OLD"
end

return M
