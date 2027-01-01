-- luamemo.nn.install — getting the own engine's C kernels (nnkern.so) onto this machine: `memo nn install`.
-- They go to the one place luamemo.nn.kernels looks, <data dir>/native/nnkern.so, by a rename: a process that has the old
-- library open keeps it. From this release's archive where there is one for this machine (luamemo.native.prebuilt), and
-- it holds several builds, each for other instruction sets; else built from the package's source (nnkern/build.sh, one
-- C file), with the compiler of this machine.
--
--   choose(dir)              of the builds in `dir`, the one for the most instruction sets among those this CPU has
--                            → its path, its kernels | nil, why (the last one's reason: none can be used here)
--   install({ build, say })  → the library's path, its kernels | nil, why. build: from source, whatever the release has.
--                            A download that fails, or is not the file expected, ends it: nothing is built in its place
--                            unasked. say(line): what is being done

local util = require("luamemo.util")
local kernels = require("luamemo.nn.kernels")
local prebuilt = require("luamemo.native.prebuilt")

local M = {}

function M.choose(dir)
    local best, path, most, why = nil, nil, -1, dir .. " holds no library"
    for _, name in ipairs(require("luamemo.native.fs").names(dir) or {}) do
        if name:find("%.so$") then
            -- (load refuses one the CPU can't run before anything of it runs)
            local k, kwhy = kernels.load({ kernels = "native", path = dir .. "/" .. name })
            if k then
                local _, sets = k.isa_built:gsub("[^,]+", "")
                if sets > most then best, path, most = k, dir .. "/" .. name, sets end
            else why = kwhy end
        end
    end
    if not best then return nil, why end
    return path, best
end

-- Of the builds in `dir` this CPU's best, put at `dest` → dest, its kernels | nil, why, "unusable" (none can be used here)
local function take(dir, dest)
    local path, got = M.choose(dir)   -- (got: its kernels, or why there is none)
    if not path then return nil, "none of the release's builds can be used here (" .. got .. ")", "unusable" end
    local ok, why = os.rename(path, dest)
    if not ok then return nil, ("couldn't put it at %s: %s"):format(dest, tostring(why)) end
    return dest, got
end

-- → dest, its kernels | nil, why
local function from_source(dest, say)
    local script, where = prebuilt.shipped("nnkern/build.sh")
    if not script then return nil, "building it needs " .. where end
    local cc = (util.env("CC") or "cc"):match("%S+")
    if util.sh("command -v " .. util.shell_quote(cc)) == "" then
        return nil, ("building it needs a C compiler, GCC 9 or newer or Clang; %s is not here"):format(cc)
    end
    say("building " .. dest .. " with " .. cc .. " (this takes up to a minute)")
    if not util.exec_ok(os.execute("bash " .. util.shell_quote(script))) then return nil, "the build failed (above)" end
    local k, why = kernels.load({ kernels = "native" })
    if not k then return nil, why end
    return dest, k
end

function M.install(opts)
    opts = opts or {}
    local refusal = util.no_place_to_install()
    if refusal then return nil, refusal end
    local say = opts.say or function() end
    local dest = kernels.default_path()
    if opts.build then return from_source(dest, say) end
    local e, why = prebuilt.entry("nnkern")
    if e then
        local path, got, fault = prebuilt.unpacked(e, dest:match("^(.*)/"), say, function(dir) return take(dir, dest) end)
        if fault == "download" then return nil, got .. " — memo nn install --build builds it from source" end
        if fault ~= "unusable" then return path, got end
        why = got
    end
    say(why .. ": building it from source")
    return from_source(dest, say)
end

return M
