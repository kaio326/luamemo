-- luamemo.cli.nn
--
-- `memo nn [status]` — the C kernels of luamemo's own engine, which its language model (MEMO_GEN_MODEL gemma-4-E2B)
-- needs, and a .gguf with MEMO_GEN_BACKEND=nn: where they are, whether they can be used here and for which instruction
-- sets they are built, where nnkern/build.sh is, whether this release has them ready-built for this machine.
-- `memo nn install [--build]` — get them (luamemo.nn.install).
-- Exit: 0 ok, 1 not possible / failed, 2 usage.

local M = {}

local prebuilt = require("luamemo.native.prebuilt")
local kernels = require("luamemo.nn.kernels")

local function sets(names) return names == "" and "any CPU of this kind" or names end

local function status()
    io.write("The own engine's kernels\n")
    io.write("  library:   ", kernels.default_path(), "\n")
    local k, why = kernels.load({ kernels = "native" })
    if k then
        io.write("  state:     can be used; built for ", sets(k.isa_built), " (this CPU has ",
            k.isa_cpu == "" and "no more than that" or k.isa_cpu, ")\n")
    else
        io.write("  state:     ", why, "\n")
    end
    local script, where = prebuilt.shipped("nnkern/build.sh")
    io.write("  source:    ", script or "not found from here — get " .. where, "\n")
    local e, none = prebuilt.entry("nnkern")
    io.write("  prebuilt:  ", e and e.asset .. " — memo nn install" or "none — " .. none
        .. (script and "; memo nn install builds it" or ""), "\n")
    return 0
end

local function install(build)
    local path, k = require("luamemo.nn.install").install({ build = build,
        say = function(line) io.write("  ", line, "\n"); io.flush() end })
    if not path then
        io.stderr:write("memo nn install: ", k, "\n")
        return 1
    end
    io.write("  installed: ", path, ", built for ", sets(k.isa_built), "\n")
    return 0
end

function M.run(argv)
    local cmd, flag = argv[1] or "status", argv[2]
    local code
    if cmd == "status" and not flag then code = status()
    elseif cmd == "install" and (not flag or flag == "--build") and not argv[3] then code = install(flag ~= nil)
    else
        io.stderr:write("memo nn: ", table.concat(argv, " "), "? (memo nn --help)\n")
        code = 2
    end
    os.exit(code)
end

return M
