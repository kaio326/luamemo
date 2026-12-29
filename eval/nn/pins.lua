-- eval/nn/pins.lua — another program's answers, pinned in eval/fixtures: what the scripts that record them
-- (gen_bpe_fixture.lua, gen_spbpe_fixture.lua, gen_nn_fixture.lua) and the tests that read them share. Development
-- only, never shipped.
--
--   P.args(usage, names)   the script's command line → { ["--name"] = value, check = true | false }. Each of `names`
--                          takes a value and is needed; --check-only (check) may be there. Anything else is `usage` and
--                          exit 2: a mistyped --check-only would overwrite what it was meant to check
--   P.fail(why)            says why; exit 1
--   P.tmpdir()             → a new empty directory, the caller's to remove
--   P.write(path, s)       the file, replaced
--   P.lines_of(cmd)        → the lines a command prints; one that fails ends the script
--   P.h16(s)               → how an answer is pinned: the first 16 hex digits of its SHA-256
--   P.read(path)           → a pinned file's lines, without its comments (#)
--   P.texts(numbers)       → the texts a check fails for, to be shown: how many and the first 8 ("" for none)
--   P.save(files, args)    files: { [path] = text }, written; with --check-only only compared with what is there. args:
--                          what P.args gave; without it an error, as a script that left it out would overwrite the pins
--                          → the exit code: 0 written, or all the same; 1 a file differs (each is named)

local sodium = require("luamemo.native.sodium")
local util = require("luamemo.util")

local P = {}

function P.args(usage, names)
    local args, takes_value, check, i = {}, {}, false, 1
    for _, name in ipairs(names) do takes_value[name] = true end
    while arg[i] do
        if arg[i] == "--check-only" then check = true
        elseif takes_value[arg[i]] and arg[i + 1] then args[arg[i]] = arg[i + 1]; i = i + 1
        else break end
        i = i + 1
    end
    local understood = arg[i] == nil
    for _, name in ipairs(names) do understood = understood and args[name] ~= nil end
    if not understood then
        io.stderr:write("usage: ", usage, "\n")
        os.exit(2)
    end
    args.check = check
    return args
end

function P.fail(why)
    io.stderr:write(arg[0], ": ", why, "\n")
    os.exit(1)
end

function P.tmpdir()
    local dir = util.sh("mktemp -d")
    if dir == "" then P.fail("mktemp -d failed") end
    return dir
end

function P.write(path, s)
    local f = assert(io.open(path, "wb"))
    f:write(s)
    f:close()
end

function P.lines_of(cmd)
    local p, out = assert(io.popen(cmd .. '; echo "@@EXIT=$?"')), {}      -- (close() does not say how the command ended)
    for line in p:lines() do out[#out + 1] = line end
    p:close()
    if table.remove(out) ~= "@@EXIT=0" then P.fail("this failed: " .. cmd) end
    return out
end

function P.h16(s) return util.to_hex(sodium.sha256(s):sub(1, 8)) end

function P.read(path)
    local out = {}
    for line in io.lines(path) do
        if line:sub(1, 1) ~= "#" then out[#out + 1] = line end
    end
    return out
end

function P.texts(numbers)
    if #numbers == 0 then return "" end
    return #numbers .. " texts: " .. table.concat(numbers, ", ", 1, math.min(#numbers, 8))
end

function P.save(files, args)
    if type(args) ~= "table" or type(args.check) ~= "boolean" then error("pins.save: what pins.args gave is needed", 2) end
    local code = 0
    for path, text in pairs(files) do
        if not args.check then
            os.execute("mkdir -p " .. util.shell_quote(path:match("^(.*)/")))
            P.write(path, text)
            print(("%s: written, %d bytes"):format(path, #text))
        elseif util.read_file(path) == text then
            print(path .. ": the same")
        else
            code = 1
            print(path .. ": differs from what this script gives now")
        end
    end
    return code
end

return P
