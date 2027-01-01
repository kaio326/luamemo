-- eval/tests/test_nn_install.lua — getting the own engine's C kernels (plan 9.3): luamemo.nn.install, `memo nn`, the
-- archive a release holds (luamemo.native.prebuilt) and what the release's scripts write.
--
-- The "release" is a file:// directory here (prebuilt.REPO_URL) and its archive holds stand-in libraries
-- (NT.stand_in), each of which says what it is built for and what this CPU has: the one installed is then known by
-- k.isa_built. Each install runs in a process of its own, as memo's does: a library loaded once stays loaded. The
-- compiler is a stand-in too (but for the CPU probe), which "builds" a library made before: the real build of
-- nnkern.c is test_nn_kernels', and the whole way through an installed rock eval/release/smoke.sh's (test_rock).
--
--   luajit eval/tests/run.lua --only nn_install

package.path = "./?.lua;./?/init.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("nn install")
local check, section = T.check, T.section
local NT = require("eval.nn.nn_test")
local prebuilt = require("luamemo.native.prebuilt")
local util = require("luamemo.util")
local q = util.shell_quote

local base = H.project("nn_install")
local VERSION = require("luamemo").VERSION
local platform = prebuilt.platform()
local V2, V3, V4, VNNI = 0x01, 0x02, 0x04, 0x08
local have_cc = (H.sh("command -v cc")) ~= ""

-- a data directory of its own for each case; where its library goes; everything in it, and what an install leaves
local function data(name) return base .. "/" .. name end
local function lib_of(name) return data(name) .. "/luamemo/native/nnkern.so" end
local function left_in(name) return (H.sh(("cd %s && find . -mindepth 1 | LC_ALL=C sort"):format(q(data(name) .. "/luamemo")))) end
local ONLY_LIB = "./native\n./native/nnkern.so"

-- The release another process sees (H.prebuilt_release): this page and these checksums
local function release(sums) return H.prebuilt_release(base .. "/release.lua", sums, "file://" .. base .. "/page") end

-- In a process of its own: install from that release → its output (the lines it says, then "ok <sets>" or
-- "refused: <why>"). env: for the shell (CC=…); first: Lua code that runs before
local function install(name, o)
    H.write_file(base .. "/install.lua", ([[
package.path = "./?.lua;./?/init.lua;" .. package.path
%s
local path, k = require("luamemo.nn.install").install({ build = %s, say = print })
if path then
    assert(path == require("luamemo.nn.kernels").default_path())
    print("ok " .. k.isa_built)
else print("refused: " .. k) end
]]):format(o.first or "", tostring(o.build == true)))
    return (H.sh(("%s %s XDG_DATA_HOME=%s %s %s 2>&1"):format(release(o.sums), o.env or "", q(data(name)), q(H.lua_bin()),
        q(base .. "/install.lua"))))
end
-- memo nn ARGS on that release, with this data directory → its output, its exit code
local function memo(name, args, o)
    return H.sh(("%s %s XDG_DATA_HOME=%s ./cli/memo nn %s 2>&1"):format(release(o and o.sums), o and o.env or "",
        q(data(name)), args))
end
-- What the library installed there says it is built for, asked by a process of its own
local function installed(name)
    return (H.sh(("XDG_DATA_HOME=%s %s -e %s 2>&1"):format(q(data(name)), q(H.lua_bin()), q([[
        package.path = "./?.lua;./?/init.lua;" .. package.path
        local k, why = require("luamemo.nn.kernels").load({ kernels = "native" })
        io.write(k and "built for " .. k.isa_built or why)]]))))
end

-- The release's archive: a folder of the files `make` puts in it → its checksums as Lua text. Packed by another user, as
-- a release's is, where this tar can say so (GNU's)
local OTHER = (H.sh("tar --version")):find("GNU", 1, true) and "--owner=1001 --group=1001" or ""
local ASSET = ("luamemo-nnkern-%s-%s.tar.gz"):format(VERSION, tostring(platform))
local PAGE = base .. "/page/releases/download/v" .. VERSION
local function publish(make)
    local name = ASSET:gsub("%.tar%.gz$", "")
    local stage = base .. "/stage"
    H.sh(("rm -rf %s && mkdir -p %s %s"):format(q(stage), q(stage .. "/" .. name), q(PAGE)))
    make(stage .. "/" .. name)
    H.sh(("tar %s -czf %s -C %s %s"):format(OTHER, q(PAGE .. "/" .. ASSET), q(stage), q(name)))
    return ("{ version = %q, nnkern = { [%q] = { asset = %q, sha256 = %q } } }"):format(VERSION, platform, ASSET,
        H.sha256_file(PAGE .. "/" .. ASSET))
end
-- A compiler that does `action` (bash; $out: the file it is to write) when it is given `source`, and is cc for everything
-- else → its path
local function stand_in_cc(name, source, action)
    local path = base .. "/" .. name
    H.write_file(path, ([[#!/usr/bin/env bash
out=""; prev=""
for a in "$@"; do [ "$prev" = -o ] && out="$a"; prev="$a"; done
case "$*" in
    *%s*) %s ;;
    *) exec cc "$@" ;;
esac
]]):format(source, action))
    H.sh("chmod +x " .. q(path))
    return path
end
-- One that "builds" `lib` from nnkern.c (the CPU probe is cc's); <its path>.log gets each build's arguments, a line each
local function compiler(name, lib)
    return stand_in_cc(name, "nnkern.c", ('echo "$*" >> %s; cp %s "$out"'):format(q(base .. "/" .. name .. ".log"), q(lib)))
end
local function builds(name) return H.slurp(base .. "/" .. name .. ".log") or "" end

section("a checkout has nothing prebuilt: memo nn says what there is and how to get it", function()
    for _, args in ipairs({ "", "status" }) do
        local out, code = memo("none", args)
        check(("memo nn %s: no library, the source beside this luamemo, nothing prebuilt; exit 0"):format(args), code == 0
            and out:find("no native library at " .. lib_of("none"), 1, true) and out:find("memo nn install", 1, true)
            and out:find("source:    [^\n]*/nnkern/build%.sh\n") and out:find("prebuilt:  none", 1, true), out)
    end
    for _, args in ipairs({ "status now", "instal", "install --buidl", "install --build twice", "install now" }) do
        local out, code = memo("none", args)
        check("memo nn " .. args .. ": a usage error, exit 2, nothing installed", code == 2
            and out:find("memo nn --help", 1, true) and not util.exists(lib_of("none")), out)
    end
    local out, code = memo("none", "install", { env = "CC=no-such-compiler" })
    check("install without a compiler: exit 1, naming what it looked for and what is needed", code == 1
        and out:find("nothing prebuilt for", 1, true) and out:find("C compiler", 1, true)
        and out:find("no-such-compiler is not here", 1, true), out)
    out = H.sh("XDG_DATA_HOME=here ./cli/memo nn install 2>&1")
    check("a data directory that depends on the working directory: no place to install it", out:find("no place to install it", 1, true)
        and not util.exists_path("here"), out)
end)

if not have_cc then
    io.write("[SKIP] no C compiler for the stand-in libraries\n")
    T.finish()
end

section("from source, where the release has nothing for this machine", function()
    local cc = compiler("cc-good", NT.stand_in(base .. "/good.so", { built = V2, cpu = V2 }))
    local out = install("source", { env = "CC=" .. q(cc) })
    check("built, loaded and in its place, and why it was built is said", out:find("nothing prebuilt for", 1, true)
        and out:find("building it from source", 1, true) and out:find("ok v2", 1, true)
        and installed("source") == "built for v2", out)
    check("… and a warning of this compiler would not have stopped it", builds("cc-good"):find("-ffp-contract=off", 1, true)
        and not builds("cc-good"):find("-Werror", 1, true), builds("cc-good"))
    out = install("fails", { env = "CC=false" })
    check("a build that fails: said, nothing installed", out:find("refused: the build failed", 1, true)
        and not util.exists(lib_of("fails")), out)
    cc = compiler("cc-old", NT.stand_in(base .. "/old.so", { abi = 1 }))
    out = install("old", { env = "CC=" .. q(cc) })
    check("a library that can't be used is not called installed", out:find("refused: ", 1, true) and out:find("built for ABI 1", 1, true), out)
end)

if not platform then
    io.write("[SKIP] no release has an archive for this machine\n")
    T.finish()
end

section("from the release: checked, the build for the most of what this CPU has, in place by a rename", function()
    local cpu = V2 + V3 + V4
    local sums = publish(function(dir)
        NT.stand_in(dir .. "/nnkern-a.so", { built = V2, cpu = cpu })
        NT.stand_in(dir .. "/nnkern-b.so", { built = V2 + V3, cpu = cpu })
        NT.stand_in(dir .. "/nnkern-c.so", { built = V2 + V3 + V4 + VNNI, cpu = cpu })   -- (more than this CPU has)
        NT.stand_in(dir .. "/nnkern-d.so", { built = 0, cpu = cpu })
        H.write_file(dir .. "/LICENSE", "text")
    end)
    -- an older library is there, and a process that has it open keeps it: another file takes its name
    H.sh("mkdir -p " .. q(data("release") .. "/luamemo/native"))
    NT.stand_in(lib_of("release"), { abi = 1 })
    local refused = installed("release")
    check("(the older one is refused, naming memo nn install)", refused:find("built for ABI 1", 1, true)
        and refused:find("memo nn install", 1, true), refused)
    H.sh(("ln %s %s"):format(q(lib_of("release")), q(base .. "/open.so")))
    local before = H.sha256_file(base .. "/open.so")
    local out = install("release", { sums = sums, env = "CC=no-such-compiler" })
    check("the one for v2,v3: not the baseline's, not one this CPU can't run", out:find("ok v2,v3\n?$") ~= nil
        and installed("release") == "built for v2,v3", out)
    check("without a compiler, and nothing built", not out:find("building", 1, true), out)
    check("the library is the only thing left there", left_in("release") == ONLY_LIB, left_in("release"))
    check("the older file is as it was for whoever has it open", H.sha256_file(base .. "/open.so") == before
        and H.sha256_file(lib_of("release")) ~= before)
    out = memo("release", "status", { sums = sums })
    check("memo nn status: usable, what it is built for, what this CPU has, what the release holds",
        out:find("can be used; built for v2,v3 (this CPU has v2,v3,v4)", 1, true)
        and out:find("prebuilt:  " .. ASSET .. " — memo nn install", 1, true), out)

    -- the first thing luamemo does on a machine
    local code
    out, code = memo("first", "install", { sums = sums, env = "CC=no-such-compiler" })
    check("memo nn install: downloaded, and where it is and what it is built for", code == 0 and out:find("downloading ", 1, true)
        and out:find("installed: " .. lib_of("first") .. ", built for v2,v3", 1, true), out)
    local modes = H.sh(("ls -ld %s %s | cut -c1-10"):format(q(data("first") .. "/luamemo"), q(data("first") .. "/luamemo/native")))
    check("… in a data directory nobody else can read", modes == "drwx------\ndrwx------", modes)
    -- (tar gives files to another user only when root runs it; in CI that is eval/release/smoke.sh's check)
    if H.sh("id -u") ~= "0" or OTHER == "" then
        io.write("[SKIP] whose the library is: needs root and GNU tar\n")
    else
        local owner = H.sh(("ls -ln %s | awk '{ print $3 }'"):format(q(lib_of("first"))))
        check("… and this user's, whoever packed the archive", owner == "0", owner)
    end

    -- native/ on another disk than the data directory
    local disk = H.other_disk()
    if disk then
        H.sh(("mkdir -p %s && ln -s %s %s"):format(q(data("disk") .. "/luamemo"), q(disk), q(data("disk") .. "/luamemo/native")))
        out = install("disk", { sums = sums, env = "CC=no-such-compiler" })
        local there = H.sh("ls -A " .. q(disk))
        check("its folder on another disk: installed there, nothing beside it", out:find("ok v2,v3\n?$") ~= nil
            and there == "nnkern.so", out .. " | " .. there)
        H.sh("rm -rf " .. q(disk))
    else io.write("[SKIP] no second filesystem here to load a library from\n") end

    local cc = compiler("cc-asked", NT.stand_in(base .. "/asked.so", { built = V2, cpu = cpu }))
    out = install("asked", { sums = sums, build = true, env = "CC=" .. q(cc) })
    check("--build: from source though the release has one", not out:find("downloading", 1, true) and out:find("ok v2\n?$") ~= nil
        and installed("asked") == "built for v2", out)
    out, code = memo("asked-memo", "install --build", { sums = sums, env = "CC=" .. q(cc) })
    check("… memo nn install --build too", code == 0 and not out:find("downloading", 1, true)
        and out:find(", built for v2\n?$") and installed("asked-memo") == "built for v2", out)

    -- interrupted (Ctrl-C arrives as an error) with the archive unpacked
    out = install("cut", { sums = sums, first = 'require("luamemo.nn.install").choose = function() error("interrupted!", 0) end' })
    check("interrupted: it ends there, and nothing is left", out:find("interrupted!", 1, true) and not out:find("refused", 1, true)
        and left_in("cut") == "./native", out .. " | " .. left_in("cut"))

    -- something is in the library's place that a rename can't replace
    H.sh("mkdir -p " .. q(lib_of("blocked") .. "/x"))
    local blocked = "./native\n./native/nnkern.so\n./native/nnkern.so/x"
    out = install("blocked", { sums = sums, env = "CC=" .. q(cc) })
    check("a folder in its place: refused, without advice that can't help; nothing left", out:find("refused: couldn't put it at "
        .. lib_of("blocked"), 1, true) and not out:find("--build", 1, true) and left_in("blocked") == blocked, out)
    out = install("blocked", { sums = sums, build = true, env = "CC=" .. q(cc) })
    check("… built: refused too, and nothing put into the folder", out:find("is a folder", 1, true)
        and out:find("refused: the build failed", 1, true) and left_in("blocked") == blocked, out .. " | " .. left_in("blocked"))

    -- a file that is not the one expected
    local wrong = sums:gsub('sha256 = "%x+"', 'sha256 = "' .. ("0"):rep(64) .. '"')
    out = install("release", { sums = wrong, env = "CC=" .. q(cc) })
    check("another file than the checksum's: refused, nothing built in its place, and how to build it", out:find("refused: ", 1, true)
        and out:find("doesn't match the checksum", 1, true) and out:find("memo nn install --build", 1, true)
        and not out:find("building", 1, true), out)
    check("… and what was installed stays, with nothing beside it", installed("release") == "built for v2,v3"
        and left_in("release") == ONLY_LIB, left_in("release"))
    -- a release of another version is not this one's
    out = install("other", { sums = (sums:gsub("version = %b\"\"", 'version = "0.0.1"')), env = "CC=no-such-compiler" })
    check("checksums of another version are never used", not out:find("downloading", 1, true) and out:find("nothing prebuilt", 1, true), out)
    -- nothing at the address
    os.remove(PAGE .. "/" .. ASSET)
    out = install("gone", { sums = sums, env = "CC=" .. q(cc) })
    check("a download that fails: refused, nothing built unasked, nothing left", out:find("refused: download failed", 1, true)
        and out:find("memo nn install --build", 1, true) and not out:find("building", 1, true) and left_in("gone") == "./native", out)
    check("(the compiler ran twice, for the two --build)", select(2, builds("cc-asked"):gsub("\n", "")) == 2, builds("cc-asked"))
end)

section("a CPU that can only use the baseline's build gets it, without a compiler", function()
    local sums = publish(function(dir)
        NT.stand_in(dir .. "/nnkern-a.so", { built = 0, cpu = 0 })
        NT.stand_in(dir .. "/nnkern-b.so", { built = V2, cpu = 0 })
    end)
    local out, code = memo("baseline", "install", { sums = sums, env = "CC=no-such-compiler" })
    check("installed, for any CPU of this kind", code == 0 and out:find(", built for any CPU of this kind\n?$")
        and left_in("baseline") == ONLY_LIB, out)
    out = memo("baseline", "status", { sums = sums })
    check("… and memo nn says so", out:find("can be used; built for any CPU of this kind (this CPU has no more than that)", 1, true), out)
end)

section("an archive none of whose builds can be used here: built from source instead", function()
    local cc = compiler("cc-here", NT.stand_in(base .. "/here.so", { built = V2, cpu = V2 }))
    for what, case in pairs({
        ["no library that loads (another C library's)"] = { "can't be loaded", function(dir) H.write_file(dir .. "/nnkern-a.so", "not a library") end },
        ["only builds for more than this CPU has"] = { "does not have (v3)", function(dir) NT.stand_in(dir .. "/nnkern-a.so", { built = V3, cpu = V2 }) end },
        ["no library at all"] = { "holds no library", function(dir) H.write_file(dir .. "/LICENSE", "text") end },
    }) do
        local name = "unusable-" .. what:gsub("%W", "")
        local out = install(name, { sums = publish(case[2]), env = "CC=" .. q(cc) })
        check(what .. ": why is said, without naming the command that runs, then built", out:find(case[1], 1, true)
            and out:find("building it from source", 1, true) and not out:find("memo nn install", 1, true) and out:find("ok v2\n?$") ~= nil
            and installed(name) == "built for v2" and left_in(name) == ONLY_LIB, out)
    end
    local sums = publish(function() end)
    H.write_file(PAGE .. "/" .. ASSET, "no archive")
    local out = install("junk", { sums = (sums:gsub('sha256 = "%x+"', 'sha256 = "' .. H.sha256_file(PAGE .. "/" .. ASSET) .. '"')),
        env = "CC=" .. q(cc) })
    check("an archive that doesn't unpack: refused, nothing left", out:find("refused: unpacking ", 1, true)
        and left_in("junk") == "./native", out)
end)

section("nnkern/build.sh: into a file for other machines, and what this CPU's own build is", function()
    local cc = compiler("cc-out", NT.stand_in(base .. "/out.so", {}))
    local function build(args, c) return H.sh(("CC=%s XDG_DATA_HOME=%s bash nnkern/build.sh %s 2>&1"):format(q(c or cc), q(data("out")), args)) end
    local out, code = build("--portable --out " .. q(base .. "/elsewhere.so"))
    check("--out FILE: there, and nothing in the data directory", code == 0 and util.exists(base .. "/elsewhere.so")
        and not util.exists_path(data("out")), out)
    out, code = build("--out")
    check("--out without a file: a usage error", code == 2 and out:find("--out needs a file", 1, true), out)
    if jit.arch == "x64" then
        out = build("--isa v2,v3 --flags --out x")
        check("--out: not tuned for the CPU it is built on", not out:find("native", 1, true) and out:find("-mavx2", 1, true), out)
        -- a compiler whose CPU probe answers as another CPU would
        local function probed(sets)
            return build("--flags", stand_in_cc("cc-" .. sets:gsub(",", "-"), "isa_probe.c",
                ([[printf '#!/bin/sh\necho %s\n' > "$out"; chmod +x "$out"]]):format(sets)))
        end
        out = probed("v2,v3,v4")
        check("a CPU with AVX-512 but no VNNI gets the AVX2 build, and it is said", out:find("built without v4", 1, true)
            and out:find("-mavx2", 1, true) and not out:find("-mavx512", 1, true), out)
        out = probed("v2,v3,v4,avxvnni")
        check("… with what else it has", out:find("-mavxvnni", 1, true) and not out:find("-mavx512", 1, true), out)
        out = probed("v2,v3,v4,vnni512")
        check("… and with VNNI the AVX-512 one", out:find("-mavx512f", 1, true) and out:find("-mavx512vnni", 1, true)
            and not out:find("built without", 1, true), out)
        out = build("--isa v2,v3,v4 --flags")
        check("--isa builds it all the same", out:find("-mavx512f", 1, true) ~= nil, out)
    end
end)

section("write_bundles.lua: a release's checksums of both kinds, where prebuilt reads them", function()
    local dir, out_file = base .. "/sums", base .. "/prebuilt_sums.lua"
    local function write(files)
        H.sh(("rm -rf %s %s && mkdir -p %s"):format(q(dir), q(out_file), q(dir)))
        for name, sum in pairs(files) do H.write_file(dir .. "/" .. name .. ".sha256", sum .. "  " .. name .. "\n") end
        return H.sh(("%s eval/release/write_bundles.lua %s %s %s 2>&1"):format(q(H.lua_bin()), VERSION, q(dir), q(out_file)))
    end
    local A, B, C = ("a1"):rep(32), ("b2"):rep(32), ("c3"):rep(32)
    local gguf = ("luamemo-gguf-%s-linux-x86_64.tar.gz"):format(VERSION)
    local nn, nn2 = ("luamemo-nnkern-%s-linux-x86_64.tar.gz"):format(VERSION), ("luamemo-nnkern-%s-macos-arm64.tar.gz"):format(VERSION)
    local out, code = write({ [gguf] = A, [nn] = B, [nn2] = C:upper() })
    local sums = code == 0 and dofile(out_file) or {}
    check("each archive under its kind and platform", code == 0 and sums.version == VERSION
        and sums.gguf["linux-x86_64"].sha256 == A and sums.gguf["linux-x86_64"].asset == gguf
        and sums.nnkern["linux-x86_64"].sha256 == B and sums.nnkern["macos-arm64"].sha256 == C
        and sums.nnkern["macos-arm64"].asset == nn2 and sums.gguf["macos-arm64"] == nil, out)
    package.loaded["luamemo.native.prebuilt_sums"] = sums
    for kind, asset in pairs({ gguf = gguf, nnkern = nn }) do
        local real = prebuilt.platform
        prebuilt.platform = function() return "linux-x86_64" end
        local e, why = prebuilt.entry(kind)
        prebuilt.platform = real
        check("… and prebuilt.entry finds " .. kind .. "'s", e and e.asset == asset and e.name == asset:gsub("%.tar%.gz$", "")
            and e.url == ("%s/releases/download/v%s/%s"):format(prebuilt.REPO_URL, VERSION, asset), why)
    end
    package.loaded["luamemo.native.prebuilt_sums"] = nil
    out, code = write({ [gguf] = A })
    check("a release without the kernels: refused", code == 1 and out:find("no luamemo%-nnkern") ~= nil and not util.exists(out_file), out)
    out, code = write({ [gguf] = A, [nn] = B, ["luamemo-nnkern-0.0.1-linux-arm64.tar.gz"] = C })
    check("an archive of another version: refused", code == 1 and out:find("0.0.1", 1, true) and not util.exists(out_file), out)
    out, code = write({ [gguf] = A, [nn] = B, [("luamemo-other-%s-linux-arm64.tar.gz"):format(VERSION)] = C })
    check("an archive of no known kind: refused", code == 1 and out:find("luamemo-other", 1, true) and not util.exists(out_file), out)
end)

T.finish()
