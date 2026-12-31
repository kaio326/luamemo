-- eval/tests/test_models.lua — luamemo.models (plan Phase 5.4; D7): the models luamemo lists, installed from a copy
-- in luamemo's own releases and checked against the SHA-256 the install ships; luamemo.fetch, the one way a checked
-- download is made; `memo model status | install`.
--
-- The "release" is a file:// directory here (models.REPO_URL), and the listed model is a small one written at test
-- time: a download that matches is installed by renaming a new folder into place (no .part left behind, the NOTICE
-- written beside it); one that doesn't match, or isn't there, installs nothing; one that breaks off is gone on with, at
-- once and by the next install (a stand-in curl breaks it off); a damaged installed copy is reported and replaced by a new folder (a process that has the old files mapped keeps them); a data directory relative to
-- the working directory is refused; a setting names a listed model or a folder; Ctrl-C ends an install, and the curl of
-- one that was killed keeps the next one waiting.
--
-- Run: luajit eval/tests/run.lua --only models   (only through the runner)

package.path = "./?.lua;./?/init.lua;eval/?.lua;" .. package.path
local H = require("eval.tests._harness")
local T = H.new("models")
local check, section = T.check, T.section
local util = require("luamemo.util")
local models = require("luamemo.models")
local fetch = require("luamemo.fetch")

local base = H.tmp_path("models_" .. (os.time() % 100000))
local release = base .. "/release"
local sha = H.sha256_file   -- (the expected sums from libsodium directly, not from the function under test)
-- (without the models directory's lock file, which stays)
local function ls(dir) return (H.sh("LC_ALL=C ls -A " .. util.shell_quote(dir) .. " 2>/dev/null | grep -vx .lock")) end
local STAGE = ".tiny-model-ab12cd3.part"   -- (where an install gathers the files; what is left when it is cut short)
fetch.PAUSE = 0   -- (no waiting between two tries)

-- The listed model under test: a working static model (H.static_model), its three files published in the file://
-- release under their asset names (H.models_fixture).
H.static_model(base)
local entry, repo_url, publish = H.models_fixture(base, release)
models.REPO_URL = repo_url
table.insert(models.LIST, entry)

section("the list: every entry pinned", function()
    for _, e in ipairs(models.LIST) do
        if e ~= entry then
            local ok = e.name:match("^[%w%.%-]+$") and e.revision:match("^%x+$") and #e.revision == 40
                and (e.kind == "static" and type(e.dim) == "number" or e.kind == "language" and e.dim == nil)
                and e.licence and e.source:match("^https://") and e.notice and #e.files > 0
            for _, f in ipairs(e.files) do
                -- (GitHub: a release's file is under 2 GiB)
                ok = ok and f.sha256:match("^%x+$") and #f.sha256 == 64 and f.size > 0 and f.size < 2147483648
                    and f.name:match("^[%w%.%-_]+$")
            end
            check(e.name .. ": kind, source, revision (40 hex), licence, notice, every file's size and SHA-256", ok)
        end
    end
    local gemma = models.get("gemma-4-E2B") or { notice = "", files = { {} } }
    check("the language model: its licence's text is one of its files, its notice says who made it, from what, and that "
        .. "luamemo changed it (what the Apache License asks)", gemma.kind == "language" and gemma.licence == "Apache-2.0"
        and gemma.files[1].name == "LICENSE" and gemma.notice:find("Google DeepMind", 1, true) ~= nil
        and gemma.notice:find("revision " .. tostring(gemma.revision), 1, true) ~= nil
        and gemma.notice:find("Modified by luamemo (eval/nn/gemma4_convert.lua)", 1, true) ~= nil, gemma.notice)
    check("names: all, or those of one kind", models.names():find("gemma-4-E2B", 1, true) ~= nil
        and models.names("language") == "gemma-4-E2B" and models.names("static"):find("potion-base-8M-q8", 1, true) ~= nil
        and not models.names("static"):find("gemma", 1, true), models.names("static"))
    check("the static models calibrate picks are listed, as static models",
        (models.get(models.pick_static(100)) or {}).kind == "static" and (models.get(models.pick_static(nil)) or {}).kind == "static")
    check("a model's folder carries its revision (another revision installs beside it)",
        models.dir(entry):match("/models/tiny%-model%-ab12cd3$") ~= nil, models.dir(entry))
    check("an asset's URL: the models release, <name>-<revision 7>-<file>",
        models.asset_url(entry, entry.files[1]) == ("file://%s/releases/download/%s/tiny-model-ab12cd3-%s")
            :format(release, models.RELEASE, entry.files[1].name))
end)

section("resolve: a listed name or a folder", function()
    local dir, why = models.resolve("tiny-model", "static")
    check("listed, not installed: refused with the install command", dir == nil
        and tostring(why):find("memo model install tiny-model", 1, true) ~= nil, why)
    dir, why = models.resolve(base, "static")
    check("a folder's path: used as it is", dir == base, why)
    dir, why = models.resolve(base .. "/config.json", "static")
    check("a path that is not a folder: refused", dir == nil and tostring(why):find("not a folder", 1, true) ~= nil, why)
    dir, why = models.resolve("no-such-model", "static")
    check("neither listed nor a path: refused, the listed names of that kind given", dir == nil
        and tostring(why):find("tiny-model", 1, true) ~= nil and not tostring(why):find("gemma", 1, true), why)
    dir, why = models.resolve("gemma-4-E2B", "static")
    check("a listed model of another kind: refused before its files are looked for, the right ones named", dir == nil
        and tostring(why):find("gemma-4-E2B is a language model, not a static one", 1, true) ~= nil
        and tostring(why):find("potion-base-8M-q8", 1, true) ~= nil, why)
    dir, why = require("luamemo.embedders.static").locate({ static_model = "gemma-4-E2B" })
    check("… so MEMO_STATIC_MODEL cannot name it", dir == nil
        and tostring(why):find("not a static one", 1, true) ~= nil, why)
end)

section("install: checked, renamed into place, nothing left behind", function()
    local said = {}
    local dir, why = models.install("tiny-model", { say = function(l) said[#said + 1] = l end })
    check("installed into its folder", dir == models.dir(entry), why)
    check("every file there, the checksums match", models.installed(entry, { verify = true }) == dir)
    check("the notice is written beside the files", util.read_file(dir .. "/NOTICE") == entry.notice)
    check("only the model's folder in the models directory (no .part, no stage)", ls(models.root()) == "tiny-model-ab12cd3",
        ls(models.root()))
    check("what was downloaded was said, with its size", #said == #entry.files and said[1]:find("downloading file://", 1, true)
        ~= nil, said[1])
    check("resolve: the listed name gives the installed folder", select(1, models.resolve("tiny-model", "static")) == dir)
    -- an installed listed model is used by name: calibrate's probe finds it ready, the runners embed with it
    local real_getenv = os.getenv
    local env = function(k) if k == "MEMO_STATIC_MODEL" then return "tiny-model" end return real_getenv(k) end
    local st = H.with(os, "getenv", env, require("luamemo.cli.probe").static_ready)
    check("calibrate's probe: the installed listed model is ready, at its dimension", st.ready == true
        and st.name == "tiny-model" and st.dim == H.STATIC.DIM, tostring(st.reason))
    local setup, serr = H.with(os, "getenv", env, require("eval.lib").embedder_setup, "static", {})
    check("the runners' --embedder static: the installed listed model, at its dimension", setup
        and setup.static_model == "tiny-model" and setup.embed_dim == H.STATIC.DIM, serr)
    require("luamemo.embedders.static").reset()
    -- installed and intact: reused, nothing downloaded (the release could be gone)
    os.execute("rm -rf " .. util.shell_quote(release .. "/releases/download/" .. models.RELEASE) .. "/*")
    said = {}
    local folder = util.stat(dir, "inode")
    local again = models.install("tiny-model", { say = function(l) said[#said + 1] = l end })
    check("installed and intact: kept (the folder itself), nothing downloaded", again == dir and #said == 0
        and folder ~= nil and util.stat(dir, "inode") == folder)
    publish(entry)
end)

section("a damaged copy: reported, replaced by a new folder", function()
    local dir = models.dir(entry)
    local path = dir .. "/model.safetensors"
    local inode = util.stat(path, "inode")
    H.write_file(path, "short")
    local ok, why = models.installed(entry)
    check("a file of the wrong size: not installed, said, with the fix", ok == nil
        and tostring(why):find("not the listed", 1, true) ~= nil and tostring(why):find("memo model install", 1, true) ~= nil, why)
    H.write_file(path, ("x"):rep(entry.files[1].size))
    check("same size, other bytes: the size check passes, verify catches it", models.installed(entry) == dir
        and models.installed(entry, { verify = true }) == nil)
    local re = models.install("tiny-model")
    check("install replaces it", re == dir and models.installed(entry, { verify = true }) == dir)
    check("… with a new file (renamed in, never rewritten in place)", util.stat(path, "inode") ~= inode)
    check("… and the old copy is gone", ls(models.root()) == "tiny-model-ab12cd3", ls(models.root()))
end)

section("a download that doesn't match, or isn't there: nothing installed", function()
    os.execute("rm -rf " .. util.shell_quote(models.dir(entry)))
    local asset = models.asset_url(entry, entry.files[2]):gsub("^file://", "")
    H.write_file(asset, '{"model":{"tampered":1}}')
    local dir, why = models.install("tiny-model")
    check("a file that doesn't match its SHA-256: refused, named", dir == nil
        and tostring(why):find("doesn't match the checksum", 1, true) ~= nil and tostring(why):find(entry.files[2].name, 1, true) ~= nil, why)
    check("… nothing installed, the wrong file gone; the right one before it is kept", not util.is_dir(models.dir(entry))
        and ls(models.root()) == STAGE and ls(models.root() .. "/" .. STAGE) == entry.files[1].name,
        ls(models.root() .. "/" .. STAGE))
    os.remove(asset)
    dir, why = models.install("tiny-model")
    check("a file missing from the release: refused (download failed), what is kept said", dir == nil
        and tostring(why):find("download failed", 1, true) ~= nil
        and tostring(why):find(util.size_text(entry.files[1].size) .. " that arrived are kept", 1, true) ~= nil, why)
    os.remove(models.root() .. "/" .. STAGE .. "/" .. entry.files[1].name)
    local first = models.asset_url(entry, entry.files[1]):gsub("^file://", "")
    os.remove(first)
    dir, why = models.install("tiny-model")
    check("the first file missing: nothing arrived, nothing left behind, nothing said to be kept", dir == nil
        and ls(models.root()) == "" and not tostring(why):find("kept", 1, true), ls(models.root()) .. " " .. tostring(why))
    publish(entry)
    dir, why = models.install("not-listed")
    check("a name luamemo doesn't list: refused, the listed names given", dir == nil
        and tostring(why):find("tiny-model", 1, true) ~= nil, why)
end)

section("fetch.get: the one checked download", function()
    local src = base .. "/config.json"
    local dest = base .. "/fetched.json"
    local want = sha(src)
    local ok, why = fetch.get("file://" .. src, dest, want:upper())
    check("a match (the checksum in either case): put in place", ok == true and util.read_file(dest) == util.read_file(src), why)
    ok, why = fetch.get("file://" .. src, base .. "/other.json", ("0"):rep(64))
    check("a mismatch: nil, both checksums said, nothing kept", ok == nil and tostring(why):find("got " .. want, 1, true)
        and not util.exists(base .. "/other.json"), why)
    check("no .part file left in either case", not ls(base):find("%.part"), ls(base))
    -- HTTPS only: a scheme spelled so it is not taken for a test's file:// is refused before curl reads anything
    -- (curl itself would read FILE:// — and no network is needed to see the rule; plain http would need one)
    ok, why = fetch.download("FILE://" .. src, base .. "/upper")
    check("any scheme but https is refused, whatever its spelling (FILE://)", ok == nil
        and why == "not a protocol it may use" and not util.exists(base .. "/upper"), why)
    -- a download that fails its check never touches a good file already at the destination
    H.write_file(base .. "/kept.json", "the good copy")
    ok = fetch.get("file://" .. src, base .. "/kept.json", ("0"):rep(64))
    check("a mismatch leaves the file already there as it was", ok == nil and util.read_file(base .. "/kept.json") == "the good copy")
end)

section("fetch: the SHA-256 itself, and why a download is refused (the kind callers word it by)", function()
    local abc = base .. "/abc.txt"
    H.write_file(abc, "abc")
    local ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"   -- (FIPS 180-2's example)
    check("sha256sum / shasum: the known answer", fetch.sha256_file(abc) == ABC, fetch.sha256_file(abc))
    local saved = os.getenv("PATH")
    H.setenv("PATH", "/nonexistent")   -- (no sha256sum, no shasum: libsodium in process)
    local inproc, missing = fetch.sha256_file(abc), fetch.sha256_file(base .. "/no-such-file")
    H.setenv("PATH", saved)
    check("libsodium (neither tool on PATH): the same known answer", inproc == ABC, inproc)
    check("… and \"\" for a file it can't read", missing == "")
    local src = base .. "/config.json"
    local want = sha(src)
    local function kind_of(url, sum)
        local dest = base .. "/kind-test"
        local ok, why, kind = fetch.get(url, dest, sum)
        local left = ls(base):find("kind%-test") ~= nil
        os.remove(dest)
        return ok, why, kind, left
    end
    for _, bad in ipairs({ false, "", want:sub(2), want:sub(2) .. "g", ("x"):rep(64) }) do
        local ok, why, kind, left = kind_of("file://" .. src, bad or nil)
        check(("no checksum to check against (%q): refused before downloading, kind setup"):format(tostring(bad)),
            ok == nil and kind == "setup" and not left and tostring(why):find("no checksum", 1, true) ~= nil, why)
    end
    local ok, why, kind, left = kind_of("file://" .. src, ("0"):rep(64))
    check("a mismatch: kind checksum, nothing left", ok == nil and kind == "checksum" and not left, why)
    ok, why, kind, left = kind_of("file://" .. base .. "/not-there", want)
    check("not there: kind download, nothing left", ok == nil and kind == "download" and not left, why)
    ok, why, kind, left = H.with(fetch, "sha256_file", function() return "" end, kind_of, "file://" .. src, want)
    check("a hash that can't be computed: kind setup, never kept", ok == nil and kind == "setup" and not left
        and tostring(why):find("couldn't compute", 1, true) ~= nil, why)
    ok, why, kind, left = H.with(os, "rename", function() return nil, "refused" end, kind_of, "file://" .. src, want)
    check("a rename that fails: kind setup, the download removed", ok == nil and kind == "setup" and not left
        and tostring(why):find("refused", 1, true) ~= nil, why)
    -- get_release: a file of luamemo's own release (the runtime, the eval kit) — only a mismatch is worded its way
    local dest = base .. "/release-test"
    ok, why, kind = fetch.get_release("file://" .. src, dest, ("0"):rep(64))
    check("get_release, a mismatch: said against the checksum this release ships, kind checksum, nothing kept",
        ok == nil and kind == "checksum" and not util.exists(dest)
        and tostring(why):find("^the download doesn't match the checksum %(got %x+, want 0+%) — the checksum this "
            .. "release ships; not installed$") ~= nil, why)
    ok, why, kind = fetch.get_release("file://" .. base .. "/not-there", dest, want)
    check("get_release, not there: get's reason as it is, kind download", ok == nil and kind == "download"
        and tostring(why):find("^download failed: ") ~= nil, why)
    ok = fetch.get_release("file://" .. src, dest, want)
    check("get_release, a match: true, the file in place", ok == true and sha(dest) == want)
    os.remove(dest)
end)

section("install's rollbacks: a rename that fails leaves the copy as it was, and nothing else behind", function()
    local dir = assert(models.install("tiny-model"))
    local path = dir .. "/model.safetensors"
    H.write_file(path, "short")   -- damaged: an install replaces it
    local real = os.rename
    local d, why = H.with(os, "rename", function(a, b)
        if a == dir then return nil, "busy" end
        return real(a, b)
    end, models.install, "tiny-model")
    local both = STAGE .. "\ntiny-model-ab12cd3"
    check("the damaged copy can't be moved aside: refused, said; it is still there, what was downloaded kept", d == nil
        and tostring(why):find("couldn't move the old copy aside", 1, true) ~= nil and util.read_file(path) == "short"
        and ls(models.root()) == both, tostring(why) .. " | " .. ls(models.root()))
    d, why = H.with(os, "rename", function(a, b)
        if a == models.root() .. "/" .. STAGE then return nil, "busy" end
        return real(a, b)
    end, models.install, "tiny-model")
    check("the new copy can't be put in place: refused, the old copy back in its place, what was downloaded kept",
        d == nil and tostring(why):find("couldn't put it in place", 1, true) ~= nil and util.read_file(path) == "short"
        and ls(models.root()) == both, tostring(why) .. " | " .. ls(models.root()))
    local said = 0
    check("… and an install that can rename replaces it, with nothing downloaded again", models.install("tiny-model",
        { say = function() said = said + 1 end }) == dir and said == 0 and models.installed(entry, { verify = true }) == dir
        and ls(models.root()) == "tiny-model-ab12cd3", said .. " " .. ls(models.root()))
end)

-- A stand-in curl, first on PATH: each call takes the next line of `plan`, "BYTES EXIT HTTP" (append BYTES more of the
-- file to the part, print HTTP, end with EXIT), one of the words below, or "real" (and when the plan is over): the real
-- curl. Every call's arguments are a line of `log`.
--   flood    a server that sends without an end (200 MB), to a curl that knows no limit; `flooded`: how much was written
--   ctrl-c   10 bytes, then an interrupt for the whole process group, as a terminal sends it
--   orphan   10 bytes, then kill -9 for the process that waits for it (the shell's parent); once `go` is there, 5 more
local bin = base .. "/bin"
assert(os.execute("mkdir -p " .. util.shell_quote(bin)))
local real_curl = H.sh("command -v curl")
H.write_file(bin .. "/curl", (([[#!/bin/sh
echo "$*" >> '@BIN/log'
step=$(head -n 1 '@BIN/plan'); sed 1d '@BIN/plan' > '@BIN/plan2'; mv '@BIN/plan2' '@BIN/plan'
case "$step" in ''|real) exec '@CURL' "$@" ;; esac
for a in "$@"; do [ "$before" = -o ] && part=$a; before=$a; file=${a#file://}; done
more() {
    have=0; [ -f "$part" ] && have=$(wc -c < "$part")
    tail -c +$((have + 1)) "$file" | head -c "$1" >> "$part"
}
case "$step" in
flood) { yes | head -c 200000000 >> "$part"; } 2>/dev/null; wc -c < "$part" > '@BIN/flooded'; exit 0 ;;
ctrl-c) more 10; kill -INT 0; sleep 5; exit 0 ;;
orphan) more 10; kill -9 $(ps -o ppid= -p $PPID)
    for i in 1 2 3 4 5 6 7 8 9 10; do [ -f '@BIN/go' ] && break; sleep 1; done
    more 5; exit 18 ;;
esac
set -- $step
[ "$1" -gt 0 ] && more "$1"
printf %s "$3"
exit "$2"
]]):gsub("@BIN", (bin:gsub("%%", "%%%%"))):gsub("@CURL", (real_curl:gsub("%%", "%%%%")))))
assert(os.execute("chmod +x " .. util.shell_quote(bin .. "/curl")))
-- The next calls of that curl; the arguments of those made since (a list)
local function set_plan(plan)
    H.write_file(bin .. "/plan", table.concat(plan, "\n") .. (#plan > 0 and "\n" or ""))
    H.write_file(bin .. "/log", "")
end
local function calls_made()
    local calls = {}
    for line in (util.read_file(bin .. "/log") or ""):gmatch("[^\n]+") do calls[#calls + 1] = line end
    return calls
end
-- fn(...) in this process with that curl → pcall's results
local function with_curl(plan, fn, ...)
    set_plan(plan)
    local saved = os.getenv("PATH")
    H.setenv("PATH", bin .. ":" .. saved)
    local res = { pcall(fn, ...) }
    H.setenv("PATH", saved)
    return unpack(res, 1, 4)
end
-- models.install("tiny-model", opts) with that curl, from a models directory holding `parts` (name → text) in the
-- stage and no installed copy (opts.keep: as it is) → its answers, the calls' arguments (a list), what was said
local function install_with(plan, parts, opts)
    if not (opts and opts.keep) then os.execute("rm -rf " .. util.shell_quote(models.dir(entry))) end
    os.execute("rm -rf " .. util.shell_quote(models.root() .. "/" .. STAGE))
    if parts then
        assert(os.execute("mkdir -p " .. util.shell_quote(models.root() .. "/" .. STAGE)))
        for name, text in pairs(parts) do H.write_file(models.root() .. "/" .. STAGE .. "/" .. name, text) end
    end
    local said = {}
    local ok, dir, why = with_curl(plan, models.install, "tiny-model", { say = function(l) said[#said + 1] = l end,
        progress = opts and opts.progress })
    assert(ok, dir)
    return dir, tostring(why), calls_made(), said
end

section("a download that breaks off is gone on with", function()
    local f1, n = entry.files[1], #entry.files
    local whole = util.read_file(base .. "/" .. f1.name)
    local function right(dir) return dir == models.dir(entry) and models.installed(entry, { verify = true }) == dir
        and ls(models.root()) == "tiny-model-ab12cd3" end
    local dir, why, calls, said = install_with({ "10 18 200", "7 56 206", "0 28 000", "5 18 206" })
    check("broken off again and again, as long as more arrives: installed in one go, every byte right", right(dir)
        and #calls == 4 + n, #calls .. " calls " .. why)
    check("… each call goes on where the part ends (-C -), by the one protocol the URL has, no larger file than listed",
        calls[1]:find("-C -", 1, true) ~= nil and calls[1]:find("--max-filesize " .. f1.size, 1, true) ~= nil
        and calls[1]:find("--proto =file", 1, true) ~= nil, calls[1])
    check("… and a server that doesn't answer, or stands still, is not waited for without an end",
        calls[1]:find("--connect-timeout 30 --speed-limit 1000 --speed-time 60 ", 1, true) ~= nil, calls[1])
    dir, why, calls = install_with({ "10 18 200", "0 28 000", "5 18 206", "0 28 000", "5 18 206", "0 28 000", "5 18 206" })
    check("three tries without anything more, but not in a row: gone on with", right(dir) and #calls == 7 + n, #calls .. why)
    install_with({}, nil)
    calls = calls_made()
    check("… and no progress bar unless asked for", calls[1]:find("-sS", 1, true) ~= nil
        and not calls[1]:find("--progress-bar", 1, true), calls[1])
    dir, why, calls = install_with({}, nil, { progress = true })
    check("progress: curl's bar", right(dir) and calls[1]:find("--progress-bar", 1, true) ~= nil, calls[1] .. why)
    -- given up when nothing more arrives; the next install goes on
    dir, why, calls = install_with({ "10 18 200", "0 56 000", "0 6 000", "0 7 000" })
    check("nothing more in three tries: given up, why, and what is kept", dir == nil and #calls == 4
        and why:find("curl: exit 7", 1, true) ~= nil and why:find("the 10 bytes that arrived are kept", 1, true) ~= nil, #calls .. why)
    local left, stage = models.unfinished(entry)
    check("unfinished: how much, where", left == 10 and stage == models.root() .. "/" .. STAGE, left)
    dir, why, calls, said = install_with({}, { [f1.name .. ".part"] = whole:sub(1, 10) })
    check("the next install goes on with it, and says so", right(dir) and #calls == n
        and said[1]:find("going on after 10 bytes", 1, true) ~= nil and models.unfinished(entry) == nil, said[1] .. why)
    dir, why, calls = install_with({}, { [f1.name .. ".part"] = whole })
    check("a part that is whole: checked, not asked for again", right(dir) and #calls == n - 1, #calls .. why)
    dir, why, calls = install_with({}, { [f1.name .. ".part"] = whole .. "x" })
    check("a part larger than the file: from the start", right(dir) and #calls == n, #calls .. why)
    dir, why, calls = install_with({}, { [f1.name] = whole })
    check("a file that arrived before: kept, its SHA-256 computed again", right(dir) and #calls == n - 1, #calls .. why)
    dir, why, calls = install_with({}, { [f1.name] = ("x"):rep(#whole) })
    check("… and one that is damaged since: downloaded again", right(dir) and #calls == n, #calls .. why)
    dir, why = install_with({}, { [f1.name .. ".part"] = ("x"):rep(10) })
    check("a part that was damaged: the whole file's SHA-256 finds it, and it is gone", dir == nil
        and why:find("doesn't match the checksum", 1, true) ~= nil and models.unfinished(entry) == nil
        and ls(models.root()) == "", why)
    dir, why = H.with(fetch, "sha256_file", function() return "" end, install_with, {})
    check("a whole download whose SHA-256 can't be computed: not installed, kept", dir == nil
        and why:find("couldn't compute", 1, true) ~= nil and models.unfinished(entry) == #whole, why)
    local real = os.rename
    dir, why = H.with(os, "rename", function(a, b)
        if a:find(f1.name .. ".part", 1, true) then return nil, "busy" end
        return real(a, b)
    end, install_with, {})
    check("… or that can't be put in its place: the same", dir == nil and why:find("busy", 1, true) ~= nil
        and models.unfinished(entry) == #whole, why)
    -- the server's answers
    for _, case in ipairs({ { "0 22 404", "HTTP 404" }, { "0 22 403", "HTTP 403" }, { "0 23 200", "is the disk full" },
                            { "0 63 200", "larger than the file expected" }, { "0 37 000", "it can't be read" },
                            { "0 1 302", "not a protocol it may use" } }) do
        dir, why, calls = install_with({ case[1] })
        check(("%s: said, not tried again"):format(case[2]), dir == nil and #calls == 1
            and why:find(case[2], 1, true) ~= nil, #calls .. why)
    end
    for _, http in ipairs({ 408, 429, 500, 503 }) do
        dir, why, calls = install_with({ "0 22 " .. http, "0 22 " .. http })
        check(("HTTP %d: tried again"):format(http), right(dir) and #calls == 2 + n, #calls .. why)
    end
    for _, answer in ipairs({ "0 22 416", "0 33 200", "0 36 200" }) do
        dir, why, calls = install_with({ answer }, { [f1.name .. ".part"] = ("x"):rep(10) })
        check(("a server that can't go on from there (%s): from the start"):format(answer), right(dir)
            and #calls == 1 + n, #calls .. why)
    end
    dir, why, calls = install_with({ "10 18 200", "0 33 200", "10 18 200", "0 33 200", "10 18 200", "0 33 200" })
    check("a server that never goes on, on a line that always breaks: given up, not tried for ever", dir == nil
        and #calls == 4, #calls .. why)
    -- (what curl before 8.4 does when the server gives no length: --max-filesize has no effect)
    dir, why, calls = install_with({ "flood" })
    local wrote = tonumber(util.read_file(bin .. "/flooded"))
    check("an answer without an end, to a curl that sets no limit: cut off by the shell's, said, not kept", dir == nil
        and #calls == 1 and why:find("larger than the file expected", 1, true) ~= nil and models.unfinished(entry) == nil
        and wrote > f1.size and wrote <= 2 * (f1.size + 67108864), tostring(wrote) .. " " .. why)
end)

section("every other download goes the same way (fetch.get without a part of its own)", function()
    local src, dest = "file://" .. base .. "/config.json", base .. "/plain.json"
    local want = sha(base .. "/config.json")
    local _, ok, why, kind = with_curl({ "10 18 200", "0 28 000", "5 28 206" }, fetch.get, src, dest, want)
    check("broken off, and stood still: gone on with, right", ok == true and sha(dest) == want and #calls_made() == 4, why)
    check("… with no limit on its size, which nobody gave", not calls_made()[1]:find("--max-filesize", 1, true), calls_made()[1])
    os.remove(dest)
    _, ok, why, kind = with_curl({ "10 18 200", "0 22 404" }, fetch.get, src, dest, want)
    check("the server's answer is said; nothing of it is left", ok == nil and kind == "download"
        and why == "download failed: " .. src .. " (HTTP 404)" and not ls(base):find("plain", 1, true), why)
    _, ok, why = with_curl({ "10 18 200", "0 7 000", "0 7 000", "0 7 000" }, fetch.get, src, dest, want)
    check("given up after three tries: nothing left either", ok == nil and #calls_made() == 4
        and why:find("curl: exit 7", 1, true) ~= nil and not ls(base):find("plain", 1, true), why)
    -- Ctrl-C, as LuaJIT gives it to the code that runs: an error
    local function interrupted(opts)
        return H.with(fetch, "download", function(_, part)
            H.write_file(part, "some of it")
            error("interrupted!", 0)
        end, pcall, fetch.get, src, dest, want, opts)
    end
    local ran, err = interrupted()
    check("interrupted: it ends there, and nothing is left", ran == false and err == "interrupted!"
        and not ls(base):find("plain", 1, true), tostring(err) .. " " .. ls(base))
    ran, err = interrupted({ part = dest .. ".mine" })
    check("… but a part the caller named is kept", ran == false and err == "interrupted!"
        and util.read_file(dest .. ".mine") == "some of it", err)
    os.remove(dest .. ".mine")
end)

section("a damaged copy: each file is read once, and those that are right are used again", function()
    local n, first, last = #entry.files, entry.files[1], entry.files[#entry.files]
    local dir = assert((install_with({})))
    local inode = util.stat(dir .. "/" .. first.name, "inode")
    -- (what an earlier install left of a file the installed copy has: gone, not put in place with it)
    os.remove(dir .. "/" .. last.name)
    local again, why, calls, said = H.with(util, "free_bytes", function() return last.size end, install_with, {},
        { [first.name .. ".part"] = "x" }, { keep = true })
    check("one file gone: only that one is downloaded, with room for no more", again == dir and #calls == 1
        and #said == 1 and said[1]:find(last.name, 1, true) ~= nil and models.installed(entry, { verify = true }) == dir,
        #calls .. " " .. why)
    check("… the others are the same files, in a new folder that holds nothing else",
        util.stat(dir .. "/" .. first.name, "inode") == inode and not ls(dir):find("part", 1, true)
        and util.read_file(dir .. "/NOTICE") == entry.notice and ls(models.root()) == "tiny-model-ab12cd3", ls(dir))
    H.write_file(dir .. "/" .. first.name, ("x"):rep(first.size))
    local read, real = {}, fetch.sha256_file
    H.with(fetch, "sha256_file", function(p) read[#read + 1] = p; return real(p) end, install_with, {}, nil, { keep = true })
    check("a damaged file of the right size: every installed file read once, and the one that was downloaded",
        #read == n + 1 and read[n + 1]:find(first.name .. ".part", 1, true) ~= nil
        and models.installed(entry, { verify = true }) == dir, table.concat(read, " "))
    os.remove(dir .. "/" .. last.name)
    local execute = os.execute
    again, why, calls = H.with(os, "execute", function(c) if c:find("^ln ") then return 1 end return execute(c) end,
        install_with, {}, nil, { keep = true })
    check("a file system without links: all of it downloaded", again == dir and #calls == n, #calls .. why)
end)

section("a NOTICE that can't be written: not installed, why said, the files kept", function()
    local stage = models.root() .. "/" .. STAGE
    os.execute("rm -rf " .. util.shell_quote(models.dir(entry)))
    assert(os.execute("mkdir -p " .. util.shell_quote(stage .. "/NOTICE")))
    local dir, why = models.install("tiny-model")
    check("it can't be opened", dir == nil and tostring(why):find("couldn't write its NOTICE: [^\n]*[Dd]irectory") ~= nil
        and not util.is_dir(models.dir(entry)) and models.unfinished(entry) == models.size(entry), why)
    assert(os.execute("rmdir " .. util.shell_quote(stage .. "/NOTICE")))
    if util.exists("/dev/full") then   -- (Linux's)
        assert(os.execute("ln -s /dev/full " .. util.shell_quote(stage .. "/NOTICE")))
        dir, why = models.install("tiny-model")
        check("the disk is full", dir == nil and tostring(why):find("No space left on device", 1, true) ~= nil, why)
        os.remove(stage .. "/NOTICE")
    end
    local said = 0
    dir, why = models.install("tiny-model", { say = function() said = said + 1 end })
    check("… and once it can: installed, nothing downloaded again", dir == models.dir(entry) and said == 0
        and util.read_file(dir .. "/NOTICE") == entry.notice, why)
end)

section("an install needs room, and is alone", function()
    local dir, why, calls = H.with(util, "free_bytes", function() return 5 end, install_with, {})
    check("too little room on the disk: refused before the first download, both sizes said", dir == nil and #calls == 0
        and why:find("not enough room on the disk: " .. util.size_text(models.size(entry)) .. " to download, 5 bytes free", 1, true)
        ~= nil and ls(models.root()) == "", why)
    local whole = util.read_file(base .. "/" .. entry.files[1].name)
    dir, why = H.with(util, "free_bytes", function() return models.size(entry) - #whole end, install_with, {},
        { [entry.files[1].name] = whole })
    check("room for what is still missing: enough", dir ~= nil, why)
    dir, why = H.with(util, "free_bytes", function() return nil end, install_with, {})
    check("df can't say: tried", dir ~= nil, why)
    assert(os.execute("mkdir -p " .. util.shell_quote(base .. "/a folder")))
    local free = util.free_bytes(base .. "/a folder")
    check("free_bytes: a number for a folder (with a blank in its name too), nil for none", type(free) == "number"
        and free > 0 and util.free_bytes(base .. "/nowhere") == nil, free)
    local HEAD = "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
    for _, case in ipairs({ { "Linux", "/dev/sdd 1055762868 512000 2048 34% /", 2048 * 1024 },
                            { "a mount point with a blank", "/dev/disk3s1 999 111 2048 34% /Volumes/My Disk", 2048 * 1024 },
                            { "df gives no numbers", "none - - - - /mnt/x" } }) do
        local got = H.with(util, "sh", function() return HEAD .. case[2] end, util.free_bytes, "/x")
        check("free_bytes, " .. case[1] .. ": what is available, in bytes", got == case[3], got)
    end
    local filelock = require("luamemo.filelock")
    local path = models.root() .. "/.lock"
    local lock = assert(filelock.take(path))
    dir, why, calls = install_with({})
    check("another install is running: refused, said, nothing touched", dir == nil and #calls == 0
        and why:find("another memo model install, or the download of one that was ended, is running", 1, true) ~= nil
        and ls(models.root()) == "", why)
    filelock.release(lock)
    dir, why = install_with({})
    check("… and once it is done: installed", dir ~= nil, why)
    lock = assert(filelock.take(path))
    local again = models.install("tiny-model")
    filelock.release(lock)
    check("a model that is installed and intact needs no lock", again == dir and dir ~= nil)
    dir, why = H.with(filelock, "take", function() return nil, "the lock file cannot be made" end, install_with, {})
    check("a lock that can't be made: refused with that reason", dir == nil and why == "the lock file cannot be made", why)
    -- (another install of this model ends between this one's start and its lock)
    local take = filelock.take
    dir, why, calls = H.with(filelock, "take", function(...)
        assert(os.execute("mkdir -p " .. util.shell_quote(models.dir(entry))))
        for _, f in ipairs(entry.files) do
            H.write_file(models.dir(entry) .. "/" .. f.name, util.read_file(base .. "/" .. f.name))
        end
        return take(...)
    end, install_with, {})
    lock = take(path)
    check("a model another install has just put there: kept, nothing downloaded, the lock let go", dir == models.dir(entry)
        and #calls == 0 and lock ~= nil, why)
    if lock then filelock.release(lock) end
    os.execute("rm -rf " .. util.shell_quote(models.dir(entry)))
    local ok, err = pcall(models.install, "tiny-model", { say = function() error("no terminal", 0) end })
    lock = take(path)
    check("an error on the way is raised, and the lock let go", not ok and err == "no terminal" and lock ~= nil, err)
    if lock then filelock.release(lock) end
    -- (filelock: a child holds the lock only when that is asked for)
    local function outlives(opts)
        local mine = assert(take(path, opts))
        local pid = H.sh("sleep 20 >/dev/null 2>&1 & echo $!")
        filelock.release(mine)
        local other = take(path)
        if other then filelock.release(other) end
        os.execute("kill " .. assert(pid:match("^%d+$")))
        return other == nil
    end
    check("a lock ends with its process, or with the last of its children when they are to hold it too",
        outlives() == false and outlives({ children = true }) == true)
    check("size_text", util.size_text(202) == "202 bytes" and util.size_text(683622) == "667.6 KB"
        and util.size_text(2018086087) == "1.9 GB" and util.size_text(1073741823) == "1024.0 MB")
end)

section("check: a folder against the listed files", function()
    check("the listed files, checksums verified: true", models.check(entry, base, { verify = true }) == true)
    local ok, why = models.check(entry, base .. "/nowhere", {})
    check("a missing file: the first one named, no install hint (the caller adds its own)", ok == nil
        and tostring(why):find(entry.files[1].name .. " is missing", 1, true) ~= nil
        and not tostring(why):find("memo model", 1, true), why)
end)

section("the release's assets (eval/release/model_assets.lua): every check before the first copy", function()
    local init = H.models_release(base .. "/init.lua", entry, "file://" .. release)
    local function stage(src, out)
        return H.sh(("%s %s eval/release/model_assets.lua tiny-model %s %s </dev/null"):format(init, H.lua_bin(),
            util.shell_quote(src), util.shell_quote(out)))
    end
    local out_dir = base .. "/assets"
    local out, code = stage(base, out_dir)
    local names = {}
    for _, f in ipairs(entry.files) do names[#names + 1] = "tiny-model-ab12cd3-" .. f.name end
    names[#names + 1] = "tiny-model-NOTICE.txt"
    table.sort(names)
    local listed = {}
    for n in ls(out_dir):gmatch("[^\n]+") do listed[#listed + 1] = n end
    table.sort(listed)   -- (ls orders by the locale's collation)
    check("staged: each file under its asset name, the NOTICE, the publish commands; exit 0", code == 0
        and table.concat(listed, " ") == table.concat(names, " ") and out:find("gh release create", 1, true) ~= nil, out)
    check("… byte for byte the listed files", sha(out_dir .. "/tiny-model-ab12cd3-" .. entry.files[1].name) == entry.files[1].sha256)
    -- the last asset is there already, the others aren't: refused before any copy
    local again = base .. "/assets2"
    assert(os.execute("mkdir -p " .. util.shell_quote(again)))
    H.write_file(again .. "/tiny-model-ab12cd3-" .. entry.files[#entry.files].name, "older")
    out, code = stage(base, again)
    check("an asset there already (the last one): exit 1, nothing staged", code == 1
        and out:find("is there already; nothing staged", 1, true) ~= nil
        and ls(again) == "tiny-model-ab12cd3-" .. entry.files[#entry.files].name, ls(again))
    -- a source file that isn't the listed one: refused, nothing created
    local bad = base .. "/bad-src"
    assert(os.execute("mkdir -p " .. util.shell_quote(bad)))
    for _, f in ipairs(entry.files) do
        assert(os.execute(("cp %s %s"):format(util.shell_quote(base .. "/" .. f.name), util.shell_quote(bad .. "/" .. f.name))))
    end
    H.write_file(bad .. "/" .. entry.files[2].name, ("x"):rep(entry.files[2].size))
    out, code = stage(bad, base .. "/assets3")
    check("a source file with other bytes: exit 1, named, the output folder not even created", code == 1
        and out:find(entry.files[2].name .. " differs from the listed file", 1, true) ~= nil
        and not util.is_dir(base .. "/assets3"), out)
    out, code = H.sh(H.lua_bin() .. " eval/release/model_assets.lua tiny-model </dev/null")
    check("too few arguments: exit 2", code == 2, out)
end)

section("the smaller copies (eval/release/static_copy.lua, plan 6.9): reproducible, checked, refused when lossy", function()
    local full = models.get("potion-base-8M")
    for _, name in ipairs({ "potion-base-8M-f16", "potion-base-8M-q8" }) do
        local copy = models.get(name)
        local names = {}
        for _, f in ipairs(copy and copy.files or {}) do names[#names + 1] = f.name end
        check(("listed: %s — its files the table, the compact vocabulary and config.json, its notice naming the "
            .. "script and potion-base-8M's revision"):format(name), copy and full
            and table.concat(names, " ") == "model.safetensors tokenizer.wordpiece config.json"
            and copy.notice:find("Modified by luamemo (eval/release/static_copy.lua)", 1, true) ~= nil
            and copy.notice:find("revision " .. full.revision .. ".", 1, true) ~= nil,
            table.concat(names, " "))
    end
    check("no default static model (owner, 2026-12-12): calibrate picks one", models.DEFAULT_STATIC == nil)
    local init = H.models_release(base .. "/init_f16.lua", entry, "file://" .. release)
    local function make(name, src, out_dir, init_prefix, format)
        return H.sh(("%s %s eval/release/static_copy.lua %s %s %s %s </dev/null 2>&1"):format(init_prefix or init,
            H.lua_bin(), name, format or "f16", util.shell_quote(src), util.shell_quote(out_dir)))
    end
    local o1, o2 = base .. "/f16-a", base .. "/f16-b"
    local out, code = make("tiny-model", base, o1)
    check("made: exit 0, the three files", code == 0 and ls(o1) == "config.json\nmodel.safetensors\ntokenizer.wordpiece", out)
    local printed = true
    for _, f in ipairs({ "model.safetensors", "tokenizer.wordpiece", "config.json" }) do
        if not out:find(sha(o1 .. "/" .. f), 1, true) then printed = false end
    end
    check("… it prints each file's SHA-256 (what the listing pins)", printed, out)
    local static = require("luamemo.embedders.static")
    local m16, m32 = static.load(o1), static.load(base)
    local same = m16 and m32 and m16.dtype == "F16" and true
    for _, text in ipairs({ "the memory", "The STORES", "zebra the [SEP]" }) do
        local a, b = m32 and m32:embed(text), m16 and m16:embed(text)
        for j = 1, H.STATIC.DIM do if not (a and b) or a[j] ~= b[j] then same = false end end
    end
    check("… it loads as F16 and gives the source model's vectors", same)
    if m16 then m16:close() end
    if m32 then m32:close() end
    make("tiny-model", base, o2)
    local equal = true
    for _, f in ipairs({ "model.safetensors", "tokenizer.wordpiece", "config.json" }) do
        if sha(o1 .. "/" .. f) ~= sha(o2 .. "/" .. f) then equal = false end
    end
    check("made again: byte for byte the same files", equal)
    out, code = make("tiny-model", base, o1)
    check("an output folder that exists: exit 1, named", code == 1 and out:find("exists already", 1, true) ~= nil, out)
    -- a source whose files are not the listed ones, a value no half can hold, a NaN: refused, nothing written
    local bad = base .. "/f16-bad-src"
    assert(os.execute("mkdir -p " .. util.shell_quote(bad)))
    for _, f in ipairs(entry.files) do
        assert(os.execute(("cp %s %s"):format(util.shell_quote(base .. "/" .. f.name), util.shell_quote(bad .. "/" .. f.name))))
    end
    H.write_file(bad .. "/config.json", "{}")
    out, code = make("tiny-model", bad, base .. "/f16-c")
    check("a source file that is not the listed one: exit 1, nothing written", code == 1
        and out:find("config.json", 1, true) ~= nil and not util.is_dir(base .. "/f16-c"), out)
    for _, case in ipairs({ { "big", 0x47800000, "beyond what a half can hold" }, { "nan", 0x7fc00000, "not a finite number" } }) do
        local dir = base .. "/f16-" .. case[1]
        assert(os.execute("mkdir -p " .. util.shell_quote(dir)))
        H.static_model(dir, { tensors = { embeddings = { dtype = "F32", rows = #H.STATIC.VOCAB, dim = H.STATIC.DIM,
            bits = { [3] = case[2] } } } })
        local e2 = H.models_fixture(dir, base .. "/release-" .. case[1])
        e2.name = "tiny-" .. case[1]
        local init2 = H.models_release(base .. "/init_" .. case[1] .. ".lua", e2, "file://" .. base .. "/release-" .. case[1])
        out, code = make(e2.name, dir, base .. "/f16-out-" .. case[1], init2)
        check(("a source value %s (%08x): exit 1, said, nothing written"):format(case[3], case[2]), code == 1
            and out:find(case[3], 1, true) ~= nil and not util.is_dir(base .. "/f16-out-" .. case[1]), out)
    end
    out, code = H.sh(H.lua_bin() .. " eval/release/static_copy.lua tiny-model f16 </dev/null 2>&1")
    check("too few arguments: exit 2", code == 2, out)
    out, code = make("no-such-model", base, base .. "/f16-d")
    check("a name that is not a listed static model: exit 2", code == 2 and out:find("not a static model", 1, true) ~= nil, out)
    out, code = make("tiny-model", base, base .. "/f16-e", nil, "q4")
    check("a format that is not f16 or q8: exit 2, nothing written", code == 2 and out:find("f16 or q8", 1, true) ~= nil
        and not util.is_dir(base .. "/f16-e"), out)
    -- q8: each row as whole numbers times one F32 scale (its largest magnitude / 127)
    local q1, q2 = base .. "/q8-a", base .. "/q8-b"
    out, code = make("tiny-model", base, q1, nil, "q8")
    check("q8 made: exit 0, the three files", code == 0 and ls(q1) == "config.json\nmodel.safetensors\ntokenizer.wordpiece", out)
    make("tiny-model", base, q2, nil, "q8")
    check("q8 made again: byte for byte the same model.safetensors; the compact vocabulary is the f16 copy's",
        sha(q1 .. "/model.safetensors") == sha(q2 .. "/model.safetensors")
        and sha(q1 .. "/tokenizer.wordpiece") == sha(o1 .. "/tokenizer.wordpiece"))
    local w = require("luamemo.nn.safetensors").open(q1 .. "/model.safetensors")
    local ffi = require("luamemo.native.loader").ffi
    local exact = w ~= nil
    if w then
        local s, q = w:tensor("scales"), w:tensor("embeddings")
        exact = s and q and s.dtype == "F32" and q.dtype == "I8" and q.shape[1] == #H.STATIC.VOCAB
            and q.shape[2] == H.STATIC.DIM and true
        if exact then
            -- (by hand: row r = { r, 2r, -r, 1 }; its scale is float(max(2r, 1) / 127), its largest value 127, and the
            -- last value 1 / scale rounded — 127 / 2r away from a half, so the float scale can't tip it, for r ≥ 2)
            local sb, qb = ffi.cast("const uint32_t *", s.ptr), ffi.cast("const int8_t *", q.ptr)
            local pun = ffi.new("union { float f; uint32_t u; }")
            for r = 0, #H.STATIC.VOCAB - 1 do
                pun.f = math.max(2 * r, 1) / 127
                if sb[r] ~= pun.u then exact = false end
                if qb[r * 4 + (r == 0 and 3 or 1)] ~= 127 then exact = false end
                if r >= 2 and qb[r * 4 + 3] ~= math.floor(127 / (2 * r) + 0.5) then exact = false end
            end
        end
        w:close()
    end
    check("q8: \"scales\" F32 [rows] and \"embeddings\" I8 [rows, dim]; each scale and each row's largest value as "
        .. "worked out by hand", exact)
    local mq, m32 = static.load(q1), static.load(base)
    local near = mq and m32 and mq.dtype == "I8" and true
    for _, text in ipairs({ "the memory", "The STORES", "zebra the [SEP]" }) do
        local a, b = m32 and m32:embed(text), mq and mq:embed(text)
        local dot = 0
        for j = 1, H.STATIC.DIM do dot = dot + (a and b and a[j] * b[j] or 0) end
        if dot < 0.999 then near = false end
    end
    check("… it loads as I8 and gives the source model's vectors to a cosine of 0.999", near)
    if mq then mq:close() end
    if m32 then m32:close() end
    -- the rounding, both signs: rows whose largest magnitude is 127 (scale exactly 1), values on a half or far from one
    local ROUND = { [1] = { 127, -2.5, -2.7, 2.5 }, [2] = { -127, 0.5, -0.5, 1.25 } }
    local WANT = { [1] = { 127, -3, -3, 3 }, [2] = { -127, 1, -1, 1 } }   -- (halves away from zero)
    local qr = base .. "/q8-round"
    H.static_model(qr, { tensors = { embeddings = { dtype = "F32", rows = #H.STATIC.VOCAB, dim = H.STATIC.DIM,
        value = function(r, c) return (ROUND[r] or H.STATIC.row(r))[c + 1] end } } })
    local er = H.models_fixture(qr, base .. "/release-q8round")
    er.name = "tiny-q8round"
    local initr = H.models_release(base .. "/init_q8round.lua", er, "file://" .. base .. "/release-q8round")
    out, code = make(er.name, qr, base .. "/q8-round-out", initr, "q8")
    local rounded, got = code == 0, {}
    local wr = rounded and require("luamemo.nn.safetensors").open(base .. "/q8-round-out/model.safetensors")
    if wr then
        local sb = ffi.cast("const uint32_t *", wr:tensor("scales").ptr)
        local qb = ffi.cast("const int8_t *", wr:tensor("embeddings").ptr)
        for r, want in pairs(WANT) do
            if sb[r] ~= 0x3f800000 then rounded = false end
            for c = 0, 3 do
                got[#got + 1] = qb[r * 4 + c]
                if qb[r * 4 + c] ~= want[c + 1] then rounded = false end
            end
        end
        wr:close()
    else rounded = false end
    check("q8 rounding: each value / its scale to the nearest whole number, halves away from zero for either sign "
        .. "(-2.5 → -3, 0.5 → 1, -0.5 → -1, -2.7 → -3)", rounded, table.concat(got, " ") .. " " .. out)
    local qn = base .. "/q8-nan"
    H.static_model(qn, { tensors = { embeddings = { dtype = "F32", rows = #H.STATIC.VOCAB, dim = H.STATIC.DIM,
        bits = { [3] = 0x7fc00000 } } } })
    local en = H.models_fixture(qn, base .. "/release-q8nan")
    en.name = "tiny-q8nan"
    local initn = H.models_release(base .. "/init_q8nan.lua", en, "file://" .. base .. "/release-q8nan")
    out, code = make(en.name, qn, base .. "/q8-out-nan", initn, "q8")
    check("q8 from a source holding a NaN: exit 1, said, nothing written", code == 1
        and out:find("not a finite number", 1, true) ~= nil and not util.is_dir(base .. "/q8-out-nan"), out)
end)

section("removing a folder never reaches outside the models directory", function()
    local keep = base .. "/keep-me"
    assert(os.execute("mkdir -p " .. util.shell_quote(keep)))
    local root = models.root()
    assert(os.execute("mkdir -p " .. util.shell_quote(root .. "/sub/deeper")))
    local refused = 0
    for _, p in ipairs({ keep, root, root .. "/", root .. "/..", root .. "/.", root .. "/sub/deeper", root .. "x/y" }) do
        if not models._remove_tree(p) then refused = refused + 1 end
    end
    check("a folder elsewhere, the root itself, .., ., a nested path, a sibling: refused", refused == 7
        and util.is_dir(keep) and util.is_dir(root .. "/sub/deeper"), refused)
    check("a folder directly under it: removed", models._remove_tree(root .. "/sub") and not util.is_dir(root .. "/sub"))
end)

section("a data directory relative to the working directory: refused", function()
    local saved = os.getenv("XDG_DATA_HOME")
    H.setenv("XDG_DATA_HOME", "relative/data")
    local dir, why = models.install("tiny-model")
    local ok, why2 = models.installed(entry)
    H.setenv("XDG_DATA_HOME", saved)
    check("install: refused, why said", dir == nil and tostring(why):find("not an absolute path", 1, true) ~= nil, why)
    check("installed: refused too (nothing is loaded from there)", ok == nil and tostring(why2):find("not an absolute path", 1, true) ~= nil, why2)
end)

section("memo model", function()
    local home, proj = base .. "/home", base .. "/proj"
    assert(os.execute("mkdir -p " .. util.shell_quote(home) .. " " .. util.shell_quote(proj)))
    local env = H.memo_env(home, proj)
    local out, code = H.memo_in(env, proj, "model status")
    check("status: the listed models, their size, licence, source and state", code == 0
        and out:find("potion-base-8M — static, 256 dimensions, 29.5 MB, MIT", 1, true) ~= nil
        and out:find("@ bf8b056", 1, true) ~= nil and (out .. "\n"):find("not installed — memo model install potion-base-8M\n", 1, true) ~= nil
        and out:find("potion-base-8M-f16 — static, 256 dimensions, 14.6 MB, MIT", 1, true) ~= nil
        and out:find("not installed — memo model install potion-base-8M-f16", 1, true) ~= nil
        and out:find("potion-base-8M-q8 — static, 256 dimensions, 7.5 MB, MIT", 1, true) ~= nil
        and out:find("not installed — memo model install potion-base-8M-q8", 1, true) ~= nil, out)
    check("status: the language model, its size in GB and no dimensions", out:find("gemma-4-E2B — language model, 1.9 GB, "
        .. "Apache-2.0", 1, true) ~= nil and out:find("not installed — memo model install gemma-4-E2B", 1, true) ~= nil
        and not out:find("unfinished", 1, true), out)
    out, code = H.memo_in(env, proj, "model install no-such-model")
    check("install of a name luamemo doesn't list: exit 1, the listed names said", code == 1
        and out:find("potion-base-8M", 1, true) ~= nil, out)
    out, code = H.memo_in(env, proj, "model frobnicate")
    check("an unknown command: exit 2", code == 2, out)
    out, code = H.memo_in(env, proj, "model --help")
    check("--help: the usage", code == 0 and out:find("memo model +%[status | install %[NAME%] %[%-%-quiet%]%]") ~= nil, out)
    for _, bad in ipairs({ "install a b", "install --bogus", "install tiny-model --quiet --quiet", "status x" }) do
        out, code = H.memo_in(env, proj, "model " .. bad)
        check("model " .. bad .. ": a usage error, exit 2", code == 2, out)
    end
    -- the test's release, as a memo process sees it (H.models_release)
    local rel_env = env .. " " .. H.models_release(base .. "/init.lua", entry, "file://" .. release)
    out, code = H.memo_in(rel_env, proj, "model install tiny-model")
    local where = home .. "/.local/share/luamemo/models/tiny-model-ab12cd3"
    check("install: exit 0, each download said, installed and checked, the settings that switch a project to it",
        code == 0 and out:find("downloading file://", 1, true) ~= nil and out:find("installed, checksums match: " .. where, 1, true)
        and out:find("memo config set MEMO_STATIC_MODEL tiny-model", 1, true) ~= nil
        and out:find("memo config set MEMO_EMBED_DIM " .. H.STATIC.DIM, 1, true) ~= nil, out)
    out, code = H.memo_in(rel_env, proj, "model status")
    check("status: installed, checksums match, where", code == 0
        and out:find("installed, checksums match: " .. where, 1, true) ~= nil, out)
    out, code = H.memo_in(rel_env, proj, "model install tiny-model --quiet")
    check("--quiet: the result only (installed and intact: nothing downloaded), no switch text", code == 0
        and out == "  installed, checksums match: " .. where, out)
    -- a language model: installed the same way, no embedder's settings; one that was cut short is in the status
    local lang = {}
    for k, v in pairs(entry) do lang[k] = v end
    lang.name, lang.kind, lang.dim = "tiny-lang", "language", nil
    publish(lang)
    local lang_env = env .. " " .. H.models_release(base .. "/init_lang.lua", lang, "file://" .. release)
    local root = home .. "/.local/share/luamemo/models"
    assert(os.execute("mkdir -p " .. util.shell_quote(root .. "/.tiny-lang-ab12cd3.part")))
    H.write_file(root .. "/.tiny-lang-ab12cd3.part/model.safetensors.part",
        util.read_file(base .. "/model.safetensors"):sub(1, 12))
    out, code = H.memo_in(lang_env, proj, "model status")
    check("status, an install that was cut short: how much arrived, where, the command that goes on with it", code == 0
        and out:find("tiny-lang — language model, ", 1, true) ~= nil and out:find("unfinished: 12 bytes of ", 1, true) ~= nil
        and out:find(root .. "/.tiny-lang-ab12cd3.part); memo model install tiny-lang goes on", 1, true) ~= nil, out)
    out, code = H.memo_in(lang_env, proj, "model install tiny-lang")
    check("install, a language model: gone on with, installed, the one setting that uses it, no embedder's", code == 0
        and out:find("going on after 12 bytes", 1, true) ~= nil
        and out:find("installed, checksums match: " .. root .. "/tiny-lang-ab12cd3", 1, true) ~= nil
        and out:find("memo config set MEMO_GEN_MODEL tiny-lang\n", 1, true) ~= nil and not out:find("MEMO_EMBED", 1, true), out)
    check("… and what it still needs to run here: the C kernels, not built in this home",
        out:find("It can't run here yet — kernels: no native library", 1, true) ~= nil, out)
    -- an install that is ended (the stand-in curl; each in a process group of its own, which bash's job control gives it)
    local curl_env = lang_env .. " PATH=" .. util.shell_quote(bin .. ":" .. os.getenv("PATH"))
    local part = root .. "/.tiny-lang-ab12cd3.part/model.safetensors.part"
    local function ended_install(step)
        os.execute("rm -rf " .. util.shell_quote(root .. "/tiny-lang-ab12cd3"))
        set_plan({ step })
        local line = ("cd %q && %s %q model install tiny-lang </dev/null >/dev/null 2>&1"):format(proj, curl_env,
            H.sh("pwd") .. "/cli/memo")
        return select(2, H.sh("bash -c " .. util.shell_quote("set -m; ( " .. line .. " ) & wait $!")))
    end
    code = ended_install("ctrl-c")
    check("Ctrl-C while it downloads: the install ends, it is not one more break to go on after", code ~= 0
        and #calls_made() == 1 and util.file_size(part) == 10, code .. " " .. #calls_made())
    out, code = H.memo_in(lang_env, proj, "model install tiny-lang")
    check("… and the next one goes on where it stopped", code == 0 and out:find("going on after 10 bytes", 1, true) ~= nil, out)
    code = ended_install("orphan")
    out = H.memo_in(curl_env, proj, "model install tiny-lang")
    check("memo killed, its curl still writing: another install is refused, and leaves the part alone", code ~= 0
        and out:find("the download of one that was ended, is running", 1, true) ~= nil and #calls_made() == 1
        and util.file_size(part) == 10, out)
    H.write_file(bin .. "/go", "")
    for _ = 1, 50 do
        out, code = H.memo_in(curl_env, proj, "model install tiny-lang")
        if not out:find("is running", 1, true) then break end
        os.execute("sleep 0.1")
    end
    check("… and once that curl has ended, it goes on after all that arrived", code == 0
        and out:find("going on after 15 bytes", 1, true) ~= nil, out)
    -- curl's bar: at a terminal only
    for _, terminal in ipairs({ true, false }) do
        local execute, asked = os.execute, nil
        pcall(H.with, os, "execute", function(c)
            if c == "[ -t 2 ]" then return terminal and 0 or 256 end
            return execute(c)
        end, H.with, models, "install", function(_, opts) asked = opts.progress; return nil, "not in this test" end,
            H.with, os, "exit", function() error("exit", 0) end, H.with, io, "stderr", { write = function() end },
            require("luamemo.cli.model").run, { "install", "tiny-model", "--quiet" })
        check(("stderr is a terminal: %s, the bar is asked for: the same"):format(tostring(terminal)), asked == terminal,
            tostring(asked))
    end
    -- no name: the model picked for this machine (models.pick_static; here the test's release makes it tiny-model)
    local pick_env = env .. " " .. H.models_release(base .. "/init_pick.lua", entry, "file://" .. release, { default = true })
    out, code = H.memo_in(pick_env, proj, "model install --quiet")
    check("install with no name: the model picked for this machine", code == 0
        and out == "  installed, checksums match: " .. where, out)
    -- … and the machine's free memory is what picks it (in-process: the reading stubbed, the install recorded)
    local probe = require("luamemo.cli.probe")
    for _, case in ipairs({ { 500, "potion-base-8M-q8" }, { 8000, "potion-base-8M-f16" } }) do
        local asked
        local ok, err = pcall(H.with, probe, "ram_mb", function() return { ok = true, value = case[1] } end,
            H.with, models, "install", function(name) asked = name; return nil, "not in this test" end,
            H.with, os, "exit", function(c) error("exit " .. tostring(c), 0) end,
            H.with, io, "stderr", { write = function() end },
            require("luamemo.cli.model").run, { "install", "--quiet" })
        check(("install with no name, %d MiB available: %s"):format(case[1], case[2]), asked == case[2]
            and tostring(err) == "exit 1", tostring(asked) .. " " .. tostring(err))
    end
    out, code = H.memo_in(env .. " MEMO_EMBEDDER=static", proj, "model status")
    check("status, the static embedder with no model set: said, and memo calibrate named", code == 0
        and out:find("MEMO_STATIC_MODEL=(not set)", 1, true) ~= nil
        and out:find("MEMO_STATIC_MODEL is not set — memo calibrate", 1, true) ~= nil, out)
    out, code = H.memo_in(env .. " MEMO_DB=" .. util.shell_quote(base .. "/doctor0.db")
        .. " MEMO_EMBEDDER=static MEMO_EMBED_DIM=256", proj, "doctor")
    check("memo doctor, the static embedder with no model set: FAIL naming memo calibrate, exit 1", code == 1
        and out:find("MEMO_STATIC_MODEL is not set — memo calibrate", 1, true) ~= nil
        and out:find("embedder:     static (dim=256)", 1, true) ~= nil, out)
    out, code = H.memo_in(env .. " MEMO_EMBEDDER=static MEMO_STATIC_MODEL=" .. util.shell_quote(base), proj, "model status")
    check("status names this project's static model and where it is", code == 0
        and out:find("This project's embedder: static", 1, true) ~= nil and out:find("→ " .. base, 1, true) ~= nil, out)
    -- memo doctor: the embedder is a line of the report, so a missing model doesn't hide the rest of it
    out, code = H.memo_in(env .. " MEMO_DB=" .. util.shell_quote(base .. "/doctor.db")
        .. " MEMO_EMBEDDER=static MEMO_STATIC_MODEL=potion-base-8M MEMO_EMBED_DIM=256", proj, "doctor")
    check("memo doctor, the static model not installed: FAIL with the install command, exit 1", code == 1
        and out:find("[FAIL] the embedder doesn't answer: static: potion-base-8M: not installed — memo model install "
            .. "potion-base-8M", 1, true) ~= nil, out)
    check("… and the rest of the report is still there (the embedder and its model, the same-memory line)",
        out:find("embedder:     static potion-base-8M (dim=256)", 1, true) ~= nil
        and out:find("    model:        missing", 1, true) ~= nil and out:find("same memory:", 1, true) ~= nil, out)
    check("… one FAIL for it, not two (the embedder is probed once)", H.count_of(out, "[FAIL]") == 1, out)
    out, code = H.memo_in(env .. " MEMO_DB=" .. util.shell_quote(base .. "/doctor2.db")
        .. " MEMO_EMBEDDER=static MEMO_STATIC_MODEL=" .. util.shell_quote(base) .. " MEMO_EMBED_DIM=384", proj, "doctor")
    check("memo doctor, a model of another size than MEMO_EMBED_DIM: FAIL with the setting to change, exit 1", code == 1
        and out:find("the embedder gives " .. H.STATIC.DIM .. ", MEMO_EMBED_DIM is 384", 1, true) ~= nil
        and out:find("memo config set MEMO_EMBED_DIM " .. H.STATIC.DIM, 1, true) ~= nil and H.count_of(out, "[FAIL]") == 1, out)
end)

os.execute("rm -rf " .. util.shell_quote(base))
T.finish()
