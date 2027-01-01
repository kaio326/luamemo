#!/usr/bin/env bash
# eval/release/smoke.sh — install the rock into a temporary tree and use it (development
# only; never shipped). Catches what the suite, run from the checkout, can't: a module
# left out of the rock, a file it doesn't copy, memo or the MCP server not finding
# their code once installed, the server loading a module from anywhere but the tree
# (a recorder logs every module's file), and the GGUF embedder not finding its shim (a
# stand-in, eval/fixtures/stub_gguf_shim.c, takes the real one's place: no llama.cpp).
#
#   bash eval/release/smoke.sh luamemo-X.Y.Z-1.rockspec   (builds it from this checkout)
#   bash eval/release/smoke.sh luamemo-X.Y.Z-1.src.rock   (the release's own rock)
#
# Env: LUAROCKS (default luarocks), LUAJIT (default luajit), SMOKE_KEEP=1 keeps the tree,
# SMOKE_GGUF_BUNDLE=<luamemo-gguf-X.Y.Z-<os>-<arch>.tar.gz>: also check that this prebuilt
# runtime loads through the installed rock (the release passes the one it is about to publish).
# SMOKE_NNKERN_BUNDLE=<luamemo-nnkern-X.Y.Z-<os>-<arch>.tar.gz>: also install the own engine's kernels from this archive
# (memo nn install, the archive's folder standing for the release's page) and run a tiny language model on them.
# Prints one PASS / FAIL line per check; exit 1 when any fails. The tree, home and
# project are temporary: nothing on this machine is read or changed.
set -uo pipefail

SPEC="${1:?usage: smoke.sh ROCKSPEC|ROCK}"
LUAROCKS="${LUAROCKS:-luarocks}"
# LuaRocks may run on another Lua (Debian's: lua5.1): a LUA_PATH set for LuaJIT — the
# test runner's — would hide its own modules.
LUAJIT="${LUAJIT:-luajit}"
# The rock is for Lua 5.1 (LuaJIT). Homebrew's LuaRocks defaults to Lua 5.4 — on macOS it is
# pointed at the LuaJIT install (a tree for 5.4 is one LuaJIT never reads). The distributions'
# LuaRocks is for 5.1 already (and, told so, would look for Lua 5.1's headers).
LR_LUA=()
if [[ "$(uname -s)" == Darwin ]]; then
    LR_LUA=(--lua-version 5.1
        --lua-dir "$(brew --prefix luajit 2>/dev/null || dirname "$(dirname "$(command -v "$LUAJIT")")")")
fi
lr() { env -u LUA_PATH -u LUA_CPATH -u LUA_PATH_5_1 -u LUA_CPATH_5_1 "$LUAROCKS" ${LR_LUA[@]+"${LR_LUA[@]}"} "$@"; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[[ "$SPEC" == /* ]] || SPEC="$PWD/$SPEC"
[[ -z "${SMOKE_GGUF_BUNDLE:-}" || "$SMOKE_GGUF_BUNDLE" == /* ]] || SMOKE_GGUF_BUNDLE="$PWD/$SMOKE_GGUF_BUNDLE"
[[ -z "${SMOKE_NNKERN_BUNDLE:-}" || "$SMOKE_NNKERN_BUNDLE" == /* ]] || SMOKE_NNKERN_BUNDLE="$PWD/$SMOKE_NNKERN_BUNDLE"
SMOKE_TMP="${TMPDIR:-/tmp}"
WORK=$(mktemp -d "${SMOKE_TMP%/}/luamemo-smoke.XXXXXX")
TREE="$WORK/tree" HOMEDIR="$WORK/home" PROJ="$WORK/project"
mkdir -p "$HOMEDIR" "$PROJ/src"
[[ "${SMOKE_KEEP:-}" == 1 ]] || trap 'rm -rf "$WORK"' EXIT

FAILS=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; [[ -n "${2:-}" ]] && printf '      %s\n' "${2:0:600}"; FAILS=$((FAILS + 1)); }
check() { local name="$1"; shift; if "$@"; then pass "$name"; else fail "$name"; fi; }

# The rock's version (luamemo-X.Y.Z-R.*).
VERSION=$(basename "$SPEC" | sed -E 's/^luamemo-([0-9]+\.[0-9]+\.[0-9]+)-[0-9]+\..*$/\1/')

# ── Install (no dependency resolution: the system's luasocket is used) ──────────
# A rockspec is built from the files a release would carry — the checkout's tracked and
# new files, never ignored ones (a gguf_shim.so built here, a .luamemorc) — not the
# working tree as it is.
case "$SPEC" in
    *.rockspec)
        mkdir -p "$WORK/src"
        (cd "$REPO" && git ls-files -co --exclude-standard -z | xargs -0 tar -cf - 2>/dev/null) \
            | tar -xf - -C "$WORK/src"
        out=$(cd "$WORK/src" && lr --tree "$TREE" make "$(basename "$SPEC")" --deps-mode none 2>&1) ;;
    *)          out=$(lr --tree "$TREE" install "$SPEC" --deps-mode none 2>&1) ;;
esac
if [[ -x "$TREE/bin/memo" ]]; then pass "the rock installs into a fresh tree"; else
    fail "the rock installs into a fresh tree" "$out"; echo "1 or more checks failed"; exit 1; fi

# Only the tree and the system: no checkout, no user settings, no MEMO_*.
LUAJIT_DIR=$(dirname "$(command -v "$LUAJIT")")
JQ_DIR=$(dirname "$(command -v jq)")   # memo needs jq (Homebrew's on macOS: /opt/homebrew/bin)
RUN=(env -i HOME="$HOMEDIR" PATH="$TREE/bin:$LUAJIT_DIR:$JQ_DIR:/usr/local/bin:/usr/bin:/bin" MEMO_LUA="$LUAJIT")
ROCKDIR=$(ls -d "$TREE"/lib/luarocks/rocks-5.1/luamemo/*/ 2>/dev/null | head -1)

# ── Every module loads, from the tree ───────────────────────────────────────────
mods=$("$LUAJIT" -e "local t = {} ; local f = assert(io.open('$ROCKDIR/luamemo-$VERSION-1.rockspec'))
local env = {}; local c = assert(loadstring(f:read('*a'))); setfenv(c, env); c()
for name in pairs(env.build.modules) do t[#t+1] = name end; table.sort(t); io.write(table.concat(t, ' '))" 2>&1)
# (+ where the dependencies are when they aren't in LuaJIT's own default path, as with
# Homebrew's: the trees LuaRocks knows, and the caller's module path — never the checkout)
dep_path() {
    local IFS=';' p out=""
    set -f   # (the entries hold ? — no globbing while splitting)
    for p in $1; do
        case "$p" in ""|./*|eval/*|"$REPO"/*) continue ;; esac
        out="${out:+$out;}$p"
    done
    set +f
    printf '%s' "$out"
}
DEP_PATH="$(lr path --lr-path 2>/dev/null);$(dep_path "${LUA_PATH:-}")"
DEP_CPATH="$(lr path --lr-cpath 2>/dev/null);$(dep_path "${LUA_CPATH:-}")"
# tree_lua ARG…: luajit on the tree's modules and the dependencies', never the checkout's
tree_lua() {
    (cd "$WORK" && "${RUN[@]}" LUA_PATH="$TREE/share/lua/5.1/?.lua;$TREE/share/lua/5.1/?/init.lua;$DEP_PATH;;" \
        LUA_CPATH="$DEP_CPATH;;" "$LUAJIT" "$@" 2>&1)
}
bad=$(tree_lua -e "local bad = {}
for name in ('$mods'):gmatch('%S+') do
    local where = package.searchpath(name, package.path)
    local ok, err = pcall(require, name)
    if not ok then bad[#bad+1] = name .. ': ' .. tostring(err):sub(1, 120)
    elseif not (where or ''):find('$TREE', 1, true) then bad[#bad+1] = name .. ' loaded from ' .. tostring(where) end
end
io.write(table.concat(bad, '; '))")
n=$(wc -w <<<"$mods")
if [[ -z "$bad" && "$n" -gt 50 ]]; then pass "all $n modules load from the tree"; else fail "all modules load from the tree" "$bad"; fi

# ── memo, as installed ───────────────────────────────────────────────────────────
check "memo help" bash -c "cd '$WORK' && $(printf '%q ' "${RUN[@]}") memo help >/dev/null"
out=$(cd "$WORK" && "${RUN[@]}" memo ping 2>&1)
if grep -q "PASS\] SQLite" <<<"$out" && grep -q "PASS\] libsodium" <<<"$out"; then pass "memo ping: SQLite + libsodium"
else fail "memo ping: SQLite + libsodium" "$out"; fi

# The project's settings, as a user writes them (memo uses a project file memo wrote or
# its user trusted — one written by hand would be ignored).
for kv in "MEMO_DB=$WORK/smoke.db" "MEMO_SCOPE=repo:smoke" "MEMO_EMBEDDER=hash"; do
    out=$(cd "$PROJ" && "${RUN[@]}" memo config set "${kv%%=*}" "${kv#*=}" 2>&1) || fail "memo config set ${kv%%=*}" "$out"
done
out=$(cd "$PROJ/src" && "${RUN[@]}" memo write --kind fact --title "smoke deploy" --body "deploys go through the staging gate" 2>&1)
out2=$(cd "$PROJ/src" && "${RUN[@]}" memo search "staging gate" 2>&1)
if grep -q '"smoke deploy"' <<<"$out2"; then pass "memo write / search in the project's database (from a subfolder)"
else fail "memo write / search in the project's database (from a subfolder)" "$out | $out2"; fi

out=$(cd "$PROJ" && "${RUN[@]}" memo calibrate --probe-only --allow-hash --no-mcp --no-plugin 2>&1); rc=$?
if [[ $rc -eq 0 ]]; then pass "memo calibrate --probe-only"; else fail "memo calibrate --probe-only" "$out"; fi

# memo eval: in the rock; the kit it runs is an optional download, not installed here.
out=$(cd "$PROJ" && "${RUN[@]}" memo eval status --json 2>&1)
[[ "$(jq -r '.luamemo + " " + (.kit.installed | tostring)' <<<"$out" 2>/dev/null)" == "$VERSION false" ]] \
    && pass "memo eval status (no kit installed — it is an optional download)" || fail "memo eval status" "$out"

# ── memo mcp: the server from the rock ───────────────────────────────────────────
INIT='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"1"}}}'
req="$INIT"'
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_search","arguments":{"query":"staging gate"}}}
{"jsonrpc":"2.0","id":4,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}'
out=$(cd "$PROJ/src" && printf '%s\n' "$req" | "${RUN[@]}" memo mcp 2>&1)
got() { jq -r "select(.id == $1) | $2" <<<"$out" 2>/dev/null; }
[[ "$(got 1 .result.serverInfo.version)" == "$VERSION" ]] && pass "memo mcp: initialize — the rock's own server ($VERSION)" \
    || fail "memo mcp: initialize — the rock's own server ($VERSION)" "$out"
[[ "$(got 1 '.result.instructions | length')" -gt 200 ]] 2>/dev/null && pass "memo mcp: the usage rules (mcp/instructions.md is in the rock)" \
    || fail "memo mcp: the usage rules (mcp/instructions.md is in the rock)" "$(got 1 .result)"
[[ "$(got 2 '.result.tools | length')" == 27 ]] && pass "memo mcp: 27 tools" || fail "memo mcp: 27 tools" "$(got 2 .result)"
got 3 '.result.content[0].text' | grep -q "smoke deploy" && pass "memo mcp: memory_search finds the memory" \
    || fail "memo mcp: memory_search finds the memory" "$(got 3 .)"
[[ "$(got 4 .result.supportedVersions[0])" == "2026-07-28" ]] && pass "memo mcp: server/discover" \
    || fail "memo mcp: server/discover" "$(got 4 .)"
out=$(cd "$PROJ" && "${RUN[@]}" memo mcp --print-config 2>&1)
# (compared as real paths: macOS's /var is /private/var, and a TMPDIR ending in / doubles a slash)
real_path() { (cd "$(dirname "$1")" 2>/dev/null && printf '%s/%s' "$(pwd -P)" "$(basename "$1")"); }
named=$(sed -n 's/^ *"command": "\([^"]*\)".*/\1/p' <<<"$out" | head -1)
[[ -n "$named" && "$(real_path "$named")" == "$(real_path "$TREE/bin/memo")" ]] \
    && pass "memo mcp --print-config names the installed memo" \
    || fail "memo mcp --print-config names the installed memo" "$out"

# ── Where the server's modules come from (0.5.3: it loaded a second copy of ffi_shim.lua
# that the rock installed beside mcp/, and looked for the GGUF shim next to that copy) ──
cp "$REPO/eval/release/lua_recorder.sh" "$WORK/lua_recorder" && chmod +x "$WORK/lua_recorder"
rec_log="$WORK/loaded.tsv"
# record_mcp DIR REQUEST: a `memo mcp` session with the recorder in front of luajit → $rec_log
record_mcp() {
    rm -f "$rec_log"
    (cd "$1" && printf '%s\n' "$2" | "${RUN[@]}" MEMO_LUA="$WORK/lua_recorder" LUA_RECORDER_BIN="$LUAJIT" \
        LUA_RECORDER_OUT="$rec_log" memo mcp >/dev/null 2>&1)
}
record_mcp "$PROJ/src" "$req"
TREE_REAL=$(cd "$TREE" && pwd -P)
# provenance NAME: every luamemo module the recorder logged came from the tree's module directory.
# (With the hash embedder the server never loads ffi_shim, the module 0.5.3 shadowed: the
# gguf_ffi session below repeats the check.)
provenance() {
    local n_mod stray
    n_mod=$(awk -F'\t' '$1 ~ /^luamemo/' "$rec_log" 2>/dev/null | wc -l | tr -d ' ')
    stray=$(awk -F'\t' -v a="$TREE/share/lua/5.1/" -v b="$TREE_REAL/share/lua/5.1/" \
        '$1 ~ /^luamemo/ && index($2, a) != 1 && index($2, b) != 1 { print $1 " <- " $2 }' "$rec_log" 2>/dev/null | head -5)
    if [[ "${n_mod:-0}" -gt 20 && -z "$stray" ]]; then pass "$1 ($n_mod modules)"
    else fail "$1" "modules logged: ${n_mod:-0}; elsewhere: $stray"; fi
}
provenance "memo mcp loads every luamemo module from the tree"

if [[ -e "$ROCKDIR/luamemo" ]]; then fail "the rock keeps no luamemo/ beside mcp/" "$(find "$ROCKDIR/luamemo" -type f | head -5)"
else pass "the rock keeps no luamemo/ beside mcp/"; fi

# The server started on its own: no memo, no LUA_PATH (only where the dependencies are). Under the
# recorder: answering with the right version is not enough, because a luamemo of the same version
# installed on this machine would answer too.
rm -f "$rec_log"
passenv=(); for v in MEMO_LIB_SQLITE3 MEMO_LIB_SODIUM; do [[ -n "${!v:-}" ]] && passenv+=("$v=${!v}"); done
out=$(cd "$PROJ" && printf '%s\n' "$INIT" | env -i HOME="$HOMEDIR" PATH="$LUAJIT_DIR:/usr/bin:/bin" \
    LUA_PATH="$DEP_PATH;;" LUA_CPATH="$DEP_CPATH;;" MEMO_DB="$WORK/direct.db" MEMO_EMBEDDER=hash \
    LUA_RECORDER_BIN="$LUAJIT" LUA_RECORDER_OUT="$rec_log" \
    ${passenv[@]+"${passenv[@]}"} "$WORK/lua_recorder" "$ROCKDIR/mcp/server.lua" 2>&1)
[[ "$(jq -r 'select(.id == 1) | .result.serverInfo.version' <<<"$out" 2>/dev/null)" == "$VERSION" ]] \
    && pass "the server starts on its own (no memo; the dependencies' paths only)" \
    || fail "the server starts on its own (no memo; the dependencies' paths only)" "$out"
provenance "the server started on its own loads every luamemo module from the tree"

# ── The GGUF embedder, with a stand-in shim (no llama.cpp, no model) ─────────────
shim=$(cd "$PROJ" && "${RUN[@]}" memo gguf status 2>&1 | sed -n 's/^ *shim: *\(.*\) (.*$/\1/p')
WORK_REAL=$(cd "$WORK" && pwd -P)
if ! command -v cc >/dev/null 2>&1; then echo "SKIP  the GGUF embedder (no C compiler)"
elif [[ "$shim" != "$WORK"/* && "$shim" != "$WORK_REAL"/* ]]; then
    fail "memo gguf status names a shim place inside the smoke test's own home" "$shim"
else
    mkdir -p "$(dirname "$shim")" && cc -O2 -fPIC -shared "$REPO/eval/fixtures/stub_gguf_shim.c" -o "$shim" -lm
    GPROJ="$WORK/project-gguf"; mkdir -p "$GPROJ"; : > "$WORK/stub.gguf"
    for kv in "MEMO_DB=$WORK/smoke-gguf.db" "MEMO_SCOPE=repo:smoke-gguf" "MEMO_EMBEDDER=gguf_ffi" "MEMO_GGUF_MODEL=$WORK/stub.gguf"; do
        out=$(cd "$GPROJ" && "${RUN[@]}" memo config set "${kv%%=*}" "${kv#*=}" 2>&1) || fail "memo config set ${kv%%=*} (gguf project)" "$out"
    done
    out=$(cd "$GPROJ" && "${RUN[@]}" memo gguf status 2>&1)
    grep -q "state:     loads" <<<"$out" && pass "memo gguf status says the stand-in shim loads" \
        || fail "memo gguf status says the stand-in shim loads" "$out"
    out=$(cd "$GPROJ" && "${RUN[@]}" memo write --kind fact --title "gguf deploy" --body "releases go through the canary ring first" 2>&1)
    out2=$(cd "$GPROJ" && "${RUN[@]}" memo search "canary ring" 2>&1)
    grep -q '"gguf deploy"' <<<"$out2" && pass "memo write / search with gguf_ffi" \
        || fail "memo write / search with gguf_ffi" "$out | $out2"
    greq="$INIT"'
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"memory_write","arguments":{"kind":"fact","title":"gguf mcp note","body":"the nightly build runs on the blue pool"}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_search","arguments":{"query":"blue pool"}}}'
    out=$(cd "$GPROJ" && printf '%s\n' "$greq" | "${RUN[@]}" memo mcp 2>&1)
    [[ "$(got 2 '.result.isError // false')" == false && -n "$(got 2 '.result.content[0].text')" ]] \
        && pass "memo mcp: memory_write with gguf_ffi" || fail "memo mcp: memory_write with gguf_ffi" "$(got 2 .)"
    got 3 '.result.content[0].text' | grep -q "gguf mcp note" && pass "memo mcp: memory_search with gguf_ffi" \
        || fail "memo mcp: memory_search with gguf_ffi" "$(got 3 .)"
    record_mcp "$GPROJ" "$greq"
    provenance "memo mcp with gguf_ffi loads every luamemo module from the tree"
fi
build_where=$("${RUN[@]}" bash "$ROCKDIR/gguf/build.sh" --where 2>&1)
[[ -n "$shim" && "$(real_path "$build_where")" == "$(real_path "$shim")" ]] \
    && pass "gguf/build.sh --where names the shim memo looks for" \
    || fail "gguf/build.sh --where names the shim memo looks for" "build.sh: $build_where | memo: $shim"

# A prebuilt-runtime tarball (luamemo-gguf-…/gguf_shim.so, as gguf_bundle.sh packs it) loaded through
# the installed rock (no model in CI: it can't embed here; the stand-in above covers that path).
bundle_check() {
    local name="$1" tarball="$2" dir bshim
    dir=$(mktemp -d "$WORK/bundle.XXXXXX") && tar -xzf "$tarball" -C "$dir"
    bshim=$(ls "$dir"/*/gguf_shim.so 2>/dev/null | head -1)
    out=$(cd "$PROJ" && "${RUN[@]}" MEMO_GGUF_SHIM="$bshim" memo gguf status 2>&1)
    # (the shim: line names the bundle's file: a default-place stand-in that loads would satisfy "loads" alone)
    if [[ -n "$bshim" ]] && grep -qF "$bshim (MEMO_GGUF_SHIM)" <<<"$out" && grep -q "state:     loads\$" <<<"$out"
    then pass "$name"   # (to the line's end: "loads, but …" is a runtime too old for this luamemo)
    else fail "$name" "${bshim:-no gguf_shim.so in $tarball}: $out"; fi
}
# The release's own bundle runs this only in the release; a stand-in tarball in the same layout runs the
# same code on every push.
if command -v cc >/dev/null 2>&1; then
    sb="$WORK/standin-bundle/luamemo-gguf-$VERSION-test"; mkdir -p "$sb"
    cc -O2 -fPIC -shared "$REPO/eval/fixtures/stub_gguf_shim.c" -o "$sb/gguf_shim.so" -lm \
        && tar -czf "$WORK/standin-bundle.tar.gz" -C "$WORK/standin-bundle" "luamemo-gguf-$VERSION-test" \
        && bundle_check "a prebuilt-runtime tarball (the release's layout) loads through the installed rock" "$WORK/standin-bundle.tar.gz"
fi
[[ -z "${SMOKE_GGUF_BUNDLE:-}" ]] || bundle_check "the release's prebuilt runtime loads through the installed rock" "$SMOKE_GGUF_BUNDLE"

# ── The own engine: a tiny language model on the installed rock, without its C kernels and with them ──
nn_model=$(cd "$REPO" && "$LUAJIT" eval/release/smoke_nn.lua write "$WORK" 2>&1)
nn_run() { tree_lua "$REPO/eval/release/smoke_nn.lua" run "$nn_model"; }
pure=$(nn_run)
NL=$'\n'   # (by name: bash 3.2, macOS's, reads $'…' otherwise inside a quoted ${…})
if [[ "$pure" == "pure$NL"* ]]; then pass "the own engine runs a language model without C kernels"
else fail "the own engine runs a language model without C kernels" "$nn_model | $pure"; fi
# nn_install NAME WANT [ARG…]: memo nn install ARG…, whose output must hold WANT; then the same tokens on those kernels
nn_install() {
    local name="$1" want="$2"; shift 2
    rm -f "$HOMEDIR/.local/share/luamemo/native/nnkern.so"
    out=$(cd "$PROJ" && "${RUN[@]}" ${NN_INIT:+"LUA_INIT=$NN_INIT"} memo nn install "$@" 2>&1); rc=$?
    out2=$(nn_run)
    if [[ $rc -eq 0 && "$out" == *"$want"* && "$out2" == "native$NL${pure#*"$NL"}" ]]; then pass "$name"
    else fail "$name" "$out | $out2"; fi
}
NN_INIT=""
if [[ -n "${SMOKE_NNKERN_BUNDLE:-}" ]]; then
    # The archive as the release will hold it, in a folder that stands for the release's page; the checksum is the rock's
    # own when it has them (a release's rock), else the one of this file.
    mkdir -p "$WORK/page/releases/download/v$VERSION" && cp "$SMOKE_NNKERN_BUNDLE" "$WORK/page/releases/download/v$VERSION/"
    cat > "$WORK/page.lua" <<EOF
local real_require = require
function require(name)
    local m = real_require(name)
    if name == "luamemo.native.prebuilt" then m.REPO_URL = "file://$WORK/page" end
    if name == "luamemo.native.prebuilt_sums" and not m.version then
        m.version = "$VERSION"
        m.nnkern = { [real_require("luamemo.native.prebuilt").platform()] = { asset = "$(basename "$SMOKE_NNKERN_BUNDLE")",
            sha256 = real_require("luamemo.fetch").sha256_file("$SMOKE_NNKERN_BUNDLE") } }
    end
    return m
end
EOF
    NN_INIT="@$WORK/page.lua"
    nn_install "memo nn install: the release's prebuilt kernels, and the engine gives the same tokens on them" "downloading "
    # (root's tar would keep the owner of whoever packed the archive: the ci job no-compiler runs this as root, on one
    # another user packed)
    if [[ -O "$HOMEDIR/.local/share/luamemo/native/nnkern.so" ]]; then pass "… and they are this user's, whoever packed them"
    else fail "… and they are this user's, whoever packed them" "$(ls -ln "$HOMEDIR/.local/share/luamemo/native" 2>&1)"; fi
fi
if command -v cc >/dev/null 2>&1; then
    nn_install "memo nn install --build: built from the rock's source, and the engine gives the same tokens on them" \
        "building " --build
elif [[ -z "${SMOKE_NNKERN_BUNDLE:-}" ]]; then
    out=$(cd "$PROJ" && "${RUN[@]}" memo nn install 2>&1); rc=$?
    [[ $rc -eq 1 && "$out" == *"needs a C compiler"* ]] && pass "memo nn install without a compiler says what it needs" \
        || fail "memo nn install without a compiler says what it needs" "$out"
fi

# ── What the rock copies ─────────────────────────────────────────────────────────
for f in mcp/server.lua mcp/instructions.md hooks/claude/pre_compact.sh hooks/claude/post_message.sh \
         hooks/claude/_save.sh hooks/hooks.json gguf/build.sh gguf/gguf_shim.c nnkern/build.sh nnkern/nnkern.c; do
    [[ -f "$ROCKDIR/$f" ]] || fail "the rock ships $f"
done
built=$(find "$ROCKDIR" -name '*.so' | head -3)
[[ -z "$built" ]] || fail "no built library in the rock" "$built"
[[ -e "$ROCKDIR/eval" ]] && fail "no eval/ in the rock (the eval kit is a release asset)"
pass "the rock ships mcp/, hooks/, gguf/ and nnkern/ (sources; no built .so, no eval/ checked above)"

echo ""
if [[ $FAILS -eq 0 ]]; then echo "smoke: all checks passed ($VERSION)"; exit 0; fi
echo "smoke: $FAILS check(s) failed"; exit 1
