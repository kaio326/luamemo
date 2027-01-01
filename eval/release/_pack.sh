# eval/release/_pack.sh — what the scripts that pack a release's archives share (sourced by gguf_bundle.sh,
# nnkern_bundle.sh and eval_kit.sh; development / CI only). The caller has set REPO, and is under `set -euo pipefail`.

# This machine's platform as the installer names it (luamemo.native.prebuilt): linux-x86_64, macos-arm64, …
# Exit 1, saying why, on one it has no name for; a name doesn't mean that a release is built for it. Needs luajit.
release_platform() {
    (cd "$REPO" && luajit -e 'package.path = "./?.lua;./?/init.lua;" .. package.path
        local platform, why = require("luamemo.native.prebuilt").platform()
        if not platform then io.stderr:write(why, "\n"); os.exit(1) end
        io.write(platform)')
}

# pack_archive OUT WORK NAME: WORK/NAME as OUT/NAME.tar.gz, its SHA-256 beside it as OUT/NAME.tar.gz.sha256
# ("<sum>  <file>": what write_bundles.lua and write_evalkit.lua read).
pack_archive() {
    local file="$1/$3.tar.gz" sum
    tar -czf "$file" -C "$2" "$3"
    if command -v sha256sum >/dev/null 2>&1; then sum=$(sha256sum "$file"); else sum=$(shasum -a 256 "$file"); fi
    printf '%s  %s\n' "${sum%% *}" "$3.tar.gz" > "$file.sha256"
    echo "== $file ($(du -h "$file" | cut -f1)) sha256 ${sum%% *}"
}
