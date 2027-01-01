#!/usr/bin/env bash
# eval/release/nnkern_bundle.sh VERSION [OUTDIR] — the own engine's C kernels, prebuilt (development / CI only; never
# shipped): every build of nnkern/ a CPU of this platform can want, in one archive of which `memo nn install` keeps the
# one for the most instruction sets this CPU has (luamemo/nn/install.lua):
#
#   OUTDIR/luamemo-nnkern-VERSION-<os>-<arch>.tar.gz   nnkern-<instruction sets>.so …, LICENSE
#   OUTDIR/luamemo-nnkern-VERSION-<os>-<arch>.tar.gz.sha256
#
# CI packs one on Linux x86-64, Linux arm64 and macOS arm64 on every push; a release attaches those and ships their
# checksums in the rock (luamemo/native/prebuilt_sums.lua, by write_bundles.lua).
# x86-64 has no build for AVX-512 without VNNI: the AVX2 one is faster there (nnkern/build.sh). Nor one for a CPU with
# SSE4 but no AVX2 (v2), which takes the baseline: a v2 build read a prompt only 13 % faster (17.0 s against 19.4,
# SmolLM2-135M Q4_K_M, 300 tokens), and `memo nn install --build` makes it.
# On Linux no build may need a glibc newer than GLIBC_MAX: it would not load on a system that has an older one.
# Needs: a C compiler, luajit, tar, sha256sum or shasum, and on Linux objdump (binutils, which the compiler needs too).
set -euo pipefail

VERSION="${1:?usage: nnkern_bundle.sh VERSION [OUTDIR]}"
OUT="${2:-dist}"
GLIBC_MAX=2.34   # (RHEL 9's; Ubuntu 22.04 has 2.35, Debian 12 2.36)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
cd "$REPO"
# shellcheck source=eval/release/_pack.sh
. eval/release/_pack.sh
PLATFORM=$(release_platform)
case "$PLATFORM" in
    *-x86_64) ISAS=(v2,v3 v2,v3,avxvnni v2,v3,v4,vnni512) ;;
    *-arm64)  ISAS=(dotprod dotprod,fp16 dotprod,fp16,i8mm) ;;
esac
NAME="luamemo-nnkern-$VERSION-$PLATFORM"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nnkern-bundle.XXXXXX")
trap 'rm -rf "${WORK:?}"' EXIT
STAGE="$WORK/$NAME"; mkdir "$STAGE"

echo "== nnkern for $PLATFORM"
# (each build is one compiler process, half a minute long: all at once)
pids=()
bash nnkern/build.sh --portable --out "$STAGE/nnkern-baseline.so" & pids+=($!)
for isa in "${ISAS[@]}"; do
    bash nnkern/build.sh --isa "$isa" --out "$STAGE/nnkern-${isa//,/-}.so" & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
cp LICENSE "$STAGE/"

if [[ "$PLATFORM" == linux-* ]]; then
    for so in "$STAGE"/*.so; do
        needs=$(objdump -T "$so" | grep -o 'GLIBC_[0-9.]*' | sed 's/^GLIBC_//' | sort -V | tail -1)
        [[ -n "$needs" ]] || { echo "nnkern_bundle: objdump names no glibc version in $so" >&2; exit 1; }
        if [[ "$(printf '%s\n' "$needs" "$GLIBC_MAX" | sort -V | tail -1)" != "$GLIBC_MAX" ]]; then
            echo "nnkern_bundle: $(basename "$so") needs glibc $needs, newer than $GLIBC_MAX" >&2; exit 1
        fi
        echo "   $(basename "$so") needs glibc $needs or newer"
    done
fi
# The installer finds one for this CPU among them.
STAGE="$STAGE" luajit -e 'package.path = "./?.lua;./?/init.lua;" .. package.path
    local path = assert(require("luamemo.nn.install").choose(os.getenv("STAGE")))
    print("   this CPU takes " .. path:match("[^/]+$"))'

pack_archive "$OUT" "$WORK" "$NAME"
