#!/usr/bin/env bash
# eval/nn/arch_check.sh — nnkern.c's bits on arm64 against x86-64's (plan 7.7). Dev only, on an x86-64 Linux machine
# with an aarch64 cross compiler and qemu-user.
#
#   eval/nn/arch_check.sh             eval/nn/arch_check.c built five ways, every line compared with the native x86 one:
#                                     x86-64 for this CPU (build.sh --flags), --isa v2,v3 (AVX2), --portable; arm64
#                                     -march=armv8-a run as a Cortex-A72 (no dot product: the NEON baseline), arm64
#                                     +dotprod run as a Neoverse-N1 (SDOT); then the load-time answer (arch_check
#                                     --isa: nn_isa_built, nn_isa_cpu) of both arm64 builds on both CPUs — the
#                                     +dotprod build must answer on the Cortex-A72, and its kernels die of SIGILL
#                                     there (the crash kernels.lua's refusal prevents)
#   eval/nn/arch_check.sh --all-f16   also every float bit pattern through the F16 row conversions (x86 F16C against
#                                     NEON's fcvtn: about 6 minutes under qemu)
#
#   ARM64_CC       a command that compiles C for aarch64 Linux (default aarch64-linux-gnu-gcc)
#   ARM64_QEMU     qemu's aarch64 user-mode emulator (default qemu-aarch64)
#   ARM64_SYSROOT  the aarch64 C library it runs against (default /usr/aarch64-linux-gnu)
# The binaries go to a temporary directory, never into the checkout. Exit 1 on any difference.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ARM64_CC="${ARM64_CC:-aarch64-linux-gnu-gcc}"
ARM64_QEMU="${ARM64_QEMU:-qemu-aarch64}"
ARM64_SYSROOT="${ARM64_SYSROOT:-/usr/aarch64-linux-gnu}"
die() { echo "arch_check.sh: $*" >&2; exit 2; }
ALL=0
case "${1:-}" in
    "") ;;
    --all-f16) ALL=1 ;;
    *) die "unknown option $1 (--all-f16)" ;;
esac
[ "$(uname -m)" = x86_64 ] || die "runs on x86-64 (it compares arm64 with this machine's build)"
command -v "${ARM64_CC%% *}" >/dev/null || die "no aarch64 compiler ($ARM64_CC): set ARM64_CC"
command -v "$ARM64_QEMU" >/dev/null || die "no $ARM64_QEMU: set ARM64_QEMU"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP:?}"' EXIT
# (build.sh's compile flags — build.sh --cflags — and -DNN_STATIC: nnkern.c compiled into the program)
CC="${CC:-cc}"
SRC="$ROOT/nnkern/nnkern.c $HERE/arch_check.c"
x86() {   # name, build.sh's target choice
    local name=$1 flags; shift
    flags="$(CC="$CC" bash "$ROOT/nnkern/build.sh" --cflags "$@")"
    # shellcheck disable=SC2086
    "$CC" $flags -DNN_STATIC -I"$ROOT/nnkern" $SRC -o "$TMP/$name" -lm -ldl
}
x86 native
x86 avx2 --isa v2,v3
x86 portable --portable
# (arm64: --portable's flags here are the common ones — x86-64's baseline adds no target flag — plus the target flags
# build.sh gives on arm64, -march=armv8-a or -march=armv8-a+dotprod: test_nn_kernels pins them there)
A64FLAGS="$(CC="$CC" bash "$ROOT/nnkern/build.sh" --cflags --portable) -DNN_STATIC -I$ROOT/nnkern"
# shellcheck disable=SC2086
$ARM64_CC $A64FLAGS -march=armv8-a $SRC -o "$TMP/a64" -lm -ldl
# shellcheck disable=SC2086
$ARM64_CC $A64FLAGS -march=armv8-a+dotprod $SRC -o "$TMP/a64dp" -lm -ldl
run64() { "$ARM64_QEMU" -cpu "$1" -L "$ARM64_SYSROOT" "${@:2}"; }

fail=0
compare() {   # name, its output
    local n
    n="$(diff "$TMP/native.txt" "$2" | grep -c '^>' || true)"
    echo "arch_check: $1 — $(wc -l < "$2" | tr -d ' ') lines, $n differ from x86-64's"
    [ "$n" = 0 ] || { diff "$TMP/native.txt" "$2" | head -20; fail=1; }
}
"$TMP/native" > "$TMP/native.txt" || { echo "arch_check: the native build failed its own checks" >&2; exit 1; }
"$TMP/avx2" > "$TMP/avx2.txt" || fail=1
compare "x86-64 --isa v2,v3" "$TMP/avx2.txt"
"$TMP/portable" > "$TMP/portable.txt" || fail=1
compare "x86-64 --portable" "$TMP/portable.txt"
run64 cortex-a72 "$TMP/a64" > "$TMP/a64.txt" || fail=1
compare "arm64 armv8-a on a Cortex-A72" "$TMP/a64.txt"
run64 neoverse-n1 "$TMP/a64dp" > "$TMP/a64dp.txt" || fail=1
compare "arm64 +dotprod on a Neoverse-N1" "$TMP/a64dp.txt"
isa() {   # what the build says, on that CPU; what it must say
    local got
    got="$(run64 "$1" "$TMP/$2" --isa 2>&1 || true)"
    if [ "$got" = "$3" ]; then echo "arch_check: $2 on a $1 — $got"
    else echo "arch_check: $2 on a $1 says \"$got\", not \"$3\""; fail=1; fi
}
isa cortex-a72 a64 "built 0x0 cpu 0x0"
isa neoverse-n1 a64 "built 0x0 cpu 0x20"
isa neoverse-n1 a64dp "built 0x20 cpu 0x20"
isa cortex-a72 a64dp "built 0x20 cpu 0x0"   # answered, not SIGILL: kernels.lua refuses it here
set +e
run64 cortex-a72 "$TMP/a64dp" > /dev/null 2>&1
code=$?
set -e
if [ "$code" = 132 ]; then echo "arch_check: a64dp's kernels on a Cortex-A72 — SIGILL, the crash the refusal prevents"
else echo "arch_check: a64dp's kernels on a Cortex-A72 exited $code, not SIGILL (132)"; fail=1; fi
if [ "$ALL" = 1 ]; then
    "$TMP/native" --all-f16 > "$TMP/native.txt"
    run64 cortex-a72 "$TMP/a64" --all-f16 > "$TMP/a64f16.txt" || fail=1
    compare "arm64 F16 conversions, every float" "$TMP/a64f16.txt"
fi
[ "$fail" = 0 ] && echo "arch_check: every build gives x86-64's bits" || exit 1
