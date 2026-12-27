#!/usr/bin/env bash
# eval/nn/arch_check.sh — nnkern.c's results on arm64 against x86-64's (plan 7.7, 7.14). Dev only, on an x86-64 Linux
# machine with an aarch64 cross compiler and qemu-user.
#
#   eval/nn/arch_check.sh             eval/nn/arch_check.c built seven ways and run at the same time.
#                                     Every line the native x86 one's (the exact kernels): x86-64 for this CPU
#                                     (build.sh --flags), --isa v2,v3 (AVX2), --portable; arm64 -march=armv8-a run as a
#                                     Cortex-A72 (the NEON baseline), +dotprod run as a Neoverse-N1 (SDOT), and with
#                                     --exact +dotprod+fp16 (Neoverse-N1) and +dotprod+fp16+i8mm (qemu's "max").
#                                     The fast path (plan 7.14), those last two builds as they ship: only the lines
#                                     arch_check.c marks as able to take it differ from x86-64's, both builds give the
#                                     same lines, and their values are within arch_check.c's tolerances, the path taken
#                                     in every such case and in no other (--compare).
#                                     Then the load-time answer (arch_check --isa: nn_isa_built, nn_isa_cpu) of the
#                                     builds on CPUs with and without their instructions — the +dotprod build must
#                                     answer on the Cortex-A72, and its kernels die of SIGILL there (the crash
#                                     kernels.lua's refusal prevents)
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
    # (|| return: job runs this with set -e off, and a refused flag must not become a build without it)
    flags="$(CC="$CC" bash "$ROOT/nnkern/build.sh" --cflags "$@")" || return 1
    # shellcheck disable=SC2086
    "$CC" $flags -DNN_STATIC -I"$ROOT/nnkern" $SRC -o "$TMP/$name" -lm -ldl
}
# (arm64: --portable's flags here are the common ones — x86-64's baseline adds no target flag — plus the target flag
# build.sh gives on arm64, one -march=armv8-a with the extensions: test_nn_kernels pins it there)
A64FLAGS="$(CC="$CC" bash "$ROOT/nnkern/build.sh" --cflags --portable) -DNN_STATIC -I$ROOT/nnkern"
a64() {   # name, extensions
    # shellcheck disable=SC2086
    $ARM64_CC $A64FLAGS "-march=armv8-a$2" $SRC -o "$TMP/$1" -lm -ldl
}
run64() { "$ARM64_QEMU" -cpu "$1" -L "$ARM64_SYSROOT" "${@:2}"; }
# job NAME COMMAND…: in the background, its output into NAME.txt and its exit code into NAME.code
job() {
    local name=$1; shift
    { set +e; "$@" > "$TMP/$name.txt"; echo $? > "$TMP/$name.code"; } &
}
ended() { [ "$(cat "$TMP/$1.code")" = 0 ]; }

job cc_native x86 native
job cc_avx2 x86 avx2 --isa v2,v3
job cc_portable x86 portable --portable
job cc_a64 a64 a64 ""
job cc_a64dp a64 a64dp +dotprod
job cc_a64fp a64 a64fp +dotprod+fp16
job cc_a64mm a64 a64mm +dotprod+fp16+i8mm
wait
for b in native avx2 portable a64 a64dp a64fp a64mm; do ended "cc_$b" || die "the $b build failed"; done

job native "$TMP/native"
job avx2 "$TMP/avx2"
job portable "$TMP/portable"
job a64 run64 cortex-a72 "$TMP/a64"
job a64dp run64 neoverse-n1 "$TMP/a64dp"
job a64fp_exact run64 neoverse-n1 "$TMP/a64fp" --exact
job a64mm_exact run64 max "$TMP/a64mm" --exact
job a64fp run64 neoverse-n1 "$TMP/a64fp"
job a64mm run64 max "$TMP/a64mm"
job native_v "$TMP/native" --values "$TMP/native.values"
job a64fp_v run64 neoverse-n1 "$TMP/a64fp" --values "$TMP/a64fp.values"
wait

fail=0
ended native || { grep -E 'DIFFER|NAN' "$TMP/native.txt" || true; die "the native build failed its own checks"; }
compare() {   # name, a job: x86-64's lines
    local n
    n="$(diff "$TMP/native.txt" "$TMP/$2.txt" | grep -c '^>' || true)"
    echo "arch_check: $1 — $(wc -l < "$TMP/$2.txt" | tr -d ' ') lines, $n differ from x86-64's"
    ended "$2" || { echo "arch_check: $1 failed its own checks (exit $(cat "$TMP/$2.code"))"; fail=1; }
    [ "$n" = 0 ] || { diff "$TMP/native.txt" "$TMP/$2.txt" | head -20; fail=1; }
}
compare "x86-64 --isa v2,v3" avx2
compare "x86-64 --portable" portable
compare "arm64 armv8-a on a Cortex-A72" a64
compare "arm64 +dotprod on a Neoverse-N1" a64dp
compare "arm64 +dotprod+fp16 --exact on a Neoverse-N1" a64fp_exact
compare "arm64 +dotprod+fp16+i8mm --exact on qemu's max" a64mm_exact

# the fast path (arch_check.c marks the lines it may change: they end in " fast")
for b in a64fp a64mm; do
    ended $b || { echo "arch_check: $b failed its own checks (exit $(cat "$TMP/$b.code"))"; grep -E 'DIFFER|NAN|LONG-ROW' "$TMP/$b.txt" || true; fail=1; }
    diff "$TMP/native.txt" "$TMP/$b.txt" | sed -n 's/^> //p' > "$TMP/$b.diff" || true
    n="$(wc -l < "$TMP/$b.diff" | tr -d ' ')" other="$(grep -cv ' fast$' "$TMP/$b.diff" || true)"
    echo "arch_check: $b as it ships — $n lines differ from x86-64's, $other of them of a case with no fast path"
    [ "$n" -gt 0 ] && [ "$other" = 0 ] || { grep -v ' fast$' "$TMP/$b.diff" | head; fail=1; }
done
if cmp -s "$TMP/a64fp.txt" "$TMP/a64mm.txt"; then echo "arch_check: the fast path with SDOT and with SMMLA — the same bits"
else echo "arch_check: the fast path with SDOT and with SMMLA differ"; diff "$TMP/a64fp.txt" "$TMP/a64mm.txt" | head; fail=1; fi
ended native_v && ended a64fp_v || { echo "arch_check: --values failed"; fail=1; }
echo "arch_check: the fast path's values against the exact ones"
"$TMP/native" --compare "$TMP/native.values" "$TMP/a64fp.values" || fail=1

isa() {   # what the build says, on that CPU; what it must say
    local got
    got="$(run64 "$1" "$TMP/$2" --isa 2>&1 || true)"
    if [ "$got" = "$3" ]; then echo "arch_check: $2 on a $1 — $got"
    else echo "arch_check: $2 on a $1 says \"$got\", not \"$3\""; fail=1; fi
}
isa cortex-a72 a64 "built 0x0 cpu 0x0"
isa neoverse-n1 a64 "built 0x0 cpu 0x60"
isa neoverse-n1 a64dp "built 0x20 cpu 0x60"
isa neoverse-n1 a64mm "built 0xe0 cpu 0x60"   # (refused there: no SMMLA)
isa max a64mm "built 0xe0 cpu 0xe0"
isa cortex-a72 a64dp "built 0x20 cpu 0x0"   # answered, not SIGILL: kernels.lua refuses it here
isa cortex-a72 a64mm "built 0xe0 cpu 0x0"
set +e
run64 cortex-a72 "$TMP/a64dp" > /dev/null 2>&1
code=$?
set -e
if [ "$code" = 132 ]; then echo "arch_check: a64dp's kernels on a Cortex-A72 — SIGILL, the crash the refusal prevents"
else echo "arch_check: a64dp's kernels on a Cortex-A72 exited $code, not SIGILL (132)"; fail=1; fi
if [ "$ALL" = 1 ]; then
    job native "$TMP/native" --all-f16
    job a64f16 run64 cortex-a72 "$TMP/a64" --all-f16
    wait
    compare "arm64 F16 conversions, every float" a64f16
fi
[ "$fail" = 0 ] && echo "arch_check: every exact build gives x86-64's bits, the fast path is within its tolerances" || exit 1
