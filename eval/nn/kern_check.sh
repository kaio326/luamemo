#!/usr/bin/env bash
# Build eval/nn/kern_check.c with nnkern/nnkern.c against a built llama.cpp, and run it (plan Phase 6.6). Dev only.
#
#   eval/nn/kern_check.sh            all checks (the 2^32 floats take about a minute)
#   eval/nn/kern_check.sh --fast     without the 2^32 sweep
#   eval/nn/kern_check.sh --asan     built with AddressSanitizer and UndefinedBehaviorSanitizer, float-cast-overflow
#                                    included (GCC's "undefined" leaves it out: a NaN cast to an int), and --fast
#   eval/nn/kern_check.sh --plant    an --asan build that reads one byte past a weight row: it must be caught
#
# LLAMA_DIR defaults to ~/llama.cpp (headers in ggml/include, libraries in build/bin). The binary goes to a temporary
# directory, never into the checkout.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LIBDIR="$LLAMA_DIR/build/bin"
[ -f "$LLAMA_DIR/ggml/include/ggml-cpu.h" ] || { echo "ggml-cpu.h not found under $LLAMA_DIR/ggml/include" >&2; exit 1; }
SAN="" RUN=""
case "${1:-}" in
    "") ;;
    --fast) RUN="--fast" ;;
    --asan) SAN="-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -g"; RUN="--fast" ;;
    --plant) SAN="-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -g"; RUN="--plant" ;;
    *) echo "kern_check.sh: unknown option $1 (--fast, --asan, --plant)" >&2; exit 2 ;;
esac
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
# (nnkern.c with the flags nnkern/build.sh uses: -ffp-contract=off is what makes the conversions ggml's; cosf and sinf
# kept two calls, as the twin makes them)
# shellcheck disable=SC2086  # SAN is a list of flags
cc -O2 -march=native -ffp-contract=off -fno-builtin-sinf -fno-builtin-cosf $SAN -Wall -Wextra "$HERE/kern_check.c" "$ROOT/nnkern/nnkern.c" -o "$OUT/kern_check" \
   -I"$ROOT/nnkern" -I"$LLAMA_DIR/ggml/include" -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-cpu -lggml-base -lm
# shellcheck disable=SC2086  # RUN is one option or none
"$OUT/kern_check" $RUN
