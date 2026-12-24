#!/usr/bin/env bash
# Build eval/nn/kern_check.c with nnkern/nnkern.c against a built llama.cpp, and run it (plan Phase 6.6). Dev only.
#
#   eval/nn/kern_check.sh            all checks (the 2^32 floats take about a minute)
#   eval/nn/kern_check.sh --fast     without the 2^32 sweep
#   eval/nn/kern_check.sh --asan     built with AddressSanitizer and UndefinedBehaviorSanitizer, float-cast-overflow
#                                    included (GCC's "undefined" leaves it out: a NaN cast to an int), and --fast
#   eval/nn/kern_check.sh --plant    an --asan build that reads one byte past a weight row: it must be caught
#   eval/nn/kern_check.sh --portable nnkern.c built as nnkern/build.sh --portable builds it (the baseline: the generic
#                                    vector code, not the AVX2 path), and --fast
#   eval/nn/kern_check.sh --avx2     nnkern.c built for an AVX2 CPU without AVX-512 (build.sh --isa v2,v3: F16C and the
#                                    AVX2 integer path, no VNNI — the cheap VPS class), and --fast
# Otherwise nnkern.c gets the target flags build.sh gives this CPU (build.sh --flags).
#
# LLAMA_DIR defaults to ~/llama.cpp (headers in ggml/include, libraries in build/bin). The binary goes to a temporary
# directory, never into the checkout.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LIBDIR="$LLAMA_DIR/build/bin"
[ -f "$LLAMA_DIR/ggml/include/ggml-cpu.h" ] || { echo "ggml-cpu.h not found under $LLAMA_DIR/ggml/include" >&2; exit 1; }
SAN="" RUN="" PICK=""
case "${1:-}" in
    "") ;;
    --fast) RUN="--fast" ;;
    --asan) SAN="-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -g"; RUN="--fast" ;;
    --plant) SAN="-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -g"; RUN="--plant" ;;
    --portable) PICK="--portable"; RUN="--fast" ;;
    --avx2) PICK="--isa v2,v3"; RUN="--fast" ;;
    *) echo "kern_check.sh: unknown option $1 (--fast, --asan, --plant, --portable, --avx2)" >&2; exit 2 ;;
esac
# (the flags nnkern/build.sh would build with — this CPU's instruction sets, or the ones named — so the build that
# ships is the one checked: -ffp-contract=off is what makes the conversions ggml's)
# shellcheck disable=SC2086  # PICK is options or nothing
CFLAGS="$(CC=cc bash "$ROOT/nnkern/build.sh" --cflags $PICK)" || exit 1
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
# (kern_check.c always native — ggml's side is the library's anyway; -DNN_STATIC: compiled into a program, the thread
# pool does not pin a library; kern_check computes on one thread — eval/nn/pool_check.sh checks the pool)
# shellcheck disable=SC2086  # CFLAGS and SAN are lists of flags or nothing
cc $CFLAGS -fPIC -DNN_STATIC $SAN -c "$ROOT/nnkern/nnkern.c" -o "$OUT/nnkern.o"
# shellcheck disable=SC2086
cc -O2 -march=native -ffp-contract=off -fno-builtin-sinf -fno-builtin-cosf -pthread $SAN -Wall -Wextra "$HERE/kern_check.c" "$OUT/nnkern.o" -o "$OUT/kern_check" \
   -I"$ROOT/nnkern" -I"$LLAMA_DIR/ggml/include" -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-cpu -lggml-base -lm -ldl
# shellcheck disable=SC2086  # RUN is one option or none
"$OUT/kern_check" $RUN
