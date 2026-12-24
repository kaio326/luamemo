#!/usr/bin/env bash
# eval/nn/llama_ref.sh — build llama_ref (eval/nn/llama_ref.c: llama.cpp as the own engine's reference, plan 6.1;
# its speed runs serve eval/nn/speed_bench.lua, plan 7.9) against a built llama.cpp checkout, linked the way
# gguf/build.sh links the shim. Dev and CI only, never shipped.
#
#   bash eval/nn/llama_ref.sh DEST [--asan]
#     LLAMA_DIR   the llama.cpp checkout, built (default ~/llama.cpp; eval/release/source_build.sh --llama-only DIR
#                 builds one at luamemo's pinned tag); its libraries are found in LLAMA_DIR/build/bin
#     --asan      also DEST/llama_ref_asan, with AddressSanitizer and UBSan, for runs that must show no memory errors
# Exit: 0 built · 1 a build failed or llama.cpp is not there · 2 usage.
set -eu -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-}"
[ -n "$OUT" ] || { echo "usage: bash eval/nn/llama_ref.sh DEST [--asan]" >&2; exit 2; }
ASAN=0
case "${2:-}" in "") ;; --asan) ASAN=1 ;; *) echo "usage: bash eval/nn/llama_ref.sh DEST [--asan]" >&2; exit 2 ;; esac
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LIBDIR="$LLAMA_DIR/build/bin"
[ -f "$LLAMA_DIR/include/llama.h" ] || { echo "llama_ref.sh: llama.h not found under $LLAMA_DIR/include" >&2; exit 1; }
[ -e "$LIBDIR/libllama.so" ] || [ -e "$LIBDIR/libllama.dylib" ] \
    || { echo "llama_ref.sh: no libllama in $LIBDIR (build llama.cpp first)" >&2; exit 1; }
CC="${CC:-cc}"
mkdir -p "$OUT"
FLAGS=(-std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror
       -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" -L"$LIBDIR" -Wl,-rpath,"$LIBDIR")
"$CC" -O2 "${FLAGS[@]}" "$HERE/llama_ref.c" -o "$OUT/llama_ref" -lllama -lggml-base -lm
if [ "$ASAN" = 1 ]; then
    "$CC" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer "${FLAGS[@]}" \
        "$HERE/llama_ref.c" -o "$OUT/llama_ref_asan" -lllama -lggml-base -lm
fi
echo "built $OUT/llama_ref$([ "$ASAN" = 1 ] && echo " and $OUT/llama_ref_asan") against" \
     "$(cd "$LLAMA_DIR" && git describe --tags 2>/dev/null || echo "$LLAMA_DIR")"
