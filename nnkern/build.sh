#!/usr/bin/env bash
# Build nnkern.so — the own engine's arithmetic (nnkern.c), loaded through the LuaJIT FFI by luamemo/nn/kernels.lua.
# Without it the engine runs on the pure-Lua twin (luamemo/nn/kernels_pure.lua): same results, slower.
#
#   ./build.sh            build for this machine's CPU (-march=native)
#   ./build.sh --portable build for any CPU of this architecture (no -march)
#   ./build.sh --where    print where the library goes, and exit
#   CC=clang ./build.sh   another compiler (GCC or Clang: the code uses their builtins)
#
# Needs nothing but a C compiler and the system's libm (expf, cosf, sinf, powf, tanhf: llama.cpp calls the same): no
# llama.cpp.
# Linux and macOS. The output is named nnkern.so on macOS too.
#
# Output: $XDG_DATA_HOME/luamemo/native/nnkern.so (default ~/.local/share/luamemo/native), where luamemo looks
# (luamemo.nn.kernels). No root needed. --portable gives the same results as the default, only slower where the CPU
# has fused multiply-add instructions that the build then does not use (libm's fmaf instead).
#
# -ffp-contract=off is required, not a tuning choice: nnkern.c writes out each fused multiply-add ggml's code has; one
# the compiler added would round once where ggml rounds twice (plan Phases 6.6, 6.7, D17).
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${XDG_DATA_HOME:-${HOME:-.}/.local/share}/luamemo"
OUT_DIR="$DATA/native"
MARCH="-march=native"
case "${1:-}" in
    --where) echo "$OUT_DIR/nnkern.so"; exit 0 ;;
    --portable) MARCH="" ;;
    "") ;;
    *) echo "build.sh: unknown option $1 (--portable, --where)" >&2; exit 2 ;;
esac
# luamemo never loads a library from a place that depends on the working directory.
case "$OUT_DIR" in
    /*) ;;
    *) echo "build.sh: HOME is not set, or XDG_DATA_HOME is not an absolute path ($OUT_DIR)" >&2; exit 1 ;;
esac

# A directory luamemo creates is 0700; one that already exists is left as it is.
mkdir -p "$(dirname "$DATA")"
[ -d "$DATA" ] || mkdir -m 700 "$DATA"
[ -d "$OUT_DIR" ] || mkdir -m 700 "$OUT_DIR"

# On Linux no symbol may be left undefined. The only library symbols it may use are libm's expf, cosf, sinf, powf,
# tanhf (fmaf, when the CPU has no fused multiply-add), the memset / memcpy / memmove a compiler emits for loops it
# recognises, and the C runtime's stack check (__stack_chk_fail, where the compiler protects the stack by default, as
# Ubuntu's does); eval/tests/test_nn_kernels.lua checks the list. -fno-builtin-sinf / -cosf: cosf and sinf of one
# angle stay two calls — joined, they become sincosf (__sincosf_stret on macOS), which need not round as they do, and
# the pure-Lua twin calls cosf and sinf.
LINK=""
[ "$(uname -s)" = "Linux" ] && LINK="-Wl,-z,defs"
# shellcheck disable=SC2086  # MARCH and LINK are flags or nothing
"${CC:-cc}" -O3 $MARCH -ffp-contract=off -fno-math-errno -fno-builtin-sinf -fno-builtin-cosf -fPIC -shared $LINK \
    -Wall -Wextra -Werror "$HERE/nnkern.c" -o "$OUT_DIR/nnkern.so.tmp" -lm
mv -f "$OUT_DIR/nnkern.so.tmp" "$OUT_DIR/nnkern.so"
echo "built $OUT_DIR/nnkern.so"
