#!/usr/bin/env bash
# Build nnkern.so — the own engine's arithmetic (nnkern.c), loaded through the LuaJIT FFI by luamemo/nn/kernels.lua.
# Without it the engine runs on the pure-Lua twin (luamemo/nn/kernels_pure.lua): same results, slower.
#
#   ./build.sh              build for the instruction sets this CPU offers (nnkern/isa_probe.c says which)
#   ./build.sh --portable   build for any CPU of this architecture (its baseline)
#   ./build.sh --isa LIST   build for the sets named (comma-separated, nnkern.h's NN_ISA_*: on x86-64 v2, v3, v4,
#                           vnni512, avxvnni — each needs the ones before it: v3 needs v2, v4 v3, vnni512 v4, avxvnni
#                           v3; on arm64 dotprod, fp16, i8mm)
#   ./build.sh --out FILE [--portable | --isa LIST]
#                           build it into FILE, for other machines: not tuned for this CPU (eval/release/nnkern_bundle.sh)
#   ./build.sh --flags [--portable | --isa LIST]
#                           print the target flags that build would use, and exit
#   ./build.sh --cflags [--portable | --isa LIST]
#                           print every compile flag that build would use (-O3, the target flags, the ones below) and
#                           -Werror, and exit: eval/nn/kern_check.sh, pool_check.sh and arch_check.sh compile nnkern.c
#                           with them, so a warning stops us there, and never the build of someone with a newer compiler
#   ./build.sh --where      print where the library goes, and exit
#   CC=clang ./build.sh     another compiler (GCC 9+ or Clang: the code uses their builtins)
#
# Needs nothing but a C compiler and the system's libm (expf, logf, cosf, sinf, powf, tanhf: llama.cpp calls the same): no
# llama.cpp. Linux and macOS. The output is named nnkern.so on macOS too.
#
# Output: $XDG_DATA_HOME/luamemo/native/nnkern.so (default ~/.local/share/luamemo/native), where luamemo looks
# (luamemo.nn.kernels); `memo nn install` runs this where a release has no prebuilt one. No root needed. Every build
# gives the same results (plan D17) but one: an arm64 build with dotprod and fp16 computes some of its sums the way that
# CPU does them best, which rounds differently (plan 7.14; nnkern.h's nn_exact asks for the others' results). --portable
# is much slower where the CPU has fused multiply-add instructions: the build does not use them (libm's fmaf instead).
#
# Instruction sets (plan 7.5): x86-64's levels as the psABI defines them, each an explicit list of flags (GCC 9 knows
# them all; -march=x86-64-v3 needs GCC 11), plus -mtune=native — never -march=native, which enables everything this CPU
# has (GFNI, AVX-512 VBMI, …: the compiler uses them), so a library built here could die of SIGILL on another CPU of the
# same level. The library records what it was built for (nn_isa_built) and luamemo refuses it on a CPU that lacks any
# of it (nn_isa_cpu, nnkern/isa.h: the probe's rule). A CPU with v4 but no vnni512 gets the v3 build: the AVX-512 one
# without VNNI took 3 times as long for a prompt of an 8-bit model and 2.6 times for a 4-bit one (plan 9.3, both builds
# timed on an i5-11400F, which has VNNI); --isa still builds it.
# arm64 (plan 7.7, 7.14): -march=armv8-a, NEON's baseline, plus +dotprod, +fp16 and +i8mm where the CPU has them —
# explicit there too (on macOS it also turns off what Apple's compiler enables by default; no -mtune: not every compiler
# takes -mtune=native there). Another architecture: its compiler's baseline.
#
# -ffp-contract=off is required, not a tuning choice: nnkern.c writes out each fused multiply-add ggml's code has; one
# the compiler added would round once where ggml rounds twice (plan Phases 6.6, 6.7, D17).
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
CC="${CC:-cc}"
DATA="${XDG_DATA_HOME:-${HOME:-.}/.local/share}/luamemo"
OUT_DIR="$DATA/native"
MODE=build PICK=probe ISA="" OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --where) echo "$OUT_DIR/nnkern.so"; exit 0 ;;
        --out) [ $# -ge 2 ] && [ -n "$2" ] || { echo "build.sh: --out needs a file" >&2; exit 2; }
               OUT="$2"; shift ;;
        --flags) MODE=flags ;;
        --cflags) MODE=cflags ;;
        --portable) PICK=portable ;;
        --isa) [ $# -ge 2 ] && [ -n "$2" ] || { echo "build.sh: --isa needs a list (v2,v3,v4,vnni512,avxvnni; dotprod,fp16,i8mm)" >&2; exit 2; }
               PICK=list ISA="$2"; shift ;;
        *) echo "build.sh: unknown option $1 (--portable, --isa LIST, --out FILE, --flags, --cflags, --where)" >&2; exit 2 ;;
    esac
    shift
done

X86=0 ARM64=0
case "$(uname -m)" in x86_64|amd64) X86=1 ;; aarch64|arm64) ARM64=1 ;; esac

# the probe: nnkern/isa_probe.c, compiled with no target flags (it must run on this CPU whatever it is)
if [ "$PICK" = probe ]; then
    TMP="$(mktemp -d)"
    trap 'rm -rf "${TMP:?}"' EXIT
    "$CC" -O1 "$HERE/isa_probe.c" -o "$TMP/isa_probe" || { echo "build.sh: the CPU probe (isa_probe.c) did not build" >&2; exit 1; }
    ISA="$("$TMP/isa_probe")" || { echo "build.sh: the CPU probe failed" >&2; exit 1; }
    case ",$ISA," in
        *,vnni512,*) ;;
        *,v4,*) ISA="${ISA/,v4/}"; echo "build.sh: built without v4: this CPU has no AVX-512 VNNI, and the v3 build is faster then" >&2 ;;
    esac
fi

# a set's flags (psABI levels; the compiler's predefined macros for them are what nn_isa_built reads); the
# architecture a set belongs to (1 x86-64, 2 arm64). arm64's are extensions of one -march, which names all of them (of
# two -march the last wins): each set's flag is the -march of the sets before it, and its own
A64="-march=armv8-a"
isa_flags() {
    case "$1" in
        v2) echo "-msse3 -mssse3 -msse4.1 -msse4.2 -mpopcnt -mcx16 -msahf" ;;
        v3) echo "-mavx -mavx2 -mbmi -mbmi2 -mf16c -mfma -mlzcnt -mmovbe -mxsave" ;;
        v4) echo "-mavx512f -mavx512bw -mavx512cd -mavx512dq -mavx512vl" ;;
        vnni512) echo "-mavx512vnni" ;;
        avxvnni) echo "-mavxvnni" ;;
        dotprod|fp16|i8mm) echo "$A64+$1" ;;
        *) return 1 ;;
    esac
}
isa_arch() { case "$1" in dotprod|fp16|i8mm) echo 2 ;; *) echo 1 ;; esac; }
# the compiler takes the flag (AVX-VNNI: GCC 11, clang 12)
cc_takes() { "$CC" "$@" -E -x c /dev/null >/dev/null 2>&1; }

TARGET="" have=","
if [ "$PICK" != portable ] && [ -n "$ISA" ]; then
    [ "$X86" = 1 ] || [ "$ARM64" = 1 ] || { echo "build.sh: --isa names x86-64 or arm64 instruction sets; this is $(uname -m)" >&2; exit 2; }
    for s in $(echo "$ISA" | tr ',' ' '); do
        f="$(isa_flags "$s")" || { echo "build.sh: unknown instruction set $s (x86-64: v2, v3, v4, vnni512, avxvnni; arm64: dotprod, fp16, i8mm)" >&2; exit 2; }
        if [ "$(isa_arch "$s")" = 1 ] && [ "$X86" = 0 ]; then
            echo "build.sh: $s is an x86-64 instruction set; this is $(uname -m)" >&2; exit 2
        fi
        if [ "$(isa_arch "$s")" = 2 ] && [ "$ARM64" = 0 ]; then
            echo "build.sh: $s is an arm64 instruction set; this is $(uname -m)" >&2; exit 2
        fi
        case "$s" in
            v3) need=v2 ;;
            v4|avxvnni) need=v3 ;;
            vnni512) need=v4 ;;
            *) need="" ;;
        esac
        if [ -n "$need" ] && [ "${have#*,"$need",}" = "$have" ]; then
            echo "build.sh: $s needs $need in the list" >&2; exit 2
        fi
        if ! cc_takes $f; then
            if [ "$PICK" = list ]; then echo "build.sh: $CC does not know $f ($s)" >&2; exit 2; fi
            echo "build.sh: $CC does not know $f: built without $s" >&2; continue
        fi
        have="$have$s,"
        if [ "$ARM64" = 1 ]; then A64="$f"; else TARGET="$TARGET $f"; fi
    done
fi
# (scheduling only: -mtune never adds an instruction)
[ "$X86" = 1 ] && [ "$PICK" != portable ] && [ -z "$OUT" ] && TARGET="-mtune=native$TARGET"
# (arm64: Armv8.0 and the sets named)
[ "$ARM64" = 1 ] && TARGET="$A64"
TARGET="${TARGET# }"
# Every compile of nnkern.c uses these (this build, and eval/nn's checks through --cflags, with -Werror on top: the
# build that ships is the one checked). -fno-builtin-sinf / -cosf: cosf and sinf of one angle stay two calls — joined,
# they become sincosf (__sincosf_stret on macOS), which need not round as they do, and the pure-Lua twin calls cosf and
# sinf. -Wno-psabi: without AVX (--portable) GCC and clang note that 32-byte vector arguments are passed differently —
# nnkern.c passes them only to its own static functions.
CFLAGS="-O3${TARGET:+ $TARGET} -ffp-contract=off -fno-math-errno -fno-builtin-sinf -fno-builtin-cosf -pthread -Wall"
CFLAGS="$CFLAGS -Wextra -Wno-psabi"
case "$MODE" in
    flags) echo "$TARGET"; exit 0 ;;
    cflags) echo "$CFLAGS -Werror"; exit 0 ;;
esac

if [ -z "$OUT" ]; then
    # luamemo never loads a library from a place that depends on the working directory.
    case "$OUT_DIR" in
        /*) ;;
        *) echo "build.sh: HOME is not set, or XDG_DATA_HOME is not an absolute path ($OUT_DIR)" >&2; exit 1 ;;
    esac
    # A directory luamemo creates is 0700; one that already exists is left as it is.
    mkdir -p "$(dirname "$DATA")"
    [ -d "$DATA" ] || mkdir -m 700 "$DATA"
    [ -d "$OUT_DIR" ] || mkdir -m 700 "$OUT_DIR"
    OUT="$OUT_DIR/nnkern.so"
fi
# (mv would put the library INTO a folder of that name, and "built" would be said)
[ ! -d "$OUT" ] || { echo "build.sh: $OUT is a folder: no library can take its place" >&2; exit 1; }
# On Linux no symbol may be left undefined. The only library symbols it may use are libm's expf, logf, cosf, sinf, powf,
# tanhf (fmaf, when the CPU has no fused multiply-add), the memset / memcpy / memmove a compiler emits for loops it
# recognises, the C runtime's stack check (__stack_chk_fail, on arm64 __stack_chk_guard too, where the compiler
# protects the stack by default, as Ubuntu's does), arm64's getauxval (isa.h's CPU check; libgcc's __getauxval) and
# the thread pool's (plan 7.3: pthreads, clock_gettime, sigfillset, and dladdr / dlopen, with which the library pins
# itself once its workers run — -ldl for a glibc before 2.34); eval/tests/test_nn_kernels.lua checks the list.
LINK=""
[ "$(uname -s)" = "Linux" ] && LINK="-Wl,-z,defs"
# shellcheck disable=SC2086  # CFLAGS and LINK are flags or nothing
"$CC" $CFLAGS -fPIC -shared $LINK "$HERE/nnkern.c" -o "$OUT.tmp" -lm -ldl
mv -f "$OUT.tmp" "$OUT"
BUILT="${have#,}"; BUILT="${BUILT%,}"
echo "built $OUT (instruction sets: ${BUILT:-the baseline})"
