#!/usr/bin/env bash
# Check nnkern's thread pool (plan 7.3): eval/nn/pool_check.c compiled with nnkern.c and run.
#
#   eval/nn/pool_check.sh          build.sh's own flags (build.sh --cflags: -O3 and the target flags for this CPU …)
#   eval/nn/pool_check.sh --tsan   under ThreadSanitizer (data races, lock order), -O1
#   eval/nn/pool_check.sh --asan   under AddressSanitizer + UndefinedBehaviorSanitizer, -O1
#
# Needs a C compiler only (no llama.cpp). Builds in a temporary directory, removed at the end.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SAN=""
CC="${CC:-cc}"
CFLAGS="$(CC="$CC" bash "$ROOT/nnkern/build.sh" --cflags)" || exit 1
case "${1:-}" in
    --tsan) SAN="-fsanitize=thread -O1" ;;   # (the last -O wins)
    --asan) SAN="-fsanitize=address,undefined -fno-sanitize-recover=all -O1" ;;
    "") ;;
    *) echo "pool_check.sh: unknown option $1 (--tsan, --asan)" >&2; exit 2 ;;
esac
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP:?}"' EXIT
# shellcheck disable=SC2086  # CFLAGS and SAN are flags or nothing
"$CC" $CFLAGS -g -DNN_STATIC $SAN "$ROOT/nnkern/nnkern.c" "$HERE/pool_check.c" -o "$TMP/pool_check" -lm -ldl
# (TSan: halt on the first report, so a race fails the run; die_after_fork=0 lets the fork check's child start its
# workers, which TSan otherwise refuses after any fork of a process with threads)
TSAN_OPTIONS="halt_on_error=1 second_deadlock_stack=1 die_after_fork=0" "$TMP/pool_check"
echo "pool_check: exit 0 with workers alive"
