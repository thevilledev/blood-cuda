#!/bin/sh
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cc -Wall -Wextra -Werror -fPIC -shared tests/driver.c -o "$dir/libcuda.so.1"
blood build compute_parity.main -o "$dir/compute-parity"
blood build dispatch_tests.main -o "$dir/dispatch-tests"
export LD_LIBRARY_PATH="$dir"
export DYLD_LIBRARY_PATH="$dir"
./parity
status=0
FAIL_SYNC=1 ./parity 2>"$dir/error" || status=$?
test "$status" = 1
grep -Fx 'CUDA driver status 700' "$dir/error"
"$dir/compute-parity" cuda
"$dir/dispatch-tests"
