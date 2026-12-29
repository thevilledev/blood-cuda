#!/bin/sh
# A Mac without GPU access can still compile all three programs.
set -eu
mkdir -p target
blood build metal_parity.main -o target/metal-parity
blood build metal_tests.main -o target/metal-tests
blood build compute_parity.main -o target/compute-parity
status=0
./target/metal-parity || status=$?
if [ "$status" = 77 ] && [ "${1:-}" = --allow-no-device ]; then
    echo "Metal execution skipped. All three binaries built successfully."
    exit 0
fi
if [ "$status" != 0 ]; then exit "$status"; fi
./target/metal-tests
./target/compute-parity metal
