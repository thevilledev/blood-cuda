#!/bin/sh
# Run from the target directory containing the prepared weights and reference.
set -eu
if [ "$(uname -s)" = Darwin ]; then
    exec ./decode
fi
nvidia-smi --query-gpu=name,driver_version --format=csv
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -lms 20 > memory.csv &
sampler=$!
stop_sampler() {
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" || true
}
trap stop_sampler EXIT
./decode
stop_sampler
trap - EXIT
awk 'NR == 1 { base=$1 } $1 > peak { peak=$1 }
     END { if (!NR) exit 1; print "GPU 0 memory (MiB): baseline", base, "peak", peak }' memory.csv
