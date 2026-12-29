#!/bin/sh
set -eu
# Keep the PTX dependency out of the library workspace.
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R tests/cuda "$dir/cuda_tests"
cp -R pkg/cuda tests/projection "${1:?pass the blood-incantation checkout}/pkg/ptx" "$dir/"
cat > "$dir/workspace.blood" <<'BLOOD'
Workspace {
    members: ["cuda", "cuda_tests", "projection", "ptx"]
    toolchain: "0.0.25"
}
BLOOD
(cd "$dir" && blood check && blood lint && blood build projection.main -o check-projection)
if [ "${2:-}" != --build-only ]; then "$dir/check-projection"; fi
