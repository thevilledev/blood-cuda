#!/bin/sh
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda pkg/compute pkg/metal tests/qwen "${1:?pass the blood-incantation checkout}/pkg/ptx" "$dir/"
cat > "$dir/workspace.blood" <<'BLOOD'
Workspace {
    members: ["cuda", "metal", "compute", "qwen", "ptx"]
    toolchain: "0.0.25"
}
BLOOD
mkdir -p target
(cd "$dir" && blood check && blood lint && blood test qwen && blood build qwen.main -o decode)
cp "$dir/decode" target/decode
