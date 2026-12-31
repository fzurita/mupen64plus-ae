#!/usr/bin/env bash
# Apply IJIM RT64 patches to upstream git submodules (run after:
#   git submodule update --init --recursive).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
patch -d "$ROOT/src/contrib/plume" -p1 --fuzz=0 < "$ROOT/patches/plume.patch"
patch -d "$ROOT/src/contrib/plume/contrib/D3D12MemoryAllocator" -p1 --fuzz=0 < "$ROOT/patches/d3d12ma.patch"
patch -d "$ROOT/src/contrib/imgui" -p1 --fuzz=0 < "$ROOT/patches/imgui.patch"
patch -d "$ROOT/src/contrib/re-spirv" -p1 --fuzz=0 < "$ROOT/patches/re-spirv.patch"
patch -d "$ROOT/src/contrib/dxc" -p1 --fuzz=0 < "$ROOT/patches/dxc.patch"
echo "Applied all submodule patches cleanly."
