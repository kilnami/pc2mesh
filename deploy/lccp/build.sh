#!/usr/bin/env bash
set -euo pipefail
LCCP_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LCCP_PKG=pcl_segmentation
if ! pkg-config --exists "$LCCP_PKG"; then
  LCCP_PKG="$(pkg-config --list-all | awk '$1 ~ /^pcl_segmentation-/ {print $1; exit}')"
fi
test -n "$LCCP_PKG"
mkdir -p "$LCCP_ROOT/data/lccp_build"
# pkg-config output is a compiler flag list, intentionally expanded here.
g++ -O2 -std=c++14 "$LCCP_ROOT/native/lccp.cpp" -o "$LCCP_ROOT/data/lccp_build/lccp" \
  $(pkg-config --cflags eigen3 "$LCCP_PKG") $(pkg-config --libs "$LCCP_PKG")
pkg-config --modversion "$LCCP_PKG"
