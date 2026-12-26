#!/bin/bash
# Build the Infunx Metal runtime dylib (macOS only).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
swiftc -emit-library -o "$DIR/libinfunx_metal.dylib" "$DIR/metal_rt.swift" \
  -Xlinker -install_name -Xlinker "$DIR/libinfunx_metal.dylib"
echo "built $DIR/libinfunx_metal.dylib"
