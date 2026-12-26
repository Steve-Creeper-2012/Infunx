#!/bin/bash
# Build the Infunx Metal runtime dylib + offline metallib compiler (macOS only).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
swiftc -emit-library -o "$DIR/libinfunx_metal.dylib" "$DIR/metal_rt.swift" \
  -Xlinker -install_name -Xlinker "$DIR/libinfunx_metal.dylib"
swiftc -o "$DIR/metalc" "$DIR/metalc.swift"
echo "built $DIR/libinfunx_metal.dylib and $DIR/metalc"
