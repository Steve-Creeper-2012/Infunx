#!/bin/bash
# One-shot verification: build Metal runtime + compiler, run all tests.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/compiler/runtime" && ./build.sh
cd "$ROOT/compiler" && cargo test
echo "ALL TESTS PASSED"
