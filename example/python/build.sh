#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "Building goom-android shared library for Python ctypes..."
cargo build --release -p goom-android --manifest-path "${ROOT_DIR}/Cargo.toml"

echo "Running Python demo..."
python3 "${SCRIPT_DIR}/demo.py"
