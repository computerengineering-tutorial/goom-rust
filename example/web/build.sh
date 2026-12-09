#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "Building goom-web WASM package into ${SCRIPT_DIR}/pkg ..."
wasm-pack build "${ROOT_DIR}/crates/goom-web" \
  --target web \
  --out-dir "${SCRIPT_DIR}/pkg" \
  --release

echo ""
echo "Done! Serve locally with:"
echo "  cd ${SCRIPT_DIR} && python3 -m http.server 8080"
