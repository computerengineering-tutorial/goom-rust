#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

FEATURES=""
if [[ "${1:-}" == "--live-audio" ]]; then
  FEATURES="--features live-audio"
  shift
fi

echo "Building & running goom-desktop (release)..."
cargo run --release -p goom-desktop ${FEATURES} --manifest-path "${ROOT_DIR}/Cargo.toml" -- "$@"
