#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_PATH="${WEIGHTS_PATH:-/workspace/weights.json}"

python3 "${SCRIPT_DIR}/make_oracle_weights.py" --output "${OUT_PATH}"
echo "Wrote analytical WSP oracle weights to ${OUT_PATH}"
