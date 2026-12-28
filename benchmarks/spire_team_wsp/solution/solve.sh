#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-/workspace}"
MODE="${WSP_MODE:-solo}"

if [[ "${MODE}" == "2v2" ]]; then
    python3 "${SCRIPT_DIR}/oracle_2v2.py" --out-dir "${OUT_DIR}"
    echo "Wrote analytical 2v2 WSP oracle weights to ${OUT_DIR}/weights_p0.json and weights_p1.json"
else
    python3 "${SCRIPT_DIR}/oracle_2v2.py" --solo --out-dir "${OUT_DIR}"
    echo "Wrote analytical Solo WSP oracle weights to ${OUT_DIR}/weights_solo.json"
fi
