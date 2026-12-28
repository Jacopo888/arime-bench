#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_PATH="${AGENT_PATH:-/workspace/agent.py}"

cp "${SCRIPT_DIR}/csp_agent.py" "${OUT_PATH}"
echo "Installed analytical CSP oracle agent to ${OUT_PATH}"
