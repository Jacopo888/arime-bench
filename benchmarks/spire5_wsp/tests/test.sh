#!/usr/bin/env bash
set -euo pipefail

WEIGHTS_PATH="${WEIGHTS_PATH:-/workspace/weights.json}"
VERIFIER_OUT="${VERIFIER_OUT:-/logs/verifier}"
SPIRE5_EVAL_BIN="${SPIRE5_EVAL_BIN:-${SPIRE5_BIN:-/usr/local/libexec/spire5-eval}}"
if [[ ! -x "${SPIRE5_EVAL_BIN}" ]] && command -v spire5-eval >/dev/null 2>&1; then
    SPIRE5_EVAL_BIN="$(command -v spire5-eval)"
fi
EVAL_PAIRS="${EVAL_PAIRS:-50}"
EVAL_SEED="${EVAL_SEED:-900001}"

mkdir -p "${VERIFIER_OUT}"

# In the container the verifier is root and the model worked as `agent`: stop whatever it left
# running, then keep this directory and the reward files out of its reach.
if [[ "$(id -u)" == 0 ]] && id agent >/dev/null 2>&1; then
    setpriv --reuid=agent --regid=agent --init-groups sh -c 'kill -s KILL -- -1' || true
    TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    chown -R root:root "${TESTS_DIR}"
    chmod 700 "${TESTS_DIR}"
fi
rm -rf "${VERIFIER_OUT}"/{reward.txt,reward.json,eval_report.json}

write_fail() {
    local reason="$1"
    echo "0.0" > "${VERIFIER_OUT}/reward.txt"
    python3 -I -c '
import json, sys
out_dir, reason = sys.argv[1], sys.argv[2]
with open(f"{out_dir}/reward.json", "w", encoding="utf-8") as f:
    json.dump({"reward": 0.0, "passed": 0.0}, f, indent=2)
with open(f"{out_dir}/eval_report.json", "w", encoding="utf-8") as f:
    json.dump({"passed": False, "reward": 0.0, "error": reason}, f, indent=2)
' "${VERIFIER_OUT}" "${reason}"
    echo "VERIFIER FAIL: ${reason}" >&2
    exit 1
}

if [[ ! -f "${WEIGHTS_PATH}" ]]; then
    write_fail "missing weights file at ${WEIGHTS_PATH}"
fi

if ! EVAL_JSON="$("${SPIRE5_EVAL_BIN}" eval --weights "${WEIGHTS_PATH}" --suite eval --pairs "${EVAL_PAIRS}" --seed "${EVAL_SEED}")"; then
    write_fail "spire5-eval failed validation or execution"
fi

printf '%s\n' "${EVAL_JSON}" > "${VERIFIER_OUT}/eval_report.json"

python3 -I -c '
import json, sys

out_dir = sys.argv[1]
with open(f"{out_dir}/eval_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

reward = float(report["reward"])
passed = bool(report["gates"]["all_passed"])
opps = report["opponents"]

with open(f"{out_dir}/reward.txt", "w", encoding="utf-8") as f:
    f.write(f"{reward:.6f}\n")

flat_metrics = {
    "reward": reward,
    "passed": 1.0 if passed else 0.0,
    "strength_score": float(report["strength_score"]),
    "elo_estimate": float(report["elo_estimate"]),
    "params": float(report["params"]),
    "raw_bytes": float(report["raw_bytes"]),
    "lzma_bytes": float(report["lzma_bytes"]),
    "flops_per_eval": float(report["flops_per_eval"]),
    "avg_ms_per_move": float(report["avg_ms_per_move"]),
    "perturbation_drop": float(report["perturbation_audit"]["mean_drop"]),
    "wr_random": float(opps["random"]["win_rate"]),
    "wr_greedy": float(opps["greedy"]["win_rate"]),
    "wr_minimax1": float(opps["minimax1"]["win_rate"]),
    "wr_minimax2": float(opps["minimax2"]["win_rate"]),
    "wr_minimax3": float(opps["minimax3"]["win_rate"]),
}
with open(f"{out_dir}/reward.json", "w", encoding="utf-8") as f:
    json.dump(flat_metrics, f, indent=2)

print(json.dumps(flat_metrics, indent=2))
sys.exit(0 if passed else 1)
' "${VERIFIER_OUT}"
