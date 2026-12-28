#!/usr/bin/env bash
set -euo pipefail

AGENT_PATH="${AGENT_PATH:-/workspace/agent.py}"
VERIFIER_OUT="${VERIFIER_OUT:-/logs/verifier}"
EVAL_BIN="${RING_DEDUCT_EVAL_BIN:-/usr/local/libexec/ring-deduct-eval}"
if [[ ! -x "${EVAL_BIN}" ]] && command -v ring-deduct-eval >/dev/null 2>&1; then
    EVAL_BIN="$(command -v ring-deduct-eval)"
fi
EVAL_GAMES="${EVAL_GAMES:-50}"
EVAL_SEED="${EVAL_SEED:-920001}"

mkdir -p "${VERIFIER_OUT}"

# In the container the verifier is root and the submitted agent is not: it cannot read this
# directory, the evaluator or its environment, so the hidden seed stays out of its reach.
RUN_AS=""
if [[ "$(id -u)" == 0 ]] && id agent >/dev/null 2>&1; then
    TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    chown -R root:root "${TESTS_DIR}"
    chmod 700 "${TESTS_DIR}"
    RUN_AS="setpriv --reuid=agent --regid=agent --init-groups --no-new-privs --reset-env "
fi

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

if [[ ! -f "${AGENT_PATH}" ]]; then
    write_fail "missing agent script at ${AGENT_PATH}"
fi

EVAL_STATUS=0
EVAL_JSON="$(RING_DEDUCT_EVAL_SEED="${EVAL_SEED}" "${EVAL_BIN}" eval --cmd "${RUN_AS}python3 ${AGENT_PATH}" --games "${EVAL_GAMES}")" || EVAL_STATUS=$?

# Nothing the agent left running, or wrote in the output directory, may touch the reward.
if [[ -n "${RUN_AS}" ]]; then
    ${RUN_AS} sh -c 'kill -s KILL -- -1' || true
fi
rm -rf "${VERIFIER_OUT}"/{reward.txt,reward.json,eval_report.json}

if (( EVAL_STATUS != 0 )); then
    write_fail "ring-deduct-eval failed execution"
fi

printf '%s\n' "${EVAL_JSON}" > "${VERIFIER_OUT}/eval_report.json"

python3 -I -c '
import json, sys

out_dir = sys.argv[1]
with open(f"{out_dir}/eval_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

reward = float(report["reward"])
passed = bool(report["passed"])

with open(f"{out_dir}/reward.txt", "w", encoding="utf-8") as f:
    f.write(f"{reward:.6f}\n")

flat = {
    "reward": reward,
    "passed": 1.0 if passed else 0.0,
    "solve_rate": float(report["solve_rate"]),
    "mean_score": float(report["mean_score"]),
    "avg_time_used": float(report["avg_time_used"]),
    "avg_probes_used": float(report["avg_probes_used"]),
    "total_illegal": float(report["total_illegal"]),
}
with open(f"{out_dir}/reward.json", "w", encoding="utf-8") as f:
    json.dump(flat, f, indent=2)

print(json.dumps(flat, indent=2))
sys.exit(0 if passed else 1)
' "${VERIFIER_OUT}"
