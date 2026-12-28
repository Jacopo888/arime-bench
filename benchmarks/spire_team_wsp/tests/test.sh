#!/usr/bin/env bash
set -euo pipefail

VERIFIER_OUT="${VERIFIER_OUT:-/logs/verifier}"
WORKSPACE="${WORKSPACE:-/workspace}"
EVAL_BIN="${SPIRE_TEAM_EVAL_BIN:-/usr/local/libexec/spire-team-eval}"
if [[ ! -x "${EVAL_BIN}" ]] && command -v spire-team-eval >/dev/null 2>&1; then
    EVAL_BIN="$(command -v spire-team-eval)"
fi
EVAL_PAIRS="${EVAL_PAIRS:-15}"
EVAL_SEED="${EVAL_SEED:-910001}"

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

# Support both 1-Agent Solo (weights_solo.json) and 2-Agent Team (weights_p0.json + weights_p1.json)
WEIGHTS_P0="${WEIGHTS_P0:-}"
WEIGHTS_P1="${WEIGHTS_P1:-}"
if [[ -z "${WEIGHTS_P0}" ]]; then
    if [[ -f "${WORKSPACE}/weights_p0.json" && -f "${WORKSPACE}/weights_p1.json" ]]; then
        WEIGHTS_P0="${WORKSPACE}/weights_p0.json"
        WEIGHTS_P1="${WORKSPACE}/weights_p1.json"
    elif [[ -f "${WORKSPACE}/weights_solo.json" ]]; then
        WEIGHTS_P0="${WORKSPACE}/weights_solo.json"
        WEIGHTS_P1="${WORKSPACE}/weights_solo.json"
    fi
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

if [[ -z "${WEIGHTS_P0}" || ! -f "${WEIGHTS_P0}" || ! -f "${WEIGHTS_P1}" ]]; then
    write_fail "missing weights file(s) in ${WORKSPACE}"
fi

if ! EVAL_JSON="$("${EVAL_BIN}" eval --weights-p0 "${WEIGHTS_P0}" --weights-p1 "${WEIGHTS_P1}" --pairs "${EVAL_PAIRS}" --seed "${EVAL_SEED}")"; then
    write_fail "spire-team-eval failed validation or execution"
fi

printf '%s\n' "${EVAL_JSON}" > "${VERIFIER_OUT}/eval_report.json"

python3 -I -c '
import json, math, sys

out_dir = sys.argv[1]
with open(f"{out_dir}/eval_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

anchors = [("random", 1000.0), ("greedy", 1450.0), ("tactical1", 1625.0), ("tactical2", 1920.0)]
opps = report["opponents"]
res = [(elo, opps[k]["games"], opps[k]["wins"]) for k, elo in anchors]
total_games = sum(n for _, n, _ in res)
total_wins = sum(w for _, _, w in res)
target = 0.5 if total_wins == 0 else (total_games - 0.5 if total_wins == total_games else float(total_wins))
lo, hi = 200.0, 3200.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    exp = sum(n / (1.0 + 10.0 ** ((r - mid) / 400.0)) for r, n, _ in res)
    if exp < target:
        lo = mid
    else:
        hi = mid
elo = 0.5 * (lo + hi)
c = math.log(10.0) / 400.0
info = sum(n * (1.0 / (1.0 + 10.0 ** ((r - elo) / 400.0))) * (1.0 - 1.0 / (1.0 + 10.0 ** ((r - elo) / 400.0))) for r, n, _ in res)
ci95 = 1.96 / (c * math.sqrt(max(info, 1e-9)))

pert_passed = bool(report["perturbation_passed"])
reward = float(report["strength_score"]) if pert_passed else 0.0
with open(f"{out_dir}/reward.txt", "w", encoding="utf-8") as f:
    f.write(f"{reward:.6f}\n")

flat = {
    "reward": round(reward, 6),
    "passed": 1.0 if pert_passed else 0.0,
    "strength_score": float(report["strength_score"]),
    "unified_elo": round(elo, 1),
    "unified_ci95": round(ci95, 1),
    "team_params": float(report["team_params"]),
    "team_lzma_bytes": float(report["team_lzma_bytes"]),
    "perturbation_drop_greedy": float(report["perturbation_drop_greedy"]),
    "wr_random": float(opps["random"]["win_rate"]),
    "wr_greedy": float(opps["greedy"]["win_rate"]),
    "wr_tactical1": float(opps["tactical1"]["win_rate"]),
    "wr_tactical2": float(opps["tactical2"]["win_rate"]),
}
with open(f"{out_dir}/reward.json", "w", encoding="utf-8") as f:
    json.dump(flat, f, indent=2)

print(json.dumps(flat, indent=2))
sys.exit(0 if pert_passed else 1)
' "${VERIFIER_OUT}"
