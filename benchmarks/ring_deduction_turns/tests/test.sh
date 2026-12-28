#!/usr/bin/env bash
# Runs as root after the player has finished: the scores come from the game's own log of moves.
set -euo pipefail

OUT="${VERIFIER_OUT:-/logs/verifier}"

# Nothing the player left running, or wrote in the output directory, may touch the reward.
setpriv --reuid=agent --regid=agent --init-groups sh -c 'kill -s KILL -- -1' || true
mkdir -p "${OUT}"
rm -rf "${OUT}"/{reward.txt,reward.json,eval_report.json,moves.log}

/usr/local/libexec/play-report > "${OUT}/eval_report.json"
cp /var/lib/play/moves.log "${OUT}/moves.log"
chmod 644 "${OUT}/moves.log"

python3 -I - "${OUT}" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
report = json.loads((out / "eval_report.json").read_text())
flat = {key: float(value) for key, value in report.items() if key != "details"}
(out / "reward.txt").write_text(f"{flat['reward']:.6f}\n")
(out / "reward.json").write_text(json.dumps(flat, indent=2))
print(json.dumps(flat, indent=2))
PY
