#!/usr/bin/env bash
# Plays the recorded answers, to prove that the whole path works and that the top score is 1.
set -euo pipefail

while IFS= read -r move; do
    play "${move}"
done < "$(dirname "${BASH_SOURCE[0]}")/answers.jsonl"
