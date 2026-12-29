# Arime Ring Deduction, move by move (`benchmarks/ring_deduction_turns/`)

The model plays 10 hidden puzzles itself, one JSON move at a time.

- **Playing:** `play` prints the state, `play '<JSON>'` makes one move. The state carries the whole history of the puzzle, so nothing has to be remembered between turns. It never lists the legal moves.
- **Mistakes:** a move that is not legal, or not one JSON object, costs no time and allows one more try. A second failure in a row loses the puzzle.
- **Score:** the mean over the 10 puzzles, from 0 to 1. Unfinished puzzles count as zero, and `finished` in `reward.json` says how many were played to the end. `passed` means at least 9 solved.
- **Precision:** ten puzzles are few. The standard error of a score near 0.7 is about 0.08, so compare models on several runs or on more puzzles.
- **Interruptions:** `OneMoveAgent` retries a failed API call for about 18 minutes and logs each failure in `turns.jsonl`. After 6 hours the game stops.
- **Separation:** the model works as the unprivileged user `agent`. The seed and the log of moves belong to root, and `play` (setuid root, not readable) is the only way to them. The log is written before a result is shown, so a move cannot be tried and taken back.
- **Verifier:** `tests/test.sh` replays the log and writes `reward.txt`, `reward.json`, `eval_report.json` and `moves.log`.
- **Reference solution:** `solution/solve.sh` plays the recorded answers at once and scores 1. It proves that the path works; it is not a player to compare with. `solution/exact_solver.py`, which knows only what a player sees, scores 0.785 (10 of 10 solved, 12.6 time units on average).

## Running it

The exact solver, from this folder:

```bash
docker build environment/ -t arime-ring-deduction-turns
docker run --rm --network none -v "$PWD/solution:/solution:ro" arime-ring-deduction-turns \
    sh -c 'setpriv --reuid=agent --regid=agent --init-groups python3 /solution/exact_solver.py && /usr/local/libexec/play-report'
```

Without tools, one new conversation per turn and one move per reply:

```bash
PYTHONPATH=. harbor run -p benchmarks/ring_deduction_turns -e docker \
    -a benchmarks.agents.one_move:OneMoveAgent -m anthropic/claude-sonnet-5-6
```

Any other Harbor agent works too, but it has a terminal: the task tells it not to write a program that chooses the moves, and nothing enforces that. Compare models only within the same agent.

To change the puzzles, write another number in `environment/hidden_seed` and record the new `answer` lines of `/usr/local/libexec/play-report` in `solution/answers.jsonl`.
