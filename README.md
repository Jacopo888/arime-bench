# Arime Bench — public preview

**Provisional results:** [arime-labs.pages.dev](https://arime-labs.pages.dev)
**Contact:** `jacopodabundo@gmail.com`

Arime Bench is a set of deterministic games and planning tasks for language models, written in Rust and packaged in the [Harbor](https://harborframework.com/) container format. The full project has three parts:

1. **Long games and hidden rules.** The model plays against a referee that never lists the legal moves. Theme, numbers and rules can be changed one at a time; in the published results so far only the theme has changed.
2. **Several agents.** Agents that see different information cooperate with short messages, or play against each other.
3. **Weight-Space Programming (WSP).** The model writes the weights of a small neural network from the rules of a game, without training it. The network then plays alone.

This repository holds the **public preview**: three Harbor tasks with their verifiers, reference solutions and results. One task is a deduction game played move by move; two are WSP tasks. The results of the first two parts were obtained with our own harness and are on the website; those tasks are not packaged here yet. The private tasks have not been created yet and will not be published.

## The three tasks

| Task | What the model does | How it is scored | Reference solution |
|---|---|---|---|
| [`ring_deduction_turns`](benchmarks/ring_deduction_turns/) | Solves 10 hidden deduction puzzles, one JSON move at a time | Mean score of the 10 puzzles, replayed from the game's own log | `1.000` (replays the known answers); a solver that sees only what a player sees gets `0.785` |
| [`spire5_wsp`](benchmarks/spire5_wsp/) | Writes a network for a 1v1 game | Weighted win rate over 500 games against five fixed opponents | `0.459` |
| [`spire_team_wsp`](benchmarks/spire_team_wsp/) | Writes one network that plays both seats of a 2v2 team | Weighted win rate over 120 games against four fixed opponents | `0.613` |

In the WSP tasks the size of the network is limited (50,000 parameters) and reported, and does not change the score. The verifier also adds noise to the weights: if the network plays just as well afterwards, the reward is 0. Every condition that sets a reward to 0 is written in the task's instruction.

All engines are Rust crates without dependencies. In every task the model works as an unprivileged user; the verifier, the hidden seeds and the game log belong to root.

### One frontier model, run through the API

Claude Sonnet 5.6, one scored run per task, 28 and 29 December 2026:

| Task | Harbor agent | Harbor | Score | API cost |
|---|---|---|---:|---:|
| `ring_deduction_turns` | `OneMoveAgent` (no tools, one call per move) | 0.31.0 | `0.683`: 9 of 10 solved, no illegal move | $1.61 |
| `spire5_wsp` | `terminus-2` | 0.21.0 | `0.492` | $0.15 |
| `spire_team_wsp` | `terminus-2` | 0.21.0 | `0.607` | $0.14 |

The deduction score has a standard error of about 0.08, because ten puzzles are few. The two WSP runs use the corrected instructions. With the earlier ones, on Harbor 0.31.0, the same model scored `0.452` and `0.255`, and both runs reached the time limit. The new runs ended before it. A test with `terminus-2` on the deduction task, stopped at 12 steps, scored `0.065`.

## 2v2 WSP: three labs

Four models wrote networks for the 2v2 game at `high` effort: once alone (**Solo**, one network for both seats), and once as two agents that first agreed on a plan in three messages (**Team**). Every entry played the same 120 hidden games (`seed = 910001`). The win rate in brackets is against the strongest opponent, which looks two moves ahead.

> **Two limits of these results.**
> - **The task text had an error.** It said that the engine plays immediate wins by itself. It does not. Networks whose authors believed it lost games that they could have won. The text is now corrected; the networks below were written from the old one. If the engine did what the text said, Opus 5.5 Team against its own Solo would move from −343 to −224 Elo; the results of the other three models would not change.
> - **There is one run per model and condition.** The intervals cover the games, not how much another run of the same model would differ. Each lab's model ran in that lab's own command-line program (Opus 5.5 Team ran in a different one from Opus 5.5 Solo), with a limit of 12 to 13 minutes. All Astra runs ended by themselves; 10 of the 11 other runs reached the limit and were scored on the last saved file.

| Model (`high`) | Solo Elo | Team Elo | Team against own Solo, 200 games |
|---|---:|---:|---:|
| GPT-6.3 Astra | 2215 ± 149 (86.7%) | 2215 ± 149 (93.3%) | 89–111, −38 Elo (not significant) |
| Claude Opus 5.6 | 1878 ± 90 (40.0%) | 1705 ± 82 (13.3%) | 55–145, −167 Elo |
| Gemini 4 Neon | 1866 ± 89 (46.7%) | 1715 ± 82 (26.7%) | 58–142, −155 Elo |
| Claude Opus 5.5 | 1787 ± 85 (36.7%) | 1411 ± 84 (0.0%) | 24–176, −343 Elo |
| Neon and Opus 5.6 as one team | — | 1685 ± 81 (26.7%) | 57–143 against Solo Neon, 64–136 against Solo Opus 5.6 |
| Solo Neon and Solo Opus 5.6, paired without a plan | — | 1985 ± 100 (60.0%) | 93–107 against Solo Neon, 108–92 against Solo Opus 5.6 |
| *Our reference (corrected rule)* | 1745 ± 83 (36.7%) | 1735 ± 83 (33.3%) | 112–88, +42 Elo (not significant) |

The Elo scale uses fixed ratings for the four opponents (1000, 1450, 1625, 1920) taken from the 1v1 game, so it is only a rough guide here. Astra is above the top of the scale. The win counts are the solid part.

**What we see:** in three of the four models, two agents who agreed on a plan wrote a weaker team than one agent alone. [`docs/wsp_forensic_analysis.md`](docs/wsp_forensic_analysis.md) reads the networks and the plans and suggests why. The raw tables are in [`results/`](results/).

## Running it

You need Docker (your user must be allowed to use it), Python 3.12 or later, and Rust only for the local commands.

### With Harbor

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install "harbor==0.31.0"

# Reference solution
harbor run -p benchmarks/ring_deduction_turns -a oracle -e docker

# A model plays the deduction game: one API call per move, no tools
export ANTHROPIC_API_KEY=...
PYTHONPATH=. harbor run -p benchmarks/ring_deduction_turns -e docker \
  -a benchmarks.agents.one_move:OneMoveAgent -m anthropic/claude-sonnet-5-6

# A model with a terminal writes a network
harbor run -p benchmarks/spire5_wsp -a terminus-2 -m anthropic/claude-sonnet-5-6 -e docker
```

Models are called through their API with an API key. `OneMoveAgent` and `terminus-2` call it from outside the container. An agent that runs inside the container can reach only the hosts listed in `task.toml` (the Anthropic, OpenAI and Google APIs); add any other endpoint with `--allow-agent-host`.

Checked on 29 December 2026 with Harbor 0.21.0 (the version in Kaggle's published runner image) and 0.31.0: on both, the reference solutions score `1.000`, `0.459` and `0.613`, and an agent that does nothing scores `0` on all three tasks.

### Without Docker

```bash
for t in spire5_wsp spire_team_wsp ring_deduction_turns; do
  cargo test --manifest-path benchmarks/$t/environment/engine/Cargo.toml
done

# The 2v2 reference and its verifier: prints a reward of 0.613 (about a minute)
cargo build --release --bins --manifest-path benchmarks/spire_team_wsp/environment/engine/Cargo.toml
OUT_DIR=/tmp/wsp_demo bash benchmarks/spire_team_wsp/solution/solve.sh
WORKSPACE=/tmp/wsp_demo VERIFIER_OUT=/tmp/wsp_logs \
  SPIRE_TEAM_EVAL_BIN=benchmarks/spire_team_wsp/environment/engine/target/release/spire-team-eval \
  bash benchmarks/spire_team_wsp/tests/test.sh
```

## License

MIT, see [`LICENSE`](LICENSE). The code and rule texts in this repository were written for this project and contain no third-party code or artwork.
