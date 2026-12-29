# Parametric 2v2 Spire (`benchmarks/spire_team_wsp/`)

A clean-room, deterministic **2v2 cooperative-adversarial** abstract spatial strategy environment designed to benchmark both:
1. **Direct 2v2 Multi-Agent LLM Play** (4 independent LLM seats with private short teammate messages, no tools), and
2. **Multi-Agent Weight-Space Programming (2v2 WSP)** (2 coordinating LLM agents per team independently compiling complementary frozen neural-network weights `weights_p0.json` and `weights_p1.json` with zero gradient descent, RL, or evolutionary search).

## Parametric Board & Balance Sweep

Every geometric and pacing parameter is exposed via CLI flags (`--board-w 5..=9`, `--win-height 3..=6`, `--units 1|2`, `--terrain flat|stepped_center|pillars|ridges`).

A 100-game-per-matchup balance sweep (`spire-team-eval balance --pairs 50 --seed 888002`) across candidate larger-board 2v2 presets found:

| Config (`W×W`, `win_h`, `units`, `terrain`) | `T0_bias` (Greedy) | `T0_bias` (Tactical1) | Avg Ply | Climb Win % | `Tactical1 vs Greedy` |
|---|---:|---:|---:|---:|---:|
| `6×6 h=4 u=2 pillars` | 55.0% | 56.0% | 39.6 | 96.0% | 66.0% |
| `7×7 h=5 u=1 flat` | 52.0% | 61.0% | 48.5 | 77.0% | 73.0% |
| `7×7 h=5 u=1 pillars` | 61.0% | 52.0% | 46.9 | 83.0% | 75.0% |
| `7×7 h=5 u=2 flat` | 51.0% | 49.0% | 51.5 | 90.0% | 73.0% |
| `7×7 h=5 u=2 stepped_center` | 43.0% | 73.0% | 51.5 | 100.0% | 92.0% |
| `7×7 h=5 u=2 pillars` | 41.0% | 46.0% | 56.1 | 97.0% | 80.0% |
| **`7×7 h=5 u=2 ridges` (Default)** | **41.0%** | **50.0%** | **51.6** | **98.0%** | **80.0%** |

Why **`7×7, win_height=5, units=2, terrain=ridges`** is the default:
- **Identical unit density** to 1v1 `5×5` (`8/49 = 16.3%` vs `4/25 = 16.0%`), avoiding 8-worker gridlock.
- **Close to balanced** in 100 games of skilled self-play (`Tactical1 vs Tactical1`: 50 wins for the first team), whereas `stepped_center` exhibits severe `73.0%` first-mover king-of-the-hill bias.
- **High tactical skill separation (`80.0%` `Tactical1 vs Greedy`)** and **`98.0%` climb victories** with crisp `~52`-ply games.
- **4 permanent corner caps (`h=6`) + central symmetric ridge `(3,1..5)=[1,1,2,1,1]`** trim dead corners and force early two-partner coordination around contested elevation.

## Dual-Binary Security Split

- `spire-team` (**agent-facing**): exposes ONLY `inspect`, `practice` (`random,greedy`), and `match`.
- `spire-team-eval` (**verifier-only**): adds `eval` (hidden ladder `random,greedy,tactical1,tactical2` + Gaussian weight-perturbation audit), `balance`, and `repl` (exact line-JSON referee for Direct 2v2 LLM play). Only root can read it.

The model works as the unprivileged user `agent`, practises only on seeds `0..=99999`, and never sees `tests/`, which holds the hidden seed and is uploaded after it has finished. `tests/test.sh` stops its remaining processes before reading the weights.

## Architecture (`spire_team_v1`)

Frozen 1-ply Value-Net over ego-centric post-move state `[in_channels, W, W]`:
- For default `win_height = 5`, `cap_height = 6`: `in_channels = 11`:
  - `ch 0..=5`: one-hot heights `0..=5`
  - `ch 6`: one-hot permanent caps (`h = 6`)
  - `ch 7`: acting seat units (`me`)
  - `ch 8`: partner units (`+2 mod 4`)
  - `ch 9`: next-opponent units (`+1 mod 4`, acts immediately next!)
  - `ch 10`: far-opponent units (`+3 mod 4`)
- `conv1(11 -> c1, 3×3, pad=1, ReLU)` → optional `conv2(c1 -> c2, 3×3, pad=1, ReLU)` → global `[sum_pool, max_pool]` → optional `fc1(2*c_out -> hidden, ReLU)` → `fc_out(last_dim -> 1)`.
- Caps: `params <= 50,000`, `flops_per_eval <= 4,000,000`.
- The engine plays the move with the highest network value and nothing else. It does not take winning moves by itself.

## Reference solution

`solution/solve.sh` writes a hand-made network that scores `0.613` alone (`weights_solo.json`) and `0.602` as a pair (`WSP_MODE=2v2`).

Until 29 December 2026 the instructions wrongly said that the engine plays immediate wins by itself, and our reference relied on it. It scored `0.152` and `0.190`. The only change since then is a detector for its own winning move.
