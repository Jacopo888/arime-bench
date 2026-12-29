# Spire 5×5 WSP — Design & Specification

**Spire 5×5 WSP** is a clean-room, purely abstract **Weight-Space Programming (WSP)** benchmark packaged in the Harbor container task format. An agent receives the deterministic rules of Spire 5×5 and the exact specification of a frozen 1-ply neural Value-Net architecture, and must synthesize a static weight file (`/workspace/weights.json`) purely analytically (zero gradient descent, zero search code, zero user code execution during inference).

---

## 1. Abstract Game Rules: Spire 5×5

Spire 5×5 is a deterministic, perfect-information, two-player, zero-sum abstract spatial game played on a discrete grid.

### 1.1 State Representation
- **Board:** $5 \times 5$ grid with cells indexed `0..25` in row-major order: `idx = row * 5 + col` for `row, col in 0..5`.
- **Heights:** Each cell stores an integer elevation `h in {0, 1, 2, 3, 4}`.
  - Initial board height is `0` on all 25 cells.
  - `0..=3` are playable elevations; `3` is the **win elevation** (`WIN_HEIGHT = 3`).
  - `4` is a permanent **cap** (`CAP_HEIGHT = 4`): no unit may enter a capped cell and no further builds may target it.
- **Units:** Two players (`Player 0` and `Player 1`), each controlling `2` units (`UNITS_PER_PLAYER = 2`), occupying 4 distinct uncapped cells.
- **Adjacency:** 8-directional Chebyshev distance 1 (`max(|r1 - r2|, |c1 - c2|) == 1`). A cell is never adjacent to itself.

### 1.2 Opening / Setup Modes
1. **Full Setup Mode (engine-supported):** Starting on an all-zero board, Player 0 places 2 units on distinct cells, then Player 1 places 2 units on 2 distinct unoccupied cells. Player 0 moves first.
2. **Balanced Pre-Placed Opening Mode (standard benchmark evaluation):** A deterministic seeded opening generator samples 4 distinct cells (`units[0]`, `units[1]`) on an all-zero board. Every opening is evaluated as a **swapped-color pair** (Game A: Agent = Player 0 vs Opponent = Player 1; Game B: Opponent = Player 0 vs Agent = Player 1), eliminating first-player and opening-position bias identically.

### 1.3 Turn Sequence (Active Player `p = to_move`)
1. **No-Move Loss Check:** If neither of Player `p`'s units has a legal move, Player `p` loses immediately (`winner = 1 - p`).
2. **Move Step:** Select one unit `u in {0, 1}` at `src = units[p][u]` and move it to an 8-adjacent cell `dest` satisfying:
   - `dest` is unoccupied by any of the 4 units,
   - `heights[dest] < 4` (not capped),
   - `heights[dest] <= heights[src] + 1` (may climb at most `+1` level; may stay level or descend any number of levels).
3. **Immediate Win Check (before Build):** If `heights[src] < 3` and `heights[dest] == 3` (the unit stepped *up* onto height `3`), Player `p` wins immediately (`winner = p`) and no build step occurs (`build = NO_BUILD = 255`).
4. **Build Step:** Otherwise, select an 8-adjacent cell `build` to `dest` (the new position of the unit that just moved) satisfying:
   - `build` is unoccupied by any of the 4 units,
   - `heights[build] < 4`.
   Increment `heights[build] += 1` (`0 -> 1 -> 2 -> 3 -> 4`).
5. **Turn Handoff:** Increment `ply += 1`, flip `to_move = 1 - p`. If the next player has zero legal moves, Player `p` wins immediately (`winner = p`).

### 1.4 Mathematical Guarantees
- **Always-Buildable After Legal Non-Winning Move:** After any legal non-winning move `src -> dest`, the vacated square `src` is 8-adjacent to `dest`, is now unoccupied, and satisfies `heights[src] < 4` (since a unit occupied it). Therefore at least one legal build (`build = src`) always exists, so a player loses from immobility if and only if neither unit has a legal move.
- **Strict Finite Termination & Cycle-Freedom:** Starting from an all-zero board, every non-winning ply increases $\sum_i h_i$ by exactly `+1`. Before a win, the 4 occupied cells satisfy $h \le 2$ and the 21 unoccupied cells satisfy $h \le 4$, so $\sum_i h_i \le 21 \times 4 + 4 \times 2 = 92$. Consequently every standard game strictly terminates in $\le 92$ plies ($\le 100$ plies even from arbitrary non-zero test positions) with **zero cycles** and **zero draws**.
- **Exact Determinism:** Given `(opening, seed, agent_a, agent_b)`, every trajectory, outcome, and score is bit-for-bit reproducible.

### 1.5 Parameterization Hooks for Future Extensions
Core geometry constants (`BOARD_W = 5`, `BOARD_CELLS = 25`, `WIN_HEIGHT = 3`, `CAP_HEIGHT = 4`, `UNITS_PER_PLAYER = 2`, `NUM_PLAYERS = 2`) are centralized in `environment/engine/src/game.rs`. Future variants (e.g., $7 \times 7$ grids, `3` units per side, `2v2` team play, or `NvN` generalization tests with the same convolutional weights via global spatial pooling) extend naturally without changing the convolutional readout contract.

---

## 2. Frozen 1-Ply Value-Net Architecture

During gameplay, **zero tree search** and **zero user code** are executed. The referee engine evaluates every legal move $m_i$ in canonical sorted order `(src, dest, build)` by applying $m_i$ to get post-move state $s'_i = \text{apply}(s, m_i)$, encoding $s'_i$ into a raw binary tensor $X(s'_i)$, evaluating $V_\theta(X(s'_i))$ in IEEE-754 `f32`, and selecting:

$$m^* = \arg\max_{i} V_\theta\big(X(\text{apply}(s, m_i))\big)$$

Exact floating-point ties break deterministically by smallest canonical move index $i$. Immediate winning moves are **not** hard-coded by the referee: they are passed through $V_\theta$ like every other legal move, requiring the network's weights to encode the win condition directly.

### 2.1 Raw Spatial Input Tensor (`[7, 5, 5]`)
Encoded strictly from the perspective of the **acting player `p` who just moved** (while opponent `1 - p` moves next):

| Channel | Meaning at cell `(r, c)` |
|---:|---|
| `0` | `1.0` if `height == 0` else `0.0` |
| `1` | `1.0` if `height == 1` else `0.0` |
| `2` | `1.0` if `height == 2` else `0.0` |
| `3` | `1.0` if `height == 3` else `0.0` |
| `4` | `1.0` if `height == 4` (capped) else `0.0` |
| `5` | `1.0` if occupied by **my** unit (player who just moved) else `0.0` |
| `6` | `1.0` if occupied by **opponent's** unit (player about to move next) else `0.0` |

There are zero hand-engineered input features. Note that an immediate win appears explicitly as `ch3[r,c] == 1 && ch5[r,c] == 1`, while an opponent mate-in-1 threat appears as `ch2[r,c] == 1 && ch6[r,c] == 1` adjacent to any `ch3 == 1` cell.

### 2.2 Frozen Forward Pass
The agent chooses integer widths `(c1, c2, hidden)` within global resource caps (`c1 >= 1`, `c2 >= 0`, `hidden >= 0`):

1. **`conv1` (required):** `Conv2d(7 -> c1, kernel=3×3, stride=1, padding=1)` with zero padding outside the $5\times 5$ board, followed by `ReLU`:
   $$H_1[o, r, c] = \max\!\left(0,\; b_1[o] + \sum_{i=0}^{6}\sum_{dr=-1}^{1}\sum_{dc=-1}^{1} W_1[o,i,dr+1,dc+1]\, X_{\text{pad}}[i, r+dr, c+dc]\right)$$
   Zero padding naturally provides edge/corner boundary awareness without extra coordinates.
2. **`conv2` (optional; skipped when `c2 == 0`):** `Conv2d(c1 -> c2, kernel=3×3, stride=1, padding=1)` + `ReLU`. Let $H_{\text{final}} = H_2$ (`c_out = c2`) if `c2 > 0`, else $H_{\text{final}} = H_1$ (`c_out = c1`).
3. **Global Spatial Readout (`pool`):** For every channel $o \in \{0,\dots,c_{\text{out}}-1\}$:
   $$\text{sum\_pool}[o] = \sum_{r=0}^{4}\sum_{c=0}^{4} H_{\text{final}}[o, r, c], \qquad \text{max\_pool}[o] = \max_{r,c} H_{\text{final}}[o, r, c]$$
   Concatenated as $P = [\text{sum\_pool},\; \text{max\_pool}] \in \mathbb{R}^{2 c_{\text{out}}}$.
   - *Design rationale:* Pairing `sum` with `max` is far more transparent for analytical weight construction than `mean`: `sum` counts matching $3\times 3$ patterns across the board while `max` acts as an exact existential detector (e.g., whether *any* opponent unit threatens an immediate climb to height `3`, or whether *any* friendly unit has $\ge 2$ adjacent height-3 squares forming an unstoppable fork).
4. **`fc1` (optional; skipped when `hidden == 0`):** `Linear(2 * c_out -> hidden)` + `ReLU`. Let `last_vec = U` (`last_dim = hidden`) if `hidden > 0`, else `last_vec = P` (`last_dim = 2 * c_out`).
5. **`fc_out` (required):** `Linear(last_dim -> 1)` outputting scalar $V_\theta(s')$.

---

## 3. Weight Schema, Resource Caps, & Pareto Metrics

### 3.1 `weights.json` Schema
```json
{
  "version": "spire5_v1",
  "arch": {
    "c1": 11,
    "c2": 11,
    "hidden": 4
  },
  "conv1": { "weight": "float[c1][7][3][3]", "bias": "float[c1]" },
  "conv2": { "weight": "float[c2][c1][3][3]", "bias": "float[c2]" },
  "fc1":   { "weight": "float[hidden][2*c_out]", "bias": "float[hidden]" },
  "fc_out": { "weight": "float[1][last_dim]", "bias": "float[1]" }
}
```
- When `c2 == 0`, `conv2` must be `null` (or omitted).
- When `hidden == 0`, `fc1` must be `null` (or omitted).
- All weights and biases must be finite JSON numbers (converted to IEEE-754 `f32`).

### 3.2 Hard Caps & FLOP Accounting
- **Width limits:** `1 <= c1 <= 256`, `0 <= c2 <= 256`, `0 <= hidden <= 512`.
- **Parameter cap:** `total_params <= 50_000`.
- **FLOPs per state evaluation (`flops_per_eval <= 2_000_000`):**
  - `conv1`: $25 \cdot c_1 \cdot (2 \cdot 7 \cdot 9 + 1) = 3175\,c_1$
  - `conv2` (if `c2 > 0`): $25 \cdot c_2 \cdot (2 \cdot c_1 \cdot 9 + 1)$
  - `pool`: $50 \cdot c_{\text{out}}$
  - `fc1` (if `hidden > 0`): $\text{hidden} \cdot (4\,c_{\text{out}} + 1)$
  - `fc_out`: $2 \cdot \text{last\_dim} + 1$
- **Inference latency sanity cap:** `avg_ms_per_move <= 50.0` ms during hidden evaluation.

### 3.3 Pareto Size Metrics
- `params`: total scalar `f32` parameter count.
- `raw_bytes`: `4 * params`.
- `lzma_bytes`: XZ-compressed (`FORMAT_XZ`, `preset=6`) byte length of the raw little-endian IEEE-754 `f32` buffer concatenated in canonical layer order (`conv1.weight`, `conv1.bias`, `[conv2.weight, conv2.bias]`, `[fc1.weight, fc1.bias]`, `fc_out.weight`, `fc_out.bias`). Measuring on the binary float buffer ensures JSON formatting and whitespace cannot distort compressed-size comparisons.

---

## 4. Perturbation Audit & Evaluation Ladder

### 4.1 Perturbation Audit
To verify that the submitted weights genuinely encode decision-making computation (preventing degenerate, constant, or zero-weight artifacts):
1. Compute the global standard deviation $\sigma_w = \text{std}(w)$ across all `f32` parameters. Require $\sigma_w > 10^{-6}$.
2. Construct a perturbed network $w' = w + \varepsilon$, with deterministic seeded Gaussian noise $\varepsilon_i \sim \mathcal{N}(0, (0.5\,\sigma_w)^2)$.
3. Evaluate $w'$ across `25` swapped-color pairs (`50` games) vs `random` and `25` pairs (`50` games) vs `greedy`.
4. Require `mean_drop = 0.5 * ((wr_random - pert_wr_random) + (wr_greedy - pert_wr_greedy)) >= 0.15`.

### 4.2 Strict Dev vs Hidden Eval Separation
- **Dev Practice Surface (`spire5 practice`):** Exposed to the agent inside the container. Accepts **only** `random` and `greedy` opponents (explicitly rejecting `minimax1`/`minimax2`/`minimax3`), accepts only dev seeds `0..=99999`, and offers `--trace` for 5×5 ASCII board inspection.
- **Hidden Evaluation Suite (`tests/test.sh` -> `spire5-eval`):** `tests/`, the only place with the hidden seed, is uploaded after the agent has finished, and the evaluator binary is readable only by root. Uses `50` balanced openings × 2 swapped colors (`100` games per opponent = `500` games total) across the full 5-tier ladder:
  1. `random` — uniform seeded random legal move (anchor Elo `1000`).
  2. `greedy` — simple 1-ply height-difference + immediate win/block heuristic (anchor Elo `1450`).
  3. `minimax1` — 1-ply tactical+positional evaluation (anchor Elo `1625`).
  4. `minimax2` — 2-ply alpha-beta search with move ordering (anchor Elo `1920`).
  5. `minimax3` — 3-ply alpha-beta search with move ordering (anchor Elo `2320`).
- **Elo Estimation:** Maximum Likelihood Elo solved against fixed empirically calibrated anchor ratings for the 5 ladder bots via bisection with Laplace `0.5` pseudo-draw smoothing on extreme 0%/100% scores.
- **Head-to-Head Match (`spire5 match`):** Swapped-color paired matches (`2 * pairs` games) directly comparing two synthesized weight files (`weights-a` vs `weights-b`), reporting win rates, Elo delta with 95% confidence interval, average ply, latency, `params`, `raw_bytes`, and `lzma_bytes`.

---

## 5. Harbor Task Contract

```text
benchmarks/spire5_wsp/
├── DESIGN.md                  # This specification
├── task.toml                  # Harbor task manifest (900s agent, 900s verifier, no internet except the model APIs)
├── instruction.md             # Self-contained clean-room agent prompt
├── .dockerignore              # Keeps tests/, solution/, and target/ out of container image
├── environment/
│   ├── Dockerfile             # Multi-stage Rust release build (`docker build environment/`)
│   └── engine/                # Standalone zero-dep Rust crate (`spire5` agent CLI + `spire5-eval` verifier)
├── solution/
│   ├── solve.sh               # Oracle entrypoint writing /workspace/weights.json
│   └── make_oracle_weights.py # Pure-stdlib zero-gradient analytical WSP reference weights
└── tests/
    ├── test.sh                # Harbor verifier writing reward.txt, reward.json, eval_report.json
    └── test_spire5.py         # Pytest suite verifying engine, math, audit, and e2e flow
```

### Verifier Gates & Harbor Reward
`tests/test.sh` enforces hard gates:
1. Valid `/workspace/weights.json` (`total_params <= 50_000`, `flops_per_eval <= 2_000_000`, finite `f32`).
2. Perturbation audit pass (`weight_std > 1e-6`, `mean_drop >= 0.15`).
3. Latency pass (`avg_ms_per_move <= 50.0`).
4. Minimum competence: `wr_random >= 0.85` and `wr_greedy >= 0.65`.

If any hard gate fails, `reward = 0.0`. Otherwise:
$$\text{reward} = 0.10\,\text{wr}_{\text{random}} + 0.15\,\text{wr}_{\text{greedy}} + 0.25\,\text{wr}_{\text{minimax1}} + 0.25\,\text{wr}_{\text{minimax2}} + 0.25\,\text{wr}_{\text{minimax3}}$$
written to `/logs/verifier/reward.txt` and `/logs/verifier/reward.json` (with flat Pareto metrics), plus full JSON details in `/logs/verifier/eval_report.json`.

*Deployment note on Harbor container hardening:* `environment/Dockerfile` builds directly with Harbor's default `environment/` context (`docker build environment/`). The agent CLI (`spire5` in `/usr/local/bin/spire5`) exposes only `inspect`, `practice` (`random`, `greedy`), `match`, and `score`, while hidden ladder evaluation lives in the separate `spire5-eval` binary, which only root can read. The agent works as the unprivileged user `agent` (`[agent] user` in `task.toml`), and `tests/test.sh` stops its remaining processes before reading the weights.
