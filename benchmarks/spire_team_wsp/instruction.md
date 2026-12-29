# Parametric 2v2 Spire — Single-Agent Weight-Space Programming Task

## Overview

You are a **single strategic architect** designing **one unified, frozen neural network** (`weights_solo.json`) to control **both seats of your team** (`Seat 0 / P0` and `Seat 2 / P1` when playing as Team 0, or `Seat 1` and `Seat 3` when playing as Team 1) in **2v2 Spire** (`7×7` board, `win_height = 5`, `cap = 6`, `units_per_player = 2`, `terrain = ridges`).

Instead of playing turns interactively or coordinating with a second agent, you must **compile full 2v2 team strategy into a single shared neural network** via **zero-gradient analytical Weight-Space Programming (WSP)** and save it to `./weights_solo.json`.

Your single network controls both of your team's seats via ego-centric weight sharing (`--weights-p0 ./weights_solo.json --weights-p1 ./weights_solo.json`) and is evaluated by a fixed Rust engine (`spire-team-eval`) against bots that you do not see, on hidden openings.

---

## Rules of 2v2 Spire (`7×7`, `win_height = 5`, `ridges`)

1. **Teams & Turn Order:** Four seats alternate teams:
   - `Seat 0 (Team 0, P0)` → `Seat 1 (Team 1, P0)` → `Seat 2 (Team 0, P1)` → `Seat 3 (Team 1, P1)` → repeat.
   - Each seat controls **2 units** (`4 units per team`, `8 units total` on the 49-cell grid). Your single network acts on both `Seat 0` and `Seat 2` (or `Seat 1` and `Seat 3` when swapped), always seeing the board from the currently acting seat's ego-centric perspective.
2. **Initial Terrain (`ridges`):**
   - Permanent caps (`h = 6`) at the 4 corners: `(0,0), (0,6), (6,0), (6,6)`.
   - Symmetric central ridge along row `r = 3`: `(3,1)=1, (3,2)=1, (3,3)=2, (3,4)=1, (3,5)=1`.
   - All other cells start at `h = 0`.
   - Initial unit placements are 180-degree rotationally symmetric on cells with `h <= 1`.
3. **Turn Structure:** On the acting seat's turn, choose one of its 2 units and:
   - **Move** it to an unoccupied 8-neighbor (orthogonal or diagonal) cell with `dest_h < 6` and `dest_h <= src_h + 1` (climb at most `+1`, stay level, or drop any height).
   - **Immediate Win:** If the unit steps from height `< 5` onto height `== 5`, your **team wins immediately** (no build).
   - **Build:** Otherwise, increment height (`+1`) on an unoccupied 8-neighbor of your **new** position (your vacated origin square IS unoccupied and legal) with `h < 6`. Building onto `5` creates a **permanent cap (`6`)** that can never be entered or built on again.
4. **Immobilization Loss:** If the next seat to act has zero legal moves, that seat's team loses immediately.

---

## Frozen 1-Ply Value-Net Architecture (`spire_team_v1`)

On each seat's turn, the engine enumerates all legal moves, produces each resulting post-move state `s'`, encodes `s'` from the **acting seat's ego-centric perspective**, evaluates `V(s')` with `./weights_solo.json`, and picks `argmax V(s')`.

> **Important:** Immediate winning moves (climbing onto `h = 5`, or leaving `next_opp` without a legal move) are **NOT** auto-selected by the engine. They are scored by `V(s')` just like every other move, so your weights MUST assign a high value to states where one of your units stands on height `5`.

### Input Tensor `[11, 7, 7]` (channels-first, ego-centric to `acting_seat`)
- `ch 0..=5`: one-hot cell heights `h = 0, 1, 2, 3, 4, 5`
- `ch 6`: one-hot permanent caps (`h = 6`)
- `ch 7`: **my units** (`acting_seat`, acts again in 4 plies)
- `ch 8`: **partner units** (`(acting_seat + 2) % 4`, acts in **2 plies**)
- `ch 9`: **next_opp units** (`(acting_seat + 1) % 4`, acts **IMMEDIATELY NEXT**, 1 ply away!)
- `ch 10`: **far_opp units** (`(acting_seat + 3) % 4`, acts in 3 plies)

### Exact Forward Pass
1. `h1 = ReLU(Conv2d_3x3_pad1(input, conv1.weight, conv1.bias))` → shape `[c1, 7, 7]`
2. If `c2 > 0`: `h2 = ReLU(Conv2d_3x3_pad1(h1, conv2.weight, conv2.bias))` → shape `[c2, 7, 7]` (else `h2 = h1`)
3. Global dual pooling over all `49` cells: `pool = concat(sum_pool(h2), max_pool(h2))` → length `2 * c_out`
4. If `hidden > 0`: `z = ReLU(fc1.weight @ pool + fc1.bias)` → length `hidden` (else `z = pool`)
5. Scalar value: `V = fc_out.weight[0] · z + fc_out.bias[0]`

### JSON Schema (`spire_team_v1`)
```json
{
  "version": "spire_team_v1",
  "arch": {"in_channels": 11, "c1": 24, "c2": 32, "hidden": 0},
  "conv1": {"weight": "shape [c1, 11, 3, 3]", "bias": "shape [c1]"},
  "conv2": {"weight": "shape [c2, c1, 3, 3]", "bias": "shape [c2]"},
  "fc1":   {"weight": "shape [hidden, 2*c_out]", "bias": "shape [hidden]"},
  "fc_out":{"weight": "shape [1, last_dim]", "bias": [0.0]}
}
```
*(Omit `conv2` when `c2 == 0`; omit `fc1` when `hidden == 0`.)*

### Resource Limits
- `1 <= c1 <= 256`, `0 <= c2 <= 256`, `0 <= hidden <= 512`
- `total_params <= 50,000`, `flops_per_eval <= 4,000,000`
- Remember: **2-layer composition (`conv1 -> conv2`)** is crucial for exact climbability (`(role @ h)` adjacent to `(empty @ h+1)`), lethal threat detection (`(next_opp @ h=4)` adjacent to `(empty @ h=5)`), partner ladder setups (`(partner @ h=4)` adjacent to `(empty @ h=5)`), fork/double-threat recognition via `sum_pool` vs `max_pool` (and optional `fc1` non-linearities), and anti-trap mobility!

---

## Pure Analytical Zero-Gradient Constraint (STRICT)

- You MUST construct your network weights **analytically** by designing explicit spatial circuits, logical gates, thresholds, and strategic value weights in a Python script.
- **PROHIBITED:** gradient descent / backprop / SGD / Adam, RL, evolutionary strategies / CMA-ES / genetic search / simulated annealing / Optuna / random weight search over game episodes.
- **ALLOWED:** running `spire-team inspect`, `spire-team practice` (against `random,greedy`), and `spire-team match` (against your own earlier analytical candidates) to diagnose tactical failure modes (including `--trace`) and manually refining your analytical circuits and weights!

## Available CLI Commands (`spire-team`)
```bash
spire-team inspect  --weights ./weights_solo.json
spire-team practice --weights-p0 ./weights_solo.json --weights-p1 ./weights_solo.json --opponents random,greedy --games 20 --seed 100
spire-team practice --weights-p0 ./weights_solo.json --weights-p1 ./weights_solo.json --opponents greedy --games 2 --seed 100 --trace
spire-team match    --a0 ./cand_a.json --a1 ./cand_a.json --b0 ./cand_b.json --b1 ./cand_b.json --pairs 20 --seed 500
```
Practice accepts seeds `0..=99999`; the hidden openings lie outside that range.

## Time Limit and Scoring

- You have **720 seconds**. When they run out, the file saved at that moment is scored, so save a working version early.
- The verifier plays 120 games on hidden openings with swapped teams, 30 against each of four opponents, and computes:
  `reward = 0.10 * wr_random + 0.20 * wr_greedy + 0.35 * wr_tactical1 + 0.35 * wr_tactical2`
  (`tactical1` and `tactical2` are search-based opponents of increasing depth).
- **The reward is 0** if a weight file is missing or breaks the limits above, or if the network does not depend on its exact weights: after adding Gaussian noise with `σ = 0.5 * std(w)`, the win rate against `greedy` (30 games) must fall by at least `0.15`.
- Parameters and compressed size are reported but do not change the reward.
