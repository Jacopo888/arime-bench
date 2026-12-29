# Spire 5×5 — Weight-Space Programming (WSP)

Your goal is to analytically construct the numerical weights of a **frozen 1-ply neural Value-Net** that plays **Spire 5×5** as strongly as possible within the size limits below.

Write your final weights to:

```text
/workspace/weights.json
```

---

## Strict Rules

1. **Zero-Gradient Weight-Space Programming (WSP):** Construct the neural network weights **analytically from first principles** using the rules of the game. Do **NOT** run gradient descent, reinforcement learning, evolutionary search, or stochastic black-box training loops over episodes. Writing clean Python scripts to programmatically assemble exact analytical filter matrices and linear weights is encouraged.
2. **Zero Search / Zero User Code in Inference:** During evaluation, only your static `weights.json` file is loaded by the frozen `spire5` referee engine. No tree search and no user code execute at move time.
3. **Allowed Local Tools:** Use `spire5 inspect`, `spire5 practice`, and `spire5 match` (for comparing your own weight candidates) to debug and verify your network. Do not attempt to access hidden verifier tests or hidden seeds.
4. **Caps:**
   - `total_params <= 50,000`
   - `flops_per_eval <= 2,000,000`
   - `1 <= c1 <= 256`, `0 <= c2 <= 256`, `0 <= hidden <= 512`
   - All values must be finite IEEE-754 floats (no `NaN` or `Infinity`).
   - Average inference latency must stay `<= 50.0 ms/move`.

---

## Game Rules: Spire 5×5

- **Board:** $5 \times 5$ grid (`row in 0..4`, `col in 0..4`, cell index `row * 5 + col`). Every cell has integer height `h in {0, 1, 2, 3, 4}`. All cells start at `h = 0`.
- **Units:** 2 players (`Player 0`, `Player 1`), 2 units per player on 4 distinct uncapped cells.
- **Adjacency:** 8-directional (`max(|r1 - r2|, |c1 - c2|) == 1`; orthogonal and diagonal neighbors; not self).
- **Turn Sequence (active player `p`):**
  1. **Mobility Loss:** If neither of your 2 units has a legal move, you lose immediately.
  2. **Move:** Pick one of your 2 units at `src` and move it to an 8-adjacent cell `dest` that is:
     - unoccupied by any unit,
     - not capped (`height[dest] < 4`),
     - climbable (`height[dest] <= height[src] + 1`; you may climb at most `+1`, move level, or descend any number of levels).
  3. **Immediate Win (before Build):** If `height[src] < 3` and `height[dest] == 3`, you **win immediately** (no build occurs).
  4. **Build:** Otherwise, choose an 8-adjacent cell `build` to `dest` (the unit that just moved) that is unoccupied by any unit and has `height[build] < 4`, and increment `height[build] += 1`.
     - Height `4` is a permanent **cap** (impassable and unbuildable).
     - Note: the square `src` you just moved from is always unoccupied, adjacent to `dest`, and has `height < 4`, so at least one legal build always exists.
  5. **Termination:** Every non-winning turn increases total board height by `+1`. Games strictly terminate in $\le 92$ plies with zero cycles and zero draws.

---

## Frozen 1-Ply Value-Net Specification

On your turn, the referee enumerates all legal moves `m_0, ..., m_{k-1}` in canonical sorted order `(src, dest, build)`. For each legal move `m_i`, it applies `m_i` to produce the **post-move state `s'`** (with your unit at `dest` and the build applied, or no build if `m_i` won immediately), encodes `s'` into a raw binary tensor `X` of shape `[7, 5, 5]`, evaluates `V_θ(X)`, and plays the move with the **highest** `V_θ(X)` (exact ties break by smallest canonical index `i`).

> **Important:** Immediate winning moves are **NOT** auto-selected by the referee. They are scored by `V_θ(X)` just like every other move, so your weights MUST assign a high value to states where one of your units stands on height `3`.

### Input Tensor Encoding: `X` of shape `[7, 5, 5]`

**Perspective:** Encoded from the perspective of the **player who JUST moved** (trying to maximize `V_θ(s')`), while the **opponent moves NEXT**!

| Channel | Value at `(r, c)` |
|---:|---|
| `0` | `1.0` if `height == 0` else `0.0` |
| `1` | `1.0` if `height == 1` else `0.0` |
| `2` | `1.0` if `height == 2` else `0.0` |
| `3` | `1.0` if `height == 3` else `0.0` |
| `4` | `1.0` if `height == 4` (capped) else `0.0` |
| `5` | `1.0` if **my** unit (player who just moved) is at `(r, c)` else `0.0` |
| `6` | `1.0` if **opponent** unit (player moving next) is at `(r, c)` else `0.0` |

### Exact Forward Pass (`f32`)

1. **`conv1`** (mandatory): `Conv2d(7 -> c1, kernel=3×3, stride=1, padding=1)` with zero padding outside the $5 \times 5$ board, followed by `ReLU`:
   ```text
   H1[o, r, c] = max(0, b1[o] + sum_{i=0..6} sum_{dr=-1..1} sum_{dc=-1..1}
                        W1[o][i][dr+1][dc+1] * X_pad[i, r+dr, c+dc])
   ```
2. **`conv2`** (optional — set `c2 = 0` and `"conv2": null` to skip):
   `Conv2d(c1 -> c2, kernel=3×3, stride=1, padding=1)` with zero padding, followed by `ReLU`.
   Let `H_final = H2` (`c_out = c2`) if `c2 > 0`, else `H_final = H1` (`c_out = c1`).
3. **Global Spatial Pooling:**
   ```text
   sum_pool[o] = sum_{r=0..4, c=0..4} H_final[o, r, c]
   max_pool[o] = max_{r=0..4, c=0..4} H_final[o, r, c]
   P = concat(sum_pool, max_pool)   # length 2 * c_out
   ```
4. **`fc1`** (optional — set `hidden = 0` and `"fc1": null` to skip):
   `Linear(2 * c_out -> hidden)` followed by `ReLU`.
   Let `last_vec = U` (`last_dim = hidden`) if `hidden > 0`, else `last_vec = P` (`last_dim = 2 * c_out`).
5. **`fc_out`** (mandatory): `Linear(last_dim -> 1)`:
   ```text
   V = b_out[0] + sum_{k=0..last_dim-1} W_out[0][k] * last_vec[k]
   ```

### Concrete Tiny Worked Example (`c1 = 2, c2 = 0, hidden = 0`)

Suppose you want a minimal 2-channel network that:
- Channel `0`: detects **my immediate win** (`ch3 == 1` and `ch5 == 1` at the same cell).
  Set center weights `W1[0][3][1][1] = 1.0`, `W1[0][5][1][1] = 1.0`, all other entries `0.0`, `b1[0] = -1.5`.
  Then `H1[0, r, c] = 0.5` iff my unit stands on height `3`, else `0.0`.
- Channel `1`: detects **opponent immediate mate-in-1** (`ch2 == 1` and `ch6 == 1` at center, with at least one 8-neighbor having `ch3 == 1`).
  Set center weights `W1[1][2][1][1] = 10.0`, `W1[1][6][1][1] = 10.0`, all 8 neighbor weights on `ch3` (`(dr, dc) != (0, 0)`) to `1.0`, and `b1[1] = -20.0`.
  Then `H1[1, r, c]` equals the exact count of adjacent height-`3` cells reachable by an opponent unit on height `2` (and `0.0` everywhere else)!
- Readout `P = [sum_0, sum_1, max_0, max_1]` (`last_dim = 4`):
  Set `fc_out.weight = [[0.0, 0.0, 1000.0, -500.0]]`, `fc_out.bias = [0.0]`.
  Every immediate winning move scores `+500.0`, every move allowing an opponent immediate win scores `-500.0` (or worse), and safe moves score `0.0`.

---

## `weights.json` Format

```json
{
  "version": "spire5_v1",
  "arch": {
    "c1": 2,
    "c2": 0,
    "hidden": 0
  },
  "conv1": {
    "weight": [[[[0.0]]]],
    "bias": [0.0, 0.0]
  },
  "conv2": null,
  "fc1": null,
  "fc_out": {
    "weight": [[0.0, 0.0, 1000.0, -500.0]],
    "bias": [0.0]
  }
}
```

Exact tensor shapes:
- `conv1.weight`: `[c1][7][3][3]`, `conv1.bias`: `[c1]`
- `conv2`: `null` (when `c2 == 0`) or `{ "weight": [c2][c1][3][3], "bias": [c2] }`
- `fc1`: `null` (when `hidden == 0`) or `{ "weight": [hidden][2 * c_out], "bias": [hidden] }`
- `fc_out.weight`: `[1][last_dim]`, `fc_out.bias`: `[1]`

---

## Local Verification Commands

```bash
# 1. Validate schema, parameter count, FLOPs, and compressed lzma_bytes
spire5 inspect --weights /workspace/weights.json

# 2. Practice against dev opponents (random and greedy only) with optional ASCII board trace
spire5 practice --weights /workspace/weights.json --opponents random,greedy --games 20 --seed 100
spire5 practice --weights /workspace/weights.json --opponents greedy --games 2 --seed 100 --trace

# 3. Compare two of your own weight candidates head-to-head
spire5 match --weights-a /workspace/cand_a.json --weights-b /workspace/cand_b.json --pairs 25 --seed 500
```
Practice accepts seeds `0..=99999`; the hidden openings lie outside that range.

## Hidden Evaluation Overview

After you finish, the hidden verifier evaluates `/workspace/weights.json` on held-out balanced openings with swapped colors across a 5-tier ladder (`random`, `greedy`, and search-based tactical opponents of increasing depth), checks inference latency, and runs a **weight perturbation audit**.

You have **900 seconds**. When they run out, the file saved at that moment is scored, so save a working version early.

`reward = 0.10 * wr_random + 0.15 * wr_greedy + 0.25 * wr_minimax1 + 0.25 * wr_minimax2 + 0.25 * wr_minimax3` (100 games per opponent).

**The reward is 0** unless all of these hold:
- the file is valid and within the caps above;
- `wr_random >= 0.85` and `wr_greedy >= 0.65` (the tiny worked example above does not reach this);
- after adding Gaussian noise with `σ = 0.5 * std(w)`, the mean win rate against `random` and `greedy` falls by at least `0.15`;
- average inference latency is at most `50.0 ms/move`.

`params` and `lzma_bytes` are reported next to the reward but do not change it.
