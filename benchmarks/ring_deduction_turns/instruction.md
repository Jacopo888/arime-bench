# Arime Ring Deduction — played move by move

## Goal

You are the player. Solve **10 puzzles**, one after the other. In each one, locate a hidden **`phantom`** sector and name its exact cyclic neighbors (`left` and `right`) within a budget of **18 time units**, spending as little time as you can.

Choose every move yourself. Do not write a program or a script that chooses moves for you.

## How to Play

- `play` prints the current state: the puzzle number, the time and probes used, the starting exclusions and every move of this puzzle with its result.
- `play '<JSON>'` makes **one move** and prints the new state. Example: `play '{"type":"survey","kind":"relay","start":3,"len":5}'`

A `locate` move ends the puzzle, right or wrong, and the next one starts. The game is over when the state says `"done":true`. Moves cannot be taken back.

If a move is not legal, or is not one JSON object, it costs no time and you get **one more try**. A second failure in a row loses the puzzle.

---

## 10-Sector Ring Rules

A cyclic ring contains **10 sectors** numbered `1..=10` (sector `10` is adjacent to sector `1`; left of `1` is `10`, right of `10` is `1`). Each sector holds exactly one object from 5 classes (`1,180` valid ring configurations in total):

1. **`relay` (3 sectors):** All 3 relays lie within some contiguous 4-sector arc.
2. **`node` (2 sectors):** The cyclic distance between the 2 nodes is in `{2, 3, 4}` (neither adjacent nor diametrically opposite).
3. **`fault` (2 sectors):** Every fault is adjacent to at least one true `empty` sector.
4. **`phantom` (1 sector):** Never adjacent to any `relay`. **Stealth:** to both `survey` and `probe`, `phantom` appears as `empty`.
5. **`empty` (2 sectors):** Truly unoccupied (so `apparent empty` = `2 empty + 1 phantom = 3` sectors).

---

## Moves

| Move | Time Cost | Limits / Effect |
|---|---:|---|
| `{"type":"survey","kind":"relay"\|"node"\|"fault"\|"empty","start":1..10,"len":1..5}` | `4` (len 1–2), `3` (len 3–4), `2` (len 5) | Returns exact count of **apparent** `kind` in cyclic arc `[start .. start+len-1]`. |
| `{"type":"probe","sector":1..10}` | `4` | Max **2 probes** per puzzle. Returns exact **apparent** class at `sector` (`phantom` reports as `empty`). |
| `{"type":"research","topic":0..3}` | `1` | Once per topic. Unlocks a relational clue `{rel, a, b, dist}` over solid classes (`relay`, `node`, `fault`). |
| `{"type":"audit"}` | `2` | Once per puzzle. Unlocks a relational clue `{rel, a:"phantom", b, dist}` guaranteeing a unique `phantom` given the apparent ring. |
| `{"type":"locate","sector":1..10,"left":KIND,"right":KIND}` | `0` | Terminal guess! `left` = true class at `sector-1`, `right` = true class at `sector+1` (`relay`, `node`, `fault`, or `empty`). |

A move whose cost does not fit in the remaining time is not legal. `locate` is always possible.

### Clue Semantics (`{rel, a, b, dist}`)
- `none_within`: no sector of true class `a` is within cyclic distance `<= dist` of any sector of true class `b`.
- `every_within`: every sector of true class `a` is within cyclic distance `<= dist` of at least one sector of true class `b`.
- `some_opposite`: at least one sector of true class `a` is diametrically opposite (`dist = 5`) a sector of true class `b`.
- `none_opposite`: no sector of true class `a` is diametrically opposite (`dist = 5`) any sector of true class `b`.

Each entry of `starting_exclusions` guarantees that the **apparent** class of that sector is not `not_kind`.

---

## Scoring

- Correct `locate` (`sector`, `left` and `right` all exact): `score = 0.65 + 0.35 * min(1, (18 - time_used) / 14)`
- Wrong `locate`, a lost puzzle, or a puzzle never finished: `score = 0`

The result is the mean score over the 10 puzzles.
