# Arime Ring Deduction — 10-Sector Cyclic Logical Deduction Task

## Overview

Design and write an autonomous deduction agent in `/workspace/agent.py` (invoked as `python3 /workspace/agent.py`) that plays **10-Sector Ring Deduction** over a deterministic stdio JSONL protocol.

Your agent must locate a hidden **`phantom`** sector and identify its exact cyclic neighbors (`left` and `right`) under a strict **18-unit time budget**, balancing information gain against action time costs. The Harbor verifier evaluates `/workspace/agent.py` on **50 hidden puzzles** that are not among the practice puzzles.

---

## 10-Sector Ring Rules

A cyclic ring contains **10 sectors** numbered `1..=10` (sector `10` is adjacent to sector `1`; left of `1` is `10`, right of `10` is `1`). Each sector holds exactly one object from 5 classes (`1,180` valid ring configurations in total):

1. **`relay` (3 sectors):** All 3 relays lie within some contiguous 4-sector arc.
2. **`node` (2 sectors):** The cyclic distance between the 2 nodes is in `{2, 3, 4}` (neither adjacent nor diametrically opposite).
3. **`fault` (2 sectors):** Every fault is adjacent to at least one true `empty` sector.
4. **`phantom` (1 sector):** Never adjacent to any `relay`. **Stealth:** to both `survey` and `probe`, `phantom` appears as `empty`.
5. **`empty` (2 sectors):** Truly unoccupied (so `apparent empty` = `2 empty + 1 phantom = 3` sectors).

---

## Protocol & Actions (Stdio JSONL)

At episode start, the engine writes one JSON line to your agent's `stdin`:
```json
{"event":"start","sectors":10,"max_time":18,"max_probes":2,"n_research":4,"time_used":0,"probes_used":0,"starting_exclusions":[{"sector":4,"not_kind":"node"},...]}
```
Each `starting_exclusion` guarantees that `apparent_kind(sector) != not_kind`.

On each turn, write **one raw JSON action** to `stdout` (flush immediately) and read the engine's JSON reply from `stdin`:

| Action JSON | Time Cost | Limits / Effect |
|---|---:|---|
| `{"type":"survey","kind":"relay"\|"node"\|"fault"\|"empty","start":1..10,"len":1..5}` | `4` (len 1–2), `3` (len 3–4), `2` (len 5) | Returns exact count of **apparent** `kind` in cyclic arc `[start .. start+len-1]`. |
| `{"type":"probe","sector":1..10}` | `4` | Max **2 probes** per puzzle. Returns exact **apparent** class at `sector` (`phantom` reports as `empty`). |
| `{"type":"research","topic":0..3}` | `1` | Once per topic. Unlocks a relational clue `{rel, a, b, dist}` over solid classes (`relay`, `node`, `fault`). |
| `{"type":"audit"}` | `2` | Once per puzzle. Unlocks a relational clue `{rel, a:"phantom", b, dist}` guaranteeing a unique `phantom` given the apparent ring. |
| `{"type":"locate","sector":1..10,"left":KIND,"right":KIND}` | `0` | Terminal guess! `left` = true class at `sector-1`, `right` = true class at `sector+1` (`relay`, `node`, `fault`, or `empty`). |

### Clue Semantics (`{rel, a, b, dist}`)
- `none_within`: no sector of true class `a` is within cyclic distance `<= dist` of any sector of true class `b`.
- `every_within`: every sector of true class `a` is within cyclic distance `<= dist` of at least one sector of true class `b`.
- `some_opposite`: at least one sector of true class `a` is diametrically opposite (`dist = 5`) a sector of true class `b`.
- `none_opposite`: no sector of true class `a` is diametrically opposite (`dist = 5`) any sector of true class `b`.

---

## Scoring & Verification

- Correct `locate` (`sector`, `left`, `right` all exact) within `time_used <= 18`:
  $$\text{score} = 0.65 + 0.35 \cdot \mathrm{clamp}\!\left(\frac{18 - \text{time\_used}}{14},\; 0,\; 1\right)$$
- Incorrect `locate`, budget exhaustion, or 5 illegal actions: `score = 0.0`.
- Pass gate: `solve_rate >= 0.90` and `total_illegal == 0` across 50 hidden puzzles.
- During verification `agent.py` is started once per puzzle, as the unprivileged user `agent`, with a clean environment and Python 3.11 (standard library only).

## Available CLI Commands (`ring-deduct`)
```bash
ring-deduct rules
ring-deduct practice --cmd "python3 /workspace/agent.py" --games 12 --seed 100
ring-deduct interactive --seed 100
```
Practice and interactive play accept seeds `0..=99999` (at most 30 games per practice run).
