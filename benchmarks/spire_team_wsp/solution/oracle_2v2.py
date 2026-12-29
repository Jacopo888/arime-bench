"""Zero-gradient 2-layer analytical reference oracle for Parametric 2v2 Spire (7x7, h=5, ridges).

Demonstrates why 2-layer spatial composition (conv1 -> conv2) is essential:
  - conv1 detects exact (role @ height) AND exact (empty @ height) cells.
  - conv2 composes them over 3x3 neighborhoods to detect TRUE legal climbs:
    e.g., (next_opp @ h=4) adjacent to (empty @ h=5) = immediate lethal threat!
    e.g., (partner @ h=4) adjacent to (empty @ h=5) = immediate partner win threat!

Produces two specialized frozen 1-ply Value-Nets:
  - weights_p0.json (Role P0: Escalator / Climber)
  - weights_p1.json (Role P1: Disruptor / Blocker)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IN_CH = 11
H0, H1, H2, H3, H4, H5, HCAP = 0, 1, 2, 3, 4, 5, 6
CH_ME, CH_PARTNER, CH_NEXT_OPP, CH_FAR_OPP = 7, 8, 9, 10
WIN_GAIN, WIN_WEIGHT = 20.0, 1000.0


def zeros_3d(ch: int) -> list[list[list[float]]]:
    return [[[0.0] * 3 for _ in range(3)] for _ in range(ch)]


def set_ring(k: list[list[list[float]]], ch: int, val: float) -> None:
    for r in range(3):
        for c in range(3):
            if r != 1 or c != 1:
                k[ch][r][c] = val


def build_net(role: str) -> dict:
    if role == "solo":
        off, defn = 1.0, 1.0
    else:
        is_p0 = role == "p0"
        off = 1.15 if is_p0 else 0.92
        defn = 0.92 if is_p0 else 1.18

    # === LAYER 1 (conv1): 27 atomic per-cell binary detectors (output 1.0 if true else 0.0) ===
    # Indices 0..19: (role_i @ h) for role in [ME, PARTNER, NEXT_OPP, FAR_OPP], h in [0,1,2,3,4]
    #   using ReLU(2*role + 2*H_h - 3.0) -> 1.0 iff both are 1.0, else 0.0!
    # Indices 20..25: empty @ h for h in [0,1,2,3,4,5]
    #   using ReLU(H_h - (ME + PARTNER + NEXT_OPP + FAR_OPP)) -> 1.0 iff cell is empty at height h!
    c1_w: list[list[list[list[float]]]] = []
    c1_b: list[float] = []

    roles = [CH_ME, CH_PARTNER, CH_NEXT_OPP, CH_FAR_OPP]
    for rch in roles:
        for h in range(5):
            k = zeros_3d(IN_CH)
            k[rch][1][1] = 2.0
            k[h][1][1] = 2.0
            c1_w.append(k)
            c1_b.append(-3.0)

    for h in range(6):
        k = zeros_3d(IN_CH)
        k[h][1][1] = 1.0
        for rch in roles:
            k[rch][1][1] = -1.0
        c1_w.append(k)
        c1_b.append(0.0)

    # Index 26: (ME @ h=5) -> this move has just won the game.
    k = zeros_3d(IN_CH)
    k[CH_ME][1][1] = 2.0
    k[H5][1][1] = 2.0
    c1_w.append(k)
    c1_b.append(-3.0)

    c1 = len(c1_w)  # 27

    def idx_rh(ri: int, h: int) -> int:
        return ri * 5 + h

    def idx_eh(h: int) -> int:
        return 20 + h

    # === LAYER 2 (conv2): pass-through heights + exact 1-step climb & lethal threat detectors ===
    c2_w: list[list[list[list[float]]]] = []
    c2_b: list[float] = []
    fc_sum: list[float] = []
    fc_max: list[float] = []

    def add_c2(k: list[list[list[float]]], b: float, ws: float, wm: float) -> None:
        c2_w.append(k)
        c2_b.append(b)
        fc_sum.append(ws)
        fc_max.append(wm)

    # 0. OWN WIN: the engine does not play winning moves by itself, so this outweighs every other term.
    k_win = zeros_3d(c1)
    k_win[26][1][1] = WIN_GAIN
    add_c2(k_win, 0.0, 0.0, WIN_WEIGHT)

    # 1. Role standing heights (h=1,2,3,4) pass-through from conv1
    # Strictly monotonic: h(k+1) - h(k) strictly exceeds max possible lost climb_access bonus!
    role_mults = [+1.0 * off, +0.95 * off, -1.25 * defn, -1.0 * defn]
    h_scores = {1: 14.0, 2: 42.0, 3: 105.0, 4: 240.0}
    for ri, rm in enumerate(role_mults):
        for h, hs in h_scores.items():
            k = zeros_3d(c1)
            k[idx_rh(ri, h)][1][1] = 1.0
            add_c2(k, 0.0, hs * rm, (hs * 0.25) * rm)

    # 2. EXACT LETHAL WIN THREATS: (role @ h=4) at center AND (empty @ h=5) in 3x3 ring!
    # ReLU(8*(role@h4)_center + (empty@h5)_ring - 8.0) -> fires = # of adjacent empty h=5 cells iff role stands on h=4!
    lethal_specs = [
        (0, +70.0 * off, +110.0 * off),     # me (acts in 4 plies)
        (1, +140.0 * off, +220.0 * off),    # partner (acts in 2 plies!)
        (2, -450.0 * defn, -1200.0 * defn), # next_opp (WINS IMMEDIATELY NEXT PLY!)
        (3, -130.0 * defn, -220.0 * defn),  # far_opp (acts in 3 plies)
    ]
    for ri, ws, wm in lethal_specs:
        k = zeros_3d(c1)
        k[idx_rh(ri, 4)][1][1] = 8.0
        set_ring(k, idx_eh(5), 1.0)
        add_c2(k, -8.0, ws, wm)

    # 3. EXACT 1-STEP CLIMB MOBILITY: (role @ h) adjacent to (empty @ h+1) for h=0,1,2,3
    climb_base = {0: 2.2, 1: 4.5, 2: 9.0, 3: 18.0}
    for ri, rm in enumerate(role_mults):
        for h, cb in climb_base.items():
            k = zeros_3d(c1)
            k[idx_rh(ri, h)][1][1] = 8.0
            set_ring(k, idx_eh(h + 1), 1.0)
            # fires = count of adjacent climbable (h+1) cells iff role@h
            add_c2(k, -8.0, cb * rm, (cb * 0.4) * rm)

    # 4. Partner synergy: (me @ h>=2) adjacent to (partner @ h>=2) -> coordinated central pressure
    k_syn = zeros_3d(c1)
    for h in (2, 3, 4):
        k_syn[idx_rh(0, h)][1][1] = 8.0
        set_ring(k_syn, idx_rh(1, h), 1.0)
    add_c2(k_syn, -8.0, 5.0 * off, 4.0 * off)

    # 5. Pure-conv interior/ridge attraction for units at h=0..3:
    # A unit at center has 8 valid neighbors (empty or occupied); on edges only 5, corners only 3.
    # Also reward my/partner units adjacent to ANY elevated open cell (h>=1) or center ridge so they
    # immediately converge inward from the 7x7 rim instead of wandering on the perimeter!
    for ri, w_in in [(0, +2.8 * off), (1, +2.0 * off), (2, -2.8 * defn), (3, -2.0 * defn)]:
        k_cen = zeros_3d(c1)
        for h in range(5):
            k_cen[idx_rh(ri, h)][1][1] = 10.0
        for h in range(6):
            set_ring(k_cen, idx_eh(h), 1.0)
        # ReLU(10*unit + count(empty neighbors) - 10) -> counts free adjacent squares (higher in interior, prevents trapping!)
        add_c2(k_cen, -10.0, w_in, 0.0)

    # 6. Pre-lethal build threat: (role @ h=3) adjacent to (empty @ h=4) AND (role @ h=4) adjacent to (empty @ h=4)
    # Encouraging our team to build h=4 platforms next to our h=3/h=4 units while denying next_opp h=4 platforms!
    for ri, ws, wm in [
        (0, +14.0 * off, +18.0 * off),
        (1, +20.0 * off, +26.0 * off),
        (2, -40.0 * defn, -65.0 * defn),
        (3, -18.0 * defn, -28.0 * defn),
    ]:
        k_p4 = zeros_3d(c1)
        k_p4[idx_rh(ri, 4)][1][1] = 8.0
        set_ring(k_p4, idx_eh(4), 1.0)
        add_c2(k_p4, -8.0, ws, wm)

    # 7. Danger of building h=5 next to enemy h=3/h=4 or leaving open h=5 near enemy h=3
    k_d5 = zeros_3d(c1)
    k_d5[idx_rh(2, 3)][1][1] = 8.0
    set_ring(k_d5, idx_eh(5), 1.0)
    add_c2(k_d5, -8.0, -35.0 * defn, -55.0 * defn)

    c2 = len(c2_w)  # 39
    return {
        "version": "spire_team_v1",
        "arch": {"in_channels": IN_CH, "c1": c1, "c2": c2, "hidden": 0},
        "conv1": {"weight": c1_w, "bias": c1_b},
        "conv2": {"weight": c2_w, "bias": c2_b},
        "fc_out": {"weight": [fc_sum + fc_max], "bias": [0.0]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--solo", action="store_true", help="Write symmetric weights_solo.json instead of p0/p1 pair")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    roles = ("solo",) if args.solo else ("p0", "p1")
    for role in roles:
        p = args.out_dir / f"weights_{role}.json"
        p.write_text(json.dumps(build_net(role)), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
