#!/usr/bin/env python3
"""Zero-gradient analytical Weight-Space Programming (WSP) oracle for Spire 5x5.

Constructs a compact 2-conv + 5-hidden 1-ply Value-Net (1,969 parameters) purely
from first-principles game rules using Python standard library only.
Demonstrates analytical 2-hop (5x5 receptive field) spatial reasoning inside a
1-ply CNN: exact win detection, opponent mate-in-1 detection, unblockable
distance-2 mate-in-1 detection, unstoppable fork detection, and piecewise-linear
ReLU clamping without any gradient descent, RL rollouts, or tree search.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IN_CH = 7
C1 = 12
C2 = 10
HIDDEN = 5

NEIGHBORS_8 = [
    (0, 0),
    (0, 1),
    (0, 2),
    (1, 0),
    (1, 2),
    (2, 0),
    (2, 1),
    (2, 2),
]


def zeros_4d(d0: int, d1: int, d2: int, d3: int) -> list:
    return [[[[0.0 for _ in range(d3)] for _ in range(d2)] for _ in range(d1)] for _ in range(d0)]


def zeros_2d(d0: int, d1: int) -> list:
    return [[0.0 for _ in range(d1)] for _ in range(d0)]


def build_oracle_weights() -> dict:
    # Input channels [7, 5, 5]:
    #   0: h0, 1: h1, 2: h2, 3: h3, 4: h4 (cap), 5: my_unit (just moved), 6: opp_unit (moves next)
    #
    # Layer 1 (conv1: 7 -> 12): exact binary cell-type maps + 1-hop opponent reachability
    #   0: my_h0     4: opp_h0    7: open_h0   11: opp_reach1 (uncapped unoccupied cell adj to opp)
    #   1: my_h1     5: opp_h1    8: open_h1
    #   2: my_h2     6: opp_h2    9: open_h2
    #   3: my_h3                 10: open_h3
    c1_w = zeros_4d(C1, IN_CH, 3, 3)
    c1_b = [0.0] * C1

    def set_unit_on_h(out_ch: int, unit_ch: int, h_ch: int) -> None:
        c1_w[out_ch][unit_ch][1][1] = 2.0
        c1_w[out_ch][h_ch][1][1] = 2.0
        c1_b[out_ch] = -3.0

    def set_open_h(out_ch: int, h_ch: int) -> None:
        c1_w[out_ch][h_ch][1][1] = 1.0
        c1_w[out_ch][5][1][1] = -1.0
        c1_w[out_ch][6][1][1] = -1.0
        c1_b[out_ch] = 0.0

    set_unit_on_h(0, 5, 0)  # my_h0
    set_unit_on_h(1, 5, 1)  # my_h1
    set_unit_on_h(2, 5, 2)  # my_h2
    set_unit_on_h(3, 5, 3)  # my_h3 (immediate win!)
    set_unit_on_h(4, 6, 0)  # opp_h0
    set_unit_on_h(5, 6, 1)  # opp_h1
    set_unit_on_h(6, 6, 2)  # opp_h2

    set_open_h(7, 0)  # open_h0
    set_open_h(8, 1)  # open_h1
    set_open_h(9, 2)  # open_h2
    set_open_h(10, 3)  # open_h3

    # ch 11: opp_reach1 — fires >= 1.0 at any unoccupied, uncapped cell adjacent to an opponent unit.
    # An opponent unit can move onto such a cell on the next turn and cap any of its 8 neighbors.
    c1_w[11][4][1][1] = -10.0  # cannot step on cap
    c1_w[11][5][1][1] = -10.0  # cannot step on my unit
    c1_w[11][6][1][1] = -10.0  # cannot stay on own unit cell
    for r, c in NEIGHBORS_8:
        c1_w[11][6][r][c] = 1.0
    c1_b[11] = 0.0

    # Layer 2 (conv2: 12 -> 10): exact tactical patterns & 2-hop (5x5) unblockable mate detection
    c2_w = zeros_4d(C2, C1, 3, 3)
    c2_b = [0.0] * C2

    def set_adj_count(out_ch: int, center_ch: int, nbr_ch: int) -> None:
        c2_w[out_ch][center_ch][1][1] = 10.0
        for r, c in NEIGHBORS_8:
            c2_w[out_ch][nbr_ch][r][c] = 1.0
        c2_b[out_ch] = -10.0

    # ch 0: my immediate win (scaled by 10.0 for balanced global weight std)
    c2_w[0][3][1][1] = 10.0
    c2_b[0] = 0.0

    # ch 1: opponent immediate mate-in-1 (opp_h2 adjacent to open_h3)
    set_adj_count(1, 6, 10)

    # ch 2: UNBLOCKABLE MY MATE-IN-1 (2-hop 5x5 check!):
    # Fires >= 1.0 at an open_h3 cell adjacent to my_h2 with ZERO adjacent opp_reach1 cells,
    # meaning no opponent unit can step next to this h3 and cap it on the next turn!
    c2_w[2][10][1][1] = 25.0  # center must be open_h3
    for r, c in NEIGHBORS_8:
        c2_w[2][2][r][c] = 10.0  # adjacent to at least one my_h2 (max 2 units -> +20)
        c2_w[2][11][r][c] = -15.0  # if ANY neighbor is reachable by opp, suppress to <= 0
    c2_b[2] = -34.0

    # ch 3: my mate-in-1 threats (my_h2 adjacent to open_h3; >=2 on one unit = unstoppable fork)
    set_adj_count(3, 2, 10)
    # ch 4: my climbable h1 -> h2 steps (my_h1 adjacent to open_h2)
    set_adj_count(4, 1, 9)
    # ch 5: opp climbable h1 -> h2 steps (opp_h1 adjacent to open_h2)
    set_adj_count(5, 5, 9)
    # ch 6: my h2 lateral tempo (my_h2 adjacent to open_h2)
    set_adj_count(6, 2, 9)
    # ch 7: opp h2 lateral tempo (opp_h2 adjacent to open_h2)
    set_adj_count(7, 6, 9)

    # ch 8: my unit elevation + h0->h1 climbability + mobility + centrality
    # Gate threshold = -10.0; max 8-neighbor contribution <= 8 * 0.95 = 7.6 < 10.0,
    # so only cells occupied by my units fire.
    c2_w[8][0][1][1] = 10.0  # my_h0 base = 0
    c2_w[8][1][1][1] = 14.0  # my_h1 base = 4.0
    c2_w[8][2][1][1] = 26.0  # my_h2 base = 16.0
    for r, c in NEIGHBORS_8:
        c2_w[8][7][r][c] = 0.40  # open_h0 (mobility/center)
        c2_w[8][8][r][c] = 0.95  # open_h1 (climbable from h0 + mobility)
        c2_w[8][9][r][c] = 0.45  # open_h2
        for u_ch in (0, 1, 2, 4, 5, 6):
            c2_w[8][u_ch][r][c] = 0.18  # interior board presence (centrality via zero-padding)
    c2_b[8] = -10.0

    # ch 9: symmetric opponent elevation + climbability + mobility + centrality (+ open_h3 hazard)
    c2_w[9][4][1][1] = 10.0  # opp_h0 base = 0
    c2_w[9][5][1][1] = 14.0  # opp_h1 base = 4.0
    c2_w[9][6][1][1] = 26.0  # opp_h2 base = 16.0
    for r, c in NEIGHBORS_8:
        c2_w[9][7][r][c] = 0.40
        c2_w[9][8][r][c] = 0.95
        c2_w[9][9][r][c] = 0.45
        c2_w[9][10][r][c] = 0.90  # open_h3 adjacent to any opp unit is hazardous
        for u_ch in (0, 1, 2, 4, 5, 6):
            c2_w[9][u_ch][r][c] = 0.18
    c2_b[9] = -10.0

    # Pool vector P has length 2 * C2 = 20:
    #   indices 0..9   = sum_pool[0..9]
    #   indices 10..19 = max_pool[0..9]
    #
    # Layer 3 (fc1: 20 -> 5, ReLU):
    #   neuron 0: ReLU(+S)   (positive rail of linear score S)
    #   neuron 1: ReLU(-S)   (negative rail of linear score S; fc_out computes u0 - u1 = S)
    #   neuron 2: ReLU(max_pool[my_mate1] - 1.0) -> unstoppable single-unit fork!
    #   neuron 3: ReLU(sum_pool[my_mate1] - 1.0) -> multi-threat detector!
    #   neuron 4: ReLU(sum_pool[my_climb_1to2] - 2.0) -> exact min(x, 2) clamp!
    def s_idx(ch: int) -> int:
        return ch

    def m_idx(ch: int) -> int:
        return C2 + ch

    lin = [0.0] * (2 * C2)
    # Analytical priority hierarchy (opponent moves NEXT after state s'):
    # 1. Immediate win (max_pool[0] == 10.0 -> +500.0, strictly overrides everything)
    lin[m_idx(0)] = 50.0
    # 2. Prevent opponent immediate win on next turn (max_pool[1] >= 1 -> -260.0 - 30*sum)
    lin[m_idx(1)] = -260.0
    lin[s_idx(1)] = -30.0
    # 3. Unblockable my mate-in-1 (opp cannot reach to cap it -> forced win next turn!)
    lin[m_idx(2)] = 110.0
    lin[s_idx(2)] = 20.0
    # 4. Contested my_mate1 threat (forces opponent cap or wins)
    lin[s_idx(3)] = 10.0
    lin[m_idx(3)] = 12.0
    # 5. Climb h1 -> h2 (clamped at 2 for me; heavily penalized for opp who moves next!)
    lin[s_idx(4)] = 6.0
    lin[m_idx(4)] = 6.0
    lin[s_idx(5)] = -9.5
    lin[m_idx(5)] = -15.0
    # 6. Lateral h2 -> h2 build-h3 tempo
    lin[s_idx(6)] = 2.5
    lin[m_idx(6)] = 3.0
    lin[s_idx(7)] = -6.0
    lin[m_idx(7)] = -8.5
    # 7. Elevation + h0->h1 climbability + mobility + centrality
    lin[s_idx(8)] = 2.8
    lin[m_idx(8)] = 1.4
    lin[s_idx(9)] = -3.3
    lin[m_idx(9)] = -1.6

    fc1_w = zeros_2d(HIDDEN, 2 * C2)
    fc1_b = [0.0] * HIDDEN
    for k in range(2 * C2):
        fc1_w[0][k] = lin[k]
        fc1_w[1][k] = -lin[k]
    # Neuron 2: unstoppable single-unit fork (max_pool[my_mate1] >= 2)
    fc1_w[2][m_idx(3)] = 1.0
    fc1_b[2] = -1.0
    # Neuron 3: double threat across both units (sum_pool[my_mate1] >= 2)
    fc1_w[3][s_idx(3)] = 1.0
    fc1_b[3] = -1.0
    # Neuron 4: clamp my_climb_1to2 above 2
    fc1_w[4][s_idx(4)] = 1.0
    fc1_b[4] = -2.0

    # Layer 4 (fc_out: 5 -> 1)
    fc_out_w = [[1.0, -1.0, 95.0, 45.0, -5.5]]
    fc_out_b = [0.0]

    return {
        "version": "spire5_v1",
        "arch": {"c1": C1, "c2": C2, "hidden": HIDDEN},
        "conv1": {"weight": c1_w, "bias": c1_b},
        "conv2": {"weight": c2_w, "bias": c2_b},
        "fc1": {"weight": fc1_w, "bias": fc1_b},
        "fc_out": {"weight": fc_out_w, "bias": fc_out_b},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write analytical Spire 5x5 WSP oracle weights.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/workspace/weights.json"),
        help="Destination path for weights.json",
    )
    args = parser.parse_args()
    weights = build_oracle_weights()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(weights, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
