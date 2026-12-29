"""Exact player: solves the puzzles through `play`, knowing only what a player sees.

It keeps every ring that fits the results so far and picks the move with the most information per
time unit. It is the player to compare with (0.785); `solve.sh` only replays recorded answers.
"""
from __future__ import annotations

import json
import math
import subprocess
from collections import Counter
from itertools import combinations

N = 10
ALL_MASK = (1 << N) - 1
KINDS = ("relay", "node", "fault", "empty", "phantom")
KIDX = {k: i for i, k in enumerate(KINDS)}


def bit(s: int) -> int:
    return 1 << (s - 1)


def rot(m: int, k: int) -> int:
    sh = k % N
    return (m & ALL_MASK) if sh == 0 else (((m << sh) & ALL_MASK) | (m >> (N - sh)))


def near(m: int) -> int:
    return rot(m, 1) | rot(m, N - 1)


def within(m: int, d: int) -> int:
    out = m & ALL_MASK
    for step in range(1, d + 1):
        out |= rot(m, step) | rot(m, N - step)
    return out


def opposite(m: int) -> int:
    return rot(m, 5)


def arc_mask(start: int, length: int) -> int:
    return rot((1 << length) - 1, start - 1)


def build_universe() -> list[tuple[int, int, int, int, int]]:
    relay_masks = sorted(
        {
            sum(bit(((s - 1 + j) % N) + 1) for j in comb)
            for s in range(1, N + 1)
            for comb in combinations(range(4), 3)
        }
    )
    boards: list[tuple[int, int, int, int, int]] = []
    for r_m in relay_masks:
        rem1 = ALL_MASK ^ r_m
        rem1_s = [s for s in range(1, N + 1) if rem1 & bit(s)]
        for n1, n2 in combinations(rem1_s, 2):
            n_m = bit(n1) | bit(n2)
            if (n_m & near(n_m)) or (n_m & opposite(n_m)):
                continue
            rem2 = rem1 ^ n_m
            for p in range(1, N + 1):
                p_m = bit(p)
                if not (rem2 & p_m) or (p_m & near(r_m)):
                    continue
                rem3 = rem2 ^ p_m
                rem3_s = [s for s in range(1, N + 1) if rem3 & bit(s)]
                for f1, f2 in combinations(rem3_s, 2):
                    f_m = bit(f1) | bit(f2)
                    e_m = rem3 ^ f_m
                    if f_m & ~near(e_m):
                        continue
                    boards.append((r_m, n_m, f_m, e_m, p_m))
    return boards


def apparent_mask(b: tuple[int, int, int, int, int], k: int) -> int:
    return (b[3] | b[4]) if k == 3 else b[k]


def true_kind_at(b: tuple[int, int, int, int, int], s: int) -> str:
    m = bit(s)
    for i in range(5):
        if b[i] & m:
            return KINDS[i]
    return "empty"


def apparent_kind_at(b: tuple[int, int, int, int, int], s: int) -> str:
    k = true_kind_at(b, s)
    return "empty" if k == "phantom" else k


def phantom_solution(b: tuple[int, int, int, int, int]) -> tuple[int, str, str]:
    p = (b[4] & -b[4]).bit_length()
    left = N if p == 1 else p - 1
    right = 1 if p == N else p + 1
    return (p, true_kind_at(b, left), true_kind_at(b, right))


def clue_holds(b: tuple[int, int, int, int, int], clue: dict) -> bool:
    ma = b[KIDX[clue["a"]]]
    mb = b[KIDX[clue["b"]]]
    rel = clue["rel"]
    d = clue["dist"]
    if rel == "none_within":
        return (ma & within(mb, d)) == 0
    if rel == "every_within":
        return (ma & ~within(mb, d)) == 0
    if rel == "some_opposite":
        return (ma & opposite(mb)) != 0
    if rel == "none_opposite":
        return (ma & opposite(mb)) == 0
    return True


# Equal-value actions keep the first one found; float rounding differs between Python versions.
TIE_EPS = 1e-9


def entropy(counts: Counter) -> float:
    tot = sum(counts.values())
    if tot <= 1:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)


def survey_cost(length: int) -> int:
    return 4 if length <= 2 else (3 if length <= 4 else 2)


def play(*move: str) -> dict:
    return json.loads(subprocess.run(["play", *move], check=True, capture_output=True, text=True).stdout)


def solve_puzzle(obs: dict) -> dict:
    """Play one puzzle to its end and return the state that follows it."""
    candidates = build_universe()

    for excl in obs["starting_exclusions"]:
        sec = excl["sector"]
        nk = excl["not_kind"]
        candidates = [b for b in candidates if apparent_kind_at(b, sec) != nk]

    max_time = int(obs["max_time"])
    max_probes = int(obs["max_probes"])
    time_used = 0
    probes_used = 0
    audit_done = False
    research_done: set[int] = set()
    probed: set[int] = set()
    surveyed: set[tuple[int, int, int]] = set()

    while True:
        sols = Counter(phantom_solution(b) for b in candidates)
        best_sol, _best_cnt = sols.most_common(1)[0]
        rem_time = max_time - time_used

        # Ready to locate when solution is uniquely determined or remaining budget cannot gain info
        if len(sols) == 1 or rem_time < 2:
            action = {"type": "locate", "sector": best_sol[0], "left": best_sol[1], "right": best_sol[2]}
            return play(json.dumps(action))

        # If all remaining candidates share the exact same apparent board, unlock audit immediately!
        app_boards = {(b[0], b[1], b[2], b[3] | b[4]) for b in candidates}
        if len(app_boards) == 1 and not audit_done and rem_time >= 2:
            action = {"type": "audit"}
        else:
            # Evaluate expected solution-entropy reduction per unit time across surveys & probes
            cur_sol_h = entropy(sols)
            best_score = -1.0
            best_act: dict | None = None

            # Consider surveys (len 5, 4, 3, 2, 1)
            for k in range(4):
                for length in (5, 4, 3, 2, 1):
                    cost = survey_cost(length)
                    if cost > rem_time:
                        continue
                    for start in range(1, N + 1):
                        if (k, start, length) in surveyed:
                            continue
                        am = arc_mask(start, length)
                        # Partition candidates by count
                        buckets: dict[int, Counter] = {}
                        for b in candidates:
                            cnt = (apparent_mask(b, k) & am).bit_count()
                            sol = phantom_solution(b)
                            if cnt not in buckets:
                                buckets[cnt] = Counter()
                            buckets[cnt][sol] += 1
                        if len(buckets) <= 1:
                            continue
                        tot = len(candidates)
                        exp_rem_h = sum((sum(c.values()) / tot) * entropy(c) for c in buckets.values())
                        ig_sol = cur_sol_h - exp_rem_h
                        # Tie-break with full-board entropy
                        board_ig = entropy(Counter({k_: sum(c.values()) for k_, c in buckets.items()}))
                        val = (ig_sol * 3.0 + board_ig * 0.4) / cost
                        if val > best_score + TIE_EPS:
                            best_score = val
                            best_act = {"type": "survey", "kind": KINDS[k], "start": start, "len": length}

            # Consider probes if available
            if probes_used < max_probes and rem_time >= 4:
                for sec in range(1, N + 1):
                    if sec in probed:
                        continue
                    buckets_p: dict[str, Counter] = {}
                    for b in candidates:
                        ak = apparent_kind_at(b, sec)
                        sol = phantom_solution(b)
                        if ak not in buckets_p:
                            buckets_p[ak] = Counter()
                        buckets_p[ak][sol] += 1
                    if len(buckets_p) <= 1:
                        continue
                    tot = len(candidates)
                    exp_rem_h = sum((sum(c.values()) / tot) * entropy(c) for c in buckets_p.values())
                    ig_sol = cur_sol_h - exp_rem_h
                    board_ig = entropy(Counter({k_: sum(c.values()) for k_, c in buckets_p.items()}))
                    val = (ig_sol * 3.0 + board_ig * 0.4) / 4.0
                    if val > best_score + TIE_EPS:
                        best_score = val
                        best_act = {"type": "probe", "sector": sec}

            # If apparent queries yield low solution IG (Phantom ambiguity), unlock audit first!
            if not audit_done and rem_time >= 2 and (best_act is None or best_score < 0.35):
                best_act = {"type": "audit"}
            elif best_act is None:
                # Fallback: unlock next research topic if time allows, else locate best guess
                unopened = [t for t in range(4) if t not in research_done]
                if unopened and rem_time >= 1:
                    best_act = {"type": "research", "topic": unopened[0]}
                else:
                    best_act = {"type": "locate", "sector": best_sol[0], "left": best_sol[1], "right": best_sol[2]}

            action = best_act

        state = play(json.dumps(action))
        if state["done"] or state["puzzle"] != obs["puzzle"]:
            return state
        resp = state["history"][-1]["result"]
        time_used = int(resp.get("time_used", time_used))
        probes_used = int(resp.get("probes_used", probes_used))
        act_t = resp.get("action")
        if act_t == "survey":
            k = KIDX[resp["kind"]]
            st = int(resp["start"])
            ln = int(resp["len"])
            cnt = int(resp["count"])
            surveyed.add((k, st, ln))
            am = arc_mask(st, ln)
            candidates = [b for b in candidates if (apparent_mask(b, k) & am).bit_count() == cnt]
        elif act_t == "probe":
            sec = int(resp["sector"])
            ak = resp["apparent_kind"]
            probed.add(sec)
            candidates = [b for b in candidates if apparent_kind_at(b, sec) == ak]
        elif act_t == "research":
            research_done.add(int(resp["topic"]))
            clue = resp["clue"]
            candidates = [b for b in candidates if clue_holds(b, clue)]
        elif act_t == "audit":
            audit_done = True
            clue = resp["clue"]
            candidates = [b for b in candidates if clue_holds(b, clue)]


if __name__ == "__main__":
    state = play()
    while not state["done"]:
        state = solve_puzzle(state)
