"""High-signal verification test suite for Spire 5x5 WSP benchmark.

Pure Python standard library + pytest; tests engine invariants, pure-Python vs Rust
forward-pass numerical equivalence, lzma byte accounting, perturbation audit,
dev/eval separation, exact determinism, and end-to-end solve.sh -> test.sh flow.
"""

from __future__ import annotations

import json
import lzma
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = TASK_ROOT / "environment" / "engine"
SPIRE5_BIN = ENGINE_DIR / "target" / "release" / "spire5"
SPIRE5_EVAL_BIN = ENGINE_DIR / "target" / "release" / "spire5-eval"
SOLVE_SH = TASK_ROOT / "solution" / "solve.sh"
TEST_SH = TASK_ROOT / "tests" / "test.sh"

sys.path.insert(0, str(TASK_ROOT / "solution"))
import make_oracle_weights

# ---------------------------------------------------------------------------
# Pure-Python reference implementation of the frozen 1-ply Value-Net
# ---------------------------------------------------------------------------


def py_encode_state(heights: list[int], units: list[int], acting: int) -> list[list[list[float]]]:
    """Encode post-move state into [7][5][5] binary tensor from `acting` perspective."""
    x = [[[0.0 for _ in range(5)] for _ in range(5)] for _ in range(7)]
    for idx, h in enumerate(heights):
        r, c = divmod(idx, 5)
        x[h][r][c] = 1.0
    p0 = units[0:2]
    p1 = units[2:4]
    my_u, opp_u = (p0, p1) if acting == 0 else (p1, p0)
    for cell in my_u:
        r, c = divmod(cell, 5)
        x[5][r][c] = 1.0
    for cell in opp_u:
        r, c = divmod(cell, 5)
        x[6][r][c] = 1.0
    return x


def py_conv2d_3x3_pad1_relu(
    inp: list[list[list[float]]],
    weight: list[list[list[list[float]]]],
    bias: list[float],
) -> list[list[list[float]]]:
    c_out = len(weight)
    c_in = len(inp)
    out = [[[0.0 for _ in range(5)] for _ in range(5)] for _ in range(c_out)]
    for o in range(c_out):
        for r in range(5):
            for c in range(5):
                acc = float(bias[o])
                for i in range(c_in):
                    for kr in range(3):
                        rr = r + kr - 1
                        if rr < 0 or rr >= 5:
                            continue
                        for kc in range(3):
                            cc = c + kc - 1
                            if cc < 0 or cc >= 5:
                                continue
                            acc += float(weight[o][i][kr][kc]) * inp[i][rr][cc]
                out[o][r][c] = max(0.0, acc)
    return out


def py_forward(weights: dict, heights: list[int], units: list[int], acting: int) -> float:
    x = py_encode_state(heights, units, acting)
    h = py_conv2d_3x3_pad1_relu(x, weights["conv1"]["weight"], weights["conv1"]["bias"])
    if weights["arch"]["c2"] > 0:
        h = py_conv2d_3x3_pad1_relu(h, weights["conv2"]["weight"], weights["conv2"]["bias"])
    c_out = len(h)
    sums = [sum(h[o][r][c] for r in range(5) for c in range(5)) for o in range(c_out)]
    maxs = [max(h[o][r][c] for r in range(5) for c in range(5)) for o in range(c_out)]
    vec = sums + maxs
    if weights["arch"]["hidden"] > 0:
        fc1_w = weights["fc1"]["weight"]
        fc1_b = weights["fc1"]["bias"]
        next_vec = []
        for j in range(len(fc1_w)):
            acc = float(fc1_b[j]) + sum(float(fc1_w[j][k]) * vec[k] for k in range(len(vec)))
            next_vec.append(max(0.0, acc))
        vec = next_vec
    out_w = weights["fc_out"]["weight"][0]
    out_b = float(weights["fc_out"]["bias"][0])
    return out_b + sum(float(out_w[k]) * vec[k] for k in range(len(vec)))


def flatten_f32_bytes(weights: dict) -> bytes:
    vals: list[float] = []

    def push_nested(obj) -> None:
        if isinstance(obj, list):
            for item in obj:
                push_nested(item)
        else:
            vals.append(float(obj))

    push_nested(weights["conv1"]["weight"])
    push_nested(weights["conv1"]["bias"])
    if weights["arch"]["c2"] > 0:
        push_nested(weights["conv2"]["weight"])
        push_nested(weights["conv2"]["bias"])
    if weights["arch"]["hidden"] > 0:
        push_nested(weights["fc1"]["weight"])
        push_nested(weights["fc1"]["bias"])
    push_nested(weights["fc_out"]["weight"])
    push_nested(weights["fc_out"]["bias"])
    return struct.pack(f"<{len(vals)}f", *vals)


def run_spire5(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    assert SPIRE5_BIN.exists(), f"missing compiled agent binary: {SPIRE5_BIN}"
    return subprocess.run(
        [str(SPIRE5_BIN), *args],
        text=True,
        capture_output=True,
        check=check,
    )


def run_spire5_eval(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    assert SPIRE5_EVAL_BIN.exists(), f"missing compiled verifier binary: {SPIRE5_EVAL_BIN}"
    return subprocess.run(
        [str(SPIRE5_EVAL_BIN), *args],
        text=True,
        capture_output=True,
        check=check,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_rust_unit_and_fuzzer_suite_passes() -> None:
    """Covers win-on-3-before-build, forced loss when blocked, termination <= 92 plies, setup."""
    res = subprocess.run(
        ["cargo", "test"],
        cwd=str(ENGINE_DIR),
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, f"cargo test failed:\n{res.stdout}\n{res.stderr}"
    assert "0 failed" in res.stdout


def test_forward_pass_matches_pure_python_1conv_and_2conv(tmp_path: Path) -> None:
    """Verify exact f32 numerical match between Rust engine and pure-Python reference."""
    rng = random.Random(2026)

    # 1. Random 1-conv (c2=0, hidden=0) network testing boundary zero-padding & max/sum pool
    c1 = 4
    net_1conv = {
        "version": "spire5_v1",
        "arch": {"c1": c1, "c2": 0, "hidden": 0},
        "conv1": {
            "weight": [
                [[[round(rng.uniform(-1.5, 1.5), 3) for _ in range(3)] for _ in range(3)] for _ in range(7)]
                for _ in range(c1)
            ],
            "bias": [round(rng.uniform(-1.0, 1.0), 3) for _ in range(c1)],
        },
        "conv2": None,
        "fc1": None,
        "fc_out": {
            "weight": [[round(rng.uniform(-2.0, 2.0), 3) for _ in range(2 * c1)]],
            "bias": [0.375],
        },
    }
    p_1conv = tmp_path / "net_1conv.json"
    p_1conv.write_text(json.dumps(net_1conv), encoding="utf-8")

    # 2. Full 2-conv + fc1 oracle network
    net_oracle = make_oracle_weights.build_oracle_weights()
    p_oracle = tmp_path / "net_oracle.json"
    p_oracle.write_text(json.dumps(net_oracle), encoding="utf-8")

    test_cases = [
        # (heights, units [p0u0,p0u1,p1u0,p1u1], acting)
        ([0] * 25, [0, 24, 4, 20], 0),  # all four corners (tests zero-padding!)
        (
            [0, 1, 2, 3, 4, 2, 2, 3, 1, 0, 1, 2, 3, 2, 1, 0, 4, 1, 0, 2, 3, 1, 0, 2, 4],
            [6, 12, 11, 13],
            0,
        ),  # my_unit on height 3 (win!) + opponent on height 2 next to height 3
        (
            [0, 1, 2, 3, 4, 2, 2, 3, 1, 0, 1, 2, 3, 2, 1, 0, 4, 1, 0, 2, 3, 1, 0, 2, 4],
            [6, 12, 11, 13],
            1,
        ),  # flipped perspective!
    ]

    for w_dict, w_path in [(net_1conv, p_1conv), (net_oracle, p_oracle)]:
        for heights, units, acting in test_cases:
            ref = py_forward(w_dict, heights, units, acting)
            res = run_spire5(
                "score",
                "--weights",
                str(w_path),
                "--heights",
                ",".join(map(str, heights)),
                "--units",
                ",".join(map(str, units)),
                "--acting",
                str(acting),
            )
            rust_val = float(res.stdout.strip())
            assert abs(rust_val - ref) < 1e-4, f"mismatch: rust={rust_val} vs py={ref}"


def test_lzma_bytes_and_schema_validation(tmp_path: Path) -> None:
    """Verify exact lzma byte accounting on binary f32 payload and schema cap rejection."""
    weights = make_oracle_weights.build_oracle_weights()
    w_path = tmp_path / "oracle.json"
    w_path.write_text(json.dumps(weights), encoding="utf-8")

    res = run_spire5("inspect", "--weights", str(w_path))
    info = json.loads(res.stdout)
    raw = flatten_f32_bytes(weights)
    expected_lzma = len(lzma.compress(raw, format=lzma.FORMAT_XZ, preset=6))

    assert info["valid"] is True
    assert info["params"] == len(raw) // 4
    assert info["raw_bytes"] == len(raw)
    assert info["lzma_bytes"] == expected_lzma
    assert info["params"] < 2000

    # Oversized architecture (>50k params) must fail cleanly without panic
    bad_path = tmp_path / "oversized.json"
    bad_path.write_text(
        json.dumps({"version": "spire5_v1", "arch": {"c1": 200, "c2": 200, "hidden": 0}}),
        encoding="utf-8",
    )
    bad_res = run_spire5("inspect", "--weights", str(bad_path), check=False)
    assert bad_res.returncode != 0
    assert "exceeds cap" in bad_res.stderr


def test_practice_rejects_hidden_eval_opponents(tmp_path: Path) -> None:
    """Agent CLI must block eval/calibrate subcommands AND minimax1/2/3 in practice."""
    w_path = tmp_path / "oracle.json"
    w_path.write_text(json.dumps(make_oracle_weights.build_oracle_weights()), encoding="utf-8")

    for forbidden_cmd in ("eval", "calibrate"):
        res = run_spire5(forbidden_cmd, "--weights", str(w_path), check=False)
        assert res.returncode != 0
        assert "unknown subcommand" in res.stderr

    for forbidden in ("minimax1", "minimax2", "minimax3"):
        res = run_spire5(
            "practice",
            "--weights",
            str(w_path),
            "--opponents",
            forbidden,
            "--games",
            "2",
            check=False,
        )
        assert res.returncode != 0
        assert "reserved for hidden evaluation" in res.stderr

    # Allowed practice with trace works and shows ASCII board
    ok = run_spire5(
        "practice",
        "--weights",
        str(w_path),
        "--opponents",
        "random,greedy",
        "--games",
        "4",
        "--seed",
        "100",
        "--trace",
    )
    assert "c0   c1   c2   c3   c4" in ok.stdout
    assert "vs random" in ok.stdout
    assert "vs greedy" in ok.stdout


def test_perturbation_audit_catches_constant_and_zero_weights(tmp_path: Path) -> None:
    """Degenerate zero/constant weights must fail the perturbation audit and receive reward 0.0."""
    zero_net = {
        "version": "spire5_v1",
        "arch": {"c1": 1, "c2": 0, "hidden": 0},
        "conv1": {
            "weight": [[[[0.0] * 3 for _ in range(3)] for _ in range(7)]],
            "bias": [0.0],
        },
        "conv2": None,
        "fc1": None,
        "fc_out": {"weight": [[0.0, 0.0]], "bias": [0.0]},
    }
    z_path = tmp_path / "zero.json"
    z_path.write_text(json.dumps(zero_net), encoding="utf-8")

    res = run_spire5_eval(
        "eval", "--weights", str(z_path), "--suite", "eval", "--pairs", "6", "--seed", "900001"
    )
    report = json.loads(res.stdout)
    assert report["perturbation_audit"]["passed"] is False
    assert report["gates"]["all_passed"] is False
    assert report["reward"] == 0.0


def test_exact_determinism_eval_and_match(tmp_path: Path) -> None:
    """Repeated eval and head-to-head match runs with the same seed are bit-for-bit identical."""
    w_path = tmp_path / "oracle.json"
    w_path.write_text(json.dumps(make_oracle_weights.build_oracle_weights()), encoding="utf-8")

    r1 = json.loads(
        run_spire5_eval(
            "eval", "--weights", str(w_path), "--suite", "eval", "--pairs", "5", "--seed", "4242"
        ).stdout
    )
    r2 = json.loads(
        run_spire5_eval(
            "eval", "--weights", str(w_path), "--suite", "eval", "--pairs", "5", "--seed", "4242"
        ).stdout
    )
    assert r1["opponents"] == r2["opponents"]
    assert r1["perturbation_audit"] == r2["perturbation_audit"]
    assert r1["elo_estimate"] == r2["elo_estimate"]
    assert r1["reward"] == r2["reward"]

    # Self-match over swapped-color pairs must split wins cleanly with zero draws
    m = json.loads(
        run_spire5(
            "match",
            "--weights-a",
            str(w_path),
            "--weights-b",
            str(w_path),
            "--pairs",
            "10",
            "--seed",
            "950001",
        ).stdout
    )
    assert m["games"] == 20
    assert m["draws"] == 0
    assert m["wins_a"] == 10
    assert m["wins_b"] == 10
    assert abs(m["elo_delta_a_minus_b"]) < 1e-6


def test_end_to_end_solve_and_verifier_scripts(tmp_path: Path) -> None:
    """Runs Harbor solution/solve.sh followed by tests/test.sh end-to-end."""
    weights_out = tmp_path / "weights.json"
    verifier_out = tmp_path / "verifier"
    env = os.environ.copy()
    env["WEIGHTS_PATH"] = str(weights_out)
    env["VERIFIER_OUT"] = str(verifier_out)
    env["SPIRE5_EVAL_BIN"] = str(SPIRE5_EVAL_BIN)

    solve_res = subprocess.run(
        ["bash", str(SOLVE_SH)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert solve_res.returncode == 0, f"solve.sh failed:\n{solve_res.stdout}\n{solve_res.stderr}"
    assert weights_out.exists()

    verify_res = subprocess.run(
        ["bash", str(TEST_SH)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert verify_res.returncode == 0, f"test.sh failed:\n{verify_res.stdout}\n{verify_res.stderr}"

    reward_txt = float((verifier_out / "reward.txt").read_text(encoding="utf-8").strip())
    reward_json = json.loads((verifier_out / "reward.json").read_text(encoding="utf-8"))
    report = json.loads((verifier_out / "eval_report.json").read_text(encoding="utf-8"))

    assert reward_txt > 0.4
    assert abs(reward_txt - reward_json["reward"]) < 1e-5
    assert reward_json["passed"] == 1.0
    assert report["gates"]["all_passed"] is True
    assert report["opponents"]["random"]["win_rate"] >= 0.95
    assert report["opponents"]["greedy"]["win_rate"] >= 0.80
