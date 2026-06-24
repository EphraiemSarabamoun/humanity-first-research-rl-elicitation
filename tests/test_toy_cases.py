"""Hand-computed toy verification of every estimator (numbers discipline:
no formula ships unverified).

The recovery cases cover BOTH selector semantics (2026-06-10 adjudication):
oracle pass@B and self-consistency majority vote, including the case where
they diverge on identical data. MATH verifier normalization cases live in
tests/test_math_verifier.py (eval-runner side, per the work partition).

Run standalone:
    ~/projects/Claudius_Maximus/.venv/bin/python tests/test_toy_cases.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import io, overlap, passk, recovery  # noqa: E402

TOL = 1e-12


def _rows(pid, arm, outcomes, start_order, answers=None):
    """Rows for one (problem, arm). Default answers: gold 'g<pid>' for
    correct samples, unique wrongs 'w<i>' otherwise (no accidental wrong
    majorities); pass an explicit answers list to control votes."""
    if answers is None:
        answers = [f"g{pid}" if o else f"w{i}" for i, o in enumerate(outcomes)]
    return [{"problem_id": pid, "arm": arm, "sample_idx": i,
             "seed": 1000 + start_order + i, "eval_order": start_order + i,
             "correct": o, "n_tokens_out": 100, "answer": a}
            for i, (o, a) in enumerate(zip(outcomes, answers))]


def _df(spec):
    """spec: list of (pid, arm, outcomes[, answers]); eval_order assigned
    sequentially."""
    rows, order = [], 0
    for entry in spec:
        pid, arm, outcomes = entry[:3]
        answers = entry[3] if len(entry) > 3 else None
        rows.extend(_rows(pid, arm, outcomes, order, answers))
        order += len(outcomes)
    return pd.DataFrame(rows)


def test_pass_at_k_estimator():
    # n=2, c=1, k=1: 1 - C(1,1)/C(2,1) = 1 - 1/2 = 0.5
    assert abs(passk.pass_at_k(2, 1, 1) - 0.5) < TOL
    # n=4, c=2, k=2: 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6
    assert abs(passk.pass_at_k(4, 2, 2) - 5 / 6) < TOL
    # n=4, c=2, k=3: n-c=2 < 3 so C(2,3)=0, pass@3 = 1
    assert abs(passk.pass_at_k(4, 2, 3) - 1.0) < TOL
    # no correct samples: 0 at any k
    assert abs(passk.pass_at_k(5, 0, 3) - 0.0) < TOL
    # all correct: 1 at any k
    assert abs(passk.pass_at_k(3, 3, 1) - 1.0) < TOL
    # pass@1 reduces to c/n: n=10, c=3 -> 0.3
    assert abs(passk.pass_at_k(10, 3, 1) - 0.3) < TOL
    # n=10, c=4, k=3: 1 - C(6,3)/C(10,3) = 1 - 20/120 = 5/6
    assert abs(passk.pass_at_k(10, 4, 3) - 5 / 6) < TOL
    # undefined beyond the sample count
    try:
        passk.pass_at_k(4, 2, 5)
        raise AssertionError("pass@k accepted k > n")
    except ValueError:
        pass
    print("PASS test_pass_at_k_estimator")


def test_curve_points():
    # Two problems, n=2 each: P1 c=1, P2 c=2.
    # pass@1 mean = (0.5 + 1.0)/2 = 0.75; pass@2 mean = (1.0 + 1.0)/2 = 1.0
    spec = [("P1", arm, [1, 0]) for arm in io.ARM_ORDER]
    spec += [("P2", arm, [1, 1]) for arm in io.ARM_ORDER]
    df = _df(spec)
    io.validate(df)
    stats = io.arm_problem_stats(df, "base")
    P = passk.per_problem_matrix(stats, [1, 2])
    point = np.nanmean(P, axis=0)
    assert abs(point[0] - 0.75) < TOL
    assert abs(point[1] - 1.0) < TOL
    print("PASS test_curve_points")


def test_crossover_detection():
    k_grid = [1, 2]
    base = {"k": np.array(k_grid), "point": np.array([0.2, 0.9]),
            "lo": np.array([0.1, 0.8]), "hi": np.array([0.3, 0.95]),
            "n_prob": np.array([10, 10])}
    rl = {"k": np.array(k_grid), "point": np.array([0.5, 0.7]),
          "lo": np.array([0.4, 0.6]), "hi": np.array([0.6, 0.8]),
          "n_prob": np.array([10, 10])}
    # k=1: base lo 0.1 < rl point 0.5; k=2: base lo 0.8 > rl point 0.7
    assert passk.detect_crossover(base, rl, k_grid) == 2
    rl_high = dict(rl, point=np.array([0.5, 0.85]))
    assert passk.detect_crossover(base, rl_high, k_grid) is None
    print("PASS test_crossover_detection")


def test_overlap_subset():
    # A solved by both, B by rl only, C by base only.
    spec = []
    for pid, by in [("A", {"base", "rl"}), ("B", {"rl"}), ("C", {"base"})]:
        for arm in io.ARM_ORDER:
            spec.append((pid, arm, [1, 0] if arm in by else [0, 0]))
    df = _df(spec)
    stats = io.all_arm_stats(df)
    table = overlap.overlap_table(stats)
    ov = overlap.overlap_metrics(table)
    # rl solves {A, B}; of those base solves {A} -> subset fraction 1/2
    assert abs(ov["subset_fraction"] - 0.5) < TOL
    assert ov["rl_only_ids"] == ["B"]
    assert ov["base_only_ids"] == ["C"]
    assert ov["n_both"] == 1 and ov["n_neither"] == 0
    print("PASS test_overlap_subset")


def test_majority_correct():
    # winner by count, even against a correct minority: oracle pass@3 would
    # be 1 here, but the selected answer is wrong -> 0 (the oracle-vs-
    # selected divergence in miniature)
    assert recovery.majority_correct([("5", 0), ("5", 0), ("7", 1)]) == 0
    # clear correct majority
    assert recovery.majority_correct([("7", 1), ("7", 1), ("5", 0)]) == 1
    # tie breaks toward earliest first occurrence
    assert recovery.majority_correct([("5", 0), ("7", 1)]) == 0
    assert recovery.majority_correct([("7", 1), ("5", 0)]) == 1
    # unparseable answers are excluded from the vote
    assert recovery.majority_correct([("", 0), ("7", 1)]) == 1
    assert recovery.majority_correct([("", 0), ("", 0)]) == 0
    print("PASS test_majority_correct")


def test_recovery_hand_computed():
    # 4 problems, 2 samples per (problem, arm).
    # base c = [0,0,1,2] -> per-problem pass@1 [0, 0, .5, 1] -> mean 0.375
    # rl   c = [0,2,2,2] -> [0, 1, 1, 1] -> mean 0.75; gain = 0.375
    # fewshot c = [0,1,1,2] -> pass@1 [0, .5, .5, 1] -> 0.5
    #   headline budget 1, BOTH selectors (coincide by definition):
    #   recovered@1 = (0.5 - 0.375)/0.375 = 1/3
    # bon (explicit answers; n=2 so the grid is [1, 2], headline budget 2):
    #   oracle@2 = mean pass@2 over c=[0,1,2,1] = (0+1+1+1)/4 = 0.75
    #     -> oracle frac = (0.75 - 0.375)/0.375 = 1.0  (ceiling)
    #   sc@2 (majority vote over both samples):
    #     P0 ["w","w"]   no gold     -> tie of wrongs -> 0
    #     P1 ["g","w"]   tie, earliest is gold        -> 1
    #     P2 ["g","g"]   gold majority                -> 1
    #     P3 ["w","g"]   tie, earliest is wrong       -> 0
    #     maj@2 = 0.5 -> sc frac = (0.5 - 0.375)/0.375 = 1/3
    #   sc@1 = oracle@1 = mean c/n = (0+.5+1+.5)/4 = 0.5 -> frac 1/3
    #   -> the SAME data shows oracle 1.0 vs sc 1/3: the divergence the
    #      both-semantics summary exists to expose.
    cs = {"base": [0, 0, 1, 2], "rl": [0, 2, 2, 2],
          "elicit_fewshot": [0, 1, 1, 2]}
    spec = [(f"P{i}", arm, [1] * c + [0] * (2 - c))
            for arm in ("base", "rl", "elicit_fewshot")
            for i, c in enumerate(cs[arm])]
    bon = [("P0", "elicit_bon", [0, 0], ["w", "w"]),
           ("P1", "elicit_bon", [1, 0], ["g1", "w"]),
           ("P2", "elicit_bon", [1, 1], ["g2", "g2"]),
           ("P3", "elicit_bon", [0, 1], ["w", "g3"])]
    df = _df(spec + bon)
    stats = io.all_arm_stats(df)
    answers = io.all_arm_answers(df)
    rec = recovery.recovery_analysis(stats, answers,
                                     np.random.default_rng(43), n_boot=50)
    assert rec["defined"]
    assert abs(rec["base_p1"] - 0.375) < TOL
    assert abs(rec["rl_p1"] - 0.75) < TOL
    assert abs(rec["gain"] - 0.375) < TOL
    for selector in ("oracle", "sc"):
        h = rec["headline"]["elicit_fewshot"][selector]
        assert h["budget"] == 1
        assert abs(h["frac"] - 1 / 3) < TOL
    h_oracle = rec["headline"]["elicit_bon"]["oracle"]
    h_sc = rec["headline"]["elicit_bon"]["sc"]
    assert h_oracle["budget"] == 2 and h_sc["budget"] == 2
    assert abs(h_oracle["frac"] - 1.0) < TOL
    assert abs(h_sc["frac"] - 1 / 3) < TOL
    bon_rows = {(r["budget"], r["selector"]): r["frac"]
                for r in rec["rows"] if r["arm"] == "elicit_bon"}
    expect = {(1, "oracle"): 1 / 3, (2, "oracle"): 1.0,
              (1, "sc"): 1 / 3, (2, "sc"): 1 / 3}
    assert set(bon_rows) == set(expect)
    for key, val in expect.items():
        assert abs(bon_rows[key] - val) < TOL, (key, bon_rows[key], val)
    print("PASS test_recovery_hand_computed")


def test_recovery_zero_gain_guard():
    # rl identical to base -> gain 0 -> recovery undefined, no division.
    spec = [(f"P{i}", arm, [1, 0] if i < 2 else [0, 0])
            for arm in io.ARM_ORDER for i in range(4)]
    df = _df(spec)
    stats = io.all_arm_stats(df)
    rec = recovery.recovery_analysis(stats, io.all_arm_answers(df),
                                     np.random.default_rng(43), n_boot=10)
    assert not rec["defined"]
    assert all(r["frac"] is None for r in rec["rows"])
    print("PASS test_recovery_zero_gain_guard")


def test_discordance_hand_computed():
    # One problem, n=2 per arm, base c=0, rl c=1 (an observed rl-only).
    # Pooled rate p = (0+1)/(2+2) = 1/4; q = (3/4)^2 = 0.5625 per arm.
    # E[rl-only] = q_base x (1 - q_rl) = 0.5625 x 0.4375 = 0.24609375,
    # and symmetrically for base-only (equal budgets). A second problem
    # with zero pooled successes (c=0 both arms) must contribute nothing.
    from analysis import paired
    spec = [("P0", arm, {"base": [0, 0], "rl": [1, 0],
                         "elicit_fewshot": [0, 0],
                         "elicit_bon": [0, 0]}[arm]) for arm in io.ARM_ORDER]
    spec += [("P1", arm, [0, 0]) for arm in io.ARM_ORDER]
    stats = io.all_arm_stats(_df(spec))
    d = paired.discordance(stats)
    assert d["n"] == 2
    assert d["observed_rl_only"] == 1 and d["observed_base_only"] == 0
    assert abs(d["expected_rl_only"] - 0.24609375) < TOL
    assert abs(d["expected_base_only"] - 0.24609375) < TOL
    print("PASS test_discordance_hand_computed")


def run_all():
    test_pass_at_k_estimator()
    test_curve_points()
    test_crossover_detection()
    test_overlap_subset()
    test_majority_correct()
    test_recovery_hand_computed()
    test_recovery_zero_gain_guard()
    test_discordance_hand_computed()
    print("ALL TOY CASES PASS")


if __name__ == "__main__":
    run_all()
