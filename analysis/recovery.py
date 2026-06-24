"""Matched-inference-compute elicitation recovery, BOTH selector semantics.

Question operationalized: of the rl pass@1 gain over base pass@1, what
fraction does a cheap base-model elicitation recover at an explicit
samples-per-problem budget?

    recovered_fraction(arm, B) = (success(arm, B) - base_pass@1) / gain
    gain = rl_pass@1 - base_pass@1

Final design (manager adjudication 2026-06-10, rl-elic-eval-amend-1): the
summary and recovery CSVs carry BOTH recovery semantics, clearly labeled;
neither replaces the other.

    selector "oracle"  success(arm, B) = mean over problems of unbiased
                       pass@B (Chen et al. 2021). With a ground-truth
                       selector, success-at-B is definitionally pass@B,
                       so this is the REACHABILITY CEILING, not a
                       deployable selection strategy.
    selector "sc"      success(arm, B) = mean over problems of
                       majority-vote success: vote over the normalized
                       answers of the FIRST B samples (sample_idx order),
                       score 1 iff the winning answer is gold. This is
                       self-consistency (Wang et al. 2022), deployable,
                       no label information at inference time. At B == 1
                       there is nothing to vote over; sc success uses the
                       same unbiased single-sample estimator as oracle
                       (c/n), so the two semantics coincide by definition.

Vote rules (deterministic, identical to eval/selector.py): unparseable
(empty) answers are excluded from the vote; ties break toward the answer
whose first occurrence has the lowest sample_idx; zero parseable answers
scores 0. Whether the winner is gold is read off the rows' own correct
bits (rows sharing a normalized answer share a correct bit under
exact-match), so recovery still recomputes from the samples file ALONE.

All recovery numbers are computed on the problems COMMON to all four arms
(paired comparison). Headline rows (few-shot at budget 1; best-of-N at its
largest power-of-two budget, once per selector) get a paired percentile
bootstrap over problems (seed 43): each replicate resamples problems ONCE
and recomputes gain and every headline success from that same resample
(fully paired across semantics), so the rng draw count is unchanged from
the single-semantics design. Replicates whose resampled gain is <= 0 are
dropped (count recorded in n_boot_kept, shared across headlines).
"""
from collections import Counter

import numpy as np

from .io import ARM_ORDER, ELICIT_ARMS
from .passk import pass_at_k

SEED_RECOVERY = 43
N_BOOT = 2000
EPS = 1e-9
HEADLINE_FEWSHOT_BUDGET = 1
BUDGET_CAP = 128
SELECTORS = ["oracle", "sc"]


def majority_correct(pairs):
    """Self-consistency vote over [(answer, correct), ...] (already in
    sample_idx order): 1 iff the majority-voted answer is the gold answer.
    See vote rules in the module docstring."""
    parsed = [(a, c) for a, c in pairs if a]
    if not parsed:
        return 0
    counts = Counter(a for a, _ in parsed)
    best = max(counts.values())
    tied = {a for a, n in counts.items() if n == best}
    winner_correct = next(c for a, c in parsed if a in tied)
    return int(winner_correct == 1)


def common_problems(stats):
    """problem_ids present in all four arms, in base-arm analysis order."""
    others = [set(stats[a]["problem_id"]) for a in ARM_ORDER[1:]]
    return [p for p in stats["base"]["problem_id"]
            if all(p in s for s in others)]


def budget_grid(stats_arm, ids, cap=BUDGET_CAP):
    """Power-of-two budgets usable for every common problem in this arm."""
    indexed = stats_arm.set_index("problem_id")
    min_n = int(min(indexed.loc[p, "n"] for p in ids))
    return [b for b in (1, 2, 4, 8, 16, 32, 64, 128) if b <= min(min_n, cap)]


def _oracle_vec(stats_arm, ids, budget):
    indexed = stats_arm.set_index("problem_id")
    return np.array([pass_at_k(int(indexed.loc[p, "n"]),
                               int(indexed.loc[p, "c"]), budget)
                     for p in ids])


def _sc_vec(stats_arm, answers_arm, ids, budget):
    """Per-problem self-consistency success at the given budget."""
    if budget == 1:
        return _oracle_vec(stats_arm, ids, 1)  # coincide by definition
    return np.array([majority_correct(answers_arm[p][:budget]) for p in ids])


def _success_vec(selector, stats_arm, answers_arm, ids, budget):
    if selector == "oracle":
        return _oracle_vec(stats_arm, ids, budget)
    return _sc_vec(stats_arm, answers_arm, ids, budget)


def recovery_analysis(stats, answers, rng, n_boot=N_BOOT):
    """rows: every (arm, selector, budget) sweep point. headline: per
    elicit arm, per selector, the quoted budget with paired-bootstrap CI.
    Few-shot headlines sit at budget 1 where the two selectors coincide;
    both are still emitted so the CSV is uniform."""
    ids = common_problems(stats)
    out = {"n_common": len(ids), "defined": False, "rows": [], "headline": {}}
    if not ids:
        return out

    v_base1 = _oracle_vec(stats["base"], ids, 1)
    v_rl1 = _oracle_vec(stats["rl"], ids, 1)
    base_p1 = float(v_base1.mean())
    rl_p1 = float(v_rl1.mean())
    gain = rl_p1 - base_p1
    out.update(base_p1=base_p1, rl_p1=rl_p1, gain=gain)
    out["defined"] = gain > EPS

    out["rows"].append({"arm": "base", "budget": 1, "selector": "oracle",
                        "success": base_p1, "frac": None, "headline": False})
    out["rows"].append({"arm": "rl", "budget": 1, "selector": "oracle",
                        "success": rl_p1, "frac": None, "headline": False})

    headline_vec = {}  # (arm, selector) -> per-problem success vector
    for arm in ELICIT_ARMS:
        grid = budget_grid(stats[arm], ids)
        hb = HEADLINE_FEWSHOT_BUDGET if arm == "elicit_fewshot" else grid[-1]
        out["headline"][arm] = {}
        for selector in SELECTORS:
            out["headline"][arm][selector] = {"budget": hb}
            for B in grid:
                vec = _success_vec(selector, stats[arm], answers[arm], ids, B)
                succ = float(vec.mean())
                frac = (succ - base_p1) / gain if out["defined"] else None
                is_headline = B == hb
                out["rows"].append({"arm": arm, "budget": B,
                                    "selector": selector, "success": succ,
                                    "frac": frac, "headline": is_headline})
                if is_headline:
                    headline_vec[(arm, selector)] = vec
                    out["headline"][arm][selector].update(success=succ,
                                                          frac=frac)

    if out["defined"]:
        n = len(ids)
        boots = {key: [] for key in headline_vec}
        kept = 0
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            gain_b = float(v_rl1[idx].mean() - v_base1[idx].mean())
            if gain_b <= EPS:
                continue
            kept += 1
            base_b = float(v_base1[idx].mean())
            for key, vec in headline_vec.items():
                boots[key].append((float(vec[idx].mean()) - base_b) / gain_b)
        for arm in ELICIT_ARMS:
            for selector in SELECTORS:
                h = out["headline"][arm][selector]
                h["n_boot_kept"] = kept
                reps = boots.get((arm, selector), [])
                if reps:
                    lo, hi = np.percentile(reps, [2.5, 97.5])
                    h.update(lo=float(lo), hi=float(hi))
    return out
