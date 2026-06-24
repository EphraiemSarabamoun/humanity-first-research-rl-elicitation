"""Paired per-problem rl-vs-base comparisons (post-panel amendment).

Added for the 2026-06-12 revision (Reviewer-2 panel, manager adjudication
rl-elic-revise-1). The panel established three measurement gaps: the pass@1
gain had no confidence interval even though every recovered fraction
divides by it; the MATH pass@64 gap was quoted without one; and the
matched-budget comparison (the same majority-vote selector at the same
budget on both arms) lived outside the gate in selector_recovery.csv. All
three now compute here, inside the recompute gate.

Per slice:

1. gain: paired CI on rl pass@1 minus base pass@1 (unbiased per-problem
   pass@1, i.e. c/n, differenced per problem).
2. gap at the top of the shared budget grid (k=64 for the real data):
   paired CI on rl pass@k minus base pass@k.
3. matched-budget table: maj@B for base and rl at every shared power-of-two
   budget, with a paired CI on the per-budget difference. The vote is the
   SAME deterministic prefix majority vote as eval/selector.py and
   recovery.majority_correct, INCLUDING at B=1 (the single first draw), so
   the table reproduces selector_recovery.csv's base/rl columns exactly
   rather than introducing a third estimator. Note the deliberate contrast
   with recovery._sc_vec, which at B=1 substitutes the unbiased c/n
   estimator: there the quantity feeds a recovered fraction whose other
   terms are unbiased pass@1; here both sides of the difference must be the
   same prefix construction or the diff would mix estimators.

Statistics: percentile bootstrap over problems, 2000 resamples, seed 44
(its own rng stream so the existing curve [42] and recovery [43] streams
are untouched and prior numbers stay byte-identical). Each replicate
resamples the problem set once and takes the mean of the per-problem
differences from that resample. NO sign conditioning: unlike the
recovered-fraction bootstrap (a ratio, undefined at non-positive resampled
gain), differences are defined everywhere, so no replicate is dropped.

rng consumption order (REPRO_CONTRACT rule 5 companion): per slice, the
gain first, then the top-k gap, then the matched-budget diffs in ascending
budget order.

Truncation table: per-arm fraction of samples whose n_tokens_out equals
the slice's completion cap (the max observed n_tokens_out across the
slice). Deterministic aggregation, no rng. Added for the panel's MATH
truncation-confound finding: cap-length completions are almost certainly
cut off mid-solution, so a high base-arm rate inflates both the rl-only
list and the large-k gap.
"""
import numpy as np

from .io import ARM_ORDER
from .recovery import _oracle_vec, budget_grid, common_problems, \
    majority_correct

SEED_PAIRED = 44
N_BOOT = 2000


def paired_diff_ci(v_a, v_b, rng, n_boot=N_BOOT):
    """Percentile bootstrap CI on mean(v_a - v_b), problems resampled once
    per replicate. Consumes exactly n_boot draws of len(v_a) indices."""
    diffs = np.asarray(v_a, dtype=float) - np.asarray(v_b, dtype=float)
    n = len(diffs)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = diffs[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": float(diffs.mean()), "lo": float(lo), "hi": float(hi),
            "n": n}


def maj_vec(answers_arm, ids, budget):
    """Prefix majority vote at the given budget for every problem in ids,
    including B=1 (single first draw). Identical vote rules to
    eval/selector.py via the shared recovery.majority_correct."""
    return np.array([majority_correct(answers_arm[p][:budget]) for p in ids])


def paired_analysis(stats, answers, rng, n_boot=N_BOOT):
    """All paired rl-vs-base quantities for one slice. See module
    docstring for definitions and the rng consumption order."""
    ids = common_problems(stats)
    out = {"n": len(ids), "defined": bool(ids)}
    if not ids:
        return out

    v_base1 = _oracle_vec(stats["base"], ids, 1)
    v_rl1 = _oracle_vec(stats["rl"], ids, 1)
    out["gain"] = paired_diff_ci(v_rl1, v_base1, rng, n_boot)

    top_k = min(budget_grid(stats["base"], ids)[-1],
                budget_grid(stats["rl"], ids)[-1])
    out["top_k"] = top_k
    out["gap_top"] = paired_diff_ci(_oracle_vec(stats["rl"], ids, top_k),
                                    _oracle_vec(stats["base"], ids, top_k),
                                    rng, n_boot)

    grid = [b for b in budget_grid(stats["base"], ids)
            if b in budget_grid(stats["rl"], ids)]
    rows = []
    for budget in grid:
        v_rl = maj_vec(answers["rl"], ids, budget)
        v_base = maj_vec(answers["base"], ids, budget)
        rows.append({"budget": budget,
                     "rl": float(v_rl.mean()),
                     "base": float(v_base.mean()),
                     "diff": paired_diff_ci(v_rl, v_base, rng, n_boot)})
    out["matched"] = rows
    return out


def discordance(stats):
    """Chance-expectation analysis for one-sided solved problems (panel
    round-2 adjudication item 1). Under the null that base and rl share
    each problem's per-sample success rate, estimated by the pooled
    plug-in rate (c_base + c_rl) / (n_base + n_rl) with the two arms'
    draws independent, the expected number of problems where one arm has
    at least one success in its samples and the other has none is a
    closed-form sum over problems: for the rl-only direction,
    (1-p)^n_base x (1 - (1-p)^n_rl), and symmetrically for base-only.
    With equal per-arm budgets the two expectations coincide. Problems
    with zero pooled successes contribute zero. Deterministic, no rng,
    so the seeded streams and all prior numbers stay byte-identical."""
    b = stats["base"].set_index("problem_id")
    r = stats["rl"].set_index("problem_id")
    ids = [p for p in stats["base"]["problem_id"] if p in r.index]
    exp_rl_only = exp_base_only = 0.0
    obs_rl_only = obs_base_only = 0
    for p in ids:
        nb, cb = int(b.loc[p, "n"]), int(b.loc[p, "c"])
        nr, cr = int(r.loc[p, "n"]), int(r.loc[p, "c"])
        obs_rl_only += int(cb == 0 and cr > 0)
        obs_base_only += int(cr == 0 and cb > 0)
        pooled = (cb + cr) / (nb + nr)
        q_b = (1.0 - pooled) ** nb
        q_r = (1.0 - pooled) ** nr
        exp_rl_only += q_b * (1.0 - q_r)
        exp_base_only += q_r * (1.0 - q_b)
    return {"n": len(ids),
            "observed_rl_only": obs_rl_only,
            "observed_base_only": obs_base_only,
            "expected_rl_only": float(exp_rl_only),
            "expected_base_only": float(exp_base_only)}


def truncation_table(df):
    """Per-arm fraction of samples at the slice's completion cap (max
    observed n_tokens_out). Deterministic, no rng."""
    cap = int(df["n_tokens_out"].max())
    rows = []
    for arm in ARM_ORDER:
        sub = df[df["arm"] == arm]
        rows.append({"arm": arm,
                     "frac": float((sub["n_tokens_out"] == cap).mean()),
                     "n_samples": int(len(sub))})
    return {"cap": cap, "rows": rows}
