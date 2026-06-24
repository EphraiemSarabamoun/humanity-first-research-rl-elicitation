"""Unbiased pass@k estimation, per-arm curves with bootstrap CIs, crossover.

Estimator: Chen et al. 2021 ("Evaluating Large Language Models Trained on
Code", arXiv:2107.03374), eq. (1): with n samples of which c are correct,
pass@k = 1 - C(n-c, k) / C(n, k), computed in the numerically stable
product form 1 - prod_{i=n-c+1..n} (1 - k/i).

Verified against hand-computed toy cases in tests/test_toy_cases.py; that
test is part of the mandatory self-test chain (numbers discipline: no
unverified formula ships).
"""
import warnings

import numpy as np

N_BOOT = 2000
SEED_CURVES = 42


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem. Defined only for 1 <= k <= n."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > n:
        raise ValueError(f"pass@{k} undefined with only {n} samples")
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def per_problem_matrix(stats, k_grid):
    """P[i, j] = pass@k_grid[j] for problem i (rows in analysis order);
    NaN where the problem has fewer than k samples."""
    P = np.full((len(stats), len(k_grid)), np.nan)
    for i, (n, c) in enumerate(zip(stats["n"].to_numpy(), stats["c"].to_numpy())):
        for j, k in enumerate(k_grid):
            if k <= n:
                P[i, j] = pass_at_k(int(n), int(c), int(k))
    return P


def curve_with_ci(stats, k_grid, rng, n_boot=N_BOOT):
    """Mean pass@k over problems per k, with a percentile bootstrap CI over
    problems (problem set resampled once per replicate, the whole curve
    recomputed from that resample, so cross-k correlation is preserved).

    rng consumption: exactly n_boot draws of len(stats) indices, in order.
    """
    P = per_problem_matrix(stats, k_grid)
    n = P.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        point = np.nanmean(P, axis=0)
        boots = np.full((n_boot, len(k_grid)), np.nan)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boots[b] = np.nanmean(P[idx], axis=0)
        lo = np.nanpercentile(boots, 2.5, axis=0)
        hi = np.nanpercentile(boots, 97.5, axis=0)
    n_prob = (~np.isnan(P)).sum(axis=0)
    return {"k": np.asarray(k_grid), "point": point, "lo": lo, "hi": hi,
            "n_prob": n_prob}


def detect_crossover(base_curve, rl_curve, k_grid):
    """Smallest k in the grid where the base 95% CI lower bound exceeds the
    rl point estimate (base significantly above rl), or None."""
    for j, k in enumerate(k_grid):
        if base_curve["n_prob"][j] > 0 and rl_curve["n_prob"][j] > 0 \
                and base_curve["lo"][j] > rl_curve["point"][j]:
            return int(k)
    return None
