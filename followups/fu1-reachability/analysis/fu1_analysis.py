"""Analysis for rl-elicitation-fu1: is the parent run's set of 6 RL-only MATH
problems reachable-but-rare or outside the base model's reachable set?

Single source of truth for every number in analysis_summary.txt. compute_all()
reads ONLY the per-example files in the data dir; build_summary() renders the
text. recompute.py delegates here so the gate's recompute == summary by
construction (REPRO_CONTRACT rule 4).

Estimator: unbiased pass@k (Chen et al. 2021, arXiv:2107.03374 eq. 1):
pass@k = 1 - C(n-c, k)/C(n, k), product form, defined for 1 <= k <= n. Group
curves are the mean over a group's problems with a percentile bootstrap CI over
problems (np.random.default_rng(42), consumed group-by-group in the order
target, positive_control, negative_control, then k ascending within each).

Inputs (all in the data dir):
  samples_fu1.csv        per-example BASE-arm rows at high k (the new data)
  parent_overlap_fu1.csv problem_id, control_group, parent_c_base, parent_c_rl
                         (the parent run's k=64 base/rl correct counts; the
                         apples-to-apples reference for base-vs-RL overlap)
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

N_BOOT = 2000
SEED = 42
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
GROUPS = ["target", "positive_control", "negative_control"]
GROUP_LABEL = {"target": "RL-only targets",
               "positive_control": "positive control",
               "negative_control": "negative control"}


def pass_at_k(n, c, k):
    """Unbiased pass@k for one problem (Chen et al. 2021). 1 <= k <= n."""
    if k > n:
        raise ValueError(f"pass@{k} undefined with only {n} samples")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


# ----------------------------------------------------------------- load

def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_per_problem(data_dir):
    """Aggregate the per-example base file to per-problem (n, c), join the
    parent k=64 reference. Returns a list of dicts in fu1 slice order."""
    data_dir = Path(data_dir)
    rows = _read_csv(data_dir / "samples_fu1.csv")
    agg = {}
    for r in rows:
        pid = r["problem_id"]
        a = agg.setdefault(pid, {"n": 0, "c": 0, "first_solve_idx": None})
        a["n"] += 1
        if int(r["correct"]):
            a["c"] += 1
            si = int(r["sample_idx"])
            if a["first_solve_idx"] is None or si < a["first_solve_idx"]:
                a["first_solve_idx"] = si
    ref = {r["problem_id"]: r
           for r in _read_csv(data_dir / "parent_overlap_fu1.csv")}
    out = []
    for pid, r in ref.items():
        if pid not in agg:
            continue
        a = agg[pid]
        out.append({
            "problem_id": pid,
            "control_group": r["control_group"],
            "parent_c_base": int(r["parent_c_base"]),
            "parent_c_rl": int(r["parent_c_rl"]),
            "n": a["n"], "c": a["c"],
            "first_solve_idx": a["first_solve_idx"],
        })
    # stable order: target, positive_control, negative_control, then by id
    out.sort(key=lambda d: (GROUPS.index(d["control_group"]), d["problem_id"]))
    return out


# ------------------------------------------------------------- compute

def group_curve(problems, k_grid, rng):
    """Mean unbiased pass@k over the group's problems, percentile bootstrap
    CI over problems. NaN-safe (a problem only contributes at k <= its n)."""
    ns = np.array([p["n"] for p in problems])
    cs = np.array([p["c"] for p in problems])
    m = len(problems)
    P = np.full((m, len(k_grid)), np.nan)
    for i in range(m):
        for j, k in enumerate(k_grid):
            if k <= ns[i]:
                P[i, j] = pass_at_k(int(ns[i]), int(cs[i]), int(k))
    point = np.nanmean(P, axis=0)
    boots = np.full((N_BOOT, len(k_grid)), np.nan)
    for b in range(N_BOOT):
        idx = rng.integers(0, m, m)
        boots[b] = np.nanmean(P[idx], axis=0)
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    n_prob = (~np.isnan(P)).sum(axis=0)
    return {"k": list(k_grid), "point": point, "lo": lo, "hi": hi,
            "n_prob": n_prob}


def compute_all(data_dir):
    problems = load_per_problem(data_dir)
    rng = np.random.default_rng(SEED)
    by_group = {g: [p for p in problems if p["control_group"] == g]
                for g in GROUPS}
    curves = {g: group_curve(by_group[g], K_GRID, rng) for g in GROUPS}

    # per-problem solve facts at the budget milestones
    def first_solve_k(p):
        if p["first_solve_idx"] is None:
            return None
        # the smallest power-of-two-or-1 grid k that already includes the
        # first success index (0-based) -> needs k >= first_solve_idx+1
        need = p["first_solve_idx"] + 1
        return next((k for k in K_GRID if k >= need), p["n"])

    per_problem = []
    for p in problems:
        n, c = p["n"], p["c"]
        per_problem.append({
            **p,
            "solve_rate": c / n if n else 0.0,
            "pass_at_64": pass_at_k(n, c, 64) if n >= 64 else float("nan"),
            "pass_at_512": pass_at_k(n, c, 512) if n >= 512 else float("nan"),
            "pass_at_1024": pass_at_k(n, c, 1024) if n >= 1024 else float("nan"),
            "solved_hi": int(c > 0),
            "first_solve_k": first_solve_k(p),
        })

    targets = [p for p in per_problem if p["control_group"] == "target"]
    pos = [p for p in per_problem if p["control_group"] == "positive_control"]
    neg = [p for p in per_problem if p["control_group"] == "negative_control"]

    # "reached beyond parent k=64" = a problem the parent's base never solved
    # in 64 draws (parent_c_base==0) that the high-k base run DOES solve. For
    # the target and negative groups every member has parent_c_base==0, so this
    # equals solved_hi there; reported explicitly because it is the verdict.
    def reached_beyond(group):
        return sum(1 for p in group if p["parent_c_base"] == 0 and p["c"] > 0)

    summary_stats = {
        "n_targets": len(targets),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "n_per_problem": problems[0]["n"] if problems else 0,
        "targets_solved_hi": sum(p["solved_hi"] for p in targets),
        "pos_solved_hi": sum(p["solved_hi"] for p in pos),
        "neg_solved_hi": sum(p["solved_hi"] for p in neg),
        "targets_reached_beyond_parent": reached_beyond(targets),
        "neg_reached_beyond_parent": reached_beyond(neg),
    }
    return {"problems": problems, "per_problem": per_problem,
            "curves": curves, "by_group": by_group, "stats": summary_stats}


# -------------------------------------------------------------- render

def _grp_passk(curve, k):
    j = K_GRID.index(k)
    return curve["point"][j], curve["lo"][j], curve["hi"][j], int(curve["n_prob"][j])


def build_summary(res):
    s = res["stats"]
    c = res["curves"]
    L = []
    A = L.append
    A("# RL-as-elicitation follow-up (fu1): are the RL-only problems reachable?")
    A("")
    A("Run rl-elicitation-20260610-fu1. Re-samples the BASE model "
      "(Qwen2.5-1.5B-Instruct, T=0.6, top_p=0.95, max_new_tokens=1024, the "
      "Yue et al. 2504.13837 pass@k convention, same task module and verifier "
      "as the parent eval) at high k on the parent run's 6 RL-only MATH "
      "targets plus a positive control (base solved at k=64) and a negative "
      "control (base AND rl both missed at k=64). One row per (problem, "
      "sample) in samples_fu1.csv. Estimator: unbiased pass@k (Chen et al. "
      "2021). Bootstrap over problems, 2000 resamples, percentile 95% CI, "
      "seed 42, consumed group-by-group in the order target, positive_control, "
      "negative_control.")
    A("")
    A(f"Budget per problem: {s['n_per_problem']} base samples. "
      f"Targets {s['n_targets']}, positive control {s['n_pos']}, "
      f"negative control {s['n_neg']}.")
    A("")
    for g in GROUPS:
        A(f"## Pass@k ({GROUP_LABEL[g]})")
        for k in (64, 512, 1024):
            pt, lo, hi, n = _grp_passk(c[g], k)
            A(f"  {g} pass_at_{k} = {pt:.4f}  (95% CI {lo:.4f}-{hi:.4f}, n={n})")
        A(f"  full per-k curve in passk_by_group.csv")
        A("")
    A("## Reachability verdict (targets)")
    A(f"  targets solved by base within {s['n_per_problem']} samples = "
      f"{s['targets_solved_hi']} of {s['n_targets']}")
    A(f"  targets reached beyond the parent k=64 (parent base never solved "
      f"them in 64 draws; high-k base does) = "
      f"{s['targets_reached_beyond_parent']} of {s['n_targets']}")
    tg = c["target"]
    p64, _, _, _ = _grp_passk(tg, 64)
    p1024, _, _, _ = _grp_passk(tg, 1024)
    A(f"  target_group_passk_rise_64_to_1024 = {p1024 - p64:.4f}")
    A("  per-target solve counts and first-solve budgets in per_problem_solve.csv")
    A("")
    A("## Apparatus check (positive control)")
    A(f"  positive-control problems solved by base within "
      f"{s['n_per_problem']} samples = {s['pos_solved_hi']} of {s['n_pos']}")
    A("  (these were chosen because the parent base solved them at k=64; the "
      "high-k run must keep finding them, and at higher pass@k, or the "
      "apparatus is broken)")
    pp64, _, _, _ = _grp_passk(c["positive_control"], 64)
    pp1024, _, _, _ = _grp_passk(c["positive_control"], 1024)
    A(f"  positive_control_passk_rise_64_to_1024 = {pp1024 - pp64:.4f}")
    A("")
    A("## Negative control")
    A(f"  negative-control problems solved by base within "
      f"{s['n_per_problem']} samples = {s['neg_solved_hi']} of {s['n_neg']}")
    A(f"  negative-control reached beyond the parent k=64 = "
      f"{s['neg_reached_beyond_parent']} of {s['n_neg']}")
    A("")
    A("## Base-vs-RL overlap (apples-to-apples with the parent k=64)")
    A("  parent k=64: every target had c_base=0 and c_rl>0 (the RL-only set).")
    A("  high-k base resampling tests whether c_base stays 0; overlap_fu1.csv")
    A("  carries parent_c_base, parent_c_rl, and the new high-k base counts.")
    A("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------- CSV out

def write_outputs(data_dir, res):
    """Write the derived CSVs + sidecars the gate and figures consume."""
    from sidecar_fu1 import write_sidecar
    data_dir = Path(data_dir)
    c = res["curves"]

    # passk_by_group.csv (+ a copy named curve.csv for the REQUIRED_ARTIFACTS)
    rows = []
    for g in GROUPS:
        cu = c[g]
        for j, k in enumerate(K_GRID):
            if cu["n_prob"][j] > 0:
                rows.append([g, k, f"{cu['point'][j]:.6f}",
                             f"{cu['lo'][j]:.6f}", f"{cu['hi'][j]:.6f}",
                             int(cu["n_prob"][j])])
    for name in ("passk_by_group.csv", "curve.csv"):
        with open(data_dir / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "k", "pass_at_k", "ci_lo", "ci_hi", "n_problems"])
            w.writerows(rows)
    write_sidecar(data_dir / "passk_by_group.csv", res,
                  "group pass@k curve (Chen et al. unbiased estimator, "
                  "problem bootstrap 95% CI)",
                  cols=["group: target|positive_control|negative_control",
                        "k: samples-per-problem budget (1..1024)",
                        "pass_at_k: mean over group problems of unbiased pass@k",
                        "ci_lo/ci_hi: 2.5/97.5 pct of the 2000-problem bootstrap",
                        "n_problems: group problems with >= k samples"])
    write_sidecar(data_dir / "curve.csv", res,
                  "identical to passk_by_group.csv; named curve.csv for the "
                  "verify-gate REQUIRED_ARTIFACTS contract",
                  cols=["group", "k", "pass_at_k", "ci_lo", "ci_hi",
                        "n_problems"])

    # per_problem_solve.csv
    with open(data_dir / "per_problem_solve.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem_id", "control_group", "parent_c_base",
                    "parent_c_rl", "n_base_hi", "c_base_hi", "solve_rate_hi",
                    "pass_at_64", "pass_at_512", "pass_at_1024",
                    "first_solve_k"])
        for p in res["per_problem"]:
            w.writerow([p["problem_id"], p["control_group"], p["parent_c_base"],
                        p["parent_c_rl"], p["n"], p["c"],
                        f"{p['solve_rate']:.6f}",
                        f"{p['pass_at_64']:.6f}", f"{p['pass_at_512']:.6f}",
                        f"{p['pass_at_1024']:.6f}",
                        "" if p["first_solve_k"] is None else p["first_solve_k"]])
    write_sidecar(data_dir / "per_problem_solve.csv", res,
                  "per-problem high-k base solve facts joined to parent k=64",
                  cols=["problem_id", "control_group",
                        "parent_c_base: correct base /64 in parent run",
                        "parent_c_rl: correct rl /64 in parent run",
                        "n_base_hi: high-k base samples drawn",
                        "c_base_hi: correct among them",
                        "solve_rate_hi: c_base_hi/n_base_hi",
                        "pass_at_64/512/1024: unbiased pass@k from the high-k draws",
                        "first_solve_k: smallest grid k whose budget includes the "
                        "first base success (blank if never solved)"])

    # overlap_fu1.csv
    with open(data_dir / "overlap_fu1.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem_id", "control_group", "parent_c_base",
                    "parent_c_rl", "c_base_hi", "n_base_hi",
                    "base_solved_hi", "rl_solved_k64"])
        for p in res["per_problem"]:
            w.writerow([p["problem_id"], p["control_group"], p["parent_c_base"],
                        p["parent_c_rl"], p["c"], p["n"], int(p["c"] > 0),
                        int(p["parent_c_rl"] > 0)])
    write_sidecar(data_dir / "overlap_fu1.csv", res,
                  "base-vs-RL solved-set overlap: parent k=64 rl/base vs the "
                  "new high-k base",
                  cols=["problem_id", "control_group", "parent_c_base",
                        "parent_c_rl", "c_base_hi: new high-k base correct",
                        "n_base_hi: new high-k base samples",
                        "base_solved_hi: 1 if c_base_hi>0",
                        "rl_solved_k64: 1 if parent_c_rl>0"])


if __name__ == "__main__":
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    res = compute_all(d)
    write_outputs(d, res)
    sys.stdout.write(build_summary(res))
