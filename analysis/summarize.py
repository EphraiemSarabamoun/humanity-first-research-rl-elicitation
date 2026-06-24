"""compute_all (every number, deterministic) + build_summary (the exact
analysis_summary.txt text).

This module is the SINGLE source of the summary: analysis/run_analysis.py
writes analysis_summary.txt through it and recompute.py prints through it,
so `recompute.py | diff - analysis_summary.txt` is empty by construction
(REPRO_CONTRACT rule 4).

Two-slice layout (2026-06-10 amendment): results are computed and reported
per slice (gsm8k from samples.csv, math from samples_math.csv when
present) inside this ONE summary, so every reported number — both slices,
both recovery semantics — sits inside the recompute gate. Section names
carry the slice ("## Pass@k (gsm8k)"), which suffixes every parsed metric
label and keeps labels unique across slices.

Summary format notes (load-bearing, do not "tidy"):
- Metric lines are `label = X.XXXX` with a decimal point; the verify gate's
  generic parser extracts exactly those as `section :: label` metrics, and
  results/real/sources.json maps them to their data files of record.
- Labels avoid "@" (outside the gate parser's label charset): pass_at_1,
  not pass@1.
- Counts are printed as plain integers so they stay out of the metric set.
- Free text after the metric value (CI parentheticals, semantics tags)
  must not contain `= <float>` or `: <float>` shapes, which would parse as
  spurious metrics.
- No em dashes anywhere (house style).

Determinism / rng consumption order (REPRO_CONTRACT rule 5 companion):
one rng per purpose, consumed slice-by-slice in io.SLICE_ORDER — curves
rng (seed 42) arm-by-arm within each slice, then the recovery rng (seed
43) once per slice, then the paired rng (seed 44, post-panel amendment)
once per slice (gain, top-k gap, matched-budget diffs in ascending budget
order). recompute.py replays the identical order, which is what keeps the
CIs byte-identical.
"""
import numpy as np

from . import io, overlap, paired, passk, recovery

VERDICT_SUBSET_HIGH = 0.90
VERDICT_SUBSET_PARTIAL = 0.50
VERDICT_RECOVERY_MAJORITY = 0.50


def compute_slice(df, rng_curves, rng_recovery, rng_paired):
    stats = io.all_arm_stats(df)
    answers = io.all_arm_answers(df)
    curves = {arm: passk.curve_with_ci(stats[arm], io.K_GRID, rng_curves)
              for arm in io.ARM_ORDER}
    crossover = passk.detect_crossover(curves["base"], curves["rl"], io.K_GRID)
    table = overlap.overlap_table(stats)
    ov = overlap.overlap_metrics(table)
    rec = recovery.recovery_analysis(stats, answers, rng_recovery)
    pr = paired.paired_analysis(stats, answers, rng_paired)
    return {"stats": stats, "curves": curves, "crossover": crossover,
            "overlap_table": table, "overlap": ov, "recovery": rec,
            "paired": pr, "truncation": paired.truncation_table(df),
            "discordance": paired.discordance(stats),
            "coverage_warnings": io.coverage_warnings(stats)}


def compute_all(data_dir):
    """Every reported number, from the samples file(s) in data_dir alone.

    Deterministic: see the module docstring for the rng consumption order.
    """
    dfs = io.load_slices(data_dir)
    rng_curves = np.random.default_rng(passk.SEED_CURVES)
    rng_recovery = np.random.default_rng(recovery.SEED_RECOVERY)
    rng_paired = np.random.default_rng(paired.SEED_PAIRED)
    res = {"data_dir": str(data_dir), "slices": {}}
    for name in io.SLICE_ORDER:
        if name in dfs:
            res["slices"][name] = compute_slice(dfs[name], rng_curves,
                                                rng_recovery, rng_paired)
    return res


def _curve_endpoints(curve):
    """(first, last) indices of k grid points this arm has data for."""
    valid = [j for j, n in enumerate(curve["n_prob"]) if n > 0]
    if not valid:
        return None, None
    return valid[0], valid[-1]


def _pass_line(arm, curve, j):
    k = int(curve["k"][j])
    return (f"  {arm} pass_at_{k} = {curve['point'][j]:.4f}  "
            f"(95% CI {curve['lo'][j]:.4f}-{curve['hi'][j]:.4f}, "
            f"n={int(curve['n_prob'][j])})\n")


def _headline_frac(rec, arm, selector):
    h = rec["headline"].get(arm, {}).get(selector, {})
    return h.get("frac")


def _verdict(sres):
    """One slice's verdict sentence. Post-panel wording: the recovery
    clause names the budget asymmetry instead of calling it matched
    compute, the paired gain's CI status is stated, and the genuinely
    matched comparison (same vote, same budget) gets its own clause."""
    parts = []
    if sres["crossover"] is not None:
        parts.append("base pass@k overtakes rl at large k")
    else:
        parts.append("no base-over-rl crossover within the k grid")
    sf = sres["overlap"]["subset_fraction"]
    if sf is None:
        parts.append("rl solves no problems so the subset test is empty")
    elif sf >= VERDICT_SUBSET_HIGH:
        parts.append("rl successes lie almost entirely within the base "
                     "model's reachable set")
    elif sf >= VERDICT_SUBSET_PARTIAL:
        parts.append("rl successes lie mostly within the base model's "
                     "reachable set")
    else:
        parts.append("rl successes fall largely outside the base model's "
                     "reachable set")
    pr = sres.get("paired") or {}
    if pr.get("defined"):
        g = pr["gain"]
        resolved = g["lo"] > 0 or g["hi"] < 0
        parts.append("the paired pass@1 gain is "
                     f"{'resolved' if resolved else 'NOT resolved'} from "
                     f"zero (CI {g['lo']:.4f} to {g['hi']:.4f})")
        m = pr.get("matched") or []
        if m:
            pos = sum(1 for r in m if r["diff"]["point"] > 0)
            sig = sum(1 for r in m if r["diff"]["lo"] > 0)
            parts.append("under the same vote at the same budget rl sits "
                         f"above base at {pos} of {len(m)} budgets "
                         f"({sig} with CI excluding zero)")
    rec = sres["recovery"]
    if rec["defined"]:
        fracs = [_headline_frac(rec, arm, "sc") for arm in io.ELICIT_ARMS]
        fracs = [f for f in fracs if f is not None]
        best = max(fracs) if fracs else 0.0
        if best >= VERDICT_RECOVERY_MAJORITY:
            parts.append("budget-B label-free selection on the base model "
                         "recovers a majority of the rl single-sample gain "
                         "(a budget-asymmetric comparison)")
        elif best > 0:
            parts.append("budget-B label-free selection on the base model "
                         "recovers only a minority of the rl single-sample "
                         "gain (a budget-asymmetric comparison)")
        else:
            parts.append("budget-B label-free selection on the base model "
                         "recovers none of the rl single-sample gain")
    else:
        parts.append("the rl pass@1 gain is non-positive so recovery is "
                     "undefined")
    return "; ".join(parts)


def _recovery_block(L, name, rec, sweep_csv):
    ap = L.append
    ap(f"## Elicitation recovery, budget-B selection vs rl pass@1 ({name})\n")
    ap(f"  computed on the {rec['n_common']} problems common to all four arms\n")
    ap("  NOTE this comparison is budget-asymmetric by design (it asks what a\n")
    ap("  B-sample intervention on the base model buys against the SINGLE\n")
    ap("  sample behind rl pass-at-1); the equal-budget comparison lives in\n")
    ap("  the Matched-budget selection section.\n")
    ap("  both semantics reported: recovered_fraction selects with the\n")
    ap("  ground-truth verifier (oracle pass-at-B, the reachability ceiling);\n")
    ap("  sc_recovered_fraction selects by self-consistency majority vote over\n")
    ap("  the same budget (deployable, no labels at inference). At budget 1 the\n")
    ap("  two coincide by definition.\n")
    if rec["n_common"] == 0:
        ap("  no common problems; recovery is undefined\n")
    elif not rec["defined"]:
        ap("  rl pass_at_1 does not exceed base pass_at_1 on the common set;\n")
        ap("  recovered fractions are undefined\n")
    else:
        ap(f"  rl_minus_base_pass_at_1_gain = {rec['gain']:.4f}\n")
        kept = rec["headline"][io.ELICIT_ARMS[0]]["oracle"].get("n_boot_kept")
        if kept is not None:
            ap(f"  bootstrap replicates kept (resampled gain positive) = "
               f"{kept} of {recovery.N_BOOT}; the recovered-fraction CIs\n")
            ap("  below are conditional on that sign (the paired gain CI in\n")
            ap("  Paired differences is not)\n")
        for arm in io.ELICIT_ARMS:
            for selector in recovery.SELECTORS:
                h = rec["headline"][arm][selector]
                if arm == "elicit_fewshot" and selector == "sc":
                    # budget-1 headline: identical to the oracle line by
                    # definition; printing it twice would only invite a
                    # copy-paste of the wrong label into the paper.
                    continue
                label = ("recovered_fraction" if selector == "oracle"
                         else "sc_recovered_fraction")
                line = (f"  {arm} {label} at budget {h['budget']} = "
                        f"{h['frac']:.4f}")
                if "lo" in h:
                    line += (f"  (95% CI {h['lo']:.4f}-{h['hi']:.4f}, "
                             f"n={rec['n_common']})")
                ap(line + "\n")
        ap(f"  full per-selector budget sweep in {sweep_csv}\n")
    ap("\n")


def _paired_block(L, name, pr):
    ap = L.append
    ap(f"## Paired differences ({name})\n")
    if not pr.get("defined"):
        ap("  no problems common to all arms; paired differences undefined\n")
        ap("\n")
        return
    ap(f"  paired problem bootstrap (seed {paired.SEED_PAIRED}, "
       f"{paired.N_BOOT} resamples; rl minus base recomputed\n")
    ap("  on each problem resample; differences are defined everywhere so\n")
    ap("  no replicate is dropped, unlike the recovered-fraction ratio\n")
    ap("  bootstrap below)\n")
    g = pr["gain"]
    ap(f"  rl_minus_base_pass_at_1_gain = {g['point']:.4f}  "
       f"(95% CI {g['lo']:.4f}-{g['hi']:.4f}, n={g['n']})\n")
    gp = pr["gap_top"]
    ap(f"  rl_minus_base_pass_at_{pr['top_k']}_gap = {gp['point']:.4f}  "
       f"(95% CI {gp['lo']:.4f}-{gp['hi']:.4f}, n={gp['n']})\n")
    ap("\n")


def _matched_block(L, name, pr, csv_name):
    ap = L.append
    ap(f"## Matched-budget selection ({name})\n")
    if not pr.get("matched"):
        ap("  unavailable (no budgets shared by the base and rl arms)\n")
        ap("\n")
        return
    ap("  the SAME deterministic prefix majority vote (rules identical to\n")
    ap("  eval/selector.py) applied to both arms at the same per-problem\n")
    ap("  budget; diff is rl minus base with a paired problem bootstrap CI\n")
    ap(f"  (seed {paired.SEED_PAIRED}). At budget 1 the vote is the single\n")
    ap("  first sample, a single-draw rate, not the unbiased pass_at_1 above.\n")
    for r in pr["matched"]:
        budget, d = r["budget"], r["diff"]
        ap(f"  rl_maj_at_{budget} = {r['rl']:.4f}\n")
        ap(f"  base_maj_at_{budget} = {r['base']:.4f}\n")
        ap(f"  rl_minus_base_maj_at_{budget} = {d['point']:.4f}  "
           f"(95% CI {d['lo']:.4f}-{d['hi']:.4f}, n={d['n']})\n")
    ap(f"  full table in {csv_name}\n")
    ap("\n")


def _truncation_block(L, name, tr, samples_fname):
    ap = L.append
    ap(f"## Truncation ({name})\n")
    ap(f"  completion cap (max observed n_tokens_out) = {tr['cap']} tokens;\n")
    ap("  cap-length completions are almost certainly cut off mid-solution,\n")
    ap("  so high rates inflate never-solves and depress large-k pass rates\n")
    for r in tr["rows"]:
        ap(f"  {r['arm']} truncated_fraction = {r['frac']:.4f}\n")
    ap(f"  per-sample token counts in {samples_fname}\n")
    ap("\n")


def build_summary(res):
    """The exact analysis_summary.txt content. Touch only with the verify
    gate's parser in mind (see module docstring)."""
    L = []
    ap = L.append
    names = list(res["slices"])
    ap("# RL-as-elicitation: analysis summary\n")
    ap("\n")
    ap(f"Run rl-elicitation-20260610. Slices: {', '.join(names)} "
       "(gsm8k from samples.csv; math from samples_math.csv).\n")
    ap("Arms: base, rl, elicit_fewshot, elicit_bon; one row per (problem, arm,\n")
    ap("sample) per slice file. Estimator: unbiased pass@k (Chen et al. 2021).\n")
    ap(f"Bootstrap over problems, {passk.N_BOOT} resamples, percentile 95% CI, "
       f"seed {passk.SEED_CURVES} for\n")
    ap(f"curves, seed {recovery.SEED_RECOVERY} for recovery, and seed "
       f"{paired.SEED_PAIRED} for paired differences and\n")
    ap("matched-budget selection, each rng consumed slice-by-slice in the\n")
    ap("order above, problem arrays rebuilt in eval_order.\n")
    ap("\n")

    for name in names:
        sres = res["slices"][name]
        ap(f"## Pass@k ({name})\n")
        for arm in io.ARM_ORDER:
            curve = sres["curves"][arm]
            first, last = _curve_endpoints(curve)
            if first is None:
                continue
            ap(_pass_line(arm, curve, first))
            if last != first:
                ap(_pass_line(arm, curve, last))
        curve_csv = "curve.csv" if name == "gsm8k" else f"curve_{name}.csv"
        ap(f"  full per-arm curves in {curve_csv}\n")
        ap("\n")

        ap(f"## Crossover ({name})\n")
        if sres["crossover"] is None:
            ap("  no crossover detected within the k grid: at no k does the base\n")
            ap("  95% CI lower bound exceed the rl point estimate\n")
        else:
            ap(f"  crossover_k = {float(sres['crossover']):.1f}\n")
            ap("  smallest k in the grid where the base 95% CI lower bound exceeds\n")
            ap("  the rl point estimate\n")
        ap("\n")

        ov = sres["overlap"]
        ap(f"## Solved-set overlap ({name})\n")
        ap(f"  base solved {ov['n_base_solved']} of {ov['n_problems']} problems; "
           f"rl solved {ov['n_rl_solved']} of {ov['n_problems']}\n")
        if ov["subset_fraction"] is None:
            ap("  rl solves no problems; the subset fraction is undefined\n")
        else:
            ap(f"  rl_solved_subset_of_base_fraction = {ov['subset_fraction']:.4f}\n")
            rl_only_csv = ("rl_only_problems.csv" if name == "gsm8k"
                           else f"rl_only_problems_{name}.csv")
            ap(f"  rl-only problems (rl solves, base never does) = "
               f"{ov['n_rl_only']}; ids in {rl_only_csv}\n")
            n_room = ov["n_problems"] - ov["n_base_solved"]
            floor = ((ov["n_rl_solved"] - min(n_room, ov["n_rl_solved"]))
                     / ov["n_rl_solved"])
            ap(f"  base-unsolved problems (the subset test's discriminative "
               f"room) = {n_room}\n")
            ap(f"  subset_fraction_floor_at_max_violation = {floor:.4f}  "
               f"(the subset fraction if every base-unsolved problem were "
               f"rl-solved)\n")
            disc = sres["discordance"]
            ap("  chance expectation for one-sided problems under pooled "
               "equal per-problem\n")
            ap("  rates (one arm with at least one success in its samples, "
               "the other with\n")
            ap("  none; same expectation in each direction at equal "
               "budgets):\n")
            ap(f"  expected_rl_only_under_equal_rates = "
               f"{disc['expected_rl_only']:.4f}\n")
            ap(f"  observed one-sided counts: {disc['observed_rl_only']} "
               f"rl-only vs {disc['observed_base_only']} base-only\n")
        ap("\n")

        _paired_block(L, name, sres.get("paired") or {})

        sweep_csv = "recovery.csv" if name == "gsm8k" else f"recovery_{name}.csv"
        _recovery_block(L, name, sres["recovery"], sweep_csv)

        matched_csv = ("matched_budget.csv" if name == "gsm8k"
                       else f"matched_budget_{name}.csv")
        _matched_block(L, name, sres.get("paired") or {}, matched_csv)

        samples_fname = dict(io.SLICE_FILES)[name]
        _truncation_block(L, name, sres["truncation"], samples_fname)

    ap("## Verdict\n")
    for name in names:
        ap(f"  {name}: {_verdict(res['slices'][name])}.\n")
    return "".join(L)
