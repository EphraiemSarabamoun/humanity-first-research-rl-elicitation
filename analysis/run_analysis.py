"""One-command analysis for run rl-elicitation-20260610.

    ~/projects/Claudius_Maximus/.venv/bin/python analysis/run_analysis.py \
        [--data-dir results/real]

Reads the slice files in <data-dir> (samples.csv = gsm8k, mandatory;
samples_math.csv = math, optional; frozen schema in results/real/SCHEMA.md)
and writes, into the same directory, PER SLICE (gsm8k keeps the original
unsuffixed names; math appends _math before .csv/.png):

    curve[_math].csv(.md)             per-arm pass@k curves with bootstrap CIs
    overlap[_math].csv(.md)           per-problem solved-set table across arms
    rl_only_problems[_math].csv(.md)  the contrapositive list, explicit
    recovery[_math].csv(.md)          budget-B-vs-pass@1 recovery sweep, BOTH
                                      selector semantics (oracle | sc)
    matched_budget[_math].csv(.md)    equal-budget maj@B for base and rl with
                                      paired diff CIs (post-panel amendment)
    figure_main[_math].png            3 panels; figure_passk/overlap/recovery
                                      as standalone paper figures, each with
                                      same-stem .csv + .md + .csv.md sidecar

and ONCE, covering all slices:

    analysis_summary.txt          via summarize.build_summary (the only writer)
    sources.json                  metric -> data-file-of-record map (gate rule 3)
    recompute.py                  gate shim (copied here if absent)
    RUN_COMPLETE                  sentinel

Everything is recomputable afterwards with
    cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import make_figure  # noqa: E402
from analysis.io import ARM_ORDER, SLICE_FILES  # noqa: E402
from analysis.sidecar import current_command, write_sidecar  # noqa: E402
from analysis.summarize import build_summary, compute_all  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_COMMAND = ("cd <data-dir> && python3 recompute.py | "
                    "diff - analysis_summary.txt   (recomputes every summary "
                    "number from the samples file(s) alone; empty diff = "
                    "reproduced)")
SLICE_SAMPLES = dict(SLICE_FILES)


def build_sources(slice_names):
    """sources.json content for the slices present. Slice-specific globs
    come FIRST: the gate resolves each metric label to the first matching
    key in insertion order, and every math-slice label carries '(math)'
    from its summary section name."""
    metrics = {}
    for name in slice_names:
        if name == "gsm8k":
            continue
        sfx = f"_{name}"
        metrics.update({
            f"*({name})*recover*": {"csv": f"recovery{sfx}.csv"},
            f"*({name})*crossover*": {"csv": f"curve{sfx}.csv"},
            f"*({name})*subset*": {"csv": f"overlap{sfx}.csv"},
            f"*({name})*expected_rl_only*": {"csv": f"overlap{sfx}.csv"},
            f"*({name})*maj_at*": {"csv": f"matched_budget{sfx}.csv"},
            f"*({name})*truncated*": {"csv": SLICE_SAMPLES[name]},
            f"*({name})*pass_at*": {"csv": f"curve{sfx}.csv"},
        })
    metrics.update({
        "*recover*": {"csv": "recovery.csv"},
        "*crossover*": {"csv": "curve.csv"},
        "*subset*": {"csv": "overlap.csv"},
        "*expected_rl_only*": {"csv": "overlap.csv"},
        "*maj_at*": {"csv": "matched_budget.csv"},
        "*truncated*": {"csv": "samples.csv"},
        "*pass_at*": {"csv": "curve.csv"},
        "*": {"csv": "samples.csv"},
    })
    per_example = [SLICE_SAMPLES[n] for n in ("gsm8k", "math") if n in slice_names]
    return {"metrics": metrics, "per_example": per_example}


def _common(seeds, source):
    return dict(
        generated_by="analysis/run_analysis.py",
        command=current_command(),
        seeds=seeds,
        source_data=source,
        analysis_command=ANALYSIS_COMMAND,
    )


def _slice_source(name):
    return (f"{SLICE_SAMPLES[name]} in this directory (per-example eval rows "
            f"for the {name} slice, frozen schema in SCHEMA.md)")


def _sfx(name):
    return make_figure.slice_suffix(name)


def write_curve_csv(sres, name, data_dir):
    rows = []
    for arm in ARM_ORDER:
        cu = sres["curves"][arm]
        for j in range(len(cu["k"])):
            if cu["n_prob"][j] == 0:
                continue
            rows.append({"arm": arm, "k": int(cu["k"][j]),
                         "pass_at_k": cu["point"][j], "ci_lo": cu["lo"][j],
                         "ci_hi": cu["hi"][j],
                         "n_problems": int(cu["n_prob"][j])})
    path = data_dir / f"curve{_sfx(name)}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")
    write_sidecar(
        path, **_common(
            "42 (curve bootstrap, np.random.default_rng, one stream consumed "
            "slice-by-slice in the order gsm8k, math, arm-by-arm within each "
            "slice in the order base, rl, elicit_fewshot, elicit_bon); "
            "per-sample generation seeds live in the samples file's 'seed' "
            "column", _slice_source(name)),
        columns=[
            "arm: base | rl | elicit_fewshot | elicit_bon",
            "k: samples-per-problem budget, powers of two up to 128 (unitless)",
            "pass_at_k: mean over problems of the unbiased Chen et al. 2021 "
            "per-problem pass@k estimate (probability, 0-1)",
            "ci_lo: 2.5th percentile of the 2000-resample problem bootstrap "
            "(probability, 0-1)",
            "ci_hi: 97.5th percentile, same bootstrap (probability, 0-1)",
            "n_problems: problems with at least k samples in this arm (count)",
        ])
    return path


def write_overlap_csv(sres, name, data_dir):
    path = data_dir / f"overlap{_sfx(name)}.csv"
    sres["overlap_table"].to_csv(path, index=False)
    cols = [f"problem_id: matches the {name} eval slice problem_id (string)"]
    for arm in ARM_ORDER:
        cols.append(f"n_{arm}: samples drawn for this problem in arm {arm} (count)")
        cols.append(f"c_{arm}: correct samples among them (count)")
        cols.append(f"solved_{arm}: 1 if c_{arm} > 0 else 0 (solved at some "
                    f"k within available samples)")
    write_sidecar(path, **_common(
        "none (deterministic aggregation of the samples file; sampling seeds "
        "live there)", _slice_source(name)), columns=cols)
    return path


def write_rl_only_csv(sres, name, data_dir):
    ov = sres["overlap"]
    table = sres["overlap_table"].set_index("problem_id")
    rows = [{"problem_id": pid,
             "n_rl": int(table.loc[pid, "n_rl"]),
             "c_rl": int(table.loc[pid, "c_rl"]),
             "n_base": int(table.loc[pid, "n_base"]),
             "c_base": int(table.loc[pid, "c_base"])}
            for pid in ov["rl_only_ids"]]
    path = data_dir / f"rl_only_problems{_sfx(name)}.csv"
    pd.DataFrame(rows, columns=["problem_id", "n_rl", "c_rl", "n_base",
                                "c_base"]).to_csv(path, index=False)
    write_sidecar(
        path, **_common("none (deterministic subset of the overlap table)",
                        _slice_source(name)),
        columns=[
            "problem_id: a problem rl solves that base never solves within "
            "its samples (the contrapositive list for the subset test)",
            "n_rl: rl samples for this problem (count)",
            "c_rl: correct rl samples, > 0 by construction (count)",
            "n_base: base samples for this problem (count)",
            "c_base: correct base samples, 0 by construction (count)",
        ],
        note="Header-only when the rl-solved set is fully contained in the "
             "base-solved set.")
    return path


def write_recovery_csv(sres, name, data_dir):
    rec = sres["recovery"]
    rows = []
    for r in rec["rows"]:
        h = (rec["headline"].get(r["arm"], {}).get(r.get("selector", ""), {})
             if r["headline"] else {})
        rows.append({
            "arm": r["arm"], "budget": r["budget"],
            "selector": r["selector"],
            "success_rate": r["success"],
            "recovered_fraction": r["frac"],
            "ci_lo": h.get("lo"),
            "ci_hi": h.get("hi"),
            "headline": int(r["headline"]),
            "n_problems": rec["n_common"],
        })
    path = data_dir / f"recovery{_sfx(name)}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f",
                              na_rep="")
    write_sidecar(
        path, **_common(
            "43 (paired recovery bootstrap, np.random.default_rng, one "
            "stream consumed slice-by-slice gsm8k then math; one problem "
            "resample per replicate scores ALL headline rows, so oracle and "
            "sc CIs are paired; replicates with non-positive resampled gain "
            "dropped, see analysis/recovery.py); per-sample generation "
            "seeds in the samples file", _slice_source(name)),
        columns=[
            "arm: base | rl | elicit_fewshot | elicit_bon",
            "budget: samples-per-problem inference budget (count)",
            "selector: oracle (success = unbiased pass@budget, ground-truth "
            "verifier selection, the reachability ceiling) | sc "
            "(self-consistency majority vote over the first `budget` "
            "samples in sample_idx order, non-oracle, deployable; at "
            "budget 1 the two coincide by definition)",
            "success_rate: mean over common problems of success under "
            "`selector` (probability, 0-1)",
            "recovered_fraction: (success_rate - base pass@1) / (rl pass@1 - "
            "base pass@1); empty for the base and rl reference rows "
            "(dimensionless, can exceed 1 or go negative)",
            "ci_lo: 2.5th percentile of the paired problem bootstrap, "
            "headline rows only (dimensionless)",
            "ci_hi: 97.5th percentile, same bootstrap, headline rows only",
            "headline: 1 for the budgets quoted in analysis_summary.txt "
            "(few-shot at budget 1, best-of-N at its largest budget, one "
            "row per selector)",
            "n_problems: problems common to all four arms (count)",
        ])
    return path


def write_matched_csv(sres, name, data_dir):
    """Matched-budget selection table (post-panel amendment): the same
    prefix majority vote on both arms at the same budget, with a paired
    bootstrap CI on the per-budget rl-minus-base difference."""
    pr = sres.get("paired") or {}
    rows = [{"budget": r["budget"], "rl_maj": r["rl"], "base_maj": r["base"],
             "rl_minus_base": r["diff"]["point"],
             "ci_lo": r["diff"]["lo"], "ci_hi": r["diff"]["hi"],
             "n_problems": r["diff"]["n"]}
            for r in pr.get("matched", [])]
    path = data_dir / f"matched_budget{_sfx(name)}.csv"
    pd.DataFrame(rows, columns=["budget", "rl_maj", "base_maj",
                                "rl_minus_base", "ci_lo", "ci_hi",
                                "n_problems"]).to_csv(
        path, index=False, float_format="%.6f", na_rep="")
    write_sidecar(
        path, **_common(
            "44 (paired-differences bootstrap, np.random.default_rng, one "
            "stream consumed slice-by-slice gsm8k then math; within a slice "
            "the pass-at-1 gain CI first, then the top-k gap CI, then these "
            "matched-budget diffs in ascending budget order; differences "
            "are defined everywhere so NO replicate is dropped); per-sample "
            "generation seeds in the samples file", _slice_source(name)),
        columns=[
            "budget: samples per problem given to BOTH arms (count)",
            "rl_maj: fraction of common problems where the rl arm's "
            "prefix-majority-voted answer is correct (probability, 0-1); "
            "vote rules identical to eval/selector.py, budget 1 = the "
            "single first sample",
            "base_maj: same quantity for the base arm (probability, 0-1)",
            "rl_minus_base: paired per-problem difference of the two "
            "(dimensionless)",
            "ci_lo: 2.5th percentile of the 2000-resample paired problem "
            "bootstrap (dimensionless)",
            "ci_hi: 97.5th percentile, same bootstrap (dimensionless)",
            "n_problems: problems common to all four arms (count)",
        ],
        note="The gate-checked equal-budget companion to the budget-"
             "asymmetric recovery CSV; supersedes the advisory "
             "selector_recovery CSVs for base/rl comparisons.")
    return path


def _figure_frames(sres, name):
    """The exact data each figure draws, keyed by SUFFIXED figure stem."""
    rec, ov = sres["recovery"], sres["overlap"]
    passk_rows = []
    for arm in ARM_ORDER:
        cu = sres["curves"][arm]
        for j in range(len(cu["k"])):
            if cu["n_prob"][j] == 0:
                continue
            passk_rows.append({"arm": arm, "k": int(cu["k"][j]),
                               "pass_at_k": cu["point"][j],
                               "ci_lo": cu["lo"][j], "ci_hi": cu["hi"][j]})
    overlap_rows = [
        {"category": "both", "n_problems": ov["n_both"]},
        {"category": "base_only", "n_problems": ov["n_base_only"]},
        {"category": "rl_only", "n_problems": ov["n_rl_only"]},
        {"category": "neither", "n_problems": ov["n_neither"]},
    ]
    recovery_rows = []
    if rec["defined"]:
        for arm, selector, _, _ in make_figure.RECOVERY_BARS:
            h = rec["headline"][arm][selector]
            recovery_rows.append({"arm": arm, "selector": selector,
                                  "budget": h["budget"],
                                  "recovered_fraction": h["frac"],
                                  "ci_lo": h.get("lo"), "ci_hi": h.get("hi")})
    main_rows = (
        [{"panel": "passk", "series": r["arm"], "x": r["k"],
          "y": r["pass_at_k"], "lo": r["ci_lo"], "hi": r["ci_hi"]}
         for r in passk_rows]
        + [{"panel": "overlap", "series": r["category"], "x": None,
            "y": r["n_problems"], "lo": None, "hi": None}
           for r in overlap_rows]
        + [{"panel": "recovery", "series": f"{r['arm']}:{r['selector']}",
            "x": r["budget"], "y": r["recovered_fraction"],
            "lo": r["ci_lo"], "hi": r["ci_hi"]}
           for r in recovery_rows])
    sfx = _sfx(name)
    return {f"figure_passk{sfx}": pd.DataFrame(passk_rows),
            f"figure_overlap{sfx}": pd.DataFrame(overlap_rows),
            f"figure_recovery{sfx}": pd.DataFrame(
                recovery_rows, columns=["arm", "selector", "budget",
                                        "recovered_fraction", "ci_lo",
                                        "ci_hi"]),
            f"figure_main{sfx}": pd.DataFrame(main_rows)}


FIGURE_DESCRIPTIONS = {
    "figure_main": [
        "panel passk: pass@k vs k (log2 x-axis), one line per arm with 95% "
        "bootstrap CI bands; dotted vertical line marks the crossover k if "
        "detected (column x = k, y = pass@k, lo/hi = CI)",
        "panel overlap: problem counts by solved-set category for base vs "
        "rl (y = count)",
        "panel recovery: fraction of the rl pass@1 gain recovered at the "
        "headline budgets, series = arm:selector with both best-of-N "
        "selector semantics shown (x = budget, y = fraction, lo/hi = "
        "paired-bootstrap CI), dashed line = full recovery",
    ],
    "figure_passk": [
        "arm: base | rl | elicit_fewshot | elicit_bon",
        "k: samples-per-problem budget (log2 x-axis in the figure)",
        "pass_at_k: mean unbiased pass@k over problems (y-axis, 0-1)",
        "ci_lo / ci_hi: 95% problem-bootstrap CI band",
    ],
    "figure_overlap": [
        "category: both | base_only | rl_only | neither (solved-set "
        "structure of base vs rl within available samples)",
        "n_problems: problems in the category (bar height)",
    ],
    "figure_recovery": [
        "arm: elicit_fewshot | elicit_bon (headline budgets only)",
        "selector: oracle (reachability ceiling) | sc (self-consistency "
        "majority vote, deployable); both best-of-N semantics shown",
        "budget: samples-per-problem inference budget",
        "recovered_fraction: (success - base pass@1) / (rl pass@1 - base "
        "pass@1), bar height; can exceed 1 or go negative",
        "ci_lo / ci_hi: paired problem-bootstrap 95% CI (error bars)",
    ],
}


def write_figures(res, data_dir):
    """Per slice: 4 PNGs (main + one per panel), each with a same-stem .csv
    holding exactly the plotted data and a same-stem .md description (the
    verify gate's figures check looks both up), plus the standard
    <name>.csv.md sidecar for each figure CSV (REPRO_CONTRACT rule 2)."""
    written = []
    for name, sres in res["slices"].items():
        written.extend(make_figure.render_slice(sres, data_dir, _sfx(name)))
        for stem, frame in _figure_frames(sres, name).items():
            csv_path = data_dir / f"{stem}.csv"
            frame.to_csv(csv_path, index=False, float_format="%.6f",
                         na_rep="")
            written.append(csv_path)
            base_stem = stem.removesuffix(_sfx(name)) if _sfx(name) else stem
            md = write_sidecar(
                csv_path,
                title=f"{stem}.png / {stem}.csv — figure + plotted data "
                      "(plots ship with CSV + description)",
                **_common("42 (curves) and 43 (recovery), as in the panel "
                          "sources; none for the overlap counts",
                          _slice_source(name)),
                columns=FIGURE_DESCRIPTIONS[base_stem],
                note="Regenerate figures: python analysis/make_figure.py "
                     "--data-dir <data-dir>. The plotted values derive from "
                     "the slice's curve/overlap/recovery CSVs in this "
                     "directory.")
            # Same content at <stem>.md, the name the gate's figures check
            # resolves for the PNG. Both regenerate together every run.
            stem_md = data_dir / f"{stem}.md"
            stem_md.write_text(md.read_text(encoding="utf-8"),
                               encoding="utf-8")
            written.extend([md, stem_md])
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=PROJECT_ROOT / "results" / "real")
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()

    res = compute_all(data_dir)
    written = []
    for name, sres in res["slices"].items():
        for w in sres["coverage_warnings"]:
            print(f"WARNING coverage ({name}): {w}")
        written.extend([write_curve_csv(sres, name, data_dir),
                        write_overlap_csv(sres, name, data_dir),
                        write_rl_only_csv(sres, name, data_dir),
                        write_recovery_csv(sres, name, data_dir),
                        write_matched_csv(sres, name, data_dir)])

    summary = build_summary(res)
    (data_dir / "analysis_summary.txt").write_text(summary, encoding="utf-8")
    written.append(data_dir / "analysis_summary.txt")

    written.extend(write_figures(res, data_dir))

    (data_dir / "sources.json").write_text(
        json.dumps(build_sources(list(res["slices"])), indent=2) + "\n",
        encoding="utf-8")
    written.append(data_dir / "sources.json")

    shim = data_dir / "recompute.py"
    canonical_shim = PROJECT_ROOT / "results" / "real" / "recompute.py"
    if not shim.exists() and canonical_shim.exists():
        shutil.copy(canonical_shim, shim)
        written.append(shim)

    (data_dir / "RUN_COMPLETE").touch()

    print(summary)
    print("wrote:")
    for p in written:
        print(f"  {p}")
    for name, fname in SLICE_FILES:
        if name in res["slices"] and not (data_dir / f"{fname}.md").exists():
            print(f"WARNING: {fname}.md sidecar missing; the eval driver "
                  "must write it at generation time (gate rule 2)")


if __name__ == "__main__":
    main()
