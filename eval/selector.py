"""Non-oracle selector analysis: self-consistency majority vote, per slice.

Companion to analysis/recovery.py (which carries the gate-checked sc
numbers): this module sweeps maj@B for ALL FOUR arms at every power-of-two
budget — the analysis quotes the elicit arms; the base/rl maj@B columns
here enable the two-sided comparison (does base + self-consistency close
the gap to rl + self-consistency?) at zero extra GPU cost.

Slice-aware (2026-06-10 seam fix): one output per slice file present in
the data dir — samples.csv -> selector_recovery.csv, samples_math.csv ->
selector_recovery_math.csv (naming contract: analysis/io.SLICE_FILES).

Vote rules (deterministic, identical to analysis/recovery.majority_correct):
vote over the normalized `answer` strings of the FIRST B samples in
sample_idx order; unparseable (empty) answers are excluded; ties break
toward the answer whose first occurrence has the lowest sample_idx; zero
parseable answers scores 0. The winner's correctness is read off the
rows' own `correct` bits (rows sharing a normalized answer share a
correct bit), so this module needs NO gold lookups and stays consistent
with the per-task verifier (exact-match for gsm8k, is_equiv for math)
automatically.

    ~/projects/Claudius_Maximus/.venv/bin/python eval/selector.py \
        --data-dir results/real
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_DIR))

from analysis.io import ARM_ORDER, SLICE_FILES  # noqa: E402
from analysis.recovery import majority_correct  # noqa: E402
from analysis.sidecar import current_command, write_sidecar  # noqa: E402

BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128]


def load_pairs(samples_path):
    """(arm, pid) -> {sample_idx: (answer, correct)}."""
    out = defaultdict(dict)
    with open(samples_path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if "answer" not in (rd.fieldnames or []):
            sys.exit(f"{samples_path} has no `answer` column; the self-"
                     "consistency selector needs it (SCHEMA.md)")
        for r in rd:
            out[(r["arm"], r["problem_id"])][int(r["sample_idx"])] = \
                (r["answer"].strip(), int(r["correct"]))
    return out


def selector_out_name(samples_fname):
    """samples.csv -> selector_recovery.csv; samples_math.csv ->
    selector_recovery_math.csv."""
    suffix = samples_fname.removeprefix("samples").removesuffix(".csv")
    return f"selector_recovery{suffix}.csv"


def analyze_slice(data_dir, slice_name, samples_fname):
    samples_path = data_dir / samples_fname
    pairs = load_pairs(samples_path)

    by_arm = defaultdict(list)  # arm -> [(pid, {idx: (answer, correct)})]
    for (arm, pid), idx_map in pairs.items():
        by_arm[arm].append((pid, idx_map))
    common = set.intersection(*({pid for pid, _ in by_arm[a]}
                                for a in ARM_ORDER))
    if not common:
        sys.exit(f"{samples_fname}: no problems common to all four arms")

    # pass@1 for the gain denominator: mean over common problems of c/n,
    # same definition as analysis/recovery.py.
    p1 = {}
    for arm in ("base", "rl"):
        vals = []
        for pid, idx_map in by_arm[arm]:
            if pid not in common:
                continue
            vals.append(sum(c for _, c in idx_map.values()) / len(idx_map))
        p1[arm] = sum(vals) / len(vals)
    gain = p1["rl"] - p1["base"]

    rows = []
    for arm in ARM_ORDER:
        n_min = min(len(idx_map) for pid, idx_map in by_arm[arm]
                    if pid in common)
        for budget in [b for b in BUDGETS if b <= n_min]:
            scores = []
            for pid, idx_map in by_arm[arm]:
                if pid not in common:
                    continue
                prefix = [idx_map[i] for i in sorted(idx_map)[:budget]]
                scores.append(majority_correct(prefix))
            maj = sum(scores) / len(scores)
            frac = (maj - p1["base"]) / gain if gain > 1e-9 else None
            rows.append({"arm": arm, "budget": budget,
                         "maj_at_budget": f"{maj:.6f}",
                         "sc_recovered_fraction":
                             "" if frac is None else f"{frac:.6f}",
                         "n_problems": len(scores)})

    out = data_dir / selector_out_name(samples_fname)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "budget", "maj_at_budget",
                                           "sc_recovered_fraction",
                                           "n_problems"])
        w.writeheader()
        w.writerows(rows)
    write_sidecar(
        out,
        generated_by="eval/selector.py",
        command=current_command(),
        seeds="none (deterministic prefix-subset majority vote over the "
              f"{samples_fname} answers; sampling seeds live there)",
        source_data=f"{samples_fname} `answer` + `correct` columns (slice "
                    f"'{slice_name}'), problems common to all four arms; "
                    f"the vote winner's correctness is its own rows' "
                    f"correct bit, so no gold lookup is involved",
        analysis_command="python3 eval/selector.py --data-dir <this dir> "
                         "(deterministic; rerun reproduces this file "
                         "byte-identically)",
        columns=[
            "arm: base | rl | elicit_fewshot | elicit_bon",
            "budget: number of samples voted over (prefix of sample_idx "
            "order; deterministic)",
            "maj_at_budget: fraction of common problems where the "
            "majority-voted answer is correct (0-1)",
            "sc_recovered_fraction: (maj_at_budget - base pass@1) / "
            "(rl pass@1 - base pass@1); empty if the gain is non-positive",
            "n_problems: problems common to all four arms",
        ],
        note="Two-sided companion to the gate-checked sc numbers in the "
             "analysis recovery CSVs (see eval/DESIGN.md RESOLVED).")
    print(f"wrote {out}")
    print(f"  [{slice_name}] base pass@1 {p1['base']:.4f}, rl pass@1 "
          f"{p1['rl']:.4f}, gain {gain:.4f}")
    for r in rows:
        if r["arm"] == "elicit_bon":
            print(f"  [{slice_name}] elicit_bon maj@{r['budget']}: "
                  f"{r['maj_at_budget']} "
                  f"(recovery {r['sc_recovered_fraction'] or 'n/a'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=PROJECT_ROOT / "results" / "real")
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    done = 0
    for slice_name, fname in SLICE_FILES:
        if (data_dir / fname).exists():
            analyze_slice(data_dir, slice_name, fname)
            done += 1
    if not done:
        sys.exit(f"no samples files found in {data_dir} "
                 f"(expected {[f for _, f in SLICE_FILES]})")


if __name__ == "__main__":
    main()
