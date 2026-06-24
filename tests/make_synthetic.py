"""Synthetic two-slice samples generator for the self-test.

Builds a fake eval output exercising all four arms, every solved-set edge
case (solved by no arm, by all arms, rl-only, base-only), and BOTH slice
files of the 2026-06-10 layout:

    samples.csv        the "gsm8k" slice — plants a base-over-rl crossover
                       at large k (the saturating-slice shape)
    samples_math.csv   the "math" slice — plants NO crossover, a lower
                       subset fraction, and a weaker bon arm (the
                       harder-slice shape), so the analysis exercises both
                       branches of every verdict clause

Answer column (required since the majority-vote amendment): correct rows
carry the problem's gold ("g<pid>"); wrong rows draw from a SMALL wrong-
answer space (collisions exercise majority-of-wrong votes) with ~5%
unparseable (empty) to exercise vote exclusion.

The generator plays the eval driver's role end to end: it also writes the
mock eval_slice CSVs and all four sidecars, plus ground_truth.json
recording the planted structure per slice so run_self_test.py can verify
the analysis against an independent recompute. Outputs go under
tests/out/, NEVER under results/real/.

    ~/projects/Claudius_Maximus/.venv/bin/python tests/make_synthetic.py \
        [--out tests/out/mockproj/results/real]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.io import ARM_ORDER  # noqa: E402
from analysis.sidecar import current_command, write_sidecar  # noqa: E402

# (category, count, {arm: (success_prob, clamp)}); clamp "ge1" forces the
# problem solved in that arm, "zero" forces it unsolved.

# gsm8k slice (seed 7): base reachable 60/80 vs rl reachable 44/80 ->
# crossover at large k; 6 rl-only problems; 14 solved by no arm.
GSM8K = dict(
    seed=7,
    prefix="syn",
    fname="samples.csv",
    slice_fname="eval_slice.csv",
    n_samples={"base": 128, "rl": 128, "elicit_fewshot": 8, "elicit_bon": 64},
    categories=[
        ("easy", 24, {"base": (0.20, "ge1"), "rl": (0.80, "ge1"),
                      "elicit_fewshot": (0.45, "ge1"), "elicit_bon": (0.20, "ge1")}),
        ("medium_rl", 8, {"base": (0.05, "ge1"), "rl": (0.50, "ge1"),
                          "elicit_fewshot": (0.15, None), "elicit_bon": (0.05, None)}),
        ("medium_norl", 8, {"base": (0.05, "ge1"), "rl": (0.0, "zero"),
                            "elicit_fewshot": (0.15, None), "elicit_bon": (0.05, None)}),
        ("base_only", 14, {"base": (0.03, "ge1"), "rl": (0.0, "zero"),
                           "elicit_fewshot": (0.0, "zero"), "elicit_bon": (0.03, None)}),
        ("rl_only", 6, {"base": (0.0, "zero"), "rl": (0.30, "ge1"),
                        "elicit_fewshot": (0.0, "zero"), "elicit_bon": (0.0, "zero")}),
        ("fewshot_strong", 6, {"base": (0.05, "ge1"), "rl": (0.60, "ge1"),
                               "elicit_fewshot": (0.70, "ge1"), "elicit_bon": (0.05, None)}),
        ("unsolved", 14, {"base": (0.0, "zero"), "rl": (0.0, "zero"),
                          "elicit_fewshot": (0.0, "zero"), "elicit_bon": (0.0, "zero")}),
    ])

# math slice (seed 11): rl stays above base at every k (no crossover),
# subset fraction ~26/34, bon budget 16 as in the real math config. base
# and rl are clamped deterministically in every category so the planted
# rl-only list is exact (no binomial leakage into the ground truth).
MATH = dict(
    seed=11,
    prefix="msyn",
    fname="samples_math.csv",
    slice_fname="eval_slice_math.csv",
    n_samples={"base": 128, "rl": 128, "elicit_fewshot": 8, "elicit_bon": 16},
    categories=[
        ("easy", 10, {"base": (0.15, "ge1"), "rl": (0.70, "ge1"),
                      "elicit_fewshot": (0.30, "ge1"), "elicit_bon": (0.15, "ge1")}),
        ("rl_strong", 16, {"base": (0.04, "ge1"), "rl": (0.50, "ge1"),
                           "elicit_fewshot": (0.10, None), "elicit_bon": (0.04, None)}),
        ("rl_only", 8, {"base": (0.0, "zero"), "rl": (0.30, "ge1"),
                        "elicit_fewshot": (0.0, "zero"), "elicit_bon": (0.0, "zero")}),
        ("base_only", 4, {"base": (0.03, "ge1"), "rl": (0.0, "zero"),
                          "elicit_fewshot": (0.0, "zero"), "elicit_bon": (0.03, None)}),
        ("unsolved", 22, {"base": (0.0, "zero"), "rl": (0.0, "zero"),
                          "elicit_fewshot": (0.0, "zero"), "elicit_bon": (0.0, "zero")}),
    ])

SLICES = {"gsm8k": GSM8K, "math": MATH}


def generate_slice(out_dir: Path, name: str, spec: dict):
    rng = np.random.default_rng(spec["seed"])
    n_samples, prefix = spec["n_samples"], spec["prefix"]

    problems, category_of = [], {}
    i = 0
    for cat, count, _ in spec["categories"]:
        for _ in range(count):
            pid = f"{prefix}-{i:03d}"
            problems.append(pid)
            category_of[pid] = cat
            i += 1
    arm_probs = {cat: probs for cat, _, probs in spec["categories"]}

    # Planted per-(problem, arm) correct counts.
    counts = {}
    for pid in problems:
        for arm in ARM_ORDER:
            p, clamp = arm_probs[category_of[pid]][arm]
            n = n_samples[arm]
            c = int(rng.binomial(n, p)) if p > 0 else 0
            if clamp == "ge1":
                c = max(c, 1)
            elif clamp == "zero":
                c = 0
            counts[(pid, arm)] = c

    # Emit rows arm-major with problems shuffled per arm (realistic driver
    # order); eval_order is the per-FILE emission index.
    rows, order = [], 0
    for arm in ARM_ORDER:
        for pid in rng.permutation(problems):
            n, c = n_samples[arm], counts[(pid, arm)]
            outcomes = rng.permutation([1] * c + [0] * (n - c))
            for s_idx, correct in enumerate(outcomes):
                if correct:
                    answer = f"g{pid}"
                elif rng.random() < 0.05:
                    answer = ""
                else:
                    answer = f"w{int(rng.integers(1, 4))}-{pid}"
                rows.append({"problem_id": pid, "arm": arm,
                             "sample_idx": s_idx,
                             "seed": int(rng.integers(1, 10**6)),
                             "eval_order": order, "correct": int(correct),
                             "n_tokens_out": int(rng.integers(50, 900)),
                             "answer": answer})
                order += 1

    # Shuffle FILE row order to prove the analysis trusts eval_order, not
    # the order rows happen to sit in the CSV (REPRO_CONTRACT rule 5).
    df = pd.DataFrame(rows).iloc[rng.permutation(len(rows))].reset_index(drop=True)
    samples_path = out_dir / spec["fname"]
    df.to_csv(samples_path, index=False)

    write_sidecar(
        samples_path,
        generated_by="tests/make_synthetic.py",
        command=current_command(),
        seeds=f"{spec['seed']} (single np.random.default_rng for category "
              f"draws, per-arm problem shuffles, outcome shuffles, answer "
              f"draws, and the file row shuffle; this is the {name} slice)",
        source_data="synthetic construction, no model run: planted per-"
                    "(problem, arm) correct counts per the slice's category "
                    "table in tests/make_synthetic.py; ground truth in "
                    "../../ground_truth.json",
        analysis_command="cd <this dir> && python3 recompute.py | "
                         "diff - analysis_summary.txt",
        columns=[
            f"problem_id: {prefix}-<i> synthetic problem id (string)",
            "arm: base | rl | elicit_fewshot | elicit_bon",
            "sample_idx: 0-based sample index within (problem, arm)",
            "seed: fake per-sample generation seed (synthetic)",
            "eval_order: 0-based per-file emission index, unique across "
            "this file's rows; file row order is deliberately shuffled",
            "correct: 0/1 planted verifier outcome",
            "n_tokens_out: fake completion token count, 50-899",
            "answer: g<pid> when correct, w<1-3>-<pid> when wrong (small "
            "space so wrong answers collide in majority votes), empty for "
            "the ~5% unparseable rows",
        ])

    slice_rows = [{"problem_id": pid, "eval_order": j,
                   "question": f"synthetic problem {pid} "
                               f"(category {category_of[pid]})",
                   "gold_answer": f"g{pid}"}
                  for j, pid in enumerate(problems)]
    slice_path = out_dir / spec["slice_fname"]
    pd.DataFrame(slice_rows).to_csv(slice_path, index=False)
    write_sidecar(
        slice_path,
        generated_by="tests/make_synthetic.py",
        command=current_command(),
        seeds=f"{spec['seed']} (shared with the slice's samples generation)",
        source_data="synthetic problem list, one per planted category slot",
        analysis_command="consumed by samples generation; analysis joins "
                         "on problem_id",
        columns=[
            f"problem_id: {prefix}-<i> synthetic problem id (string)",
            f"eval_order: position within the slice, 0..{len(problems) - 1}",
            "question: placeholder text naming the planted category",
            "gold_answer: the slice's gold answer token g<pid> (matches "
            "the samples answer column for correct rows)",
        ])

    return {
        "seed": spec["seed"],
        "n_problems": len(problems),
        "n_samples": n_samples,
        "category_of": category_of,
        "counts": {f"{pid}|{arm}": counts[(pid, arm)]
                   for pid in problems for arm in ARM_ORDER},
        "planted_rl_only": [p for p in problems
                            if category_of[p] == "rl_only"],
    }, len(df)


def generate(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    truth = {"slices": {}}
    for name, spec in SLICES.items():
        truth["slices"][name], n_rows = generate_slice(out_dir, name, spec)
        print(f"wrote {out_dir / spec['fname']} ({n_rows} rows, "
              f"{truth['slices'][name]['n_problems']} problems)")
    truth_path = out_dir.parents[1] / "ground_truth.json"
    truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {truth_path}")
    return out_dir / "samples.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=PROJECT_ROOT / "tests" / "out" / "mockproj"
                            / "results" / "real")
    args = ap.parse_args()
    out = args.out.resolve()
    real_dir = (PROJECT_ROOT / "results" / "real").resolve()
    if out == real_dir or real_dir in out.parents:
        sys.exit("refusing to write synthetic data under results/real/")
    generate(out)


if __name__ == "__main__":
    main()
