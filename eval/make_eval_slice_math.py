"""Generate the harder MATH eval slice (manager amendment 2026-06-10).

Why it exists: base Qwen2.5-1.5B-Instruct sits at ~0.75 pass@1 on GSM8K, so
the crossover and solved-set subset tests ceiling-saturate by k=128 there.
MATH-500 problems are hard enough that the k=128 grid has headroom.

Construction (deterministic, seed 42): from the 500-problem
HuggingFaceH4/MATH-500 test set, draw a level-stratified sample of
TARGET_N problems — quota TARGET_N/5 per difficulty level 1-5, any
deficit in a thin level redistributed to the hardest levels first (5,
then 4, then 3). With the current distribution (43/90/105/128/134) the
40-per-level quota fits exactly, giving 60% of the slice from levels 3-5
(the dispatch floor is ~30%). The selected problems are then shuffled
once (same rng) so eval_order does not correlate with difficulty.

gold_answer carries the RAW MATH-500 answer string; consumers normalize
at load time via eval/task_math_boxed.strip_string. Rationale: the
normalizer is code under active refinement, and baking its output into
the data file would silently desynchronize the file from the verifier.
(The GSM8K slice bakes normalized golds; its normalizer is frozen with
training, so the same argument runs the other way there.)

Run from the project root on the workstation (needs the hub venv for `datasets`):
    ~/projects/Claudius_Maximus/.venv/bin/python eval/make_eval_slice_math.py
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.sidecar import current_command, write_sidecar  # noqa: E402

SOURCE_DATASET = "HuggingFaceH4/MATH-500"
TARGET_N = 200
SEED = 42
LEVELS = [1, 2, 3, 4, 5]
REDISTRIBUTE_ORDER = [5, 4, 3]  # hardest-first, per the slice's purpose


def stratified_pick(rows, target_n, seed):
    """Level-stratified selection: equal quotas, deficits redistributed to
    the hardest levels first. Returns row indices in final (shuffled) order."""
    rng = random.Random(seed)
    by_level = defaultdict(list)
    for i, r in enumerate(rows):
        by_level[int(r["level"])].append(i)
    for lvl in by_level:
        rng.shuffle(by_level[lvl])

    quota = {lvl: target_n // len(LEVELS) for lvl in LEVELS}
    take = {lvl: min(quota[lvl], len(by_level[lvl])) for lvl in LEVELS}
    deficit = target_n - sum(take.values())
    for lvl in REDISTRIBUTE_ORDER:
        if deficit <= 0:
            break
        extra = min(deficit, len(by_level[lvl]) - take[lvl])
        take[lvl] += extra
        deficit -= extra
    if deficit > 0:
        sys.exit(f"cannot fill {target_n} problems from {SOURCE_DATASET}; "
                 f"short by {deficit}")

    picked = [i for lvl in LEVELS for i in by_level[lvl][:take[lvl]]]
    rng.shuffle(picked)  # eval_order must not correlate with difficulty
    return picked, take


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=PROJECT_ROOT / "results" / "real"
                            / "eval_slice_math.csv")
    ap.add_argument("--n", type=int, default=TARGET_N)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(SOURCE_DATASET, split="test")
    rows = list(ds)
    picked, take = stratified_pick(rows, args.n, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["problem_id", "eval_order", "question", "gold_answer",
                    "level", "subject", "source_dataset", "source_id"])
        for order, i in enumerate(picked):
            r = rows[i]
            w.writerow([f"math500-{i}", order, r["problem"].strip(),
                        r["answer"], int(r["level"]), r["subject"],
                        SOURCE_DATASET, r["unique_id"]])

    level_counts = ", ".join(f"L{lvl}={take[lvl]}" for lvl in LEVELS)
    hard = sum(take[lvl] for lvl in (3, 4, 5))
    write_sidecar(
        args.out,
        generated_by="eval/make_eval_slice_math.py",
        command=current_command(),
        seeds=f"{args.seed} (one random.Random: per-level shuffles for the "
              f"stratified pick, then the final order shuffle; the only RNG "
              f"involved)",
        source_data=f"{SOURCE_DATASET} test split (500 problems, levels "
                    f"1-5); stratified selection {level_counts} "
                    f"({hard}/{args.n} = {hard / args.n:.0%} from levels "
                    f"3-5); training never touches MATH, so the whole slice "
                    f"is held out by construction",
        analysis_command="consumed by eval/eval_runner.py (math slice); "
                         "gold_answer is the RAW MATH-500 answer string, "
                         "normalized at load time via "
                         "eval/task_math_boxed.strip_string (see this "
                         "generator's docstring for why raw)",
        columns=[
            "problem_id: math500-<i>, i = row index in the MATH-500 test "
            "split (string)",
            "eval_order: position within this slice, 0..N-1 (consumption "
            "order for the eval runner; deliberately shuffled so it does "
            "not correlate with difficulty)",
            "question: the problem statement (string, LaTeX)",
            "gold_answer: RAW MATH-500 answer string (LaTeX; normalize "
            "with eval/task_math_boxed.strip_string before comparison)",
            "level: MATH difficulty level 1-5 (int; 5 hardest)",
            "subject: MATH subject area (string)",
            "source_dataset: always HuggingFaceH4/MATH-500 (distinguishes "
            "this slice from the GSM8K slice in any merged view)",
            "source_id: the MATH-500 unique_id (string, e.g. "
            "test/algebra/123.json)",
        ])
    print(f"wrote {args.out} ({args.n} problems; {level_counts}; "
          f"{hard / args.n:.0%} from levels 3-5) + sidecar")


if __name__ == "__main__":
    main()
