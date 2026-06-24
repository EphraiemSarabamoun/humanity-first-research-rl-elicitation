"""Load and validate the frozen per-example schema (results/real/SCHEMA.md).

Two-slice layout (manager amendment 2026-06-10): the GSM8K slice lives in
samples.csv (mandatory) and the harder MATH slice in samples_math.csv
(optional, same columns). Each file is validated independently and analyzed
as its own slice; problem universes never mix. Two files rather than a
slice column keep the original GSM8K emission path byte-identical and let
the gate's per-example checks run per file.

The analysis order contract (REPRO_CONTRACT rule 5): per-arm problem arrays
are rebuilt by sorting rows on eval_order and taking problems in order of
first appearance. File row order is irrelevant; eval_order is authoritative
WITHIN its file (each slice file carries its own 0..N-1 range).
"""
from pathlib import Path

import pandas as pd

ARM_ORDER = ["base", "rl", "elicit_fewshot", "elicit_bon"]
ELICIT_ARMS = ["elicit_fewshot", "elicit_bon"]
# `answer` was promoted from optional to required on 2026-06-10 (manager
# amendment): elicitation recovery is scored on the majority-voted answer,
# which correctness bits alone cannot reconstruct. See SCHEMA.md.
REQUIRED_COLUMNS = ["problem_id", "arm", "sample_idx", "seed", "eval_order",
                    "correct", "n_tokens_out", "answer"]
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128]

# (slice name, file name) in analysis order. The first is mandatory.
SLICE_FILES = [("gsm8k", "samples.csv"), ("math", "samples_math.csv")]
SLICE_ORDER = [name for name, _ in SLICE_FILES]


class SchemaError(ValueError):
    """A samples file violates the frozen schema in results/real/SCHEMA.md."""


def _read(path):
    # answer must load as strings: an all-numeric column would otherwise
    # parse to floats and "2" would become "2.0", silently splitting
    # majority-vote buckets. Empty cells (unparseable samples) become ""
    # via fillna at the consumer (arm_problem_answers).
    return pd.read_csv(path, dtype={"problem_id": str, "arm": str,
                                    "answer": str})


def load_slices(data_dir):
    """{slice_name: validated df} for every slice file present.

    samples.csv (the gsm8k slice) is mandatory; samples_math.csv is
    optional so a GSM8K-only run still analyzes cleanly.
    """
    out = {}
    for name, fname in SLICE_FILES:
        path = Path(data_dir) / fname
        if not path.exists():
            if name == SLICE_ORDER[0]:
                raise SchemaError(
                    f"{path} not found (eval CSVs not landed yet?)")
            continue
        df = _read(path)
        validate(df, fname)
        out[name] = df
    return out


def load_samples(data_dir):
    """Back-compat single-slice loader (the gsm8k slice only)."""
    return load_slices(data_dir)[SLICE_ORDER[0]]


def validate(df, fname="samples.csv"):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{fname} missing column(s): {', '.join(missing)}")
    arms = set(df["arm"].unique())
    if arms != set(ARM_ORDER):
        raise SchemaError(
            f"{fname} must carry exactly the arms {ARM_ORDER}; found {sorted(arms)}")
    bad = set(df["correct"].unique()) - {0, 1}
    if bad:
        raise SchemaError(f"{fname}: correct must be 0/1; found values {sorted(bad)}")
    if df["eval_order"].isna().any():
        raise SchemaError(f"{fname}: eval_order must be filled on every row")
    if df["eval_order"].duplicated().any():
        raise SchemaError(f"{fname}: eval_order values must be unique across all rows")
    dup = df.duplicated(subset=["problem_id", "arm", "sample_idx"])
    if dup.any():
        raise SchemaError(
            f"{fname}: {int(dup.sum())} duplicate (problem_id, arm, sample_idx) row(s)")


def arm_problem_stats(df, arm):
    """Per-problem sample counts for one arm: columns problem_id, n, c.

    Rows are in ANALYSIS ORDER: ascending min eval_order of each problem's
    rows within the arm. Every bootstrap in this package consumes problems
    in exactly this order, which is what makes recompute.py reproduce the
    CIs byte-identically.
    """
    sub = df[df["arm"] == arm].sort_values("eval_order", kind="mergesort")
    g = (sub.groupby("problem_id", sort=False)
            .agg(n=("correct", "size"), c=("correct", "sum"),
                 first_order=("eval_order", "min"))
            .reset_index())
    g = g.sort_values("first_order", kind="mergesort", ignore_index=True)
    return g[["problem_id", "n", "c"]]


def all_arm_stats(df):
    return {arm: arm_problem_stats(df, arm) for arm in ARM_ORDER}


def arm_problem_answers(df, arm):
    """Per-problem sample_idx-ordered (answer, correct) pairs for one arm:
    {problem_id: [(answer, correct), ...]}. Empty answer = unparseable.
    The majority-vote scoring in recovery.py consumes prefixes of these
    lists, so the ordering (by sample_idx) is part of the contract."""
    sub = df[df["arm"] == arm].sort_values("sample_idx", kind="mergesort")
    out = {}
    for pid, g in sub.groupby("problem_id", sort=False):
        answers = g["answer"].fillna("").astype(str).str.strip()
        out[pid] = list(zip(answers, g["correct"].astype(int)))
    return out


def all_arm_answers(df):
    return {arm: arm_problem_answers(df, arm) for arm in ARM_ORDER}


def coverage_warnings(stats):
    """Human-readable warnings for problems not covered by every arm."""
    ids = {arm: set(stats[arm]["problem_id"]) for arm in ARM_ORDER}
    union = set().union(*ids.values())
    out = []
    for arm in ARM_ORDER:
        gap = len(union - ids[arm])
        if gap:
            out.append(f"{arm}: {gap} problem(s) in other arms have no rows here")
    return out
