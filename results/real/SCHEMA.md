# Frozen CSV schema — run rl-elicitation-20260610

Status: FROZEN as of 2026-06-10. The analysis layer (analysis/, recompute.py,
the verify-gate artifacts) is built and self-tested against exactly this
schema. The eval worker emits CSVs to comply with it; if a change is truly
unavoidable, change this file AND rerun the self-test
(tests/run_self_test.py) in the same commit.

Amended 2026-06-10 (manager adjudication, rl-elic-eval-amend-1), two
changes. (1) The `answer` column is REQUIRED, not optional. (2) A second,
harder eval slice exists: its per-example rows live in `samples_math.csv`,
SAME columns, in THIS directory — not in a subdirectory — so both slices
feed the ONE gate-checked analysis_summary.txt. Two files rather than a
slice column keep the GSM8K emission path unchanged; each file validates
independently and analyzes as its own slice (problem universes never mix).

## samples.csv / samples_math.csv — the per-example data of record

One row per (problem, arm, sample); samples.csv carries the GSM8K slice,
samples_math.csv the MATH slice. These are the only inputs the analysis
reads; every reported number recomputes from them alone.

| Column | Type | Meaning |
|---|---|---|
| problem_id | string | matches `problem_id` in the slice's eval slice file (`test-588` for GSM8K, `math500-164` for MATH) |
| arm | string | exactly one of `base`, `rl`, `elicit_fewshot`, `elicit_bon` |
| sample_idx | int | 0-based index of the sample within (problem, arm) |
| seed | int | the sampler RNG seed used to generate this sample (or the batch seed; state which in the sidecar) |
| eval_order | int | 0-based row index in driver emission order; unique and filled WITHIN this file (each slice file carries its own 0..N-1 range; REPRO_CONTRACT rule 5) |
| correct | int | 1 if the verifier scored the sample correct, else 0 |
| n_tokens_out | int | completion tokens generated for this sample |
| answer | string | REQUIRED (added optional 2026-06-10 with the eval runner, promoted to required the same day by manager amendment): the normalized predicted answer, empty when unparseable. The analysis scores selector "sc" recovery on the majority-voted answer (analysis/recovery.py), and correctness bits alone cannot reconstruct a majority vote. Normalization is per slice: task_math.norm_number for GSM8K, task_math_boxed.strip_string for MATH — vote buckets group by this exact string, so the runner must store the same normalization the verifier compares with. |

Constraints the loader enforces per file (analysis/io.py, fail-closed):

1. All four arms present, no others.
2. `correct` only 0/1; `eval_order` unique and filled everywhere;
   (problem_id, arm, sample_idx) unique.
3. File row order is free; eval_order is authoritative. The analysis
   rebuilds per-arm problem arrays by sorting on eval_order and taking
   problems in first-appearance order, and all bootstraps consume them in
   that order. That is what makes the seeded CIs byte-reproducible.

Sample-count requirements (not loader-enforced, but the design):

1. `base` and `rl`: 128 samples per problem (k grid runs to 128; a problem
   with fewer samples silently drops out of the larger-k curve points).
2. `elicit_fewshot`: at least 1 sample per problem (headline budget is 1;
   more samples enable the budget sweep in the recovery CSVs).
3. `elicit_bon`: N samples per problem where N is the best-of-N budget;
   the headline recovery quotes the largest power of two <= min N.
4. All four arms cover the same problem_ids as the slice's eval slice
   file (200 for both slices as configured).

Decoding parameters (temperature, top-p, max tokens, prompt template per
arm) are not columns; record them in the samples file's sidecar
(samples.csv.md / samples_math.csv.md, written at generation time).

## eval_slice.csv — the held-out GSM8K slice

Already written by the training/eval driver (with its sidecar). Schema as
landed, which this document freezes:

| Column | Type | Meaning |
|---|---|---|
| problem_id | string | `test-<i>`, i = row index in the original GSM8K test split |
| eval_order | int | position of the problem within the slice, 0..199 |
| question | string | the problem text |
| gold_answer | string | normalized exact-match target |

Dataset provenance (source dataset, config, split, selection seed) lives in
the eval_slice.csv.md sidecar's Source-Data field rather than in columns;
the intake sketch's `source_dataset` / `split_origin` columns were folded
into the sidecar when the driver landed the file.

## eval_slice_math.csv — the held-out MATH slice

Written by eval/make_eval_slice_math.py (200 problems from
HuggingFaceH4/MATH-500, level-stratified 40 per level, seed 42, final
order shuffled; sidecar written at generation time).

| Column | Type | Meaning |
|---|---|---|
| problem_id | string | `math500-<i>`, i = row index in the MATH-500 test split |
| eval_order | int | position within the slice, 0..199 (does not correlate with difficulty) |
| question | string | the problem statement (LaTeX) |
| gold_answer | string | RAW MATH-500 answer string; consumers normalize at load via eval/task_math_boxed.strip_string (raw on purpose: the normalizer is code under refinement, and baking its output into the data file would desynchronize file from verifier) |
| level | int | MATH difficulty level 1-5 (5 hardest) |
| subject | string | MATH subject area |
| source_dataset | string | always `HuggingFaceH4/MATH-500` (distinguishes this slice in any merged view) |
| source_id | string | the MATH-500 unique_id (e.g. `test/algebra/123.json`) |

## Sidecars (REPRO_CONTRACT rule 2)

Every `results/real/*.csv` ships `<name>.csv.md` with all seven fields
non-empty: Generated-By, Command, Git-Commit, Seeds, Source-Data,
Analysis-Command, Columns. The eval worker writes samples.csv.md and
samples_math.csv.md at generation time (both eval slice sidecars already
exist). Use `analysis.sidecar.write_sidecar()` to get the format right,
and set Analysis-Command to:

    cd results/real && python3 recompute.py | diff - analysis_summary.txt

The analysis writes the sidecars for everything it generates (the curve /
overlap / rl_only_problems / recovery CSVs and all figures, per slice).

## What the analysis produces from the samples files

`analysis/run_analysis.py` (one command) writes, per slice present —
gsm8k keeps the unsuffixed names, math appends `_math` — curve.csv,
overlap.csv, rl_only_problems.csv, recovery.csv (budget sweep with a
`selector` column carrying BOTH semantics: oracle pass@B and
self-consistency majority vote), and the four figures; plus, once,
analysis_summary.txt (every slice, every semantics, inside the recompute
gate), sources.json, RUN_COMPLETE, and all sidecars. `recompute.py` (here
and at the project root) reproduces analysis_summary.txt from the samples
files alone. Estimator and seed conventions are documented in
analysis/README.md.
