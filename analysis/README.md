# Analysis layer — run rl-elicitation-20260610

Built and self-tested 2026-06-10 against the frozen schema in
`results/real/SCHEMA.md`, before any real eval CSVs exist, so that the
moment they land the analysis is one command and the reproducibility gate
passes on the first try. Amended the same day (rl-elic-eval-amend-1):
TWO slices (gsm8k + math) analyzed into ONE gate-checked summary, and
recovery reported in BOTH selector semantics (oracle pass@B + self-
consistency majority vote). The self-test runs the REAL gate
(`~/projects/Claudius_Maximus/tools/verify/verify_run.py`) against a
two-slice synthetic mock project and requires recompute,
csv_traceability, eval_order, metric_consistency, figures, and
reference_count to all PASS, then independently recomputes the overlap
AND sc-recovery numbers with plain csv code.

## The one command once real data lands

The eval worker drops `samples.csv` (gsm8k slice) and `samples_math.csv`
(math slice), each with its generation-time sidecar, into `results/real/`,
then:

```bash
~/projects/Claudius_Maximus/.venv/bin/python analysis/run_analysis.py
```

That reads both slice files and writes everything else, per slice (gsm8k
keeps unsuffixed names; math appends `_math`): `curve.csv`,
`overlap.csv`, `rl_only_problems.csv`, `recovery.csv` (budget sweep with
a `selector` column: oracle | sc), `figure_main.png` plus the three
panels as standalone paper figures (each with same-stem `.csv` + `.md`),
and once: `analysis_summary.txt`, `sources.json`, the `recompute.py`
shim, `RUN_COMPLETE`, and all REPRO_CONTRACT sidecars. Verify afterwards
with:

```bash
cd results/real && python3 recompute.py | diff - analysis_summary.txt
~/projects/Claudius_Maximus/.venv/bin/python \
    ~/projects/Claudius_Maximus/tools/verify/verify_run.py . --skip-network
```

(The full gate also wants `drafts/paper.md`; until the writeup exists the
paper-side checks fail or skip by design. The analysis-side checks are
what this layer guarantees.)

## How the eval worker must emit CSVs

The complete contract is `results/real/SCHEMA.md`; the short version:

1. One file per slice, same columns: `problem_id, arm, sample_idx, seed,
   eval_order, correct, n_tokens_out, answer`. Arms exactly `base`, `rl`,
   `elicit_fewshot`, `elicit_bon`. `answer` is REQUIRED (the normalized
   predicted answer, empty when unparseable) — majority votes bucket by
   this exact string.
2. `eval_order` is a 0-based emission index, unique and filled WITHIN
   each file. The analysis sorts on it and consumes problems in
   first-appearance order; that ordering is what makes the seeded
   bootstrap CIs byte-reproducible (REPRO_CONTRACT rule 5).
3. base and rl want 128 samples per problem; elicit_fewshot at least 1;
   elicit_bon exactly its best-of-N budget. Each arm covers the same
   problem_ids as the slice's eval slice file.
4. Write the samples sidecar at generation time with all seven fields
   (use `analysis.sidecar.write_sidecar()`); record decoding parameters
   per arm there.

## What gets computed (per slice)

| Module | Output | Method |
|---|---|---|
| passk.py | per-arm pass@k curves, k in {1,2,4,...,128}, + crossover | Chen et al. 2021 unbiased estimator; percentile bootstrap over problems, 2000 resamples, seed 42; crossover = smallest k where the base CI lower bound exceeds the rl point estimate |
| overlap.py | solved-set table, subset fraction, explicit rl-only list | solved = any correct sample within the arm's budget; subset fraction = share of rl-solved problems base also solves |
| recovery.py | matched-compute recovery sweep + headlines, BOTH selectors | recovered fraction = (success at budget B minus base pass@1) / (rl pass@1 minus base pass@1) on the problems common to all arms; selector oracle = unbiased pass@B (reachability ceiling), selector sc = majority vote over the first B samples (deployable; coincides with oracle at B=1); paired bootstrap, seed 43, one problem resample per replicate scores ALL headlines |
| summarize.py | `analysis_summary.txt` | single source of the summary text for BOTH run_analysis.py and recompute.py, so the gate's byte-diff passes by construction; per-slice sections, slice names in section headers |
| make_figure.py | four figures per slice | panels read the same computed results the CSVs hold; the recovery panel shows few-shot plus BOTH best-of-N selectors |

Estimator implementations are verified against hand-computed toy cases in
`tests/test_toy_cases.py` (pass@k closed forms, subset fractions, both
recovery semantics on the same data — including the case where oracle
says 1.0 and sc says 1/3). Do not edit the estimators without keeping
those green. MATH verifier normalization cases live in
`tests/test_math_verifier.py` (eval-runner side).

Rng consumption order (load-bearing for byte-reproducibility): one rng
per purpose, consumed slice-by-slice in io.SLICE_ORDER (gsm8k, math) —
curves rng arm-by-arm within each slice, then the recovery rng once per
slice. recompute.py replays the identical order.

Summary format note: metric lines in `analysis_summary.txt` are parsed by
the verify gate's generic parser and mapped to data files through
`sources.json` (slice-specific globs first — every math label carries
"(math)" from its section name). Label conventions (no `@` in labels,
counts as plain integers, floats as X.XXXX, no `= <float>` shapes in
free text) are documented in `summarize.py`; change the format only with
the parser in mind.

## Self-test

```bash
~/projects/Claudius_Maximus/.venv/bin/python tests/run_self_test.py
```

Generates a two-slice synthetic dataset under `tests/out/mockproj/`
(gsm8k slice plants a base-over-rl crossover; math slice plants none;
answers planted with collisions and ~5% unparseable so majority votes
have real structure), runs the full chain on it, byte-diffs recompute.py,
builds a mock paper referencing all eight figures, runs the real verify
gate, and finally recomputes the overlap numbers AND the sc recovery
headline independently with the plain csv module against the planted
ground truth. Synthetic outputs stay under `tests/out/`, never under
`results/real/`.

## For the writer phase

The gate's figures check wants figures referenced from `drafts/paper.md`,
each on disk with same-stem `.csv` and `.md` files: the per-slice
`figure_main`, `figure_passk`, `figure_overlap`, `figure_recovery`
(unsuffixed and `_math`) satisfy it out of the box. Reference them by
filename (they resolve from `results/real/`). Every number quoted in the
paper must appear in `analysis_summary.txt` at the paper's printed
precision (metric_consistency check) — note the summary now carries two
recovery labels per slice (`recovered_fraction` = oracle ceiling,
`sc_recovered_fraction` = deployable selector); quote the sc number as
the headline and label the oracle number as the ceiling, never the
reverse. `citations.bib` already exists at the project root
(`project.yaml` points `references_bib` there).
