# matched_budget_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 44 (paired-differences bootstrap, np.random.default_rng, one stream consumed slice-by-slice gsm8k then math; within a slice the pass-at-1 gain CI first, then the top-k gap CI, then these matched-budget diffs in ascending budget order; differences are defined everywhere so NO replicate is dropped); per-sample generation seeds in the samples file
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- budget: samples per problem given to BOTH arms (count)
- rl_maj: fraction of common problems where the rl arm's prefix-majority-voted answer is correct (probability, 0-1); vote rules identical to eval/selector.py, budget 1 = the single first sample
- base_maj: same quantity for the base arm (probability, 0-1)
- rl_minus_base: paired per-problem difference of the two (dimensionless)
- ci_lo: 2.5th percentile of the 2000-resample paired problem bootstrap (dimensionless)
- ci_hi: 97.5th percentile, same bootstrap (dimensionless)
- n_problems: problems common to all four arms (count)

The gate-checked equal-budget companion to the budget-asymmetric recovery CSV; supersedes the advisory selector_recovery CSVs for base/rl comparisons.
