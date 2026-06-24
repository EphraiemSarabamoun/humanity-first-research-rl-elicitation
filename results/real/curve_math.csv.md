# curve_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 42 (curve bootstrap, np.random.default_rng, one stream consumed slice-by-slice in the order gsm8k, math, arm-by-arm within each slice in the order base, rl, elicit_fewshot, elicit_bon); per-sample generation seeds live in the samples file's 'seed' column
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- arm: base | rl | elicit_fewshot | elicit_bon
- k: samples-per-problem budget, powers of two up to 128 (unitless)
- pass_at_k: mean over problems of the unbiased Chen et al. 2021 per-problem pass@k estimate (probability, 0-1)
- ci_lo: 2.5th percentile of the 2000-resample problem bootstrap (probability, 0-1)
- ci_hi: 97.5th percentile, same bootstrap (probability, 0-1)
- n_problems: problems with at least k samples in this arm (count)
