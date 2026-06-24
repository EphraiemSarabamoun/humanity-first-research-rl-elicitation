# recovery_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 43 (paired recovery bootstrap, np.random.default_rng, one stream consumed slice-by-slice gsm8k then math; one problem resample per replicate scores ALL headline rows, so oracle and sc CIs are paired; replicates with non-positive resampled gain dropped, see analysis/recovery.py); per-sample generation seeds in the samples file
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- arm: base | rl | elicit_fewshot | elicit_bon
- budget: samples-per-problem inference budget (count)
- selector: oracle (success = unbiased pass@budget, ground-truth verifier selection, the reachability ceiling) | sc (self-consistency majority vote over the first `budget` samples in sample_idx order, non-oracle, deployable; at budget 1 the two coincide by definition)
- success_rate: mean over common problems of success under `selector` (probability, 0-1)
- recovered_fraction: (success_rate - base pass@1) / (rl pass@1 - base pass@1); empty for the base and rl reference rows (dimensionless, can exceed 1 or go negative)
- ci_lo: 2.5th percentile of the paired problem bootstrap, headline rows only (dimensionless)
- ci_hi: 97.5th percentile, same bootstrap, headline rows only
- headline: 1 for the budgets quoted in analysis_summary.txt (few-shot at budget 1, best-of-N at its largest budget, one row per selector)
- n_problems: problems common to all four arms (count)
