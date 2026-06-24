# rl_only_problems_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: none (deterministic subset of the overlap table)
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- problem_id: a problem rl solves that base never solves within its samples (the contrapositive list for the subset test)
- n_rl: rl samples for this problem (count)
- c_rl: correct rl samples, > 0 by construction (count)
- n_base: base samples for this problem (count)
- c_base: correct base samples, 0 by construction (count)

Header-only when the rl-solved set is fully contained in the base-solved set.
