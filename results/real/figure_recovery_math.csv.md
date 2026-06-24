# figure_recovery_math.png / figure_recovery_math.csv — figure + plotted data (plots ship with CSV + description)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 42 (curves) and 43 (recovery), as in the panel sources; none for the overlap counts
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- arm: elicit_fewshot | elicit_bon (headline budgets only)
- selector: oracle (reachability ceiling) | sc (self-consistency majority vote, deployable); both best-of-N semantics shown
- budget: samples-per-problem inference budget
- recovered_fraction: (success - base pass@1) / (rl pass@1 - base pass@1), bar height; can exceed 1 or go negative
- ci_lo / ci_hi: paired problem-bootstrap 95% CI (error bars)

Regenerate figures: python analysis/make_figure.py --data-dir <data-dir>. The plotted values derive from the slice's curve/overlap/recovery CSVs in this directory.
