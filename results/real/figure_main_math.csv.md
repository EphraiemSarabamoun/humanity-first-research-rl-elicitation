# figure_main_math.png / figure_main_math.csv — figure + plotted data (plots ship with CSV + description)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 42 (curves) and 43 (recovery), as in the panel sources; none for the overlap counts
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- panel passk: pass@k vs k (log2 x-axis), one line per arm with 95% bootstrap CI bands; dotted vertical line marks the crossover k if detected (column x = k, y = pass@k, lo/hi = CI)
- panel overlap: problem counts by solved-set category for base vs rl (y = count)
- panel recovery: fraction of the rl pass@1 gain recovered at the headline budgets, series = arm:selector with both best-of-N selector semantics shown (x = budget, y = fraction, lo/hi = paired-bootstrap CI), dashed line = full recovery

Regenerate figures: python analysis/make_figure.py --data-dir <data-dir>. The plotted values derive from the slice's curve/overlap/recovery CSVs in this directory.
