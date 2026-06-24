# figure_overlap_math.png / figure_overlap_math.csv — figure + plotted data (plots ship with CSV + description)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 42 (curves) and 43 (recovery), as in the panel sources; none for the overlap counts
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- category: both | base_only | rl_only | neither (solved-set structure of base vs rl within available samples)
- n_problems: problems in the category (bar height)

Regenerate figures: python analysis/make_figure.py --data-dir <data-dir>. The plotted values derive from the slice's curve/overlap/recovery CSVs in this directory.
