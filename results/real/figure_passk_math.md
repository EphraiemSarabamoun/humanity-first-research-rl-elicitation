# figure_passk_math.png / figure_passk_math.csv — figure + plotted data (plots ship with CSV + description)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: 42 (curves) and 43 (recovery), as in the panel sources; none for the overlap counts
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- arm: base | rl | elicit_fewshot | elicit_bon
- k: samples-per-problem budget (log2 x-axis in the figure)
- pass_at_k: mean unbiased pass@k over problems (y-axis, 0-1)
- ci_lo / ci_hi: 95% problem-bootstrap CI band

Regenerate figures: python analysis/make_figure.py --data-dir <data-dir>. The plotted values derive from the slice's curve/overlap/recovery CSVs in this directory.
