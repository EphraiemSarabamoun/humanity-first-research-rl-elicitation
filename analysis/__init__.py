"""Analysis layer for run rl-elicitation-20260610.

Frozen input schema: results/real/SCHEMA.md. One command runs everything:

    ~/projects/Claudius_Maximus/.venv/bin/python analysis/run_analysis.py

Modules: io (load/validate), passk (unbiased pass@k + bootstrap + crossover),
overlap (solved-set structure), recovery (matched-compute elicitation),
summarize (compute_all + the exact analysis_summary.txt text), make_figure,
sidecar (REPRO_CONTRACT sidecars), run_analysis (orchestrator).
"""
