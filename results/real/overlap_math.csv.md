# overlap_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/run_analysis.py
Command: python analysis/run_analysis.py
Git-Commit: a71e7e5c37a289afdc7e225afb12675914db543d
Seeds: none (deterministic aggregation of the samples file; sampling seeds live there)
Source-Data: samples_math.csv in this directory (per-example eval rows for the math slice, frozen schema in SCHEMA.md)
Analysis-Command: cd <data-dir> && python3 recompute.py | diff - analysis_summary.txt   (recomputes every summary number from the samples file(s) alone; empty diff = reproduced)
Columns:
- problem_id: matches the math eval slice problem_id (string)
- n_base: samples drawn for this problem in arm base (count)
- c_base: correct samples among them (count)
- solved_base: 1 if c_base > 0 else 0 (solved at some k within available samples)
- n_rl: samples drawn for this problem in arm rl (count)
- c_rl: correct samples among them (count)
- solved_rl: 1 if c_rl > 0 else 0 (solved at some k within available samples)
- n_elicit_fewshot: samples drawn for this problem in arm elicit_fewshot (count)
- c_elicit_fewshot: correct samples among them (count)
- solved_elicit_fewshot: 1 if c_elicit_fewshot > 0 else 0 (solved at some k within available samples)
- n_elicit_bon: samples drawn for this problem in arm elicit_bon (count)
- c_elicit_bon: correct samples among them (count)
- solved_elicit_bon: 1 if c_elicit_bon > 0 else 0 (solved at some k within available samples)
