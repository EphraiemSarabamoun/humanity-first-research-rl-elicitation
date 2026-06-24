# per_problem_solve.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/fu1_analysis.py
Command: cd followups/fu1-reachability/results/real && python3 recompute.py
Git-Commit: cb34a89b6c972109bd738c566c3858e920883a8f
Seeds: 42 (np.random.default_rng for the problem bootstrap, consumed group-by-group in the order target, positive_control, negative_control; per-sample generation seeds live in the 'seed' column of samples_fu1.csv)
Source-Data: samples_fu1.csv (per-example high-k BASE-arm rows; schema in SCHEMA_fu1.md) and parent_overlap_fu1.csv (parent run k=64 base/rl correct counts) in this directory
Analysis-Command: cd <this dir> && python3 recompute.py | diff - analysis_summary.txt   (empty diff = reproduced)
Description: per-problem high-k base solve facts joined to parent k=64
Columns:
- problem_id
- control_group
- parent_c_base: correct base /64 in parent run
- parent_c_rl: correct rl /64 in parent run
- n_base_hi: high-k base samples drawn
- c_base_hi: correct among them
- solve_rate_hi: c_base_hi/n_base_hi
- pass_at_64/512/1024: unbiased pass@k from the high-k draws
- first_solve_k: smallest grid k whose budget includes the first base success (blank if never solved)
