# overlap_fu1.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/fu1_analysis.py
Command: cd followups/fu1-reachability/results/real && python3 recompute.py
Git-Commit: cb34a89b6c972109bd738c566c3858e920883a8f
Seeds: 42 (np.random.default_rng for the problem bootstrap, consumed group-by-group in the order target, positive_control, negative_control; per-sample generation seeds live in the 'seed' column of samples_fu1.csv)
Source-Data: samples_fu1.csv (per-example high-k BASE-arm rows; schema in SCHEMA_fu1.md) and parent_overlap_fu1.csv (parent run k=64 base/rl correct counts) in this directory
Analysis-Command: cd <this dir> && python3 recompute.py | diff - analysis_summary.txt   (empty diff = reproduced)
Description: base-vs-RL solved-set overlap: parent k=64 rl/base vs the new high-k base
Columns:
- problem_id
- control_group
- parent_c_base
- parent_c_rl
- c_base_hi: new high-k base correct
- n_base_hi: new high-k base samples
- base_solved_hi: 1 if c_base_hi>0
- rl_solved_k64: 1 if parent_c_rl>0
