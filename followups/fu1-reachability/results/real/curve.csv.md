# curve.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/fu1_analysis.py
Command: cd followups/fu1-reachability/results/real && python3 recompute.py
Git-Commit: cb34a89b6c972109bd738c566c3858e920883a8f
Seeds: 42 (np.random.default_rng for the problem bootstrap, consumed group-by-group in the order target, positive_control, negative_control; per-sample generation seeds live in the 'seed' column of samples_fu1.csv)
Source-Data: samples_fu1.csv (per-example high-k BASE-arm rows; schema in SCHEMA_fu1.md) and parent_overlap_fu1.csv (parent run k=64 base/rl correct counts) in this directory
Analysis-Command: cd <this dir> && python3 recompute.py | diff - analysis_summary.txt   (empty diff = reproduced)
Description: identical to passk_by_group.csv; named curve.csv for the verify-gate REQUIRED_ARTIFACTS contract
Columns:
- group
- k
- pass_at_k
- ci_lo
- ci_hi
- n_problems
