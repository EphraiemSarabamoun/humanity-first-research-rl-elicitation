# passk_by_group.csv — sidecar (REPRO_CONTRACT)

Generated-By: analysis/fu1_analysis.py
Command: cd followups/fu1-reachability/results/real && python3 recompute.py
Git-Commit: cb34a89b6c972109bd738c566c3858e920883a8f
Seeds: 42 (np.random.default_rng for the problem bootstrap, consumed group-by-group in the order target, positive_control, negative_control; per-sample generation seeds live in the 'seed' column of samples_fu1.csv)
Source-Data: samples_fu1.csv (per-example high-k BASE-arm rows; schema in SCHEMA_fu1.md) and parent_overlap_fu1.csv (parent run k=64 base/rl correct counts) in this directory
Analysis-Command: cd <this dir> && python3 recompute.py | diff - analysis_summary.txt   (empty diff = reproduced)
Description: group pass@k curve (Chen et al. unbiased estimator, problem bootstrap 95% CI)
Columns:
- group: target|positive_control|negative_control
- k: samples-per-problem budget (1..1024)
- pass_at_k: mean over group problems of unbiased pass@k
- ci_lo/ci_hi: 2.5/97.5 pct of the 2000-problem bootstrap
- n_problems: group problems with >= k samples
