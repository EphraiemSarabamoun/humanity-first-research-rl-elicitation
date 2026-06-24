# eval_slice_fu1.csv — sidecar (REPRO_CONTRACT)

Generated-By: eval/make_fu1_slice.py
Command: python3 eval/make_fu1_slice.py
Git-Commit: cb34a89b6c972109bd738c566c3858e920883a8f
Seeds: none (fully deterministic; ties broken by problem_id, no RNG)
Source-Data: results/real/overlap_math.csv (parent run k=64 solve labels) and results/real/eval_slice_math150.csv (the parent's 150-problem held-out MATH-500 slice; held out from GRPO training by construction since training never touches MATH). All 39 problems are a subset of the parent slice, so the parent's base/rl k=64 solve labels apply to the same exact problems.
Analysis-Command: consumed by eval/sample_base_highk.py (base arm, high k) and analysis/analyze_fu1.py
Selection:
- target (6): the parent's rl_only set (c_base==0 at k=64, c_rl>0 at k=64). The problems the RL model solved that the base never hit in 64 draws.
- positive_control (20): base solved at k=64 (c_base>0), stratified by c_base band (10 from 1-4, 5 from 5-20, 3 from 21-50, 2 from 51-64; rarest-first within band, tie by problem_id). The rare band is the closest comparison class to the targets and the apparatus check: if high-k sampling finds MORE solves here, the apparatus can surface rare-but-reachable answers.
- negative_control (13): base AND rl both missed at k=64 (c_base==0 & c_rl==0). This is the COMPLETE population of such problems in the parent's 150-slice (only 13 exist; the design target of ~20 is capped by availability). Tests whether problems neither arm reached at k=64 are reachable by the base at higher budget.
Columns:
- problem_id: matches the parent MATH slice problem_id (string)
- fu1_order: 0-based row index in this file (targets, then positive_control, then negative_control)
- control_group: target | positive_control | negative_control
- parent_c_base: correct base samples out of 64 in the parent run (int)
- parent_c_rl: correct rl samples out of 64 in the parent run (int)
- question: MATH-500 problem statement (LaTeX)
- gold_answer: RAW MATH-500 answer string; normalize with eval/task_math_boxed.strip_string before comparison
- level, subject, source_dataset, source_id: carried from the parent slice
