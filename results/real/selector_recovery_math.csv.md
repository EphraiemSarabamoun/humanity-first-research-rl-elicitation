# selector_recovery_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: eval/selector.py
Command: python eval/selector.py
Git-Commit: d107b9e6ed6df85f3bdf8e67bff48762d8f7528c
Seeds: none (deterministic prefix-subset majority vote over the samples_math.csv answers; sampling seeds live there)
Source-Data: samples_math.csv `answer` + `correct` columns (slice 'math'), problems common to all four arms; the vote winner's correctness is its own rows' correct bit, so no gold lookup is involved
Analysis-Command: python3 eval/selector.py --data-dir <this dir> (deterministic; rerun reproduces this file byte-identically)
Columns:
- arm: base | rl | elicit_fewshot | elicit_bon
- budget: number of samples voted over (prefix of sample_idx order; deterministic)
- maj_at_budget: fraction of common problems where the majority-voted answer is correct (0-1)
- sc_recovered_fraction: (maj_at_budget - base pass@1) / (rl pass@1 - base pass@1); empty if the gain is non-positive
- n_problems: problems common to all four arms

Two-sided companion to the gate-checked sc numbers in the analysis recovery CSVs (see eval/DESIGN.md RESOLVED).
