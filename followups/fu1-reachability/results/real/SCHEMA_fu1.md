# Frozen schema — rl-elicitation-fu1 per-example data

## samples_fu1.csv

One row per (problem, base sample). The single per-example source from which
every summary number and figure is recomputed (REPRO_CONTRACT).

| column | type | meaning |
|---|---|---|
| problem_id | str | MATH-500 problem id, matches eval_slice_fu1.csv |
| arm | str | always `base` (this run re-samples only the base model) |
| sample_idx | int | 0-based sample index within (problem, arm), 0..k-1 |
| seed | int | per-micro-batch generation seed, crc32(base_seed\|fu1\|base\|problem_id\|micro_batch_idx), recorded on every row of the micro-batch; torch.manual_seed(seed) before the batched generate |
| eval_order | int | 0-based global generation-order index, unique within the file |
| correct | int | 1 if the boxed answer is Hendrycks-equivalent to gold (eval/task_math_boxed.py verify path, identical to the parent eval), else 0 |
| n_tokens_out | int | completion tokens generated for this sample |
| answer | str | normalized predicted boxed answer (empty when no parseable \boxed{}) |

Decoding (read from eval/config.yaml, identical to the parent MATH eval): model
Qwen/Qwen2.5-1.5B-Instruct, temperature 0.6, top_p 0.95, max_new_tokens 1024,
the system+user chat template with no few-shot, the Yue et al. 2504.13837 pass@k
convention. k = 1024 samples per problem.

## parent_overlap_fu1.csv

The parent run's k=64 base/rl solve counts for the same 39 problems, the
apples-to-apples reference for the base-vs-RL overlap. Derived from the parent
run's overlap_math.csv (a deterministic aggregation of its samples_math.csv).

| column | type | meaning |
|---|---|---|
| problem_id | str | MATH-500 problem id |
| control_group | str | target \| positive_control \| negative_control |
| parent_c_base | int | correct base samples out of 64 in the parent run |
| parent_c_rl | int | correct rl samples out of 64 in the parent run |
