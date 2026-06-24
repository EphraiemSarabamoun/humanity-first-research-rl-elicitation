# samples_fu1.csv — sidecar (REPRO_CONTRACT)

Generated-By: eval/sample_base_highk.py
Command: python3 eval/sample_base_highk.py --k 1024 --micro-batch <mb> --out results/fu1/samples_fu1_base.part.csv
Git-Commit: cb34a89b6c972109bd738c566c3858e920883a8f
Seeds: base_seed 1000; per-MICRO-BATCH generation seed = crc32(base_seed|fu1|base|problem_id|micro_batch_idx) recorded on every row of the micro-batch; torch.manual_seed(seed) before each batched generate (same mechanism as the parent eval_runner; only the batch shape differs, batching i.i.d. samples of one problem to saturate the GPU)
Source-Data: model Qwen/Qwen2.5-1.5B-Instruct (base, no adapter); problems from results/fu1/eval_slice_fu1.csv (6 RL-only targets + 20 positive + 13 negative controls, all from the parent's held-out MATH-500 slice); decoding T=0.6 top_p=0.95 max_new_tokens=1024 for all samples (Yue et al. 2504.13837 convention); task math_boxed (eval/task_math_boxed.py, same extractor/verifier as the parent); backend transformers+bf16 on one consumer GPU; k=1024 base samples per problem
Analysis-Command: cd <this dir> && python3 recompute.py | diff - analysis_summary.txt   (empty diff = reproduced)
Columns:
- problem_id: matches eval_slice_fu1.csv problem_id (string)
- arm: always base
- sample_idx: 0-based sample index within (problem, arm), 0..1023
- seed: per-micro-batch generation seed for this row
- eval_order: 0-based global generation-order index, unique in this file
- correct: 1 if the boxed answer is Hendrycks-equivalent to gold, else 0
- n_tokens_out: completion tokens generated for this sample
- answer: normalized predicted boxed answer (empty when unparseable)
