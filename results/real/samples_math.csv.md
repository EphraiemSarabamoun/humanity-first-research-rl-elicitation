# samples_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: eval/eval_runner.py
Command: python3 eval/eval_runner.py all --slice math --rl-checkpoint /home/ephra/rl-elicitation/runs/real/checkpoint-final
Git-Commit: 5781d4561f112780cb4e5347ad5cfa893a3bb626
Seeds: base_seed 1000; per-BATCH generation seed = crc32(base_seed|math|arm|sample_idx|batch_idx) recorded in every row of the batch (batch-seed convention per SCHEMA.md); torch.manual_seed(seed) before each batched generate call
Source-Data: model Qwen/Qwen2.5-1.5B-Instruct; rl arm = base + LoRA adapter /home/ephra/rl-elicitation/runs/real/checkpoint-final (merged); problems from eval_slice_math150.csv (slice 'math', task math_boxed, held out from training); few-shot exemplars from eval/fewshot_exemplars_math.json (train pool only); decoding T=0.6 top_p=0.95 max_new_tokens=1024 for all arms (Yue et al. 2504.13837 convention); backend hf; samples per problem: base=64, rl=64, elicit_fewshot=8, elicit_bon=16
Analysis-Command: cd <this dir> && python3 recompute.py | diff - analysis_summary.txt
Columns:
- problem_id: matches eval_slice_math150.csv problem_id (string)
- arm: base | rl | elicit_fewshot | elicit_bon
- sample_idx: 0-based sample index within (problem, arm)
- seed: the per-batch generation seed this row was sampled under
- eval_order: 0-based row index in merge order, unique WITHIN this file (part files concatenated base, rl, elicit_fewshot, elicit_bon, each in generation sequence); filled on every row
- correct: 1 if the task verifier accepts the extracted answer (gsm8k: exact match on the normalized final number; math_boxed: Hendrycks-normalized boxed-answer equivalence), else 0 (eval/task_math.py / eval/task_math_boxed.py)
- n_tokens_out: completion tokens generated for this sample
- answer: the normalized predicted answer (empty when unparseable); REQUIRED by the majority-vote selector scoring in analysis/recovery.py and eval/selector.py
