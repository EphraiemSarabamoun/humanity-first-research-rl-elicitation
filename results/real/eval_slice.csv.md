# eval_slice.csv — held-out eval slice for run rl-elicitation-20260610

Generated-By: src/make_eval_slice.py (Command: python3 src/make_eval_slice.py --out results/eval_slice.csv --n 200 --seed 42
Git-Commit: 88ba769
Seeds: 42 (slice-selection shuffle of the GSM8K test split; the only RNG involved)
Source-Data: HuggingFace dataset openai/gsm8k, config "main", split "test" (1319 problems); slice = first 200 after a seed-42 shuffle. Training pool is the GSM8K TRAIN split, so this slice is held out by construction.
Analysis-Command: none yet — this file DEFINES the held-out eval slice; the eval suite (dispatched separately) consumes it and its pass@k outputs will reference these problem_ids.
Columns:
- problem_id: "test-<i>" where <i> is the row index in the original GSM8K test split (unitless)
- eval_order: position of the problem within this slice, 0..199 (consumption order for the eval suite)
- question: the GSM8K problem text (string)
- gold_answer: normalized exact-match target (string; commas/dollar signs stripped, integers rendered without a decimal point — see task_math.norm_number)
