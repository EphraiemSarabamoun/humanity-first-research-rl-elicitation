# eval_slice_math.csv — sidecar (REPRO_CONTRACT)

Generated-By: eval/make_eval_slice_math.py
Command: python eval/make_eval_slice_math.py
Git-Commit: d281a8f281fb118c907f897ad85b3724c8066f02
Seeds: 42 (one random.Random: per-level shuffles for the stratified pick, then the final order shuffle; the only RNG involved)
Source-Data: HuggingFaceH4/MATH-500 test split (500 problems, levels 1-5); stratified selection L1=40, L2=40, L3=40, L4=40, L5=40 (120/200 = 60% from levels 3-5); training never touches MATH, so the whole slice is held out by construction
Analysis-Command: consumed by eval/eval_runner.py (math slice); gold_answer is the RAW MATH-500 answer string, normalized at load time via eval/task_math_boxed.strip_string (see this generator's docstring for why raw)
Columns:
- problem_id: math500-<i>, i = row index in the MATH-500 test split (string)
- eval_order: position within this slice, 0..N-1 (consumption order for the eval runner; deliberately shuffled so it does not correlate with difficulty)
- question: the problem statement (string, LaTeX)
- gold_answer: RAW MATH-500 answer string (LaTeX; normalize with eval/task_math_boxed.strip_string before comparison)
- level: MATH difficulty level 1-5 (int; 5 hardest)
- subject: MATH subject area (string)
- source_dataset: always HuggingFaceH4/MATH-500 (distinguishes this slice from the GSM8K slice in any merged view)
- source_id: the MATH-500 unique_id (string, e.g. test/algebra/123.json)
