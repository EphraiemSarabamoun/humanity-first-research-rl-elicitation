# RUN.md — rl-elicitation-20260610 GRPO training run

Run for the question "How does RL affect models? Can all the changes be represented as elicitation?" (intake/payload.json, approved 2026-06-10). This file records the training leg; the eval suite (pass@k crossover, solved-set subset structure, matched-compute elicitation recovery) is dispatched separately.

## Where everything is

| Thing | Location |
|---|---|
| Training code | (git repo, local-only) |
| Harness commit | `88ba769` ("rl-elicitation: GSM8K GRPO harness adapted from rl-cot-faithfulness") |
| Parent harness | (proven GRPO+LoRA stack, untouched) |
| Checkpoints | (`checkpoint-0` = pre-RL anchor, `checkpoint-100..1900` every 100 steps, `checkpoint-final`) |
| Training log | |
| tmux session | `run-rl-elic-grpo` on the GPU host |
| Held-out eval slice | (+ `.csv.md` sidecar, written at generation time) |
| Smoke run | + `runs/smoke-math.log` (12 steps, PASS) |

## Model, task, split

Model: **Qwen/Qwen2.5-1.5B-Instruct** (HF-cached on the GPU host). Per the design, 1.5B was preferred over 3B and the smoke test showed it trains cleanly, so no escalation was needed.

Task: **GSM8K** (`openai/gsm8k`, config "main"), exact-match verifiable numeric answers. Reward is outcome-only: 1.0 exact match on the normalized final number, 0.1 parseable-but-wrong, 0.0 unparseable (same shaping as the parent harness).

Split: training pool = the full GSM8K **train** split (7,473 problems, seed-42 shuffled). Held-out eval slice = **200 problems from the GSM8K test split** (seed-42 selection from the 1,319-problem test split), held out by construction since training never touches the test split. Slice definition + sidecar in `results/real/eval_slice.csv(.md)`.

## Exact command (launched 2026-06-10 14:12:20 PDT, the GPU host)

```bash
cd ~/rl-elicitation && tmux new-session -d -s run-rl-elic-grpo \
  "python3 src/train_grpo_math.py --max-steps 1900 --save-steps 100 \
   --num-generations 8 --per-device-batch 8 --grad-accum 4 --lr 1e-5 \
   --beta 0.04 --temperature 1.0 --max-completion-length 640 \
   --output-dir runs/real --seed 42 2>&1 | tee runs/real.log"
```

Seeds: 42 everywhere (training shuffle + GRPOConfig seed; eval slice selection also 42). Stack: system python3 with trl 1.5.1, transformers 4.57.6, peft 0.19.1, datasets 3.6.0, torch 2.12.0+cu130 on the RTX 5090 (the 3060 is off the bus; single-GPU run).

Config rationale: LoRA r16/alpha32 on all attention+MLP projections, bf16, gradient checkpointing, HF generate (no vLLM on Blackwell) — all carried over from the parent harness's validated smoke. `beta=0.04` adds a KL anchor to the base policy (the parent harness used 0 for its 20-step smoke; for a ~1,900-step run the anchor prevents distribution collapse, and staying near the base distribution is exactly the regime the elicitation hypothesis is about). `max_completion_length=640` for step-by-step arithmetic (observed completions ~200-320 tokens, clipped ratio ~0).

## Sizing

Smoke (12 steps, n_train=256, same batch geometry): mean 15.2 s/step, 23.2/32.6 GB VRAM, GPU ~89%. At 32 completions/step (8 per-device × 4 grad-accum) and num_generations=8, each step visits 4 unique prompts, so 1,900 steps ≈ 7,600 prompt visits ≈ **1.0 epoch over the full train split**. Wall-clock estimate **8.0-8.5 h** (15.2-16 s/step × 1,900), inside the 8-10 GPU-hour training target and leaving the eval suite its 5-7 h under the 24 GPU-hour ceiling. ETA ≈ **22:15-22:45 PDT 2026-06-10**.

## Smoke result (gate for the real launch)

12/12 steps, no errors, no OOM. Exact-match reward live and non-degenerate (per-step means 0.55-0.94; `frac_reward_zero_std` 0.25-0.75, so roughly half the GRPO groups carry gradient). KL ~3e-4, grad norms 0.06-0.14, completions terminate naturally.

**Watch-item:** base Qwen2.5-1.5B-Instruct is already ~0.75 on GSM8K train at temperature 1.0 single-sample, so the maximum possible RL lift is ~25 points and many GRPO groups are all-correct (no gradient). Signal exists but is thinner than at the ~0.5 difficulty sweet spot. The ≥5-point pass@1 lift kill criterion (intake) is the arbiter; if the lift comes in under it, the fallback is a harder math mix (MATH subset / harder GSM8K-style set), which would be a new run under the same harness.

## Health at launch + 21 min (confirmed 14:34 PDT)

82 steps logged at mean 15.0 s/step (median 13.6). Reward trending up: first-half mean 0.748 → second-half 0.768. KL rising gently to ~0.001 (policy moving, anchor holding). GPU 90% util, 24.0/32.6 GB, 347 W, 65 °C. `checkpoint-0` (pre-RL anchor) written; periodic `checkpoint-100` confirmed written (adapter safetensors present) at 14:39 PDT. tmux session alive, training detached from any SSH session. Remaining ETA at the check: 7.6 h → completion ≈ 22:15 PDT.

## Training completed (~22:15 PDT 2026-06-10; verified 2026-06-11 08:20 PDT)

All 1,900 steps ran; `[train] done` in runs/real.log, tmux session exited, GPU released. Wall-clock 28,910 s = 8.03 h (sizing estimate was 8.0-8.5 h). 21 checkpoints on disk (checkpoint-0 pre-RL anchor, checkpoint-100 through checkpoint-1900, checkpoint-final). Train-time single-sample reward (temperature 1.0, exact-match): first-50-step mean 0.7549 to last-50-step mean 0.8147, best 50-step window 0.8688 around steps 1594-1643. KL to base stayed small throughout (last-50 mean 0.0043, max 0.0082): the policy stayed near the base distribution, which is the regime the elicitation hypothesis targets. No errors or truncation warnings in the log (clipped completion ratio ~0; mean completion ~270 tokens at the end). Note for the eval read: the ~6-point train-reward lift is at temperature 1.0 on training prompts; held-out pass@1 at the eval decoding convention (T=0.6) is what the kill criterion (>= 5 points) reads against.

## Eval grid launched (2026-06-11 08:26 PDT, tmux run-rl-elic-eval on the GPU host)

Pre-flight: sanity-check PASS (checkpoint-0 vs base: 20/20 identical greedy completions, 16/20 correct both — adapter path verified on GPU). Suite staged to at commit 5781d45.

Measured throughput at the real operating point (batch 64; the README's --limit 8 smoke under-batches the GPU and reads ~3-5x low — corrected here): GSM8K rl arm ~1,500-1,635 tok/s, mean completion ~247 tokens; MATH base arm ~909 tok/s, mean completion ~565 tokens (longer sequences cost both more tokens AND fewer tok/s). Applying the DESIGN.md trim ladder with per-slice rates: tier 0 ~12.4 h, tier 1 ~11.1 h, tier 2 ~8.6 h, tier 3 ~5.3 h. **Tier 3 chosen** (first fit under the ~6 GPU-hour budget): GSM8K base/rl k=64; MATH first 150 eval_order rows (level mix 36/30/28/28/28 = 56% from levels 3-5, above the ~30% floor) and base/rl k=64. Trims applied to the STAGED config on the GPU host (results/real/eval_slice_math150.csv + k edits, commented "tier-3 trim 2026-06-11"); the canonical 200-problem eval_slice_math.csv on the workstation is untouched. Arithmetic: GSM8K 200x152x247 = 7.5M tok / 1,500 = 1.4 h; MATH 150x152x565 = 12.9M tok / 909 = 3.9 h.

Sequence (eval/README.md): `all --slice gsm8k` then `all --slice math`, serial in one tmux, log at ETA ~14:00 PDT 2026-06-11.

## Deviations from the design

1. `beta=0.04` (KL anchor) instead of the parent harness's smoke default `beta=0` — deliberate, reasons above.
2. Base-model GSM8K competence (~0.75 at temp 1.0) is higher than the ideal ~0.5 difficulty band — accepted, GSM8K is the design-named task; flagged as a watch-item for the ≥5-point kill criterion.
3. Nothing else: model, dataset, split sizes, checkpoint cadence, and budget are as specified in the dispatch.
