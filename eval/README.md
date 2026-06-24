# Eval suite — how to run it tonight (both slices)

Everything below assumes GRPO training has finished and RUN.md names the
final checkpoint (expected: `~/rl-elicitation/runs/real/checkpoint-final`
on the GPU host; training ETA ~22:15 PDT). Design rationale in DESIGN.md;
schema contract in results/real/SCHEMA.md. Do not start while training
still holds the GPU (`tmux has-session -t run-rl-elic-grpo` must fail, or
its log must show "[train] done").

Two slices run tonight: `gsm8k` (primary, training-distribution) and
`math` (harder, out-of-distribution; see DESIGN.md "The MATH slice").
Both merge into results/real/ — samples.csv and samples_math.csv — and
analyze into ONE gate-checked summary.

## 0. Plumbing check (any machine, no GPU, ~2 min)

```bash
~/projects/Claudius_Maximus/.venv/bin/python tests/run_eval_plumbing_test.py
~/projects/Claudius_Maximus/.venv/bin/python tests/run_self_test.py
```

Both must end in PASS before anything ships to the GPU host.

## 1. Stage the suite on the GPU host (from this machine)

```bash
cd ~/projects/rl-elicitation
rsync -a --exclude tests/out --exclude .git/objects/pack \
    ./ <gpu-host>

(The full project goes over, .git included, so generation sidecars record
the real commit. Qwen2.5-1.5B and GSM8K are already in the host's HF
cache from training; MATH-500 and the MATH train pool download on first
use, a few MB.)

## 2. Sanity check + smoke on the GPU host (~5 min, decides the grid)

```bash
ssh <gpu-host>
cd ~/rl-elic-eval

# (a) checkpoint-0 == base within noise (PASS >= 18/20 identical greedy
#     completions; catches a wrong/corrupt adapter path before any burn)
python3 eval/eval_runner.py sanity-check --slice gsm8k \
    --rl-checkpoint ~/rl-elicitation/runs/real/checkpoint-final

# (b) throughput smoke at the REAL operating point: --limit must equal
#     the batch size (64) or the GPU under-batches and tok/s reads 3-5x
#     low (measured 2026-06-11: limit 8 gave ~420 tok/s where limit 64
#     gave ~1,500 on the same arm)
python3 eval/eval_runner.py generate --arm rl --slice gsm8k \
    --limit 64 --k 2 \
    --rl-checkpoint ~/rl-elicitation/runs/real/checkpoint-final \
    --out-dir /tmp/eval-smoke
python3 eval/eval_runner.py generate --arm base --slice math \
    --limit 64 --k 1 --out-dir /tmp/eval-smoke-math
```

Read the printed tok/s (and the math smoke's mean completion length —
the sizing's softest assumption). Pick the trim tier from the ladder in
DESIGN.md "Sizing":

| measured tok/s | action |
|---|---|
| >= 2230 | full grid, both slices (tier 0) |
| >= 1920 | GSM8K base/rl k -> 64 (tier 1) |
| >= 1530 | tier 1 + MATH slice -> first 150 eval_order rows (tier 2) |
| >= 1210 | tier 2 + MATH base/rl k -> 64 (tier 3) |
| below   | run MATH first, GSM8K at tier-1; escalate to the manager |

Trim by editing the slice's `arms` k values in eval/config.yaml on the
GPU host (and slicing eval_slice_math.csv for tier 2); note the tier in
RUN.md. This is also the adapter path's first GPU exercise; if it fails,
nothing has been written to results.

## 3. The full run (one tmux, both slices, serial)

```bash
tmux new-session -d -s run-rl-elic-eval \
  "cd ~/rl-elic-eval && \
   python3 eval/eval_runner.py all --slice gsm8k \
       --rl-checkpoint ~/rl-elicitation/runs/real/checkpoint-final && \
   python3 eval/eval_runner.py all --slice math \
       --rl-checkpoint ~/rl-elicitation/runs/real/checkpoint-final \
   2>&1 | tee eval-run.log"
```

`all` per slice = make-fewshot (greedy exemplar scan with the RL
checkpoint, train pool of that slice's dataset), then the four arms
serially (rl, base, fewshot, bon), then merge + schema validation + the
samples sidecar. Resume-safe: rerunning skips completed (problem,
sample_idx) pairs. GSM8K runs first (the primary replication lands even
if something dies overnight); MATH follows in the same session.

Expected wall-clock: see the tier table (tier 0 at 3,000 tok/s is ~4.5 h).

## 4. Pull results back and analyze (this machine)

```bash
cd ~/projects/rl-elicitation
rsync -a <gpu-host>
rsync -a '<gpu-host>
~/projects/Claudius_Maximus/.venv/bin/python analysis/run_analysis.py
~/projects/Claudius_Maximus/.venv/bin/python eval/selector.py
cd results/real && python3 recompute.py | diff - analysis_summary.txt
```

The analysis emits per-slice outputs (gsm8k unsuffixed, math with _math)
plus the one analysis_summary.txt carrying both slices and BOTH recovery
semantics (oracle + self-consistency; DESIGN.md "RESOLVED"). Then the
verify gate:

```bash
~/projects/Claudius_Maximus/.venv/bin/python \
    ~/projects/Claudius_Maximus/tools/verify/verify_run.py . --skip-network
```

(Paper-side checks fail or skip until drafts/paper.md exists; the
analysis-side checks must be green.)

## Per-arm invocations (if running arms individually)

```bash
python3 eval/eval_runner.py make-fewshot --slice gsm8k --rl-checkpoint <ckpt>
python3 eval/eval_runner.py generate --arm rl --slice gsm8k --rl-checkpoint <ckpt>
python3 eval/eval_runner.py generate --arm base --slice gsm8k
python3 eval/eval_runner.py generate --arm elicit_fewshot --slice gsm8k
python3 eval/eval_runner.py generate --arm elicit_bon --slice gsm8k
python3 eval/eval_runner.py merge --slice gsm8k
# same five with --slice math, then merge --slice math -> samples_math.csv
```
