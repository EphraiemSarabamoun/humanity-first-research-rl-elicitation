# Eval suite design — run rl-elicitation-20260610

Author: eval-runner worker (Eli), 2026-06-10; amended the same day under
rl-elic-eval-amend-1 (manager adjudication, executed by Leo): recovery
carries BOTH selector semantics inside the gate, the harder MATH slice
lands in results/real (one combined gate-checked summary), and the
checkpoint-0 sanity mode stays. Work partition for the amendment: the
eval-runner side (eval_runner.py, task_math_boxed.py + its hand-checked
verifier tests, config.yaml, plumbing test) is Eli's; the analysis side
(both-semantics recovery, slice-aware gate coverage, eval_slice_math.csv,
SCHEMA/sources, synthetic + self tests, this document, README) is Leo's.

## Arms

All four arms decode with temperature 0.6, top_p 0.95. The temperature and
top_p follow Yue et al. (arXiv:2504.13837), who state: "For sampling
procedures for both base and RLVR models, we use a temperature of 0.6 and
a top-p value of 0.95." Using identical decoding for every arm keeps the
base-vs-rl comparison the paper's headline replication. Max new tokens is
per slice: 640 for GSM8K (matches training's max_completion_length;
observed completions run 200-320 tokens) and 1024 for MATH (harder
problems run longer; a 640 cap would truncate the long tail into
unparseable answers and depress every arm equally but noisily). The
prompt is per slice and identical across arms within a slice: GSM8K uses
the training harness's own prompt (eval/task_math.py, copied with
attribution from the GPU host's src/task_math.py), so the rl arm is
evaluated in exactly the format it was trained in and the base arm
differs only in weights; MATH uses the boxed-answer prompt in
eval/task_math_boxed.py.

**base.** Plain sampling from Qwen/Qwen2.5-1.5B-Instruct, k=128 samples per
problem (the pass@k grid runs to 128).

**rl.** Identical sampling from base + the GRPO LoRA adapter
(checkpoint-final), merged before inference so the two arms run at the same
speed and differ only in weights. k=128.

**elicit_fewshot.** The base model with a few-shot prompt whose exemplars
are problems the RL model solves, FROM THE TRAINING-DISTRIBUTION POOL ONLY
(never the eval slice). Exemplar selection (deterministic, run once per
slice as `make-fewshot`):

  - GSM8K: greedy-decode the RL checkpoint on the first 64 problems of the
    seed-42 shuffled GSM8K train pool (the training data's own ordering),
    keep the first 4 it solves, and use the RL model's own completions as
    the assistant turns. The eval slice comes from the GSM8K test split,
    so exemplar leakage into the eval set is impossible by construction.
  - MATH: same procedure over the seed-42 shuffled MATH TRAIN pool
    (EleutherAI/hendrycks_math, all seven subjects, train split, problems
    with a parseable boxed gold), scan limit raised because the 1.5B
    solves fewer MATH problems greedily. The eval slice comes from
    MATH-500, which is drawn from the MATH TEST split, so train-pool
    exemplars cannot leak into it by construction. Worth stating in the
    paper: GRPO training never saw MATH at all, so on this slice few-shot
    exemplars elicit with in-distribution demonstrations while the RL
    delta is pure transfer.

  The exemplars file records problem ids, checkpoint, scan size, and git
  commit for audit. k=8 (headline recovery quotes budget 1; the extra
  samples give the budget sweep a fewshot curve).

**elicit_bon.** The base model, plain sampling, k=16 fresh draws per
problem, selected by a NON-ORACLE selector: self-consistency majority vote
over the normalized final answers (Wang et al. 2022). The ground-truth
verifier is deliberately NOT the selector: with an oracle selector,
success-at-budget-B is definitionally pass@B, so "recovery" would just
restate the pass@k crossover. Majority voting uses no label information at
inference time and is the standard deployable selector for math. Vote
rules (deterministic): unparseable answers excluded; ties break toward the
answer whose first occurrence has the lowest sample_idx; zero parseable
answers scores 0. Fresh draws (rather than reusing the base arm's samples)
keep the selector estimate independent of the pass@k curve's samples.

## Why the per-sample `answer` column is required

Majority voting needs answer equivalence classes, not just correctness
bits: c correct out of N does not determine whether the majority vote is
correct when c <= N/2 (wrong answers may or may not concentrate). The
runner therefore records the normalized predicted answer for every sample
(all arms; empty when unparseable). Vote buckets group by this exact
string, which is why normalization lives INSIDE the stored answer (per
slice: task_math.norm_number / task_math_boxed.strip_string) rather than
only inside the equivalence check — two stored spellings of the same
value would silently split votes. A bonus: maj@B is computable for base
and rl from their existing 128 samples at zero extra GPU cost, enabling
the two-sided comparison (base + self-consistency vs rl + self-
consistency) in selector_recovery.csv.

## RESOLVED (2026-06-10 adjudication): BOTH recovery semantics in the gate

History, for the record: the frozen analysis originally scored elicit_bon
recovery as ORACLE pass@B (per the intake payload's "best-of-N with the
task verifier"); a first amendment direction had majority-vote REPLACE
oracle at budgets >= 2; the final adjudication keeps BOTH, neither
replacing the other. analysis/recovery.py computes, and the ONE
gate-checked analysis_summary.txt prints, two clearly labeled headline
lines per slice:

    elicit_bon recovered_fraction at budget 16 = ...     <- oracle pass-at-B,
                                                            the reachability
                                                            ceiling
    elicit_bon sc_recovered_fraction at budget 16 = ...  <- self-consistency
                                                            majority vote, the
                                                            deployable selector

recompute.py reproduces both (same compute_all path), so the paper's
actual headline — the deployable-selector number — sits inside the
reproducibility gate rather than stranded in a side CSV. Consequences:

1. The samples files' `answer` column is REQUIRED (SCHEMA.md); the
   majority vote is not reconstructible from correct bits alone. The vote
   winner's correctness is read off the rows' own correct bits, so
   recovery still recomputes from the samples files ALONE.
2. recovery.csv / recovery_math.csv carry an explicit `selector` column
   (oracle | sc) over the full budget sweep, with paired-bootstrap CIs on
   the headline rows of both selectors (one problem resample scores all
   headlines, so the CIs are paired). At budget 1 the two selectors
   coincide by definition.
3. eval/selector.py stays as the budget-sweep companion (it adds base/rl
   maj@B for the two-sided comparison); the gate-checked numbers live in
   the analysis.
4. The summary's verdict line reads the sc semantics, matching the
   intake's recovery criterion as amended below.

Note for the run record: the intake payload's recovery criterion (">50% of
the RL pass@1 gain at matched inference compute") reads against
self-consistency semantics, which is a HARDER target than the oracle
selector the payload named. If sc recovery comes in under 50% while oracle
recovery clears it, that is a finding (the gain is reachable but not
cheaply selectable), not a kill.

## The MATH slice (manager amendment, rationale + construction)

Base Qwen2.5-1.5B-Instruct sits at ~0.75 pass@1 on GSM8K (observed in
training), so base pass@k approaches 1.0 well before k=128: the crossover
test saturates (both curves pinned at the ceiling) and the solved-set
subset test degenerates (base reaches nearly everything). The second
slice is 200 problems from MATH-500 (HuggingFaceH4/MATH-500, the OpenAI
PRM800K test subset of MATH, Hendrycks et al. 2103.03874), level-
stratified 40 per difficulty level 1-5 (60% from levels 3-5, against the
dispatch floor of ~30%), seed 42, final order shuffled; written with its
generation-time sidecar by eval/make_eval_slice_math.py. gold_answer is
the RAW MATH-500 answer; consumers normalize at load (rationale in the
sidecar and SCHEMA.md). GRPO trained only on GSM8K, so this slice is both
held out AND out-of-distribution — the elicitation question gets asked
under transfer, where it is hardest for RL to win by re-weighting.

Verification (Eli's side): boxed-answer extraction with brace matching +
Hendrycks-recipe normalization (task_math_boxed.py, adapted with
attribution from the MATH repo's math_equivalence.py), exact string
equivalence after normalization with a numeric fallback; no symbolic CAS
(a strict-but-fair underestimate applied identically to every arm).
Hand-checked unit cases live in tests/test_math_verifier.py.

Data layout: math rows land in results/real/samples_math.csv (same frozen
columns; SCHEMA.md), and the analysis reports both slices in the ONE
gate-checked analysis_summary.txt with per-slice sections. No
supplementary subdirectories: a results directory the gate never reads is
exactly where a wrong number would hide.

## Matched-compute accounting (unchanged by the amendment)

The budget unit is GENERATED COMPLETIONS PER PROBLEM. Completion tokens
dominate inference FLOPs here, and samples-per-problem is the unit the
pass@k literature uses. Two disclosed deviations from a strict FLOPs
match:

1. The few-shot prompt adds prompt tokens per call (4 exemplars; ~1.4k
   tokens on GSM8K, more on MATH where exemplar solutions run longer).
   Prefill is compute-bound and cheap relative to decode, but a strict
   accounting would price fewshot@1 above base@1. We quote budgets in
   samples and state this caveat wherever the fewshot recovery number
   appears.
2. Self-consistency at budget N is N times the inference compute of rl
   pass@1. The claim it supports is therefore NOT "the base model matches
   rl at equal compute"; it is "N times inference compute on the base
   model buys back X% of the RL gain". The deliverable is the full
   recovery-vs-budget curve (budgets 1, 2, 4, ..., N), with the headline
   quoted at N=16 and labeled with its compute multiplier. The reader
   sees the tradeoff rather than a single cherry-picked point.

| Comparison | Compute | Source |
|---|---|---|
| fewshot pass@1 vs rl pass@1 | 1 sample each (prompt caveat above) | recovery[_math].csv |
| bon sc maj@B vs rl pass@1, B in 1..16 | B samples vs 1 | recovery[_math].csv (selector=sc, IN THE GATE) |
| bon oracle pass@B, same budgets | reachability ceiling, not a selector | recovery[_math].csv (selector=oracle) |
| base maj@B vs rl maj@B, B in 1..128 | equal on both sides | eval selector_recovery.csv (free from existing samples) |

## Sizing (arithmetic shown; combined grid, both slices)

Per slice: 200 problems x (128 base + 128 rl + 8 fewshot + 16 bon)
= 56,000 completions.

    GSM8K: mean completion ~260 tokens (training observed 200-320)
        -> 56,000 x 260 = 14.6M generated tokens
    MATH:  mean completion ~600 tokens assumed (cap 1024; longer
           reasoning, some cap hits) -> 56,000 x 600 = 33.6M
    Combined: ~48.2M generated tokens (+ prefill, small)

GPU-hours at measured throughput r tok/s = 48.2e6 / r / 3600:

    r = 3000 -> 4.5 h     r = 2000 -> 6.7 h     r = 1500 -> 8.9 h

Throughput model for HF batched generate (no vLLM on the GPU host),
Qwen2.5-1.5B bf16 ~3.1 GB weights, decode memory-bandwidth bound: RTX
5090 at 1.79 TB/s gives a ~37k tok/s ceiling at batch 64; HF generate
typically realizes 10-20% (3.7k-7.4k tok/s). The smoke MEASURES r before
anything commits; the assumed MATH mean length is the softest number
here, so read the smoke's math-arm token counts too.

### Trim ladder (decision rule against the ~6 GPU-hour eval budget)

Apply the FIRST tier that fits the projected tokens into ~6 h at the
measured r; the ladder trims what saturates before what discriminates
(GSM8K large-k saturates anyway; MATH's k=128 is the point of the slice;
problem count costs CI width only as sqrt, so MATH problems trim before
MATH k):

| Tier | Change | Total tokens | Fits 6 h at |
|---|---|---|---|
| 0 | full grid, both slices | 48.2M | r >= 2230 |
| 1 | GSM8K base/rl k 128 -> 64 | 41.5M | r >= 1920 |
| 2 | tier 1 + MATH slice 200 -> 150 problems | 33.1M | r >= 1530 |
| 3 | tier 2 + MATH base/rl k 128 -> 64 | 26.2M | r >= 1210 |
| 4 | below r ~1200: run MATH first (the non-saturated slice), then GSM8K at tier-1 settings; escalate to the manager before exceeding budget | — | — |

Tier arithmetic: GSM8K at k=64 is 200 x 152 x 260 = 7.9M; MATH tiers are
200 x 280 x 600 = 33.6M (full), 150 x 280 x 600 = 25.2M (tier 2), 150 x
152 x 600 = 13.7M (tier 3); totals add the other slice's figure. The
tier-2 trim slices eval_slice_math.csv to its first 150 eval_order rows
(the slice was shuffled at generation, so the prefix preserves the level
stratification in expectation); record any trim in RUN.md.

## Sequencing on one GPU

Arms run serially in one process group (one model resident at a time),
slice-major: for each slice, make-fewshot (loads rl), then rl, base,
fewshot, bon (base weights). The runner is resume-safe per (problem,
sample_idx), so a crash loses at most one batch. The optional
sanity-check (checkpoint-0 vs base: greedy completions on ~20 problems,
PASS at >= 18 identical, per eval/config.yaml `sanity`) runs before the
grid; see eval/README.md for tonight's exact sequence.
