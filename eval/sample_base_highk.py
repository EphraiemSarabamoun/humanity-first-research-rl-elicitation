"""High-k base-model sampler for the rl-elicitation-fu1 follow-up.

Question: the parent run found 6 MATH problems the RL model solved that the
base model never hit in k=64 draws. Are those 6 genuinely OUTSIDE the base
model's reachable set, or was k=64 simply too few draws? This script re-samples
the BASE model at much higher k (default 1024) on those 6 targets plus positive
and negative control problems, so pass@k can be measured as a function of k.

Apples-to-apples with the parent eval BY CONSTRUCTION: it reuses the parent
harness's task module (eval/task_math_boxed.py: same boxed-answer extraction,
same Hendrycks normalization, same verifier), the same prompt template
(system + user chat turns, no few-shot), the same model id, and the same
decoding config read straight from eval/config.yaml (T=0.6, top_p=0.95,
max_new_tokens=1024, the Yue et al. 2504.13837 pass@k convention). The ONLY
deviation from eval_runner.py's `generate` is batch SHAPE: instead of one
batch of distinct problems per sample_idx pass, it batches many i.i.d. samples
of a SINGLE problem at a time, which keeps the 1.5B model's GPU saturated for a
~40k-generation sweep. Same decoding RNG mechanism (torch.manual_seed(seed)
before each batched generate; do_sample advances the generator across the
batch, yielding distinct i.i.d. draws), so the draws are statistically
identical to the harness's; only the bitwise seed lineage differs (documented,
and checked against the parent's k=64 base solve labels as a consistency gate).

Schema of the output part file (results/fu1/samples_fu1_base.part.csv) matches
the parent samples_math.csv frozen schema plus the eval_order column required
by the deliverable contract:
    problem_id, arm, sample_idx, seed, eval_order, correct, n_tokens_out, answer

Resume-safe: already-written (problem_id, sample_idx) pairs are skipped, so a
suspend/crash (the the GPU host idle-suspend gotcha) costs at most one micro-batch.
"""
import argparse
import csv
import sys
import time
import zlib
from pathlib import Path

import yaml

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_DIR))

import task_math_boxed  # noqa: E402  (the parent harness's MATH task module)

SYSTEM_PROMPT = task_math_boxed.SYSTEM_PROMPT
COLUMNS = ["problem_id", "arm", "sample_idx", "seed", "eval_order",
           "correct", "n_tokens_out", "answer"]


def stable_seed(*parts):
    """Deterministic 31-bit seed from strings (crc32; never python hash()).
    Identical helper to eval_runner.stable_seed."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def load_slice(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"problem_id": r["problem_id"],
                         "question": r["question"],
                         "gold": r["gold_answer"],            # RAW, is_equiv normalizes
                         "control_group": r.get("control_group", "")})
    return rows


def existing_counts(path):
    """Map problem_id -> set of completed sample_idx (resume support)."""
    done = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                done.setdefault(r["problem_id"], set()).add(int(r["sample_idx"]))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=EVAL_DIR / "config.yaml")
    ap.add_argument("--eval-slice", type=Path,
                    default=PROJECT_ROOT / "results/fu1/eval_slice_fu1.csv")
    ap.add_argument("--out", type=Path,
                    default=PROJECT_ROOT / "results/fu1/samples_fu1_base.part.csv")
    ap.add_argument("--k", type=int, default=1024,
                    help="samples per problem (the high-k budget)")
    ap.add_argument("--micro-batch", type=int, default=256,
                    help="i.i.d. samples of one problem generated per GPU call")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N problems only (smoke test)")
    ap.add_argument("--smoke-k", type=int, default=None,
                    help="override k for a quick throughput smoke")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    model_id = cfg["model"]["base"]
    temperature = float(cfg["sampling"]["temperature"])
    top_p = float(cfg["sampling"]["top_p"])
    max_new = int(cfg["slices"]["math"]["max_new_tokens"])
    base_seed = int(cfg["seeds"]["base_seed"])
    k = args.smoke_k or args.k
    mb = args.micro_batch

    print(f"[fu1] model={model_id} T={temperature} top_p={top_p} "
          f"max_new={max_new} k={k} micro_batch={mb}", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # decoder-only batch generate (matches HFBackend)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    rows = load_slice(args.eval_slice)
    if args.limit:
        rows = rows[:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_counts(args.out)

    # eval_order continues from the largest existing value (global gen order).
    eval_order = 0
    if args.out.exists():
        with open(args.out, newline="", encoding="utf-8") as fh:
            eval_order = max((int(r["eval_order"]) for r in csv.DictReader(fh)),
                             default=-1) + 1

    fh = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLUMNS)
    if eval_order == 0:
        w.writeheader()

    t_start = time.monotonic()
    total_new = 0
    for pi, it in enumerate(rows):
        pid = it["problem_id"]
        have = done.get(pid, set())
        todo = [s for s in range(k) if s not in have]
        if not todo:
            print(f"[fu1] {pid} ({it['control_group']}) already complete", flush=True)
            continue
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": it["question"]}]
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
        p_t0 = time.monotonic()
        p_tokens = p_correct = 0
        # micro-batch the remaining samples of THIS problem
        for b0 in range(0, len(todo), mb):
            idxs = todo[b0:b0 + mb]
            n = len(idxs)
            enc = tok([prompt] * n, return_tensors="pt", padding=True).to("cuda")
            seed = stable_seed(base_seed, "fu1", "base", pid, b0 // mb)
            torch.manual_seed(seed)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new,
                    pad_token_id=tok.pad_token_id,
                )
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            n_toks = (gen != tok.pad_token_id).sum(dim=1).tolist()
            batch_rows = []
            for s, text, ntok in zip(idxs, texts, n_toks):
                pred = task_math_boxed.extract_answer(text)
                correct = int(pred is not None
                              and task_math_boxed.is_equiv(pred, it["gold"]))
                batch_rows.append({
                    "problem_id": pid, "arm": "base", "sample_idx": s,
                    "seed": seed, "eval_order": eval_order,
                    "correct": correct, "n_tokens_out": int(ntok),
                    "answer": "" if pred is None else pred})
                eval_order += 1
                p_tokens += int(ntok)
                p_correct += correct
            w.writerows(batch_rows)
            fh.flush()
            total_new += len(batch_rows)
        dt = time.monotonic() - p_t0
        rate = f"{p_tokens / dt:,.0f} tok/s" if dt > 0 else "n/a"
        elapsed = (time.monotonic() - t_start) / 60
        print(f"[fu1] {pi + 1}/{len(rows)} {pid} ({it['control_group']}) "
              f"c_base={it.get('control_group')}: {p_correct}/{len(todo)} correct, "
              f"{len(todo)} samples in {dt:.1f}s ({rate}); "
              f"elapsed {elapsed:.1f} min", flush=True)
    fh.close()
    print(f"[fu1] DONE: {total_new} new rows written to {args.out} "
          f"in {(time.monotonic() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
