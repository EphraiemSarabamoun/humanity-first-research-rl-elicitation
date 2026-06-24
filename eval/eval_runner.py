"""Eval runner for run rl-elicitation-20260610.

Generates the per-example samples files for the four arms (base, rl,
elicit_fewshot, elicit_bon) EXACTLY per results/real/SCHEMA.md, with the
mandatory sidecar written at generation time. Config-driven
(eval/config.yaml); every knob overridable on the CLI. Two eval slices
(--slice gsm8k | math), BOTH writing into results/real/ under slice-
derived names — gsm8k: samples_<arm>.part.csv -> samples.csv; math:
samples_math_<arm>.part.csv -> samples_math.csv — so the analysis reads
them as two slices of ONE gate-checked summary (the naming contract is
analysis/io.SLICE_FILES; the runner conforms to the analysis, not vice
versa). Design rationale in eval/DESIGN.md, invocation in eval/README.md.

Subcommands:
    sanity-check   verify checkpoint-0 (pre-RL LoRA anchor) == base within
                   noise on the first sanity.n_problems slice problems,
                   greedy decoding; run BEFORE the real grid
    make-fewshot   greedy-scan the slice's TRAIN pool with the RL
                   checkpoint, pick the first n_exemplars problems it
                   solves, store (question, RL solution) pairs
    generate       run one arm; appends to the slice's per-arm part file
                   (resume-safe: already-generated rows are skipped)
    merge          part files -> the slice's merged samples file with
                   per-file eval_order + sidecar; validates the frozen
                   schema
    all            make-fewshot (if needed) + all four arms + merge

Backends: hf (transformers + peft batched generation; the GPU host has no
vLLM; the rl arm loads base + LoRA adapter and MERGES it, see DESIGN.md)
and mock (no GPU, deterministic fake completions through the SAME
prompt/verifier/CSV path, for plumbing tests on any machine).

Seeding: per-batch seed = crc32(f"{base_seed}|{slice}|{arm}|{sample_idx}|
{batch_idx}") recorded in every row of the batch (SCHEMA.md allows batch
seeds; the sidecar states it). Rerunning a batch with the same seed
regenerates the same completions on the same stack, which is what makes
resume-after-crash consistent.
"""
import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import yaml

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_DIR))

import task_math  # noqa: E402  (eval-local copy, see its header)
import task_math_boxed  # noqa: E402
from analysis.io import ARM_ORDER, SLICE_FILES, validate  # noqa: E402
from analysis.sidecar import current_command, write_sidecar  # noqa: E402

# The analysis layer's slice -> merged-file naming contract. The runner
# emits exactly these names so both slices feed one gate-checked summary.
SLICE_SAMPLES = dict(SLICE_FILES)

PART_COLUMNS = ["problem_id", "arm", "sample_idx", "seed", "gen_seq",
                "correct", "n_tokens_out", "answer"]
FINAL_COLUMNS = ["problem_id", "arm", "sample_idx", "seed", "eval_order",
                 "correct", "n_tokens_out", "answer"]


# ------------------------------------------------------------------ tasks

class Gsm8kTask:
    name = "gsm8k"
    system_prompt = task_math.SYSTEM_PROMPT

    @staticmethod
    def extract(completion):
        return task_math.extract_answer(completion)

    @staticmethod
    def verify(pred, gold):
        return int(pred is not None and pred == gold)

    @staticmethod
    def norm_gold(raw):
        return task_math.norm_number(raw)

    @staticmethod
    def load_train_items(n, seed):
        return task_math.load_train_items(n=n, seed=seed)

    @staticmethod
    def mock_completion(rng, gold, correct):
        if correct:
            return f"Step 1: read the problem. Step 2: compute. Answer: {gold}"
        return ("I cannot determine a numeric value here."
                if rng.random() < 0.04 else
                f"Step 1: read. Step 2: compute. Answer: {gold}{rng.randint(1, 9)}")


class MathBoxedTask:
    name = "math_boxed"
    system_prompt = task_math_boxed.SYSTEM_PROMPT

    @staticmethod
    def extract(completion):
        return task_math_boxed.extract_answer(completion)

    @staticmethod
    def verify(pred, gold):
        return int(pred is not None and task_math_boxed.is_equiv(pred, gold))

    @staticmethod
    def norm_gold(raw):
        return raw  # keep the original LaTeX; is_equiv normalizes both sides

    @staticmethod
    def load_train_items(n, seed):
        """MATH train pool for exemplar selection: EleutherAI/hendrycks_math
        (all subjects), gold = last boxed content of the reference
        solution. Downloads on first use (GPU host has network)."""
        import random
        from datasets import get_dataset_config_names, load_dataset
        items = []
        for cfg_name in sorted(get_dataset_config_names(
                "EleutherAI/hendrycks_math")):
            ds = load_dataset("EleutherAI/hendrycks_math", cfg_name,
                              split="train")
            for i, ex in enumerate(ds):
                g = task_math_boxed.last_boxed_content(ex["solution"])
                if g is None:
                    continue
                items.append({"id": f"math-train-{cfg_name}-{i}",
                              "question": ex["problem"].strip(), "gold": g})
        random.Random(seed).shuffle(items)
        return items[:n] if n is not None else items

    @staticmethod
    def mock_completion(rng, gold, correct):
        if correct:
            return ("We work through the algebra step by step. "
                    f"The final answer is \\boxed{{{gold}}}.")
        return ("The problem has no consistent solution."
                if rng.random() < 0.04 else
                f"We compute carefully. The final answer is "
                f"\\boxed{{{gold}+{rng.randint(1, 9)}}}.")


TASKS = {"gsm8k": Gsm8kTask, "math_boxed": MathBoxedTask}


# ------------------------------------------------------------------ config

def load_config(path, overrides=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return cfg


def slice_cfg(cfg, slice_name):
    if slice_name not in cfg["slices"]:
        sys.exit(f"unknown slice {slice_name!r}; have "
                 f"{sorted(cfg['slices'])}")
    sc = dict(cfg["slices"][slice_name])
    sc["name"] = slice_name
    sc["task_obj"] = TASKS[sc["task"]]
    return sc


def resolve(path_str, base=PROJECT_ROOT):
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (base / p)


def stable_seed(*parts):
    """Deterministic 31-bit seed from strings (crc32; never python hash())."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def load_slice_rows(path, task):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"problem_id": r["problem_id"],
                         "question": r["question"],
                         "gold": task.norm_gold(r["gold_answer"])})
    if not rows:
        sys.exit(f"empty eval slice at {path}")
    return rows


# ---------------------------------------------------------------- prompts

def standard_messages(task, question):
    return [{"role": "system", "content": task.system_prompt},
            {"role": "user", "content": question}]


def fewshot_messages(task, exemplars, question):
    """System prompt, then each exemplar as a user/assistant turn (the RL
    model's own solution text as the assistant reply), then the question."""
    msgs = [{"role": "system", "content": task.system_prompt}]
    for ex in exemplars:
        msgs.append({"role": "user", "content": ex["question"]})
        msgs.append({"role": "assistant", "content": ex["solution"]})
    msgs.append({"role": "user", "content": question})
    return msgs


def load_exemplars(sc):
    path = resolve(sc["exemplars_file"])
    if not path.exists():
        sys.exit(f"{path} missing — run `eval_runner.py make-fewshot "
                 f"--slice {sc['name']}` first")
    return json.loads(path.read_text(encoding="utf-8"))["exemplars"]


# ---------------------------------------------------------------- backends

class MockBackend:
    """Deterministic fake completions for plumbing tests. Goes through the
    SAME prompt construction, verifier, and CSV path as the real backend;
    only the GPU call is replaced. Correctness is Bernoulli(p_correct[arm])
    per (seed, problem), with ~4% unparseable completions to exercise the
    verifier's None path."""

    def __init__(self, cfg, arm=None):
        self.p_correct = cfg["mock"]["p_correct"]

    def generate(self, items, messages_batch, arm, seed, gen_cfg,
                 greedy=False):
        import random
        task = gen_cfg["task_obj"]
        outs = []
        for it in items:
            rng = random.Random(stable_seed(seed, it["problem_id"]))
            correct = greedy or rng.random() < self.p_correct.get(arm, 0.3)
            text = task.mock_completion(rng, it["gold"] or "0", correct)
            outs.append((text, rng.randint(150, 350)))
        return outs


class HFBackend:
    """transformers + peft batched generation (no vLLM on the GPU host).
    Loads the base model once; checkpoint arms apply the LoRA adapter and
    MERGE it (merge_and_unload), so every arm runs at plain-model speed and
    arms differ only in weights. Merging is exact for LoRA (W + BA is a
    closed-form weight update); the unmerged-adapter alternative would slow
    generation ~10-20% for zero fidelity gain. Documented in DESIGN.md."""

    def __init__(self, cfg, checkpoint=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        base = cfg["model"]["base"]
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # decoder-only batch generate
        model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16, device_map="cuda")
        if checkpoint:
            from peft import PeftModel
            ckpt = str(resolve(checkpoint))
            model = PeftModel.from_pretrained(model, ckpt).merge_and_unload()
            print(f"[hf] applied + merged LoRA adapter {ckpt}")
        model.eval()
        self.model = model

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()

    def generate(self, items, messages_batch, arm, seed, gen_cfg,
                 greedy=False):
        tok = self.tokenizer
        prompts = [tok.apply_chat_template(m, tokenize=False,
                                           add_generation_prompt=True)
                   for m in messages_batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        self.torch.manual_seed(seed)
        with self.torch.no_grad():
            out = self.model.generate(
                **enc,
                do_sample=not greedy,
                temperature=None if greedy else gen_cfg["temperature"],
                top_p=None if greedy else gen_cfg["top_p"],
                max_new_tokens=gen_cfg["max_new_tokens"],
                pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        n_toks = (gen != tok.pad_token_id).sum(dim=1).tolist()
        return list(zip(texts, n_toks))


def make_backend(cfg, checkpoint=None):
    if cfg["backend"] == "mock":
        return MockBackend(cfg)
    if cfg["backend"] == "hf":
        return HFBackend(cfg, checkpoint=checkpoint)
    sys.exit(f"unknown backend {cfg['backend']!r}")


def gen_cfg_for(cfg, sc):
    """Per-call generation settings: shared sampling + the slice's task and
    completion cap."""
    return {"task_obj": sc["task_obj"],
            "temperature": cfg["sampling"]["temperature"],
            "top_p": cfg["sampling"]["top_p"],
            "max_new_tokens": int(sc["max_new_tokens"])}


# ----------------------------------------------------------- part files

def merged_name(sc):
    """The slice's merged samples file name per analysis/io.SLICE_FILES
    (samples.csv for gsm8k, samples_math.csv for math)."""
    return SLICE_SAMPLES.get(sc["name"], f"samples_{sc['name']}.csv")


def part_path(out_dir, sc, arm):
    """Per-slice part files: both slices share results/real/, so non-primary
    slices carry their name (samples_math_<arm>.part.csv); the gsm8k names
    are unchanged from the single-slice design."""
    prefix = "samples" if sc["name"] == "gsm8k" else f"samples_{sc['name']}"
    return out_dir / f"{prefix}_{arm}.part.csv"


def existing_pairs(path):
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                done.add((r["problem_id"], int(r["sample_idx"])))
    return done


def append_rows(path, rows):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PART_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


def chunks(seq, size):
    for i in range(0, len(seq), size):
        yield i // size, seq[i:i + size]


# -------------------------------------------------------------- generate

def cmd_generate(cfg, sc, arm, limit=None):
    if arm not in ARM_ORDER:
        sys.exit(f"arm must be one of {ARM_ORDER}")
    task = sc["task_obj"]
    out_dir = resolve(sc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_rows = load_slice_rows(resolve(sc["eval_slice"]), task)
    if limit:
        slice_rows = slice_rows[:limit]
    k = int(sc["arms"][arm]["k"])
    gen_cfg = gen_cfg_for(cfg, sc)
    base_seed = int(cfg["seeds"]["base_seed"])
    exemplars = load_exemplars(sc) if arm == "elicit_fewshot" else None

    # The fewshot and bon arms sample the BASE model (that is the point:
    # elicitation interventions on the base model); only `rl` loads the
    # adapter. See eval/DESIGN.md.
    backend = make_backend(
        cfg, checkpoint=cfg["model"]["rl_checkpoint"] if arm == "rl" else None)
    path = part_path(out_dir, sc, arm)
    done = existing_pairs(path)
    gen_seq = 0
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            gen_seq = max((int(r["gen_seq"]) for r in csv.DictReader(fh)),
                          default=-1) + 1
    n_written = n_skipped = 0

    for s in range(k):
        t0 = time.monotonic()
        pass_tokens = 0
        for batch_i, chunk in chunks(slice_rows,
                                     int(cfg["sampling"]["batch_size"])):
            missing = [it for it in chunk
                       if (it["problem_id"], s) not in done]
            if not missing:
                n_skipped += len(chunk)
                continue
            seed = stable_seed(base_seed, sc["name"], arm, s, batch_i)
            if arm == "elicit_fewshot":
                msgs = [fewshot_messages(task, exemplars, it["question"])
                        for it in chunk]
            else:
                msgs = [standard_messages(task, it["question"])
                        for it in chunk]
            outs = backend.generate(chunk, msgs, arm, seed, gen_cfg)
            rows = []
            for it, (text, n_tok) in zip(chunk, outs):
                if (it["problem_id"], s) in done:
                    continue  # regenerated for batch determinism, not kept
                pred = task.extract(text)
                rows.append({
                    "problem_id": it["problem_id"], "arm": arm,
                    "sample_idx": s, "seed": seed, "gen_seq": gen_seq,
                    "correct": task.verify(pred, it["gold"]),
                    "n_tokens_out": int(n_tok),
                    "answer": "" if pred is None else pred,
                })
                done.add((it["problem_id"], s))
                gen_seq += 1
                pass_tokens += int(n_tok)
            append_rows(path, rows)
            n_written += len(rows)
        dt = time.monotonic() - t0
        rate = f", {pass_tokens / dt:,.0f} tok/s" if pass_tokens and dt > 0 \
            else ""
        print(f"[{sc['name']}/{arm}] sample_idx {s + 1}/{k} done in {dt:.1f}s "
              f"({n_written} new rows{rate})", flush=True)
    print(f"[{sc['name']}/{arm}] complete: {n_written} new rows, "
          f"{n_skipped} skipped (resume), part file {path}")


# --------------------------------------------------------- sanity-check

def cmd_sanity_check(cfg, sc):
    """checkpoint-0 is the pre-RL LoRA-attached anchor: its adapter is the
    LoRA initialization (B=0), so merged it must equal the base model
    exactly up to bf16 kernel nondeterminism. Greedy-decode both on the
    first sanity.n_problems slice problems and compare BEFORE burning the
    real grid. Catches: wrong checkpoint path, adapter-loading bugs,
    corrupted anchor, tokenizer drift."""
    task = sc["task_obj"]
    n = int(cfg["sanity"]["n_problems"])
    min_identical = int(cfg["sanity"]["min_identical"])
    rows = load_slice_rows(resolve(sc["eval_slice"]), task)[:n]
    gen_cfg = gen_cfg_for(cfg, sc)
    seed = stable_seed(cfg["seeds"]["base_seed"], sc["name"], "sanity")

    results = {}
    for label, ckpt in (("base", None),
                        ("checkpoint-0", cfg["model"]["anchor_checkpoint"])):
        backend = make_backend(cfg, checkpoint=ckpt)
        outs = []
        for _, chunk in chunks(rows, int(cfg["sampling"]["batch_size"])):
            msgs = [standard_messages(task, it["question"]) for it in chunk]
            outs.extend(backend.generate(chunk, msgs, "base", seed, gen_cfg,
                                         greedy=True))
        if hasattr(backend, "close"):
            backend.close()
        texts = [t for t, _ in outs]
        correct = sum(task.verify(task.extract(t), it["gold"])
                      for t, it in zip(texts, rows))
        results[label] = {"texts": texts, "correct": correct}
        print(f"[sanity] {label}: {correct}/{n} correct (greedy)")

    identical = sum(a == b for a, b in zip(results["base"]["texts"],
                                           results["checkpoint-0"]["texts"]))
    same_correct = (results["base"]["correct"]
                    == results["checkpoint-0"]["correct"])
    ok = identical >= min_identical or same_correct
    print(f"[sanity] identical greedy completions: {identical}/{n} "
          f"(threshold {min_identical}); correct counts "
          f"{results['base']['correct']} vs "
          f"{results['checkpoint-0']['correct']}")
    print(f"[sanity] {'PASS' if ok else 'FAIL'} — checkpoint-0 "
          f"{'matches' if ok else 'DOES NOT match'} base within noise")
    if not ok:
        sys.exit(1)


# ----------------------------------------------------------- make-fewshot

def _mock_exemplars(task, n):
    if task.name == "math_boxed":
        return [{"problem_id": f"MOCK-math-train-{i}",
                 "question": f"MOCK exemplar: what is {i} + {i}?",
                 "solution": f"Adding {i} and {i} gives "
                             f"\\boxed{{{2 * i}}}.",
                 "gold": str(2 * i)} for i in range(1, n + 1)]
    return [{"problem_id": f"MOCK-train-{i}",
             "question": f"MOCK exemplar question {i}: what is {i} + {i}?",
             "solution": f"Adding {i} and {i} gives {2 * i}.\n"
                         f"Answer: {2 * i}",
             "gold": str(2 * i)} for i in range(1, n + 1)]


def cmd_make_fewshot(cfg, sc):
    fs = cfg["fewshot"]
    task = sc["task_obj"]
    out_path = resolve(sc["exemplars_file"])
    n_ex = int(fs["n_exemplars"])
    scan_limit = int(sc.get("scan_limit", fs["scan_limit"]))

    if cfg["backend"] == "mock":
        exemplars, scanned = _mock_exemplars(task, n_ex), 0
    else:
        # Deterministic procedure (eval/DESIGN.md): greedy-decode the RL
        # checkpoint on the first scan_limit problems of the seed-42
        # shuffled TRAIN pool of this slice's dataset (train pools only;
        # both eval slices come from test splits, so leakage is impossible
        # by construction), keep the first n_exemplars it solves.
        backend = make_backend(cfg, checkpoint=cfg["model"]["rl_checkpoint"])
        pool = task.load_train_items(n=scan_limit,
                                     seed=int(fs["train_pool_seed"]))
        gen_cfg = gen_cfg_for(cfg, sc)
        exemplars, scanned = [], 0
        for batch_i, chunk in chunks(pool, int(cfg["sampling"]["batch_size"])):
            msgs = [standard_messages(task, it["question"]) for it in chunk]
            seed = stable_seed(cfg["seeds"]["base_seed"], sc["name"],
                               "fewshot-scan", batch_i)
            outs = backend.generate(chunk, msgs, "rl", seed, gen_cfg,
                                    greedy=True)
            scanned += len(chunk)
            for it, (text, _) in zip(chunk, outs):
                if len(exemplars) >= n_ex:
                    break
                if task.verify(task.extract(text), it["gold"]):
                    exemplars.append({"problem_id": it["id"],
                                      "question": it["question"],
                                      "solution": text.strip(),
                                      "gold": it["gold"]})
            if len(exemplars) >= n_ex:
                break
        if len(exemplars) < n_ex:
            sys.exit(f"only {len(exemplars)} exemplars found in the first "
                     f"{scanned} train-pool problems; raise the slice's "
                     f"scan_limit (or fewshot.scan_limit)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "slice": sc["name"],
        "procedure": "first n_exemplars problems of the seed-{}-shuffled "
                     "{} TRAIN pool that the RL checkpoint solves with "
                     "greedy decoding; solutions are the RL model's own "
                     "completions. Train pool only; the eval slice is from "
                     "the test split (no leakage by construction)."
                     .format(fs["train_pool_seed"], sc["name"]),
        "backend": cfg["backend"],
        "rl_checkpoint": str(cfg["model"]["rl_checkpoint"]),
        "scan_limit": scan_limit,
        "scanned": scanned,
        "git_commit": task_math.git_commit_hash(cwd=str(PROJECT_ROOT)),
        "exemplars": exemplars,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(exemplars)} exemplars, slice "
          f"{sc['name']}, backend={cfg['backend']})")


# ---------------------------------------------------------------- merge

def cmd_merge(cfg, sc):
    out_dir = resolve(sc["out_dir"])
    all_rows = []
    for arm in ARM_ORDER:
        path = part_path(out_dir, sc, arm)
        if not path.exists():
            sys.exit(f"missing part file {path}; run `generate --arm {arm} "
                     f"--slice {sc['name']}`")
        with open(path, newline="", encoding="utf-8") as fh:
            rows = sorted(csv.DictReader(fh), key=lambda r: int(r["gen_seq"]))
        all_rows.extend(rows)
    fname = merged_name(sc)
    final = out_dir / fname
    with open(final, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FINAL_COLUMNS)
        w.writeheader()
        for eval_order, r in enumerate(all_rows):
            w.writerow({"problem_id": r["problem_id"], "arm": r["arm"],
                        "sample_idx": r["sample_idx"], "seed": r["seed"],
                        "eval_order": eval_order, "correct": r["correct"],
                        "n_tokens_out": r["n_tokens_out"],
                        "answer": r.get("answer", "")})

    import pandas as pd
    validate(pd.read_csv(final, dtype={"problem_id": str, "arm": str,
                                       "answer": str}), fname)

    sampling, arms = cfg["sampling"], sc["arms"]
    write_sidecar(
        final,
        generated_by="eval/eval_runner.py",
        command=current_command(),
        seeds=(f"base_seed {cfg['seeds']['base_seed']}; per-BATCH generation "
               f"seed = crc32(base_seed|{sc['name']}|arm|sample_idx|"
               f"batch_idx) recorded in every row of the batch (batch-seed "
               f"convention per SCHEMA.md); torch.manual_seed(seed) before "
               f"each batched generate call"),
        source_data=(f"model {cfg['model']['base']}; rl arm = base + LoRA "
                     f"adapter {cfg['model']['rl_checkpoint']} (merged); "
                     f"problems from {Path(sc['eval_slice']).name} "
                     f"(slice '{sc['name']}', task {sc['task']}, held out "
                     f"from training); few-shot exemplars from "
                     f"{sc['exemplars_file']} (train pool only); decoding "
                     f"T={sampling['temperature']} top_p={sampling['top_p']} "
                     f"max_new_tokens={sc['max_new_tokens']} for all arms "
                     f"(Yue et al. 2504.13837 convention); backend "
                     f"{cfg['backend']}; samples per problem: "
                     + ", ".join(f"{a}={arms[a]['k']}" for a in ARM_ORDER)),
        analysis_command="cd <this dir> && python3 recompute.py | "
                         "diff - analysis_summary.txt",
        columns=[
            f"problem_id: matches {Path(sc['eval_slice']).name} problem_id "
            f"(string)",
            "arm: base | rl | elicit_fewshot | elicit_bon",
            "sample_idx: 0-based sample index within (problem, arm)",
            "seed: the per-batch generation seed this row was sampled under",
            "eval_order: 0-based row index in merge order, unique WITHIN "
            "this file (part files concatenated base, rl, elicit_fewshot, "
            "elicit_bon, each in generation sequence); filled on every row",
            "correct: 1 if the task verifier accepts the extracted answer "
            "(gsm8k: exact match on the normalized final number; "
            "math_boxed: Hendrycks-normalized boxed-answer equivalence), "
            "else 0 (eval/task_math.py / eval/task_math_boxed.py)",
            "n_tokens_out: completion tokens generated for this sample",
            "answer: the normalized predicted answer (empty when "
            "unparseable); REQUIRED by the majority-vote selector scoring "
            "in analysis/recovery.py and eval/selector.py",
        ])
    print(f"wrote {final} ({len(all_rows)} rows) + sidecar; schema valid")


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["generate", "make-fewshot", "merge",
                                        "all", "sanity-check"])
    ap.add_argument("--config", type=Path, default=EVAL_DIR / "config.yaml")
    ap.add_argument("--slice", default="gsm8k", help="gsm8k | math")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--backend", default=None, help="override config backend")
    ap.add_argument("--out-dir", default=None,
                    help="override the slice's out_dir")
    ap.add_argument("--eval-slice", default=None,
                    help="override the slice's eval_slice csv")
    ap.add_argument("--rl-checkpoint", default=None)
    ap.add_argument("--anchor-checkpoint", default=None)
    ap.add_argument("--exemplars-file", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="first N problems only (GPU smoke test)")
    ap.add_argument("--k", type=int, default=None,
                    help="override k for the chosen arm (smoke test)")
    args = ap.parse_args()

    overrides = {}
    if args.backend:
        overrides["backend"] = args.backend
    if args.out_dir:
        overrides[f"slices.{args.slice}.out_dir"] = args.out_dir
    if args.eval_slice:
        overrides[f"slices.{args.slice}.eval_slice"] = args.eval_slice
    if args.rl_checkpoint:
        overrides["model.rl_checkpoint"] = args.rl_checkpoint
    if args.anchor_checkpoint:
        overrides["model.anchor_checkpoint"] = args.anchor_checkpoint
    if args.exemplars_file:
        overrides[f"slices.{args.slice}.exemplars_file"] = args.exemplars_file
    cfg = load_config(args.config, overrides)
    if args.k and args.arm:
        cfg["slices"][args.slice]["arms"][args.arm]["k"] = args.k
    sc = slice_cfg(cfg, args.slice)

    if args.command == "sanity-check":
        cmd_sanity_check(cfg, sc)
    elif args.command == "make-fewshot":
        cmd_make_fewshot(cfg, sc)
    elif args.command == "generate":
        if not args.arm:
            sys.exit("generate needs --arm")
        cmd_generate(cfg, sc, args.arm, limit=args.limit)
    elif args.command == "merge":
        cmd_merge(cfg, sc)
    elif args.command == "all":
        if not resolve(sc["exemplars_file"]).exists():
            cmd_make_fewshot(cfg, sc)
        for arm in ARM_ORDER:
            cmd_generate(cfg, sc, arm, limit=args.limit)
        cmd_merge(cfg, sc)


if __name__ == "__main__":
    main()
