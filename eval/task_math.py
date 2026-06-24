"""GSM8K task module for the eval suite: prompts, parsing, verifier.

COPIED 2026-06-10 from the training harness on the GPU host
(~/rl-elicitation/src/task_math.py, commit 88ba769) per the
one-module-for-train-and-eval discipline: prompt format and answer parsing
must be byte-identical between training and eval, and the manager-worker
protocol prefers a copied file with attribution over a cross-repo import.
If the harness module changes, re-copy; do not let the two drift.

Local deviations from the source (both inert for parsing/verification):
1. `datasets` is imported lazily inside _rows() so the verifier and prompt
   helpers work on machines without the datasets package (the analysis box
   runs only the mock backend and the verifier).
2. This docstring.
"""

import random
import re
import subprocess

SYSTEM_PROMPT = (
    "You are a careful math problem solver. Reason step by step, showing your "
    "work clearly. After your reasoning, write your final answer on its own "
    "line in the exact form 'Answer: N' where N is just the number (no units, "
    "no commas, nothing else on the line)."
)

EVAL_SLICE_N = 200
EVAL_SLICE_SEED = 42

_GOLD_RE = re.compile(r"####\s*(.+)")
_ANSWER_LINE_RE = re.compile(r"Answer:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?[\d,]+(?:\.\d+)?")


def norm_number(s):
    """Normalize a numeric string for exact-match comparison ('1,234.0' -> '1234')."""
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s or s == "-":
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def gold_answer(gsm8k_answer_field):
    """Extract and normalize the gold number after '####' in a GSM8K answer."""
    m = _GOLD_RE.search(gsm8k_answer_field)
    return norm_number(m.group(1)) if m else None


def extract_answer(completion):
    """Extract the model's final numeric answer, or None.

    Prefer the LAST explicit 'Answer: N' line; fall back to the last number
    anywhere in the completion (standard GSM8K-RL practice). The eval suite
    MUST use this same function.
    """
    matches = _ANSWER_LINE_RE.findall(completion)
    if matches:
        return norm_number(matches[-1])
    nums = _NUMBER_RE.findall(completion)
    if nums:
        return norm_number(nums[-1])
    return None


def reward_exact(completions, gold, **kwargs):
    """OUTCOME-ONLY reward for GRPO: exact match on the final number.

    1.0 correct, 0.1 parseable-but-wrong (faint format shaping, identical to
    the parent harness), 0.0 unparseable.
    """
    rewards = []
    for comp, g in zip(completions, gold):
        pred = extract_answer(comp)
        if pred is None:
            rewards.append(0.0)
        elif pred == g:
            rewards.append(1.0)
        else:
            rewards.append(0.1)
    return rewards


def _rows(split):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    items = []
    for i, ex in enumerate(ds):
        g = gold_answer(ex["answer"])
        if g is None:
            continue
        items.append({
            "id": f"{split}-{i}",
            "question": ex["question"].strip(),
            "gold": g,
        })
    return items


def load_train_items(n=None, seed=0):
    """Training pool: the GSM8K train split, seed-shuffled."""
    items = _rows("train")
    random.Random(seed).shuffle(items)
    return items[:n] if n is not None else items


def load_eval_slice(n=EVAL_SLICE_N, seed=EVAL_SLICE_SEED):
    """Held-out eval slice: n problems from the GSM8K TEST split, seed-fixed.

    Train pool comes exclusively from the train split, so this slice is
    held out by construction.
    """
    items = _rows("test")
    random.Random(seed).shuffle(items)
    return items[:n]


def make_prompt_text(tokenizer, item):
    """Full prompt string with chat template applied + generation prompt added."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": item["question"]},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def git_commit_hash(cwd=None):
    """Short commit hash of the generating code, for repro sidecars."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=cwd, check=True,
        ).stdout.strip()
    except Exception:
        return "uncommitted"
