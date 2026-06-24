"""Build the rl-elicitation-fu1 problem slice: the 6 RL-only targets plus a
positive control (base solves at low k) and a negative control (base AND RL
both miss at k=64), all drawn from the parent run's 150-problem MATH slice so
the parent's k=64 solve labels apply apples-to-apples. Fully deterministic:
no RNG; ties broken by problem_id. Writes results/fu1/eval_slice_fu1.csv plus
its REPRO_CONTRACT sidecar at generation time."""
import csv, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OVERLAP = ROOT / "results/real/overlap_math.csv"
SLICE = ROOT / "results/real/eval_slice_math150.csv"
OUT = ROOT / "results/fu1/eval_slice_fu1.csv"

TARGETS = ["math500-361", "math500-295", "math500-156",
           "math500-326", "math500-372", "math500-164"]
N_POS = 20  # positive controls

def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    except Exception:
        return "unknown"

ov = {r["problem_id"]: r for r in csv.DictReader(open(OVERLAP))}
rows = {r["problem_id"]: r for r in csv.DictReader(open(SLICE))}

# --- targets (assert the parent labels) ---
for t in TARGETS:
    o = ov[t]
    assert int(o["c_base"]) == 0 and int(o["c_rl"]) > 0, f"target {t} mislabeled"

# --- positive control: base solved (c_base>0), stratified by c_base band,
#     emphasising the rare band (closest comparison class to the targets) ---
pos_cand = [pid for pid, o in ov.items()
            if int(o["c_base"]) > 0 and pid not in TARGETS]
def keyfn(pid):
    return (int(ov[pid]["c_base"]), pid)
bands = {  # (lo, hi inclusive): how many to take
    (1, 4):   10,   # base barely reaches it: the apparatus-critical band
    (5, 20):  5,
    (21, 50): 3,
    (51, 64): 2,
}
pos = []
for (lo, hi), n in bands.items():
    band = sorted([p for p in pos_cand if lo <= int(ov[p]["c_base"]) <= hi],
                  key=keyfn)
    pos.extend(band[:n])
assert len(pos) == N_POS, f"got {len(pos)} positive controls, want {N_POS}"

# --- negative control: base AND rl both miss at k=64 (c_base==0 & c_rl==0).
#     This is the FULL population of such problems in the parent's 150-slice. ---
neg = sorted([pid for pid, o in ov.items()
              if int(o["c_base"]) == 0 and int(o["c_rl"]) == 0
              and pid not in TARGETS], key=lambda p: p)

groups = [("target", TARGETS), ("positive_control", sorted(pos, key=keyfn)),
          ("negative_control", neg)]

OUT.parent.mkdir(parents=True, exist_ok=True)
cols = ["problem_id", "fu1_order", "control_group", "parent_c_base",
        "parent_c_rl", "question", "gold_answer", "level", "subject",
        "source_dataset", "source_id"]
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    i = 0
    for gname, pids in groups:
        for pid in pids:
            src = rows[pid]; o = ov[pid]
            w.writerow([pid, i, gname, o["c_base"], o["c_rl"],
                        src["question"], src["gold_answer"], src["level"],
                        src["subject"], src["source_dataset"], src["source_id"]])
            i += 1

n_t, n_p, n_n = len(TARGETS), len(pos), len(neg)
sidecar = OUT.with_suffix(".csv.md")
sidecar.write_text(f"""# eval_slice_fu1.csv — sidecar (REPRO_CONTRACT)

Generated-By: eval/make_fu1_slice.py
Command: python3 eval/make_fu1_slice.py
Git-Commit: {git_commit()}
Seeds: none (fully deterministic; ties broken by problem_id, no RNG)
Source-Data: results/real/overlap_math.csv (parent run k=64 solve labels) and results/real/eval_slice_math150.csv (the parent's 150-problem held-out MATH-500 slice; held out from GRPO training by construction since training never touches MATH). All {n_t+n_p+n_n} problems are a subset of the parent slice, so the parent's base/rl k=64 solve labels apply to the same exact problems.
Analysis-Command: consumed by eval/sample_base_highk.py (base arm, high k) and analysis/analyze_fu1.py
Selection:
- target ({n_t}): the parent's rl_only set (c_base==0 at k=64, c_rl>0 at k=64). The problems the RL model solved that the base never hit in 64 draws.
- positive_control ({n_p}): base solved at k=64 (c_base>0), stratified by c_base band (10 from 1-4, 5 from 5-20, 3 from 21-50, 2 from 51-64; rarest-first within band, tie by problem_id). The rare band is the closest comparison class to the targets and the apparatus check: if high-k sampling finds MORE solves here, the apparatus can surface rare-but-reachable answers.
- negative_control ({n_n}): base AND rl both missed at k=64 (c_base==0 & c_rl==0). This is the COMPLETE population of such problems in the parent's 150-slice (only {n_n} exist; the design target of ~20 is capped by availability). Tests whether problems neither arm reached at k=64 are reachable by the base at higher budget.
Columns:
- problem_id: matches the parent MATH slice problem_id (string)
- fu1_order: 0-based row index in this file (targets, then positive_control, then negative_control)
- control_group: target | positive_control | negative_control
- parent_c_base: correct base samples out of 64 in the parent run (int)
- parent_c_rl: correct rl samples out of 64 in the parent run (int)
- question: MATH-500 problem statement (LaTeX)
- gold_answer: RAW MATH-500 answer string; normalize with eval/task_math_boxed.strip_string before comparison
- level, subject, source_dataset, source_id: carried from the parent slice
""", encoding="utf-8")

print(f"wrote {OUT}: {n_t} targets + {n_p} positive + {n_n} negative = "
      f"{n_t+n_p+n_n} problems")
print("positive control c_base values:",
      [int(ov[p]["c_base"]) for p in sorted(pos, key=keyfn)])
print("negative control:", neg)
