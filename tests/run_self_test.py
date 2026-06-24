"""End-to-end self-test of the analysis layer against synthetic data AND
the real verify gate.

    ~/projects/Claudius_Maximus/.venv/bin/python tests/run_self_test.py

Chain: toy estimator cases (hand-computed) -> two-slice synthetic samples
(samples.csv with a planted crossover; samples_math.csv with none) ->
full analysis (per-slice curves, overlap, recovery in BOTH selector
semantics, figures, ONE summary, sidecars) -> recompute.py byte-diff ->
a mock project (project.yaml + paper embedding the summary) ->
tools/verify/verify_run.py, asserting the contract checks (recompute,
csv_traceability, eval_order, metric_consistency, figures,
reference_count) PASS and overall is green -> independent plain-csv
recomputes of the overlap numbers AND the self-consistency recovery
headline, per slice, against both the planted ground truth and the
analysis outputs.

Everything lands under tests/out/mockproj/. Exit code 0 iff every step
passes.
"""
import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HUB = Path.home() / "projects" / "Claudius_Maximus"
VERIFY = HUB / "tools" / "verify" / "verify_run.py"
MOCK = PROJECT_ROOT / "tests" / "out" / "mockproj"
DATA = MOCK / "results" / "real"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

# slice name -> (samples file, eval slice file, rl_only csv, file suffix)
SLICES = {"gsm8k": ("samples.csv", "eval_slice.csv",
                    "rl_only_problems.csv", ""),
          "math": ("samples_math.csv", "eval_slice_math.csv",
                   "rl_only_problems_math.csv", "_math")}

PASS_COUNT = 0


def step(msg):
    global PASS_COUNT
    PASS_COUNT += 1
    print(f"\n[{PASS_COUNT}] {msg}")


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       **kw)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise AssertionError(f"command failed ({r.returncode}): {cmd}")
    return r


def section(text, header):
    """The summary block starting at `header` up to the next '## '."""
    i = text.index(header)
    j = text.find("\n## ", i + 1)
    return text[i:j if j != -1 else len(text)]


def independent_overlap(samples_path):
    solved = defaultdict(set)
    with open(samples_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["correct"] == "1":
                solved[row["arm"]].add(row["problem_id"])
    return solved.get("base", set()), solved.get("rl", set())


def independent_sc_recovery(samples_path, slice_path, budget):
    """Plain-csv recompute of the bon sc headline: majority vote against
    the slice file's golds (a DIFFERENT correctness path than the
    analysis, which reads the rows' own correct bits)."""
    gold = {}
    with open(slice_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            gold[r["problem_id"]] = r["gold_answer"]
    per_arm = defaultdict(lambda: defaultdict(dict))
    with open(samples_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per_arm[r["arm"]][r["problem_id"]][int(r["sample_idx"])] = \
                (r["answer"].strip(), r["correct"] == "1")
    common = set.intersection(*(set(per_arm[a]) for a in per_arm))

    def p1(arm):
        vals = []
        for pid in common:
            pairs = per_arm[arm][pid]
            vals.append(sum(c for _, c in pairs.values()) / len(pairs))
        return sum(vals) / len(vals)

    base_p1, rl_p1 = p1("base"), p1("rl")
    scores = []
    for pid in common:
        idx_map = per_arm["elicit_bon"][pid]
        prefix = [idx_map[i][0] for i in sorted(idx_map)[:budget]]
        parsed = [a for a in prefix if a]
        if not parsed:
            scores.append(0)
            continue
        counts = Counter(parsed)
        best = max(counts.values())
        tied = [a for a, n in counts.items() if n == best]
        winner = min(tied, key=parsed.index)
        scores.append(int(winner == gold[pid]))
    maj = sum(scores) / len(scores)
    return (maj - base_p1) / (rl_p1 - base_p1)


def main():
    step("toy estimator cases (hand-computed)")
    import test_toy_cases
    test_toy_cases.run_all()

    step("regenerate two-slice synthetic mock project")
    # Scoped reset of the self-test's own output tree only; asserted to sit
    # under tests/out/ so nothing pre-existing is ever touched.
    assert "tests/out" in str(MOCK), MOCK
    if MOCK.exists():
        shutil.rmtree(MOCK)
    run([sys.executable, PROJECT_ROOT / "tests" / "make_synthetic.py",
         "--out", DATA])

    step("full analysis on synthetic data (both slices, one summary)")
    r = run([sys.executable, PROJECT_ROOT / "analysis" / "run_analysis.py",
             "--data-dir", DATA])
    print(r.stdout[r.stdout.find("# RL-as-elicitation"):][:1200])
    ref = (DATA / "analysis_summary.txt").read_text(encoding="utf-8")

    step("per-slice structure of the summary")
    for name, (_, _, rl_only_csv, sfx) in SLICES.items():
        for head in ("Pass@k", "Crossover", "Solved-set overlap",
                     "Paired differences",
                     "Elicitation recovery, budget-B selection vs rl pass@1",
                     "Matched-budget selection", "Truncation"):
            assert f"## {head} ({name})" in ref, f"missing {head} ({name})"
        paired_block = section(ref, f"## Paired differences ({name})")
        assert re.search(r"rl_minus_base_pass_at_1_gain = -?\d", paired_block), \
            f"{name}: paired gain line missing"
        assert re.search(r"rl_minus_base_pass_at_\d+_gap = -?\d", paired_block), \
            f"{name}: paired top-k gap line missing"
        matched_block = section(ref, f"## Matched-budget selection ({name})")
        assert re.search(r"rl_minus_base_maj_at_1 = -?\d", matched_block), \
            f"{name}: matched-budget diff line missing"
        rec_block = section(ref, f"## Elicitation recovery, budget-B "
                                 f"selection vs rl pass@1 ({name})")
        assert re.search(r"elicit_bon recovered_fraction at budget \d+ = ",
                         rec_block), f"{name}: oracle bon line missing"
        assert re.search(r"elicit_bon sc_recovered_fraction at budget \d+ = ",
                         rec_block), f"{name}: sc bon line missing"
        assert re.search(r"elicit_fewshot recovered_fraction at budget 1 = ",
                         rec_block), f"{name}: fewshot line missing"
        assert (DATA / f"curve{sfx}.csv").exists()
        assert (DATA / f"recovery{sfx}.csv").exists()
        assert (DATA / f"matched_budget{sfx}.csv").exists()
        assert (DATA / f"figure_main{sfx}.png").exists()
    # the gsm8k slice plants a crossover; the math slice plants none
    assert "crossover_k = " in section(ref, "## Crossover (gsm8k)"), \
        "planted gsm8k crossover not detected"
    assert "no crossover detected" in section(ref, "## Crossover (math)"), \
        "math slice should have no crossover"
    print("both slices present, both recovery semantics in the summary")

    step("recompute.py byte-diff against analysis_summary.txt")
    shim = DATA / "recompute.py"
    assert shim.exists(), "run_analysis did not install the recompute shim"
    rec = run([sys.executable, shim], cwd=DATA)
    assert rec.stdout == ref, "recompute output differs from analysis_summary.txt"
    print("byte-identical")

    step("mock project.yaml + paper.md + references.bib for the gate")
    # Paper-side scaffolding exists only so the gate's draft checks have
    # something minimally valid to chew on; the self-test's real subject is
    # the analysis-side contract. If the gate grows NEW paper-side checks
    # (it gained `figures` and `reference_count` on 2026-06-10 alone),
    # extend this scaffolding; analysis-side failures are real bugs.
    (MOCK / "drafts").mkdir(exist_ok=True)
    (MOCK / "project.yaml").write_text(
        'name: rl-elicitation-synthetic-selftest\n'
        'title: "Synthetic self-test of the rl-elicitation analysis layer"\n'
        'question: "Does the analysis layer pass the verify gate end to end?"\n'
        'stage: build\n'
        'status: "synthetic gate-validation artifact"\n'
        'references_bib: references.bib\n', encoding="utf-8")
    # reference_count wants >= 15 draft-cited bib keys.
    n_refs = 16
    bib = "\n".join(
        f"@misc{{mockref{i:02d},\n"
        f"  title = {{Synthetic placeholder reference {i:02d}}},\n"
        f"  author = {{Mock, Author}},\n  year = {{2026}},\n}}\n"
        for i in range(1, n_refs + 1))
    (MOCK / "references.bib").write_text(bib, encoding="utf-8")
    cites = "Placeholder citations: " + " ".join(
        f"[@mockref{i:02d}]" for i in range(1, n_refs + 1)) + "."
    # The paper embeds the summary verbatim (fenced, so the style check
    # skips it) which makes every parsed metric findable at full precision,
    # and references all generated figures, both slices (the figures check
    # wants >= 4 on-disk figures with same-stem .csv + .md sidecars).
    figs = "\n\n".join(
        f"![{stem}{sfx}]({stem}{sfx}.png)"
        for _, (_, _, _, sfx) in SLICES.items()
        for stem in ("figure_main", "figure_passk", "figure_overlap",
                     "figure_recovery"))
    (MOCK / "drafts" / "paper.md").write_text(
        "# Synthetic self-test writeup\n\n"
        "### Gate-validation artifact, not a real paper\n\n"
        "## Results\n\n"
        "The complete analysis summary is reproduced verbatim below.\n\n"
        "```\n" + ref + "```\n\n" + figs + "\n\n" + cites + "\n",
        encoding="utf-8")

    step("verify gate (tools/verify/verify_run.py --skip-network)")
    r = subprocess.run([sys.executable, str(VERIFY), str(MOCK),
                        "--skip-network"], capture_output=True, text=True)
    print(r.stdout)
    report = json.loads((DATA / "gate_report.json").read_text(encoding="utf-8"))
    status = {c["name"]: c["status"] for c in report["checks"]}
    for name in ("recompute", "csv_traceability", "eval_order",
                 "metric_consistency", "figures", "reference_count"):
        assert status[name] == "pass", f"{name}: {status[name]}"
    assert status["artifacts"] in ("pass", "warn"), status["artifacts"]
    assert report["overall"] == "pass", f"gate overall: {report['overall']}"
    assert r.returncode == 0, "verify_run.py exited nonzero"

    step("independent recompute of overlap + sc recovery vs ground truth")
    truth = json.loads((MOCK / "ground_truth.json").read_text(encoding="utf-8"))
    for name, (samples_f, slice_f, rl_only_csv, sfx) in SLICES.items():
        t = truth["slices"][name]
        base_s, rl_s = independent_overlap(DATA / samples_f)
        rl_only = sorted(rl_s - base_s)
        assert rl_only == sorted(t["planted_rl_only"]), \
            f"{name} rl-only mismatch: {rl_only} vs {t['planted_rl_only']}"
        with open(DATA / rl_only_csv, newline="", encoding="utf-8") as fh:
            csv_rl_only = sorted(r["problem_id"] for r in csv.DictReader(fh))
        assert csv_rl_only == rl_only, f"{rl_only_csv} disagrees"
        subset = len(rl_s & base_s) / len(rl_s)
        ov_block = section(ref, f"## Solved-set overlap ({name})")
        m = re.search(r"rl_solved_subset_of_base_fraction = ([0-9.]+)",
                      ov_block)
        assert m, f"{name}: subset fraction missing from summary"
        assert abs(float(m.group(1)) - round(subset, 4)) < 5e-5, \
            f"{name} subset: summary {m.group(1)} vs independent {subset:.6f}"

        rec_block = section(ref, f"## Elicitation recovery, budget-B "
                                 f"selection vs rl pass@1 "
                                 f"({name})")
        mg = re.search(r"rl_minus_base_pass_at_1_gain = ([0-9.]+)", rec_block)
        assert mg and float(mg.group(1)) > 0, f"{name}: positive gain missing"
        msc = re.search(r"elicit_bon sc_recovered_fraction at budget (\d+) = "
                        r"(-?[0-9.]+)", rec_block)
        assert msc, f"{name}: sc headline missing"
        budget, summary_frac = int(msc.group(1)), float(msc.group(2))
        indep = independent_sc_recovery(DATA / samples_f, DATA / slice_f,
                                        budget)
        assert abs(indep - summary_frac) < 5e-5, \
            (f"{name} sc recovery: summary {summary_frac} vs independent "
             f"{indep:.6f}")
        print(f"  {name}: subset {subset:.4f}, rl-only {len(rl_only)}, "
              f"sc@{budget} recovery {indep:.4f} — independent recompute "
              f"agrees")

    print("\nSELF-TEST PASS — all steps green")


if __name__ == "__main__":
    main()
