"""COMBINED integration test: eval runner (mock backend) for BOTH slices
into ONE data dir, through the full analysis, the recompute gate, and the
selector — the exact chain tonight's real run uses. This is the test that
the 2026-06-10 seam bug (runner writing MATH to math_supplementary/ while
the analysis expected samples_math.csv in results/real/) slipped past,
because each side was only ever tested in isolation.

    ~/projects/Claudius_Maximus/.venv/bin/python tests/run_eval_plumbing_test.py

Chain: real eval_slice.csv + eval_slice_math.csv (copied, read-only
sources) -> eval_runner sanity-check + make-fewshot + four arms + merge,
PER SLICE, all into one mock dir -> per-file row/schema checks -> resume
idempotency per slice -> analysis run_analysis.py ONCE over both slices ->
summary structure (per-slice sections, BOTH recovery semantics lines) ->
recompute.py byte-diff -> REAL gate checks (recompute, csv_traceability,
eval_order) imported from tools/verify -> selector.py per-slice outputs ->
selector-vs-analysis sc agreement per slice. Everything lands under
tests/out/evalmock/, never results/real/.
"""
import csv
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MOCK = PROJECT_ROOT / "tests" / "out" / "evalmock"
DATA = MOCK / "results" / "real"
RUNNER = PROJECT_ROOT / "eval" / "eval_runner.py"
VERIFY = Path.home() / "projects" / "Claudius_Maximus" / "tools" / "verify" \
    / "verify_run.py"

# slice -> (eval slice file, merged samples file, selector output, arm ks)
SLICES = {
    "gsm8k": {"slice_csv": "eval_slice.csv", "samples": "samples.csv",
              "selector": "selector_recovery.csv", "n_problems": 200,
              "ks": {"base": 32, "rl": 32, "elicit_fewshot": 4,
                     "elicit_bon": 8}},
    "math": {"slice_csv": "eval_slice_math.csv", "samples": "samples_math.csv",
             "selector": "selector_recovery_math.csv", "n_problems": 200,
             "ks": {"base": 16, "rl": 16, "elicit_fewshot": 2,
                    "elicit_bon": 4}},
}

STEP = 0


def step(msg):
    global STEP
    STEP += 1
    print(f"\n[{STEP}] {msg}")


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       **kw)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise AssertionError(f"command failed ({r.returncode}): {cmd}")
    return r


def runner_cmd(slice_name, *args):
    spec = SLICES[slice_name]
    return [sys.executable, RUNNER, *args,
            "--slice", slice_name,
            "--backend", "mock",
            "--out-dir", str(DATA),
            "--eval-slice", str(DATA / spec["slice_csv"]),
            "--exemplars-file",
            str(MOCK / f"fewshot_exemplars_{slice_name}.json")]


def gate_check(name):
    """Run one of the REAL verify gate's analysis-side checks on the mock
    data dir (imported from tools/verify, not reimplemented here)."""
    spec = importlib.util.spec_from_file_location("verify_run", VERIFY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, f"check_{name}")
    return fn(DATA)


def section(text, header):
    i = text.index(header)
    j = text.find("\n## ", i + 1)
    return text[i:j if j != -1 else len(text)]


def main():
    step("fresh mock dir + copies of BOTH real eval slices (read-only)")
    assert "tests/out" in str(MOCK), MOCK
    if MOCK.exists():
        shutil.rmtree(MOCK)
    DATA.mkdir(parents=True)
    for spec in SLICES.values():
        shutil.copy(PROJECT_ROOT / "results" / "real" / spec["slice_csv"],
                    DATA / spec["slice_csv"])

    step("sanity-check subcommand (mock: identical by construction)")
    r = run(runner_cmd("gsm8k", "sanity-check"))
    assert "PASS" in r.stdout, r.stdout[-300:]

    for name, spec in SLICES.items():
        step(f"runner, slice {name}: exemplars + 4 arms + merge into the "
             f"SHARED data dir")
        run(runner_cmd(name, "make-fewshot"))
        for arm, k in spec["ks"].items():
            run(runner_cmd(name, "generate", "--arm", arm, "--k", str(k)))
        run(runner_cmd(name, "merge"))

    step("per-file row counts + schema sanity (both merged files present)")
    for name, spec in SLICES.items():
        path = DATA / spec["samples"]
        assert path.exists(), f"{spec['samples']} not written"
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        expect = spec["n_problems"] * sum(spec["ks"].values())
        assert len(rows) == expect, \
            f"{name}: {len(rows)} rows, expected {expect}"
        assert (DATA / f"{spec['samples']}.md").exists(), \
            f"{name}: samples sidecar missing"
        assert "answer" in rows[0], f"{name}: answer column missing"
        orders = {int(r["eval_order"]) for r in rows}
        assert orders == set(range(expect)), \
            f"{name}: eval_order not a clean per-file 0..N-1"
        prefixes = {r["problem_id"].split("-")[0] for r in rows}
        assert len(prefixes) == 1, \
            f"{name}: slice files must not mix problem universes: {prefixes}"
    leftovers = [p.name for p in DATA.glob("*math_supplementary*")]
    assert not leftovers, f"math_supplementary remnants: {leftovers}"

    step("resume idempotency per slice: rerun one arm, expect zero new rows")
    for name, spec in SLICES.items():
        arm = "base"
        r = run(runner_cmd(name, "generate", "--arm", arm, "--k",
                           str(spec["ks"][arm])))
        assert "complete: 0 new rows" in r.stdout, \
            f"{name} resume not idempotent: {r.stdout[-300:]}"

    step("ONE analysis over both slices")
    run([sys.executable, PROJECT_ROOT / "analysis" / "run_analysis.py",
         "--data-dir", DATA])
    ref = (DATA / "analysis_summary.txt").read_text(encoding="utf-8")
    for name in SLICES:
        rec_block = section(ref, f"## Matched-compute elicitation recovery "
                                 f"({name})")
        assert re.search(r"elicit_bon recovered_fraction at budget \d+ = ",
                         rec_block), f"{name}: oracle bon headline missing"
        assert re.search(r"elicit_bon sc_recovered_fraction at budget \d+ = ",
                         rec_block), f"{name}: sc bon headline missing"
        assert "rl_minus_base_pass_at_1_gain" in rec_block, \
            f"{name}: gain line missing"
    print("summary carries per-slice sections with BOTH recovery semantics")

    step("recompute.py byte-diff")
    rec = run([sys.executable, DATA / "recompute.py"], cwd=DATA)
    assert rec.stdout == ref, "recompute differs from analysis_summary.txt"
    print("byte-identical")

    step("REAL gate checks on the mock dir (imported from tools/verify)")
    for check_name in ("recompute", "csv_traceability", "eval_order"):
        res = gate_check(check_name)
        assert res["status"] == "pass", f"{check_name}: {res['detail']}"
        print(f"  {check_name}: pass — {res['detail'][:90]}")

    step("self-consistency selector, per-slice outputs")
    r = run([sys.executable, PROJECT_ROOT / "eval" / "selector.py",
             "--data-dir", DATA])
    print(r.stdout.strip()[-300:])
    for name, spec in SLICES.items():
        assert (DATA / spec["selector"]).exists(), \
            f"{spec['selector']} missing"
        assert (DATA / f"{spec['selector']}.md").exists(), \
            f"{spec['selector']} sidecar missing"

    step("selector-vs-analysis sc agreement per slice (budgets >= 2; "
         "budget 1 differs by design: analysis uses the c/n estimator)")
    for name, spec in SLICES.items():
        rec_csv = "recovery.csv" if name == "gsm8k" else f"recovery_{name}.csv"
        with open(DATA / rec_csv, newline="", encoding="utf-8") as fh:
            rec_rows = {(r["arm"], r["budget"]): r for r in csv.DictReader(fh)
                        if r["selector"] == "sc" and int(r["budget"]) >= 2}
        with open(DATA / spec["selector"], newline="",
                  encoding="utf-8") as fh:
            sel_rows = {(r["arm"], r["budget"]): r for r in
                        csv.DictReader(fh)}
        assert rec_rows, f"{name}: no sc rows in {rec_csv}"
        for key, rr in rec_rows.items():
            assert key in sel_rows, f"{name}: selector missing {key}"
            d = abs(float(rr["success_rate"])
                    - float(sel_rows[key]["maj_at_budget"]))
            assert d < 1e-9, f"{name}: maj mismatch at {key}: {d}"
        print(f"  {name}: {len(rec_rows)} sc rows agree across the two "
              f"implementations")

    print("\nEVAL PLUMBING TEST PASS — combined two-slice chain green")


if __name__ == "__main__":
    main()
