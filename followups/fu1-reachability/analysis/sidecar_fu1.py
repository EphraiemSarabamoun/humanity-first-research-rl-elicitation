"""REPRO_CONTRACT sidecar writer for the fu1 follow-up. Every generated CSV
(and figure) gets a <name>.md next to it at generation time, recording the
generator, command, git commit, seeds, source data, and column meanings, so a
human can reproduce the artifact from the per-example file alone."""
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT)).decode().strip()
    except Exception:
        return "unknown"


def write_sidecar(path, res, description, cols, generator="analysis/fu1_analysis.py"):
    path = Path(path)
    seeds = ("42 (np.random.default_rng for the problem bootstrap, consumed "
             "group-by-group in the order target, positive_control, "
             "negative_control; per-sample generation seeds live in the "
             "'seed' column of samples_fu1.csv)")
    body = [f"# {path.name} — sidecar (REPRO_CONTRACT)", "",
            f"Generated-By: {generator}",
            "Command: cd followups/fu1-reachability/results/real && python3 recompute.py",
            f"Git-Commit: {git_commit()}",
            f"Seeds: {seeds}",
            "Source-Data: samples_fu1.csv (per-example high-k BASE-arm rows; "
            "schema in SCHEMA_fu1.md) and parent_overlap_fu1.csv (parent run "
            "k=64 base/rl correct counts) in this directory",
            "Analysis-Command: cd <this dir> && python3 recompute.py | diff - "
            "analysis_summary.txt   (empty diff = reproduced)",
            f"Description: {description}",
            "Columns:"]
    for c in cols:
        body.append(f"- {c}")
    path.with_suffix(path.suffix + ".md").write_text("\n".join(body) + "\n",
                                                     encoding="utf-8")
