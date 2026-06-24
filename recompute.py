#!/usr/bin/env python3
"""Recompute the full analysis summary from per-example data alone.

Canonical entrypoint (REPRO_CONTRACT rule 4). Reads ONLY
<data-dir>/samples.csv, recomputes every reported number (pass@k curves,
crossover, solved-set overlap, matched-compute recovery) and prints the
analysis_summary.txt content to stdout, byte-identical to what
analysis/run_analysis.py wrote, because both go through the same
compute_all + build_summary code path in analysis/summarize.py.

    python3 recompute.py                  # data dir = results/real/
    python3 recompute.py --data-dir DIR
    python3 recompute.py --write          # also rewrite DIR/analysis_summary.txt

Gate usage (results/real/recompute.py is a thin shim over the same code):
    cd results/real && python3 recompute.py | diff - analysis_summary.txt
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from analysis.summarize import build_summary, compute_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "results" / "real")
    ap.add_argument("--write", action="store_true",
                    help="also rewrite <data-dir>/analysis_summary.txt")
    args = ap.parse_args()
    text = build_summary(compute_all(args.data_dir))
    sys.stdout.write(text)
    if args.write:
        (args.data_dir / "analysis_summary.txt").write_text(
            text, encoding="utf-8")


if __name__ == "__main__":
    main()
