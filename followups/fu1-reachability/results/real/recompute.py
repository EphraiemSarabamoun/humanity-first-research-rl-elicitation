#!/usr/bin/env python3
"""Gate-facing recompute (REPRO_CONTRACT rule 4): rebuild every number in
analysis_summary.txt from samples_fu1.csv (+ parent_overlap_fu1.csv) alone and
print the summary to stdout.

    python3 recompute.py | diff - analysis_summary.txt    # must be empty

Delegates to analysis/fu1_analysis.py (compute_all + build_summary), the exact
code path that wrote analysis_summary.txt, so agreement is by construction.
The analysis package is located by walking up from this file.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
root = next((p for p in HERE.parents
            if (p / "analysis" / "fu1_analysis.py").exists()), None)
if root is None:
    sys.exit(f"cannot locate the fu1 analysis package above {HERE}")
sys.path.insert(0, str(root / "analysis"))

from fu1_analysis import build_summary, compute_all  # noqa: E402

sys.stdout.write(build_summary(compute_all(HERE)))
