#!/usr/bin/env python3
"""Gate-facing recompute (REPRO_CONTRACT rule 4): rebuild every number in
analysis_summary.txt from samples.csv alone and print the summary to stdout.

    python3 recompute.py | diff - analysis_summary.txt    # must be empty

Single source of truth: this shim delegates to the project's
analysis/summarize.py (compute_all + build_summary), the exact code path
that wrote analysis_summary.txt, so agreement is by construction rather
than by a parallel implementation kept in sync by hand. The analysis
package is located by walking up from this file, which works from the real
results/real/ and from any synthetic copy under tests/out/.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
root = next((p for p in HERE.parents if (p / "analysis" / "passk.py").exists()),
            None)
if root is None:
    sys.exit(f"cannot locate the analysis package above {HERE}")
sys.path.insert(0, str(root))

from analysis.summarize import build_summary, compute_all  # noqa: E402

sys.stdout.write(build_summary(compute_all(HERE)))
