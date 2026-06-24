"""REPRO_CONTRACT rule-2 sidecars, written at generation time.

Each data file results/real/<name> ships <name>.md with the seven required
fields, every one non-empty. The gate (verify_run.py csv_traceability)
checks presence mechanically; truth is on the writer, which is why this
helper takes the actual command line and resolves the actual git commit at
write time instead of accepting prose from memory.
"""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FIELDS = ["Generated-By", "Command", "Git-Commit", "Seeds",
                   "Source-Data", "Analysis-Command", "Columns"]


def git_commit(repo_dir=PROJECT_ROOT):
    try:
        r = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "none (not a git repository at generation time)"


def current_command():
    """The actual invocation, for the Command field."""
    return Path(sys.executable).name + " " + " ".join(sys.argv)


def write_sidecar(data_path, *, generated_by, command, seeds, source_data,
                  analysis_command, columns, title=None, note=None,
                  repo_dir=PROJECT_ROOT):
    """Write <data_path>.md. `columns` is a list of "name: description with
    units" strings, rendered as continuation lines under Columns: (the
    multi-line shape the gate's sidecar parser accepts)."""
    data_path = Path(data_path)
    lines = [f"# {data_path.name} — sidecar (REPRO_CONTRACT)"
             if title is None else f"# {title}", ""]
    lines.append(f"Generated-By: {generated_by}")
    lines.append(f"Command: {command}")
    lines.append(f"Git-Commit: {git_commit(repo_dir)}")
    lines.append(f"Seeds: {seeds}")
    lines.append(f"Source-Data: {source_data}")
    lines.append(f"Analysis-Command: {analysis_command}")
    lines.append("Columns:")
    for col in columns:
        lines.append(f"- {col}")
    if note:
        lines.append("")
        lines.append(note)
    out = data_path.with_name(data_path.name + ".md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
