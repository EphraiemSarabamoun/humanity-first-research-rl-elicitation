"""Per-slice figures: figure_main<suffix>.png (three panels: pass@k curves
with CIs, solved-set structure, recovery bars) plus each panel standalone.
Per the standing rule every figure ships with its source CSVs (curve,
overlap, recovery, all sidecar'd) and a same-stem .csv + .md written by
run_analysis.py. The gsm8k slice keeps the original unsuffixed names; the
math slice appends _math.

The recovery panel shows BOTH selector semantics for best-of-N (oracle
ceiling vs self-consistency majority vote) next to the few-shot budget-1
bar, per the 2026-06-10 both-semantics adjudication.

Standalone regen (all slices present in the data dir):
    ~/projects/Claudius_Maximus/.venv/bin/python analysis/make_figure.py \
        --data-dir results/real
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.io import ARM_ORDER  # noqa: E402
else:
    from .io import ARM_ORDER

ARM_COLORS = {"base": "C0", "rl": "C3", "elicit_fewshot": "C2",
              "elicit_bon": "C4"}
ARM_LABELS = {"base": "base", "rl": "rl", "elicit_fewshot": "few-shot",
              "elicit_bon": "best-of-N"}
# (arm, selector) bars for the recovery panel, in display order.
RECOVERY_BARS = [("elicit_fewshot", "oracle", "few-shot", "C2"),
                 ("elicit_bon", "oracle", "best-of-N\n(oracle ceiling)", "C4"),
                 ("elicit_bon", "sc", "best-of-N\n(majority vote)", "C5")]


def _panel_curves(ax, sres):
    for arm in ARM_ORDER:
        cu = sres["curves"][arm]
        mask = cu["n_prob"] > 0
        if not mask.any():
            continue
        k, p = cu["k"][mask], cu["point"][mask]
        ax.plot(k, p, marker="o", ms=4, color=ARM_COLORS[arm],
                label=ARM_LABELS[arm])
        ax.fill_between(k, cu["lo"][mask], cu["hi"][mask],
                        color=ARM_COLORS[arm], alpha=0.15, lw=0)
    if sres["crossover"] is not None:
        ax.axvline(sres["crossover"], color="grey", ls=":", lw=1)
        ax.annotate(f"crossover k={sres['crossover']}",
                    xy=(sres["crossover"], 0.05), fontsize=8, color="grey",
                    rotation=90, va="bottom", ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(sres["curves"]["base"]["k"]))
    ax.set_xticklabels([str(int(k)) for k in sres["curves"]["base"]["k"]])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("k (samples per problem)")
    ax.set_ylabel("pass@k")
    ax.set_title("Pass@k with 95% bootstrap CIs")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def _panel_overlap(ax, sres):
    ov = sres["overlap"]
    cats = ["both", "base only", "rl only", "neither"]
    counts = [ov["n_both"], ov["n_base_only"], ov["n_rl_only"],
              ov["n_neither"]]
    colors = ["C7", "C0", "C3", "lightgrey"]
    bars = ax.bar(cats, counts, color=colors)
    for b, v in zip(bars, counts):
        ax.annotate(str(v), xy=(b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", fontsize=9)
    sf = ov["subset_fraction"]
    sub = ("subset fraction undefined" if sf is None
           else f"rl-solved also base-solvable: {sf:.3f}")
    ax.set_title(f"Solved-set structure (base vs rl)\n{sub}", fontsize=10)
    ax.set_ylabel("# problems")
    ax.grid(alpha=0.25, axis="y")


def _panel_recovery(ax, sres):
    rec = sres["recovery"]
    if not rec["defined"]:
        ax.text(0.5, 0.5, "rl pass@1 gain <= 0\nrecovery undefined",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Elicitation recovery")
        ax.set_xticks([])
        return
    xs, heights, errs, labels, colors = [], [], [[], []], [], []
    for i, (arm, selector, label, color) in enumerate(RECOVERY_BARS):
        h = rec["headline"][arm][selector]
        xs.append(i)
        heights.append(h["frac"])
        errs[0].append(max(0.0, h["frac"] - h["lo"]) if "lo" in h else 0.0)
        errs[1].append(max(0.0, h["hi"] - h["frac"]) if "hi" in h else 0.0)
        labels.append(f"{label}\n(budget {h['budget']})")
        colors.append(color)
    ax.bar(xs, heights, color=colors,
           yerr=errs if any(errs[0] + errs[1]) else None, capsize=4)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(1.0, color="grey", ls="--", lw=1)
    ax.annotate("full recovery", xy=(0.98, 1.0), xycoords=("axes fraction", "data"),
                xytext=(0, 3), textcoords="offset points", ha="right",
                fontsize=8, color="grey")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("fraction of rl pass@1 gain recovered")
    ax.set_title(f"Matched-compute recovery (gain {rec['gain']:.3f})")
    ax.grid(alpha=0.25, axis="y")


def render(sres, out_path):
    """The 3-panel main figure for one slice."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    _panel_curves(axes[0], sres)
    _panel_overlap(axes[1], sres)
    _panel_recovery(axes[2], sres)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _single(panel_fn, sres, out_path, figsize=(5.4, 4.6)):
    fig, ax = plt.subplots(figsize=figsize)
    panel_fn(ax, sres)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return Path(out_path)


def render_slice(sres, out_dir, suffix=""):
    """figure_main<suffix>.png plus the three panels as standalone figures,
    for ONE slice (the verify gate's figures check wants paper-referencable
    figures, each with a same-stem .csv + .md; run_analysis writes those)."""
    out_dir = Path(out_dir)
    return [
        render(sres, out_dir / f"figure_main{suffix}.png"),
        _single(_panel_curves, sres, out_dir / f"figure_passk{suffix}.png"),
        _single(_panel_overlap, sres, out_dir / f"figure_overlap{suffix}.png"),
        _single(_panel_recovery, sres, out_dir / f"figure_recovery{suffix}.png"),
    ]


def slice_suffix(name):
    return "" if name == "gsm8k" else f"_{name}"


def render_all(res, out_dir):
    """All slices. Kept as the public entry point for regen."""
    written = []
    for name, sres in res["slices"].items():
        written.extend(render_slice(sres, out_dir, slice_suffix(name)))
    return written


def main():
    from analysis.summarize import compute_all
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "results" / "real")
    args = ap.parse_args()
    res = compute_all(args.data_dir)
    for p in render_all(res, args.data_dir):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
