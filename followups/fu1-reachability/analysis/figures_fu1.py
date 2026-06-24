"""Figures for the fu1 follow-up. Five figures, each with a CSV of the exact
plotted data and a .md sidecar written at generation time:

  figure_main.png        group pass@k curves (target / positive / negative), CI bands
  figure_passk_targets   the 6 targets' individual pass@k curves vs the group mean
  figure_solve_rate      per-problem high-k base solve-rate, grouped/colored
  figure_overlap         base-vs-RL solved-set overlap (parent rl k=64 vs high-k base)
  figure_reachable       reachable-vs-cheaply-selectable schematic with live counts

Run:  python3 figures_fu1.py <data_dir>
Reads only the per-example files via fu1_analysis.compute_all, so the figures
trace to the same source data as every summary number.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fu1_analysis import (GROUPS, GROUP_LABEL, K_GRID, compute_all,  # noqa: E402
                          pass_at_k)
from sidecar_fu1 import write_sidecar  # noqa: E402

COLOR = {"target": "#c1121f", "positive_control": "#2a9d8f",
         "negative_control": "#6c757d"}


def _csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def fig_main(data_dir, res):
    c = res["curves"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    rows = []
    for g in GROUPS:
        cu = c[g]
        ks = [k for k, n in zip(K_GRID, cu["n_prob"]) if n > 0]
        pt = [cu["point"][i] for i, n in enumerate(cu["n_prob"]) if n > 0]
        lo = [cu["lo"][i] for i, n in enumerate(cu["n_prob"]) if n > 0]
        hi = [cu["hi"][i] for i, n in enumerate(cu["n_prob"]) if n > 0]
        ax.plot(ks, pt, "-o", color=COLOR[g], label=GROUP_LABEL[g], lw=2, ms=4)
        ax.fill_between(ks, lo, hi, color=COLOR[g], alpha=0.15)
        for k, p, l, h in zip(ks, pt, lo, hi):
            rows.append([g, k, f"{p:.6f}", f"{l:.6f}", f"{h:.6f}"])
    ax.axvline(64, color="k", ls=":", lw=1, alpha=0.6)
    ax.text(64, ax.get_ylim()[1] * 0.02, " parent k=64", fontsize=8, alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("samples k (log scale)")
    ax.set_ylabel("pass@k (base model)")
    ax.set_title("Base-model pass@k vs budget: targets, positive, negative controls")
    ax.legend(loc="center left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(data_dir / "figure_main.png", dpi=150)
    plt.close(fig)
    _csv(data_dir / "figure_main.csv",
         ["group", "k", "pass_at_k", "ci_lo", "ci_hi"], rows)
    write_sidecar(data_dir / "figure_main.csv", res,
                  "plotted data for figure_main.png: base pass@k curve per "
                  "control group with problem-bootstrap 95% CI band; dotted "
                  "line marks the parent run's k=64 budget",
                  cols=["group", "k", "pass_at_k", "ci_lo", "ci_hi"])
    # figure .md companion (matches REQUIRED_ARTIFACTS naming used by parent)
    (data_dir / "figure_main.md").write_text(
        (data_dir / "figure_main.csv.md").read_text(encoding="utf-8"),
        encoding="utf-8")


def fig_passk_targets(data_dir, res):
    targets = [p for p in res["per_problem"] if p["control_group"] == "target"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    rows = []
    for p in targets:
        ks = [k for k in K_GRID if k <= p["n"]]
        pk = [pass_at_k(p["n"], p["c"], k) for k in ks]
        ax.plot(ks, pk, "-o", lw=1.3, ms=3,
                label=f"{p['problem_id']} (c={p['c']}/{p['n']})")
        for k, v in zip(ks, pk):
            rows.append([p["problem_id"], k, f"{v:.6f}", p["c"], p["n"]])
    cu = res["curves"]["target"]
    ks = [k for k, n in zip(K_GRID, cu["n_prob"]) if n > 0]
    pt = [cu["point"][i] for i, n in enumerate(cu["n_prob"]) if n > 0]
    ax.plot(ks, pt, "k--", lw=2.2, label="target group mean")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("samples k (log scale)")
    ax.set_ylabel("pass@k (base model)")
    ax.set_title("The 6 RL-only targets: does the base reach them at higher k?")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(data_dir / "figure_passk_targets.png", dpi=150)
    plt.close(fig)
    _csv(data_dir / "figure_passk_targets.csv",
         ["problem_id", "k", "pass_at_k", "c_base_hi", "n_base_hi"], rows)
    write_sidecar(data_dir / "figure_passk_targets.csv", res,
                  "per-target base pass@k curves plus the target-group mean "
                  "(dashed) for figure_passk_targets.png",
                  cols=["problem_id", "k", "pass_at_k",
                        "c_base_hi: correct base samples at high k",
                        "n_base_hi: total base samples"])


def fig_solve_rate(data_dir, res):
    pp = res["per_problem"]
    order = sorted(pp, key=lambda p: (GROUPS.index(p["control_group"]),
                                      -p["solve_rate"], p["problem_id"]))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xs = np.arange(len(order))
    vals = [p["solve_rate"] for p in order]
    cols = [COLOR[p["control_group"]] for p in order]
    ax.bar(xs, vals, color=cols)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylabel("high-k base solve rate (c/n, symlog)")
    ax.set_xlabel("problem (grouped: targets | positive control | negative control)")
    ax.set_title("Per-problem base solve rate at high k")
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=COLOR[g], label=GROUP_LABEL[g])
                       for g in GROUPS], loc="upper right")
    ax.set_xticks([])
    fig.tight_layout()
    fig.savefig(data_dir / "figure_solve_rate.png", dpi=150)
    plt.close(fig)
    _csv(data_dir / "figure_solve_rate.csv",
         ["plot_x", "problem_id", "control_group", "solve_rate", "c_base_hi",
          "n_base_hi"],
         [[i, p["problem_id"], p["control_group"], f"{p['solve_rate']:.6f}",
           p["c"], p["n"]] for i, p in enumerate(order)])
    write_sidecar(data_dir / "figure_solve_rate.csv", res,
                  "per-problem high-k base solve rate (bar heights) for "
                  "figure_solve_rate.png, in plotted left-to-right order",
                  cols=["plot_x: bar position", "problem_id", "control_group",
                        "solve_rate: c_base_hi/n_base_hi", "c_base_hi",
                        "n_base_hi"])


def fig_overlap(data_dir, res):
    s = res["stats"]
    targets = [p for p in res["per_problem"] if p["control_group"] == "target"]
    neg = [p for p in res["per_problem"] if p["control_group"] == "negative_control"]
    # The 6 targets: rl solved at k=64 (all), base solved at k=64 (none, by
    # construction), base solved at high k (the new measurement).
    cats = ["RL solved\n(parent k=64)", "Base solved\n(parent k=64)",
            f"Base solved\n(high k={s['n_per_problem']})"]
    vals = [sum(1 for p in targets if p["parent_c_rl"] > 0),
            sum(1 for p in targets if p["parent_c_base"] > 0),
            s["targets_solved_hi"]]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    bars = ax.bar(cats, vals, color=["#264653", "#e9c46a", "#c1121f"])
    ax.bar_label(bars)
    ax.set_ylabel("number of the 6 RL-only target problems")
    ax.set_ylim(0, max(6, max(vals)) + 0.6)
    ax.set_title("Base-vs-RL overlap on the 6 RL-only targets")
    fig.tight_layout()
    fig.savefig(data_dir / "figure_overlap.png", dpi=150)
    plt.close(fig)
    _csv(data_dir / "figure_overlap.csv", ["category", "n_target_problems"],
         [[cats[i].replace("\n", " "), vals[i]] for i in range(3)])
    write_sidecar(data_dir / "figure_overlap.csv", res,
                  "counts behind figure_overlap.png: of the 6 RL-only targets, "
                  "how many each condition solves",
                  cols=["category: which condition",
                        "n_target_problems: count of the 6 targets solved"])


def fig_reachable(data_dir, res):
    """Schematic: base reachable set (within budget) vs the cheaply-selectable
    set (single sample / pass@1). The RL-only targets sit in the gap between
    pass@1 and pass@high-k; the negative-control sits outside even pass@high-k.
    Counts are live from the data."""
    s = res["stats"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    from matplotlib.patches import Ellipse, FancyBboxPatch
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 9.2, 9.2, boxstyle="round,pad=0.1",
                                fc="#f1f1f1", ec="#999"))
    ax.add_patch(Ellipse((5, 5), 8.2, 7.2, fc="#cfe8e3", ec="#2a9d8f", lw=2))
    ax.add_patch(Ellipse((4, 5), 4.6, 4.4, fc="#a8d8d0", ec="#1d6f64", lw=2))
    ax.text(5, 9.05, "all MATH problems", ha="center", fontsize=10, color="#555")
    ax.text(4, 6.6, "cheaply selectable\n(base pass@1)", ha="center",
            fontsize=9, color="#13433c")
    ax.text(6.7, 7.3, "base reachable\nwithin high k", ha="center", fontsize=9,
            color="#13433c")
    tg_solved = s["targets_solved_hi"]
    tg_unsolved = s["n_targets"] - tg_solved
    # targets reached: in the reachable ring but outside pass@1; unsolved: outside ring
    ax.scatter([6.6], [4.6], s=260, marker="*", color="#c1121f", zorder=5,
               edgecolor="k")
    ax.text(6.6, 3.9, f"{tg_solved}/{s['n_targets']} RL-only targets\n"
            "reachable-but-rare", ha="center", fontsize=8.5, color="#c1121f")
    if tg_unsolved:
        ax.scatter([9.0], [2.2], s=260, marker="X", color="#7b2cbf", zorder=5,
                   edgecolor="k")
        ax.text(9.0, 1.4, f"{tg_unsolved}/{s['n_targets']} targets\noutside",
                ha="center", fontsize=8.5, color="#7b2cbf")
    ax.scatter([9.1], [8.3], s=120, marker="s", color="#6c757d", zorder=5,
               edgecolor="k")
    ax.text(8.0, 8.9, f"negative control: "
            f"{s['neg_solved_hi']}/{s['n_neg']} reached", ha="center",
            fontsize=8.5, color="#444")
    ax.set_title("Reachable vs cheaply-selectable: where the RL-only targets land")
    fig.tight_layout()
    fig.savefig(data_dir / "figure_reachable.png", dpi=150)
    plt.close(fig)
    _csv(data_dir / "figure_reachable.csv", ["region", "count", "of_total"],
         [["targets_reachable_within_high_k", tg_solved, s["n_targets"]],
          ["targets_outside_within_high_k", tg_unsolved, s["n_targets"]],
          ["negative_control_reached_high_k", s["neg_solved_hi"], s["n_neg"]]])
    write_sidecar(data_dir / "figure_reachable.csv", res,
                  "live counts annotating the reachable-vs-selectable schematic "
                  "figure_reachable.png (a conceptual diagram; only the counts "
                  "are data)",
                  cols=["region: which part of the schematic",
                        "count: number of problems there",
                        "of_total: group size"])


def main(data_dir):
    data_dir = Path(data_dir)
    res = compute_all(data_dir)
    fig_main(data_dir, res)
    fig_passk_targets(data_dir, res)
    fig_solve_rate(data_dir, res)
    fig_overlap(data_dir, res)
    fig_reachable(data_dir, res)
    print(f"wrote 5 figures + CSV/md sidecars to {data_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
