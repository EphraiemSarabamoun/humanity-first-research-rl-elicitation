"""Per-problem solved-set structure across arms.

"Solved" for a problem in an arm = at least one correct sample among that
arm's samples for the problem (solved-at-some-k within the available
samples; for base/rl at the full design budget this is solved-at-k<=128).

The subset test: what fraction of rl-solved problems does the base model
also solve within its samples. The contrapositive list (problems rl solves
that base never does) is written out explicitly to rl_only_problems.csv.
"""
import pandas as pd

from .io import ARM_ORDER


def overlap_table(stats):
    """One row per problem (union over arms, ordered by first appearance in
    ARM_ORDER then analysis order), with n_/c_/solved_ per arm. Problems
    missing from an arm get n=0, c=0, solved=0."""
    order, seen = [], set()
    for arm in ARM_ORDER:
        for pid in stats[arm]["problem_id"]:
            if pid not in seen:
                seen.add(pid)
                order.append(pid)
    indexed = {arm: stats[arm].set_index("problem_id") for arm in ARM_ORDER}
    rows = []
    for pid in order:
        row = {"problem_id": pid}
        for arm in ARM_ORDER:
            if pid in indexed[arm].index:
                n = int(indexed[arm].loc[pid, "n"])
                c = int(indexed[arm].loc[pid, "c"])
            else:
                n, c = 0, 0
            row[f"n_{arm}"] = n
            row[f"c_{arm}"] = c
            row[f"solved_{arm}"] = int(c > 0)
        rows.append(row)
    return pd.DataFrame(rows)


def overlap_metrics(table):
    """Counts, the subset fraction, and the explicit rl-only / base-only
    problem lists (in table order, deterministic)."""
    solved = {arm: table.loc[table[f"solved_{arm}"] == 1, "problem_id"].tolist()
              for arm in ARM_ORDER}
    base_set, rl_set = set(solved["base"]), set(solved["rl"])
    both = [p for p in solved["rl"] if p in base_set]
    rl_only = [p for p in solved["rl"] if p not in base_set]
    base_only = [p for p in solved["base"] if p not in rl_set]
    n_problems = len(table)
    neither = n_problems - len(base_set | rl_set)
    subset_fraction = (len(both) / len(solved["rl"])) if solved["rl"] else None
    return {
        "n_problems": n_problems,
        "n_base_solved": len(solved["base"]),
        "n_rl_solved": len(solved["rl"]),
        "n_both": len(both),
        "n_rl_only": len(rl_only),
        "n_base_only": len(base_only),
        "n_neither": neither,
        "rl_only_ids": rl_only,
        "base_only_ids": base_only,
        "subset_fraction": subset_fraction,
        "solved": solved,
    }
