"""Report follower/following distributions from SAVED adaptive simulations.

Run from project root:
    python scripts/report_adaptive_degrees.py
    python scripts/report_adaptive_degrees.py --results results/adaptive

Only human-to-human directed edges are counted: an edge i -> j means i follows j.
Reports the initial (t=0) and final saved network for every condition/q/replicate.
No networks are generated and no simulations are rerun.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


FILE_RE = re.compile(r"(?P<condition>.+)_rep(?P<replicate>\d+)\.npz$")
STATS = ("mean", "median", "p25", "p75", "p95", "p99", "maximum")


def degree_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Return descriptive statistics of human accounts' follower/following counts."""
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_p99": float(np.percentile(values, 99)),
        f"{prefix}_maximum": float(np.max(values)),
    }


def describe_snapshot(followees: np.ndarray, n_humans: int) -> dict[str, float]:
    """Compute degrees of the induced human-only directed follower graph.

    Row i lists the IDs followed by node i, padded with -1. Humans are the
    first n_humans rows/IDs. Bots are excluded as followers AND followees.
    """
    if followees.ndim != 2 or followees.shape[0] < n_humans or n_humans < 1:
        raise ValueError("Snapshot has an invalid followee matrix or n_humans")
    human_rows = followees[:n_humans]
    valid = (human_rows >= 0) & (human_rows < n_humans)
    following = valid.sum(axis=1)
    followers = np.bincount(human_rows[valid], minlength=n_humans)
    assert int(following.sum()) == int(followers.sum())
    return {
        "human_nodes": n_humans,
        "human_edges": int(following.sum()),
        **degree_stats(followers, "followers"),
        **degree_stats(following, "following"),
    }


def extract_rows(path: Path, step_choice: str) -> list[dict]:
    match = FILE_RE.fullmatch(path.name)
    if match is None:
        return []

    with np.load(path, allow_pickle=False) as saved:
        n_h = int(saved["n_humans"])
        steps = int(saved["steps"])
        q = float(saved["q"])
        states = [("initial", 0), ("final", steps)]
        if step_choice != "both":
            states = [item for item in states if item[0] == step_choice]

        results = []
        for state, step in states:
            key = f"followees_t{step}"
            if key not in saved.files:
                raise KeyError(
                    f"{path}: missing {key}. Enable output.save_edge_snapshots_at "
                    f"for 0 and last, then rerun the simulation."
                )
            results.append({
                "replicate": int(match.group("replicate")),
                "q": q,
                "condition": match.group("condition"),
                "state": state,
                "timestep": step,
                **describe_snapshot(saved[key], n_h),
            })
        return results


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    """Average each per-network statistic across replicates (do not pool nodes)."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["q"], row["condition"], row["state"])].append(row)

    summary = []
    for (q, condition, state), members in sorted(grouped.items()):
        record = {
            "q": q,
            "condition": condition,
            "state": state,
            "replicates": len(members),
            "human_nodes": int(members[0]["human_nodes"]),
        }
        for metric in ("human_edges", *[f"{side}_{stat}"
                       for side in ("followers", "following") for stat in STATS]):
            record[metric] = float(np.mean([m[metric] for m in members]))
        summary.append(record)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure saved adaptive network degrees")
    parser.add_argument("--results", type=Path, default=Path("results/adaptive"),
                        help="Directory containing q_*/*.npz (default: results/adaptive)")
    parser.add_argument("--step", choices=("initial", "final", "both"), default="both",
                        help="Measure initial and/or final network (default: both)")
    args = parser.parse_args()

    files = sorted(args.results.glob("q_*/*_rep*.npz"))
    if not files:
        parser.error(f"No result files found under {args.results}/q_*/*.npz")

    all_rows: list[dict] = []
    for path in files:
        try:
            all_rows.extend(extract_rows(path, args.step))
        except (KeyError, ValueError) as exc:
            parser.error(str(exc))

    if not all_rows:
        parser.error("No matching adaptive result files found")

    summary = summarize(all_rows)
    args.results.mkdir(parents=True, exist_ok=True)
    per_run_path = args.results / "degree_stats_per_run.csv"
    summary_path = args.results / "degree_stats_summary.csv"
    write_rows(per_run_path, all_rows)
    write_rows(summary_path, summary)

    print(f"Read {len(files)} saved simulations; "
          f"found {len(set(row['replicate'] for row in all_rows))} distinct replicate IDs.")
    print("Human-only follows: bot edges excluded. Values below are averages across replicates.")
    for r in summary:
        print(f"q={r['q']:g}  {r['condition']:<13} {r['state']:<7} "
              f"(n={r['replicates']})  "
              f"followers mean={r['followers_mean']:.2f}, "
              f"median={r['followers_median']:.2f}, p95={r['followers_p95']:.2f}, "
              f"max={r['followers_maximum']:.2f}  |  "
              f"following mean={r['following_mean']:.2f}, "
              f"median={r['following_median']:.2f}, p95={r['following_p95']:.2f}, "
              f"max={r['following_maximum']:.2f}")
    print(f"\nSaved per-run statistics: {per_run_path}")
    print(f"Saved across-replicate summary: {summary_path}")


if __name__ == "__main__":
    main()
