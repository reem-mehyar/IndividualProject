"""Run the directed adaptive experiment across q values and paired replicates.

Run from the project root:
    python scripts/run_adaptive.py --config config/adaptive.yaml

Outputs: results/adaptive/<run-name>/summary.csv, paired.csv, per-run NPZ files,
          and a copy of the configuration used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np

from botsim.adaptive.experiment import run_conditions, save_result, summary_row
from botsim.adaptive.graphs import directed_human_graph_from_cfg
from botsim.config import load_config
from botsim.graphs import CONDITIONS
from botsim.metrics import paired_metrics
from botsim.reporting import write_csv


def check_adaptive_config(cfg: dict) -> None:
    gen = cfg["network"]["generator"]
    net = cfg["network"]

    required = {"in_degree.exponent": gen["in_degree"]["exponent"], "out_degree.mu": gen["out_degree"]["mu"], "out_degree.sigma": gen["out_degree"]["sigma"]}
    missing = [key for key, value in required.items() if value is None]

    if missing:
        raise ValueError(f"Uncalibrated network parameters: {missing}")
    if not 0 < gen["mean_degree"] < net["n_humans"]:
        raise ValueError("Invalid network mean_degree")
    if not 1 <= cfg["bots"]["followers"] <= net["n_humans"]:
        raise ValueError("Invalid initial bot follower count")

def q_label(q: float) -> str:
    """Safe filename tag, e.g. q_0p05."""
    return "q_" + format(q, ".12g").replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the adaptive follower-network experiment")
    parser.add_argument("--config", default="config/adaptive.yaml", help="Adaptive YAML configuration")
    parser.add_argument("--output", default=None, help="Override output directory")
    parser.add_argument("--replicates", type=int, default=None, help="Override replicate count (for pilot runs)")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if args.replicates is not None:
        cfg["simulation"]["replicates"] = args.replicates
    check_adaptive_config(cfg)

    out_dir = Path(args.output or cfg.get("output", {}).get("dir", "results/adaptive"))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, out_dir / "config_used.yaml")

    conditions = list(cfg["experiment"]["conditions"])
    threshold = float(cfg["metrics"]["influenced_threshold"])
    sign = 1.0 if cfg["bots"]["opinion"] >= cfg["metrics"]["baseline"] else -1.0
    summaries, paired_rows = [], []

    for rep in range(cfg["simulation"]["replicates"]):
        for q in cfg["rewiring"]["q_values"]:
            q = float(q)
            print(f"Replicate {rep + 1}/{cfg['simulation']['replicates']} | q={q:g}", flush=True)
            results = run_conditions( cfg, replicate=rep, q=q, human_graph_fn=directed_human_graph_from_cfg, conditions=conditions)
            baseline = results["no_bot"]
            for condition, res in results.items():
                path = out_dir / q_label(q) / f"{condition}_rep{rep:03d}.npz"
                save_result(path, res)
                summaries.append(summary_row(res))
                if condition != "no_bot":
                    comparison = paired_metrics(res, baseline, threshold, bot_sign=sign)
                    paired_rows.append({
                        "replicate": rep, "q": q, "condition": condition,
                        "mean_individual_revision": comparison["mean_individual_revision"],
                        "mean_bot_attributable": comparison["mean_bot_attributable"],
                        "mean_abs_bot_attributable": comparison["mean_abs_bot_attributable"],
                        "proportion_influenced": comparison["proportion_influenced"],
                        "proportion_influenced_toward_bot": comparison["proportion_influenced_toward_bot"],
                    })

    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "paired.csv", paired_rows)
    print(f"Saved {len(summaries)} runs and {len(paired_rows)} paired comparisons to {out_dir}")


if __name__ == "__main__":
    main()