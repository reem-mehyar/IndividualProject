"""Adaptive experiment runner.

Graph contract: human_graph_fn(cfg, rngs) -> nx.DiGraph, with human IDs 0..N-1
and edges follower -> followed.

Metrics contract: botsim.adaptive.metrics.network_metrics(followees, x, n_humans)
returns a dict of scalar, human-only structural measurements. This function
is implemented separately in adaptive/metrics.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import networkx as nx
import numpy as np

from botsim import metrics as opinion_metrics
from botsim.config import get
from botsim.experiment import save_result 
from botsim.graphs import NULL_CONDITION, build_network, to_followee_matrix
from .rewiring import AdaptiveSimulation
from botsim.rng import STREAMS, create_rngs

from .metrics import network_metrics, average_path_length

NULL_STREAM_OFFSET = 1_000_000


def _human_activity(cfg: dict, n_humans: int, replicate: int) -> np.ndarray:
    """Assign activity once per replicate, identically for every condition/q.

    Supported forms:
      humans.activity: 1.0
      humans.activity:
        mode: fixed
        fixed_value: 1.0
      humans.activity:
        mode: categorical
        groups:
          - {fraction: 0.05, weight: 0.08}
          - {fraction: 0.20, weight: 0.04}
          - {fraction: 0.25, weight: 0.02}
          - {fraction: 0.50, weight: 0.01}

    Categorical weights are normalized to have population mean 1.0.
    """
    spec = cfg["humans"]["activity"]
    if isinstance(spec, (int, float)):
        if spec <= 0:
            raise ValueError("Human activity must be positive")
        return np.full(n_humans, float(spec))

    mode = spec["mode"]
    if mode == "fixed":
        value = float(spec["fixed_value"])
        if value <= 0:
            raise ValueError("Human activity must be positive")
        return np.full(n_humans, value)
    if mode != "categorical":
        raise ValueError(f"Unknown human activity mode: {mode}")

    groups = spec["groups"]
    fractions = np.asarray([g["fraction"] for g in groups], dtype=float)
    weights = np.asarray([g["weight"] for g in groups], dtype=float)
    if (fractions < 0).any() or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Activity group fractions must sum to 1")
    if (weights <= 0).any():
        raise ValueError("Activity weights must be positive")

    rng = np.random.default_rng(np.random.SeedSequence(
        entropy=cfg["simulation"]["master_seed"],
        spawn_key=(replicate, len(STREAMS)),
    ))
    counts = rng.multinomial(n_humans, fractions)
    group_ids = np.repeat(np.arange(len(groups)), counts)
    rng.shuffle(group_ids)
    activity = weights[group_ids]
    return activity / activity.mean()


def _bot_connections(cfg: dict, human_graph: nx.DiGraph) -> int:
    specified = cfg["bots"].get("followers")
    if specified is not None:
        k = int(specified)
    else:
        k = int(round(np.mean([d for _, d in human_graph.in_degree()])))
    if not 1 <= k <= human_graph.number_of_nodes():
        raise ValueError("Initial bot connections must be between 1 and n_humans")
    return k

def run_replicate( cfg: dict, condition: str, replicate: int, human_graph: nx.DiGraph, q: float, *, record_history: bool | None = None, ) -> dict:
    """Run one condition at one q, paired to the same initial human network."""
    if not human_graph.is_directed():
        raise ValueError("Adaptive human graph must be directed")

    net, hum, bot = cfg["network"], cfg["humans"], cfg["bots"]
    sim_cfg, met_cfg = cfg["simulation"], cfg["metrics"]
    steps = int(sim_cfg["steps"])
    n_h = human_graph.number_of_nodes()
    n_b = 0 if condition in ("no_bot", NULL_CONDITION) else int(net["n_bots"])

    rngs = create_rngs(sim_cfg["master_seed"], replicate)
    if condition == NULL_CONDITION:
        other = create_rngs(sim_cfg["master_seed"], replicate + NULL_STREAM_OFFSET)
        for key in ("attention", "rewiring", "replacement"):
            rngs[key] = other[key]

    graph = build_network(
        condition, human_graph, n_b, _bot_connections(cfg, human_graph),
        rngs["bot_attachment"],
    )
    followees = to_followee_matrix(graph)

    # Both opinions and thresholds are identical for the same replicate at all q.
    x0 = rngs["opinions"].uniform(hum["opinion_min"], hum["opinion_max"], n_h)
    eps = np.clip( rngs["epsilon"].normal(hum["epsilon_mean"], hum["epsilon_sd"], n_h), hum["epsilon_min"], None)
    human_activity = _human_activity(cfg, n_h, replicate)
    activity = np.concatenate((human_activity, np.full(n_b, bot["activity"])))
    x = np.concatenate((x0, np.full(n_b, bot["opinion"])))

    sim = AdaptiveSimulation(
        followees, n_h, x, eps, activity,
        rng_attention=rngs["attention"],
        rng_rewiring=rngs["rewiring"],
        rng_replacement=rngs["replacement"],
        sigma=cfg["attention"]["limit"], q=float(q),
        include_self=get(cfg, "opinion_update", "include_self", default=True),
        threshold_inclusive=get(cfg, "opinion_update", "threshold_inclusive", default=True),
        replacement_candidates=get(cfg, "rewiring", "replacement", "candidates", default="all_nodes"),
        follow_back=float(get(cfg, "rewiring", "follow_back", "probability", default=0.0)),
        follow_back_gate=float(get(cfg, "rewiring", "follow_back", "gate_on_confidence", default=False)),
        local_probability=float(get(cfg, "rewiring", "replacement", "local_probability", default=0.0)),
    )

    every = int(met_cfg.get("network_every", 10))
    if every <= 0:
        raise ValueError("metrics.network_every must be positive")
    network_steps = sorted(set(range(0, steps + 1, every)) | {steps})
    network_times = set(network_steps)
    snapshot_cfg = cfg.get("output", {}).get("save_edge_snapshots_at", [0, 100, "last"])
    snapshot_times = {steps if t in ("last", "final") else int(t) for t in snapshot_cfg}

    if record_history is None:
        record_history = cfg.get("output", {}).get("save_opinion_history", True)
    history = (np.empty((steps + 1, n_h), dtype=np.float32)
               if record_history else None)
    nan_series = lambda: np.full(steps + 1, np.nan)
    series = {name: nan_series() for name in (
        "entropy", "tendency", "polarization", "h2br",
        "accepted_bot_exposure", "n_unfollow", "n_unfollow_bot",
        "n_replaced_with_bot", "mean_absolute_change",
    )}
    structural = {}
    snapshots = {}

    def record(t: int) -> None:
        humans = sim.x[:n_h]
        series["entropy"][t] = opinion_metrics.opinion_entropy( humans, met_cfg["entropy_bins"])
        series["tendency"][t] = opinion_metrics.opinion_tendency( humans, met_cfg["baseline"])
        series["polarization"][t] = opinion_metrics.opinion_polarization( humans, met_cfg["baseline"])
        if history is not None:
            history[t] = humans
        if t in network_times:
            values = network_metrics(sim.followees, sim.x, n_h)
            for key, value in values.items():
                structural.setdefault(key, []).append(float(value))
        if t in snapshot_times:
            snapshots[f"followees_t{t}"] = sim.followees.copy()

    record(0)
    for t in range(1, steps + 1):
        before = sim.x[:n_h].copy()
        info = sim.step()
        series["h2br"][t] = info.h2br
        series["accepted_bot_exposure"][t] = info.accepted_bot_exposure
        series["n_unfollow"][t] = info.n_unfollow
        series["n_unfollow_bot"][t] = info.n_unfollow_bot
        series["n_replaced_with_bot"][t] = info.n_replaced_with_bot
        series["mean_absolute_change"][t] = np.mean(np.abs(sim.x[:n_h] - before))
        record(t)

    def human_graph_at(followees, n_humans):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(n_humans))

        for i in range(n_humans):
            for j in followees[i]:
                if 0 <= j < n_humans:
                    graph.add_edge(i, int(j))
        return graph

    initial_graph = human_graph_at( snapshots["followees_t0"], n_h)
    final_graph = human_graph_at( sim.followees, n_h)
    initial_avg_path_length = average_path_length(initial_graph)
    final_avg_path_length = average_path_length(final_graph)

    return {
        "condition": condition,
        "replicate": replicate,
        "q": float(q),
        "n_humans": n_h,
        "n_bots": n_b,
        "steps": steps,
        "burn_in": int(sim_cfg["burn_in"]),
        "x0": x0,
        "eps": eps,
        "human_activity": human_activity,
        "x_final": sim.x[:n_h].copy(),
        "network_steps": np.asarray(network_steps),
        **series,
        **{key: np.asarray(values) for key, values in structural.items()},
        **({"x_history": history} if history is not None else {}),
        **snapshots,
        "initial_avg_path_length": initial_avg_path_length,
        "final_avg_path_length": final_avg_path_length,
        "total_local_replacements": sim.n_local_replacements,
        "total_global_replacements": sim.n_global_replacements,
        "total_local_fallbacks": sim.n_local_fallbacks,
    }

def run_conditions( cfg: dict, replicate: int, q: float, human_graph_fn: Callable[[dict, dict], nx.DiGraph], *, conditions: list[str] | None = None, ) -> dict[str, dict]:
    """Generate one human network and reuse it across all conditions at q."""
    rngs = create_rngs(cfg["simulation"]["master_seed"], replicate)
    human_graph = human_graph_fn(cfg, rngs)
    conditions = cfg["experiment"]["conditions"] if conditions is None else conditions
    return {
        condition: run_replicate(cfg, condition, replicate, human_graph, q)
        for condition in conditions
    }


def summary_row(result: dict) -> dict:
    """One output row per replicate, condition and q."""
    post = slice(result["burn_in"] + 1, None)
    row = {
        "replicate": result["replicate"],
        "condition": result["condition"],
        "q": result["q"],
        "final_entropy": float(result["entropy"][-1]),
        "final_tendency": float(result["tendency"][-1]),
        "final_polarization": float(result["polarization"][-1]),
        "mean_h2br": float(np.nanmean(result["h2br"][post])),
        "mean_accepted_bot_exposure": float(np.nanmean(result["accepted_bot_exposure"][post])),
        "total_unfollows": int(np.nansum(result["n_unfollow"])),
        "total_unfollows_of_bots": int(np.nansum(result["n_unfollow_bot"])),
        "total_replaced_with_bot": int(np.nansum(result["n_replaced_with_bot"])),
        "initial_avg_path_length": float(result["initial_avg_path_length"]),
        "final_avg_path_length": float(result["final_avg_path_length"]),
        "total_local_replacements": result["total_local_replacements"],
        "total_global_replacements": result["total_global_replacements"],
        "total_local_fallbacks": result["total_local_fallbacks"],
    }

    for key in (
        "mean_bot_in_degree", "opinion_assortativity", "in_degree_gini",
        "reciprocity", "clustering_coef", "largest_wcc_proportion", "largest_scc_proportion",
    ):
        if key in result:
            row[f"final_{key}"] = float(result[key][-1])
    return row

__all__ = ["run_replicate", "run_conditions", "summary_row", "save_result"]
