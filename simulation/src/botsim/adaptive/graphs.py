"""Human-only directed configuration-model graph for the adaptive experiment.

An edge u -> v means u follows v. Bots are introduced later using
``botsim.graphs.build_network``; this module never changes static graphs.

The two degree families are sampled, then calibrated to a common edge count
N * mean_degree. This rescaling preserves degree heterogeneity but means the
*realized* marginal distributions are not exact unscaled draws from the input
families. Record their empirical distributions when reporting methodology.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from .social_structure import add_social_structure
from statistics import NormalDist


def _degrees_with_total(raw: np.ndarray, total: int, maximum: int, rng: np.random.Generator) -> np.ndarray:
    """Scale, integerize and cap positive sampled degrees to an exact total."""
    raw = np.asarray(raw, dtype=float)
    n = len(raw)
    if n == 0 or not 0 <= total <= n * maximum:
        raise ValueError("Requested degree total is impossible for this graph size")
    if np.any(~np.isfinite(raw)) or np.any(raw <= 0):
        raise ValueError("Degree samples must be finite and positive")

    # Find a scaling factor accounting for the upper bound on each degree.
    lo, hi = 0.0, max(1.0, total / raw.min())
    for _ in range(70):
        mid = (lo + hi) / 2
        if np.minimum(raw * mid, maximum).sum() < total:
            lo = mid
        else:
            hi = mid
    values = np.minimum(raw * hi, maximum)
    degrees = np.floor(values).astype(np.int64)
    remaining = total - int(degrees.sum())
    if remaining:
        fractional = values - degrees
        eligible = np.flatnonzero(degrees < maximum)
        # Largest-remainder integerization, randomized for ties.
        order = np.lexsort((rng.random(len(eligible)), -fractional[eligible]))
        degrees[eligible[order[:remaining]]] += 1
    assert int(degrees.sum()) == total
    return degrees

def correlate_out_in(in_deg: np.ndarray, out_deg: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    """permute out degrees so their ranks correlate w in degree ranks."""

    if rho == 0:
        return out_deg
    if not -1 < rho < 1:
        raise ValueError("in_out_correlation must be within -1, 1")

    n = len(in_deg)
    ranks = np.argsort(np.argsort(in_deg + rng.random(n) * 1e-6))
    z_in = np.array([NormalDist().inv_cdf((r + 0.5) / n) for r in ranks])
    score = rho * z_in + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    permuted = np.empty_like(out_deg)
    permuted[np.argsort(score)] = np.sort(out_deg)
    
    return permuted

def _sample_sequences(cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    net = cfg["network"]
    gen = net["generator"]
    n = int(net["n_humans"])
    target_mean = float(gen["mean_degree"])
    in_cfg, out_cfg = gen["in_degree"], gen["out_degree"]
    exponent = in_cfg["exponent"]
    mu, sigma = out_cfg["mu"], out_cfg["sigma"]

    missing = [name for name, val in (
        ("in_degree.exponent", exponent), ("out_degree.mu", mu),
        ("out_degree.sigma", sigma)) if val is None]
    if missing:
        raise ValueError("Calibrate network.generator before running: " + ", ".join(missing))

    if gen["method"] != "directed_configuration_model":
        raise ValueError("Expected network.generator.method: directed_configuration_model")
    if in_cfg["family"] != "truncated_power_law" or out_cfg["family"] != "lognormal":
        raise ValueError("Expected truncated_power_law in-degree and lognormal out-degree")
    if gen["allow_self_loops"] or gen["allow_multi_edges"]:
        raise ValueError("This generator implements simple directed graphs only")
    if n < 3 or not np.isfinite(target_mean) or not 0 < target_mean < n - 1:
        raise ValueError("Require at least 3 humans and 0 < mean_degree < n_humans-1")
    if not np.isfinite(float(exponent)) or float(exponent) <= 1:
        raise ValueError("in_degree.exponent must exceed 1")
    if not np.isfinite(float(mu)) or not np.isfinite(float(sigma)) or float(sigma) < 0:
        raise ValueError("out_degree.mu must be finite and sigma nonnegative")
    max_in = int(in_cfg["max_degree"])
    if not 1 <= max_in <= n - 1:
        raise ValueError("in_degree.max_degree must be between 1 and n_humans-1")

    edges = int(round(n * target_mean))
    if edges > n * max_in:
        raise ValueError("mean_degree exceeds maximum possible in-degree")

    # Discrete, truncated power-law *samples*, one per node.
    values = np.arange(1, max_in + 1, dtype=float)
    probabilities = values ** (-float(exponent))
    probabilities /= probabilities.sum()
    sampled_in = rng.choice(values.astype(int), size=n, p=probabilities)
    # Lognormal *samples* for following counts.
    sampled_out = np.exp(np.clip(float(mu) + float(sigma) * rng.standard_normal(n), -40, 40))
    in_degrees = _degrees_with_total(sampled_in, edges, max_in, rng)
    max_out_degree = n - 1 - cfg["attention"]["limit"]
    out_degrees = _degrees_with_total(sampled_out, edges, max_out_degree, rng)
    out_degrees = correlate_out_in(in_degrees, out_degrees, float(gen.get("in_out_correlation", 0.0)), rng)
    return in_degrees, out_degrees


def _simple_realization(in_degrees: np.ndarray, out_degrees: np.ndarray, rng: np.random.Generator) -> nx.DiGraph:
    """Pair stubs by the directed configuration model and repair to a simple graph.

    Configuration-model pairing produces a directed multigraph. Discarding loops
    and duplicate edges loses degrees, so attempt to fill degree deficits; if
    this becomes blocked, use an exact directed Havel-Hakimi realization of
    the *same* sequences. The fallback preserves the intended degree totals.
    """
    n = len(in_degrees)
    if not nx.is_digraphical(in_degrees.tolist(), out_degrees.tolist()):
        raise ValueError("Sampled degree sequences are not graphical as a simple directed graph")

    multi = nx.directed_configuration_model( in_degrees.tolist(), out_degrees.tolist(), seed=rng, )
    graph = nx.DiGraph(multi)
    graph.remove_edges_from(nx.selfloop_edges(graph))

    remaining_in = in_degrees - np.fromiter((graph.in_degree(i) for i in range(n)), dtype=int)
    remaining_out = out_degrees - np.fromiter((graph.out_degree(i) for i in range(n)), dtype=int)

    # Add missing stubs directly, with random tie-breaking; initial pairings
    # survive unless they prevent a valid completion.
    while remaining_out.sum():
        sources = np.flatnonzero(remaining_out > 0)
        if not len(sources):
            break
        # Prioritize the hardest-to-place remaining source.
        i = int(sources[np.argmax(remaining_out[sources] + rng.random(len(sources)) * .01)])
        targets = np.flatnonzero(remaining_in > 0)
        targets = [int(j) for j in targets if j != i and not graph.has_edge(i, int(j))]
        if not targets:
            break
        probs = remaining_in[targets].astype(float)
        probs /= probs.sum()
        j = int(rng.choice(targets, p=probs))
        graph.add_edge(i, j)
        remaining_out[i] -= 1
        remaining_in[j] -= 1

    if remaining_out.sum():
        # Guaranteed exact degrees for graphical sequences; without this
        # fallback, silently simplifying a MultiDiGraph biases mean degree.
        graph = nx.directed_havel_hakimi_graph(in_degrees.tolist(), out_degrees.tolist())
        # Randomize some edges without altering degree sequences or simplicity.
        edge_count = graph.number_of_edges()
        if edge_count >= 4:
            try:
                nx.algorithms.swap.directed_edge_swap(
                    graph, nswap=min(edge_count, 3000),
                    max_tries=max(100, 20 * min(edge_count, 3000)), seed=rng,
                )
            except (nx.NetworkXError, nx.NetworkXAlgorithmError):
                pass

    assert not nx.number_of_selfloops(graph)
    assert all(graph.in_degree(i) == int(in_degrees[i]) for i in range(n))
    assert all(graph.out_degree(i) == int(out_degrees[i]) for i in range(n))
    nx.set_node_attributes(graph, False, "is_bot")
    return graph


def directed_human_graph_from_cfg(cfg: dict, rngs: dict) -> nx.DiGraph:
    """Generate one human follower graph using the YAML network.generator settings."""
    rng = rngs["graph"]
    in_deg, out_deg = _sample_sequences(cfg, rng)
    # Graphicality is not guaranteed when sampling heterogeneous marginals.
    # Resample before attempting a new configuration-model realization.
    for attempt in range(400):
        if nx.is_digraphical(in_deg.tolist(), out_deg.tolist()):
            graph = _simple_realization(in_deg, out_deg, rng)
            social = cfg["network"]["generator"].get("social_structure", {})
            if social.get("enabled", False):
                hum = cfg["humans"]
                x0 = rngs["opinions"].uniform(hum["opinion_min"],hum["opinion_max"], cfg["network"]["n_humans"],)
                graph = add_social_structure( graph, x0, rng, reciprocity=float(social.get("reciprocity_target", 0.30)), closure=float(social.get("closure_fraction", 0.25)), homophily=social.get("homophily", None))  
            return graph
        in_deg, out_deg = _sample_sequences(cfg, rng)
    raise ValueError(
        "Could not sample a graphical in/out-degree sequence in 40 attempts. "
        "Reduce degree concentration or recalibrate the distribution parameters.")
