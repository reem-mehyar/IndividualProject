"""Network-structure metrics for the directed adaptive follower experiment.

Every graph-based metric except bot follower count is evaluated on humans
only, for fair comparison with no-bot conditions. Clustering here is computed
on the mutual-follow human graph (both A -> B and B -> A required).
"""

from __future__ import annotations
import networkx as nx
import numpy as np
from botsim import metrics as shared_metrics


def human_follow_graph(followees: np.ndarray, n_humans: int) -> nx.DiGraph:
    """Reconstruct human -> human follow edges from the padded followee matrix."""
    followees = np.asarray(followees)
    if followees.ndim != 2 or not 0 < n_humans <= followees.shape[0]:
        raise ValueError("Expected a 2D followee matrix and a valid n_humans")
    rows = followees[:n_humans]
    src, col = np.nonzero((rows >= 0) & (rows < n_humans))
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n_humans))  # retain human isolates
    graph.add_edges_from(zip(src.tolist(), rows[src, col].tolist()))
    return graph


def average_path_length(graph):
    """Mean shortest directed path across all reachable human pairs."""
    total_distance = 0
    reachable_pairs = 0

    for source, distances in nx.all_pairs_shortest_path_length(graph):
        for target, distance in distances.items():
            if source != target:
                total_distance += distance
                reachable_pairs += 1

    return (
        total_distance / reachable_pairs
        if reachable_pairs > 0
        else float("nan")
    )

def network_metrics(followees: np.ndarray, x: np.ndarray, n_humans: int) -> dict[str, float]:
    """Return scalar structural measurements for an adaptive experiment step.

    Component fractions use all human accounts in the denominator. Reciprocity
    is the fraction of human->human edges with an opposite human->human edge.
    Clustering is NetworkX average undirected clustering on mutual follows.
    nodes with fewer than two mutual neighbours contribute zero.
    """
    f = np.asarray(followees)
    x = np.asarray(x)
    if x.shape != (f.shape[0],):
        raise ValueError("x must have one opinion per node")
    graph = human_follow_graph(f, n_humans)
    human_in_degree = np.fromiter((d for _, d in graph.in_degree()), dtype=int)

    # Whole-network in-degree includes bot follows; bots do not follow anyone.
    destinations = f[f >= 0]
    total_in_degree = np.bincount(destinations, minlength=f.shape[0])

    wcc = max((len(c) for c in nx.weakly_connected_components(graph)), default=0)
    scc = max((len(c) for c in nx.strongly_connected_components(graph)), default=0)
    mutual = graph.to_undirected(reciprocal=True)

    return {
        "mean_bot_in_degree": shared_metrics.mean_bot_degree(total_in_degree, n_humans),
        "opinion_assortativity": shared_metrics.opinion_assortativity(f, x, n_humans),
        "in_degree_gini": shared_metrics.gini(human_in_degree),
        "reciprocity": float(nx.reciprocity(graph)) if graph.number_of_edges() else float("nan"),
        "clustering_coef": float(nx.average_clustering(mutual)),
        "largest_wcc_proportion": wcc / n_humans,
        "largest_scc_proportion": scc / n_humans,
    }


__all__ = ["human_follow_graph", "network_metrics"]
