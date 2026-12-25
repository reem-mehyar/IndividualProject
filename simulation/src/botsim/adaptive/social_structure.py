"""Optional social structure for the adaptive human follower graph.

A directed edge u -> v means u follows v.  The transformation preserves
node count and total directed edge count, not each node's individual degree.
Opinion affinity is optional; use homophily=None to avoid initial opinion sorting.
"""
from __future__ import annotations

import networkx as nx
import numpy as np


def _weights(distances: np.ndarray, homophily: float | None) -> np.ndarray:
    if homophily is None:
        return np.ones(len(distances), dtype=float) / len(distances)
    if homophily <= 0:
        raise ValueError("homophily must be positive or None")
    scores = np.exp(-np.asarray(distances, dtype=float) / homophily)
    total = float(scores.sum())
    if not np.isfinite(total) or total <= 0:
        return np.ones(len(distances), dtype=float) / len(distances)
    return scores / total


def _neighbors(g: nx.DiGraph, node: int) -> set[int]:
    return set(g.successors(node)) | set(g.predecessors(node))

def _remove_one_way(g: nx.DiGraph, rng: np.random.Generator, count: int, protected: set[tuple[int, int]], tournament: int = 8) -> None:
    """Pay for added reverse edges by removing weakly embedded one-way edges."""
    candidates = [(u, v) for u, v in g.edges()
                  if (u, v) not in protected and not g.has_edge(v, u)]
    if len(candidates) < count:
        raise ValueError("Insufficient one-way edges to preserve edge count")

    for _ in range(count):
        indices = rng.integers(len(candidates), size=min(tournament, len(candidates)))
        def embeddedness(index: int) -> int:
            u, v = candidates[int(index)]
            return len(_neighbors(g, u) & _neighbors(g, v))
        chosen = int(indices[min(range(len(indices)), key=lambda k: embeddedness(indices[k]))])
        u, v = candidates[chosen]
        g.remove_edge(u, v)
        candidates[chosen] = candidates[-1]
        candidates.pop()


def add_follow_backs(graph: nx.DiGraph, x: np.ndarray, rng: np.random.Generator, target: float, homophily: float | None = None) -> nx.DiGraph:
    """Increase reciprocity through follow-backs while preserving total edges."""
    if not 0 <= target <= 1:
        raise ValueError("reciprocity target must be in [0, 1]")
    g = graph.copy()
    e = g.number_of_edges()
    if e == 0:
        return g
    edges = np.asarray(list(g.edges()), dtype=int).reshape(-1, 2)
    is_mutual = np.asarray([g.has_edge(int(v), int(u)) for u, v in edges])
    desired = max(0, int(round((target * e - int(is_mutual.sum())) / 2)))
    if desired == 0:
        return g
    one_way = np.flatnonzero(~is_mutual)
    # Each follow-back converts 2 existing/added edges into reciprocal ones.
    # An additional one-way edge must be available for deletion, hence 3k <= one-way.
    if 3 * desired > len(one_way):
        raise ValueError("Requested reciprocity is not achievable with this follow-back method")

    u = edges[one_way, 0]
    v = edges[one_way, 1]
    probabilities = _weights(np.abs(x[u] - x[v]), homophily)
    picked = rng.choice(one_way, size=desired, replace=False, p=probabilities)
    protected: set[tuple[int, int]] = set()
    for index in picked:
        a, b = map(int, edges[index])
        g.add_edge(b, a)
        protected.add((a, b))
        protected.add((b, a))
    _remove_one_way(g, rng, desired, protected)
    assert g.number_of_edges() == e
    return g


def close_mutual_triads(graph: nx.DiGraph, x: np.ndarray, rng: np.random.Generator, fraction: float, homophily: float | None = None, tournament: int = 8) -> nx.DiGraph:
    """Exchange weakly embedded mutual pairs for mutual friend-of-friend pairs."""
    if not 0 <= fraction <= 1:
        raise ValueError("closure fraction must be in [0, 1]")
    g = graph.copy()
    mutual = {u: {v for v in g.successors(u) if g.has_edge(v, u)}
              for u in g.nodes()}
    pairs = sorted({(min(u, v), max(u, v)) for u in mutual for v in mutual[u]})
    if not pairs or fraction == 0:
        return g
    target = round(fraction * len(pairs))
    nodes = [u for u in mutual if mutual[u]]
    completed = attempts = 0
    while completed < target and attempts < 100 * max(target, 1):
        attempts += 1
        u = int(nodes[rng.integers(len(nodes))])
        if not mutual[u]:
            continue
        neighbors = tuple(mutual[u])
        v = int(neighbors[rng.integers(len(neighbors))])
        possible = [int(w) for w in mutual[v]
                    if w != u and w not in mutual[u]
                    and not g.has_edge(u, w) and not g.has_edge(w, u)]
        if not possible:
            continue
        probabilities = _weights(np.abs(x[possible] - x[u]), homophily)
        w = int(rng.choice(possible, p=probabilities))
        keep = {frozenset((u, v)), frozenset((v, w))}

        selected = None
        for _ in range(tournament):
            index = int(rng.integers(len(pairs)))
            a, b = pairs[index]
            if b not in mutual[a] or frozenset((a, b)) in keep:
                continue
            embeddedness = len(mutual[a] & mutual[b])
            if selected is None or embeddedness < selected[0]:
                selected = (embeddedness, index, a, b)
        if selected is None:
            continue
        _, index, a, b = selected
        g.remove_edge(a, b)
        g.remove_edge(b, a)
        mutual[a].remove(b)
        mutual[b].remove(a)
        g.add_edge(u, w)
        g.add_edge(w, u)
        mutual[u].add(w)
        mutual[w].add(u)
        pairs[index] = (min(u, w), max(u, w))
        completed += 1

    if completed < target:
        print(f"Social closure: completed {completed}/{target} proposed mutual-pair moves")
    return g


def add_social_structure(graph: nx.DiGraph, x: np.ndarray,
                         rng: np.random.Generator, *,
                         reciprocity: float = 0.30,
                         closure: float = 0.25,
                         homophily: float | None = None) -> nx.DiGraph:
    """Apply follow-back and mutual-triad closure to human-only graph."""
    x = np.asarray(x, dtype=float)
    if set(graph.nodes) != set(range(len(x))):
        raise ValueError("Human nodes must be numbered 0..n_humans-1")
    if graph.is_multigraph() or not graph.is_directed() or nx.number_of_selfloops(graph):
        raise ValueError("Require simple directed graph without self-loops")
    original_edges = graph.number_of_edges()
    g = add_follow_backs(graph, x, rng, reciprocity, homophily)
    if closure:
        g = close_mutual_triads(g, x, rng, closure, homophily)
    assert g.number_of_edges() == original_edges
    assert nx.number_of_selfloops(g) == 0
    return g
