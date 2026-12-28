"""Degree-preserving initial social structure for a directed human follower graph.

Drop-in replacement for ``botsim/adaptive/social_structure.py``.
An edge u -> v means u follows v. All changes occur before bot attachment.

Reciprocity: targeted degree-preserving directed 2-switches, followed by neutral
mixing to escape local optima. Clustering: mutual-pair exchanges which keep
reciprocity AND every in/out degree exactly fixed.

The target reciprocity is not guaranteed: an upper bound from min(in,out) may
be loose and some degree sequences cannot realize the requested target.
"""
from __future__ import annotations
import warnings
import networkx as nx
import numpy as np

def _reciprocity(g):
    e = g.number_of_edges()
    return sum(g.has_edge(v, u) for u, v in g.edges()) / e if e else 0.0

def _mutual_neighbors(g):
    return {u: {v for v in g.successors(u) if g.has_edge(v, u)} for u in g}

def _reciprocity_swaps(g, rng, target, x, homophily):
    """Preferentially create a reverse edge by swapping two unilateral edges.

    Given a->b, b->d, c->a, replace b->d and c->a by b->a and c->d.
    Both removed edges are unilateral, so no reciprocal ties are destroyed.
    The swap preserves each node's in/out degree exactly. We search several
    candidate pairs per selected one-way edge rather than blindly guessing one.

    When stuck, a bounded number of neutral 2-switches is accepted to permit
    different local configurations; neutral switches never reduce reciprocity.
    """
    e = g.number_of_edges()
    if not e:
        return 0
    desired_pairs = int(np.ceil(target * e / 2))
    paired = sum(g.has_edge(v, u) for u, v in g.edges()) // 2
    if paired >= desired_pairs:
        return 0

    edges = list(g.edges())
    indexes = {edge: i for i, edge in enumerate(edges)}
    one_out = {u: set() for u in g}
    one_in = {u: set() for u in g}
    for u, v in edges:
        if not g.has_edge(v, u):
            one_out[u].add(v)
            one_in[v].add(u)

    def refresh(u, v):
        # Refresh the unilateral status of both directions of pair {u,v}.
        one_out[u].discard(v)
        one_in[v].discard(u)
        one_out[v].discard(u)
        one_in[u].discard(v)
        uv, vu = g.has_edge(u, v), g.has_edge(v, u)
        if uv and not vu:
            one_out[u].add(v)
            one_in[v].add(u)
        if vu and not uv:
            one_out[v].add(u)
            one_in[u].add(v)

    def apply(old1, old2, new1, new2):
        for u, v in (old1, old2):
            g.remove_edge(u, v)
        for u, v in (new1, new2):
            g.add_edge(u, v)
        i, j = indexes.pop(old1), indexes.pop(old2)
        edges[i], edges[j] = new1, new2
        indexes[new1], indexes[new2] = i, j
        for u, v in (old1, old2, new1, new2):
            refresh(u, v)

    def delta_pairs(old1, old2, new1, new2):
        removed = {old1, old2}
        added = {new1, new2}
        affected = {frozenset(edge) for edge in removed | added}
        before = after = 0
        for pair in affected:
            u, v = tuple(pair)
            before += g.has_edge(u, v) and g.has_edge(v, u)
            def exists(a, b):
                return (a, b) in added or ((a, b) not in removed and g.has_edge(a, b))
            after += exists(u, v) and exists(v, u)
        return after - before

    successes = 0
    total_attempts = 0
    # Attempt budget scales with size, while stagnation terminates unproductive passes.
    budget = max(80_000, 32 * e)
    stagnation = max(16_000, 5 * e)
    last_gain = 0
    neutral_count = 0
    neutral_limit = max(8_000, e // 2)
    while paired < desired_pairs and total_attempts < budget:
        total_attempts += 1
        a, b = edges[int(rng.integers(e))]
        if b not in one_out[a] or not one_out[b] or not one_in[a]:
            continue
        d_candidates = tuple(one_out[b])
        c_candidates = tuple(one_in[a])
        # Sample several combinations, prioritizing a second reciprocal tie.
        candidate = None
        tries = min(14, max(3, len(d_candidates) * len(c_candidates)))
        for _ in range(tries):
            d = d_candidates[int(rng.integers(len(d_candidates)))]
            c = c_candidates[int(rng.integers(len(c_candidates)))]
            if len({a, b, c, d}) != 4 or g.has_edge(c, d):
                continue
            if homophily is not None:
                if rng.random() >= np.exp(-abs(float(x[b]) - float(x[a])) / homophily):
                    continue
            candidate = ((b, d), (c, a), (b, a), (c, d))
            if g.has_edge(d, c):  # creates a second reciprocal pair
                break
        if candidate is not None:
            apply(*candidate)
            # Both deleted edges are unilateral. First new edge always reciprocates.
            paired += 1 + int(g.has_edge(candidate[3][1], candidate[3][0]))
            successes += 1
            last_gain = total_attempts
            continue

        # When targeted swaps become scarce, allow neutral 2-switches that
        # rearrange the unilateral subgraph without changing reciprocity.
        if total_attempts - last_gain > stagnation // 4 and neutral_count < neutral_limit:
            u, v = edges[int(rng.integers(e))]
            c, d = edges[int(rng.integers(e))]
            if len({u, v, c, d}) == 4 and not g.has_edge(u, d) and not g.has_edge(c, v):
                gain = delta_pairs((u, v), (c, d), (u, d), (c, v))
                if gain == 0:
                    apply((u, v), (c, d), (u, d), (c, v))
                    neutral_count += 1
        if total_attempts - last_gain > stagnation:
            break
    return successes



def _mixed_reciprocity_swaps(g, rng, target, x, homophily):
    """Second pass: permit dismantling one mutual pair to create two new pairs.

    This escapes the local optima of unilateral-only moves while requiring a
    *strictly positive net* gain in reciprocal pairs on each accepted swap.
    """
    e = g.number_of_edges()
    paired = int(round(_reciprocity(g) * e / 2))
    goal = int(np.ceil(target * e / 2))
    edges = list(g.edges())
    indexes = {edge: i for i, edge in enumerate(edges)}
    budget = max(100_000, 12 * e)
    stale = max(45_000, 5 * e)
    last_gain = 0
    changes = 0
    for attempt in range(budget):
        if paired >= goal or attempt - last_gain > stale:
            break
        a, b = edges[int(rng.integers(e))]
        if g.has_edge(b, a) or not g.out_degree(b) or not g.in_degree(a):
            continue
        bs = list(g.successors(b))
        cs = list(g.predecessors(a))
        found = None
        for _ in range(8):
            d = bs[int(rng.integers(len(bs)))]
            c = cs[int(rng.integers(len(cs)))]
            if len({a, b, c, d}) < 4 or g.has_edge(c, d):
                continue
            # Change in reciprocal *pairs*: reverse a->b gains 1;
            # reverse d->c may gain 1; reverse ties destroyed may cost 1.
            delta = (1 + int(g.has_edge(d, c))
                     - int(g.has_edge(d, b)) - int(g.has_edge(a, c)))
            if delta > 0:
                if homophily is not None and rng.random() >= np.exp(
                        -abs(float(x[a]) - float(x[b])) / homophily):
                    continue
                found = (b, d, c, a, delta)
                if delta == 2:
                    break
        if found is None:
            continue
        b, d, c, a, delta = found
        old1, old2 = (b, d), (c, a)
        new1, new2 = (b, a), (c, d)
        g.remove_edges_from((old1, old2))
        g.add_edges_from((new1, new2))
        i, j = indexes.pop(old1), indexes.pop(old2)
        edges[i], edges[j] = new1, new2
        indexes[new1], indexes[new2] = i, j
        paired += delta
        changes += 1
        last_gain = attempt
    return changes

def _mutual_triangle_swaps(g, rng, fraction, x, homophily):
    """Mutual-pair swaps that raise triangle count and preserve reciprocity."""
    if fraction <= 0:
        return 0
    mutual = _mutual_neighbors(g)
    pairs = sum(map(len, mutual.values())) // 2
    target_swaps = int(round(fraction * pairs))
    nodes = [u for u in mutual if mutual[u]]
    if not nodes or target_swaps == 0:
        return 0
    successes = attempts = 0
    max_attempts = max(10_000, 100 * target_swaps)
    while successes < target_swaps and attempts < max_attempts:
        attempts += 1
        u = nodes[int(rng.integers(len(nodes)))]
        if not mutual[u]:
            continue
        neigh = tuple(mutual[u])
        v = neigh[int(rng.integers(len(neigh)))]
        candidates = [w for w in mutual[v] if w != u and w not in mutual[u]
                      and not g.has_edge(u, w) and not g.has_edge(w, u)]
        if not candidates:
            continue
        w = candidates[int(rng.integers(len(candidates)))]
        a_choices = tuple(mutual[u] - {v, w})
        b_choices = tuple(mutual[w] - {v, u})
        if not a_choices or not b_choices:
            continue
        a = a_choices[int(rng.integers(len(a_choices)))]
        b = b_choices[int(rng.integers(len(b_choices)))]
        if len({u, w, a, b}) < 4 or g.has_edge(a, b) or g.has_edge(b, a):
            continue
        lost = len(mutual[u] & mutual[a]) + len(mutual[w] & mutual[b])
        gained = (len((mutual[u] - {a}) & (mutual[w] - {b}))
                  + len((mutual[a] - {u}) & (mutual[b] - {w})))
        if gained <= lost:
            continue
        if homophily is not None:
            difference = abs(float(x[u]) - float(x[w])) + abs(float(x[a]) - float(x[b]))
            if rng.random() >= np.exp(-difference / (2.0 * homophily)):
                continue
        g.remove_edges_from(((u, a), (a, u), (w, b), (b, w)))
        g.add_edges_from(((u, w), (w, u), (a, b), (b, a)))
        mutual[u].remove(a); mutual[a].remove(u)
        mutual[w].remove(b); mutual[b].remove(w)
        mutual[u].add(w); mutual[w].add(u)
        mutual[a].add(b); mutual[b].add(a)
        successes += 1
    return successes


def add_social_structure(graph: nx.DiGraph, x: np.ndarray,
                         rng: np.random.Generator, *,
                         reciprocity: float = 0.30, closure: float = 0.25,
                         homophily: float | None = None) -> nx.DiGraph:
    """Public API used by ``adaptive/graphs.py``; preserves all node degrees."""
    x = np.asarray(x, dtype=float)
    if not isinstance(graph, nx.DiGraph) or graph.is_multigraph():
        raise ValueError("Expected a simple nx.DiGraph")
    if set(graph.nodes) != set(range(len(x))):
        raise ValueError("Human nodes must be labelled 0..n_humans-1")
    if nx.number_of_selfloops(graph):
        raise ValueError("Graph cannot contain self-loops")
    if not 0 <= reciprocity <= 1 or not 0 <= closure <= 1:
        raise ValueError("reciprocity and closure must be in [0,1]")
    if homophily is not None and (not np.isfinite(homophily) or homophily <= 0):
        raise ValueError("homophily must be positive or None")

    g = graph.copy()
    in_before = np.fromiter((g.in_degree(i) for i in range(len(x))), dtype=int)
    out_before = np.fromiter((g.out_degree(i) for i in range(len(x))), dtype=int)
    edges_before = g.number_of_edges()
    upper_bound = sum(min(int(in_before[i]), int(out_before[i])) for i in range(len(x))) / edges_before if edges_before else 0.0
    initial_reciprocity = _reciprocity(g)
    targeted_swaps = _reciprocity_swaps(g, rng, reciprocity, x, homophily)
    after_targeted = _reciprocity(g)
    mixed_swaps = 0
    if after_targeted + 1e-9 < reciprocity:
        mixed_swaps = _mixed_reciprocity_swaps(g, rng, reciprocity, x, homophily)
    before_clustering = _reciprocity(g)
    triangle_swaps = _mutual_triangle_swaps(g, rng, closure, x, homophily)
    after_clustering = _reciprocity(g)
    print(
        "[social_structure] "
        f"initial={initial_reciprocity:.4f} "
        f"after_targeted={after_targeted:.4f} "
        f"before_clustering={before_clustering:.4f} "
        f"after_clustering={after_clustering:.4f} "
        f"target={reciprocity:.4f} upper_bound={upper_bound:.4f} "
        f"swaps(targeted={targeted_swaps}, mixed={mixed_swaps}, "
        f"triangles={triangle_swaps})",
        flush=True,
    )
    assert g.number_of_edges() == edges_before
    assert nx.number_of_selfloops(g) == 0
    assert np.array_equal(in_before, np.fromiter((g.in_degree(i) for i in range(len(x))), dtype=int))
    assert np.array_equal(out_before, np.fromiter((g.out_degree(i) for i in range(len(x))), dtype=int))
    achieved = _reciprocity(g)
    if g.number_of_edges() and achieved + .005 < reciprocity:
        warnings.warn(
            f"Degree-preserving rewiring reached reciprocity {achieved:.3f} "
            f"(target {reciprocity:.3f}; degree upper bound {upper_bound:.3f}). "
            "Target may be infeasible or search exhausted.", stacklevel=2)
    return g
