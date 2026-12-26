"""Verify the expected-area dual of path-tail §9.6 on a finite staircase panel."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import pairwise
from math import ceil, comb, lcm

import networkx as nx
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

type Curve = tuple[F, F]
type Gap = tuple[frozenset[int], F]
type PathKey = tuple[int, int]


def path_law(*, n: int, m: int, curve: Curve) -> dict[PathKey, F]:
    """Compute §G.3 rank probabilities, merging indistinguishable all-m paths."""
    q, w = curve
    law: dict[PathKey, F] = defaultdict(F)
    for d in range(n + 1):
        for e in range(m + 1):
            key = (d, e) if d and e < m else (0, m)
            law[key] += (
                comb(n, d)
                * q**d
                * (1 - q) ** (n - d)
                * comb(m, e)
                * w**e
                * (1 - w) ** (m - e)
            )
    return dict(law)


def staircase_gaps(panel: list[Curve]) -> list[Gap]:
    """Integrate vertical gaps and group them by the set of curves above."""
    areas: dict[frozenset[int], F] = defaultdict(F)
    for left, right in pairwise(sorted({F(0), F(1), *(q for q, _ in panel)})):
        heights = [w if left < q else F(1) for q, w in panel]
        for lo, hi in pairwise(sorted(set(heights))):
            above = frozenset(i for i, y in enumerate(heights) if y >= hi)
            areas[above] += (right - left) * (hi - lo)
    return list(areas.items())


def cut_value(*, gaps: list[Gap], h: F, penalties: list[F]) -> F:
    """Minimize span cost plus penalties by one integer cut per selected anchor."""
    best = sum(penalties, F(0))
    costs = [h * area for _, area in gaps]
    scale = lcm(*(x.denominator for x in penalties + costs))
    force = 1 + int(scale * (best + sum(costs, F(0))))
    for anchor in range(len(penalties)):
        graph = nx.DiGraph()
        graph.add_nodes_from(["s", "t"])
        for i, penalty in enumerate(penalties):
            graph.add_edge(
                "s", i, capacity=force if i == anchor else int(scale * penalty)
            )
        for j, (above, _) in enumerate(gaps):
            node = ("gap", j)
            graph.add_edge(node, "t", capacity=int(scale * costs[j]))
            for i in range(len(penalties)):
                if (anchor in above) != (i in above):
                    graph.add_edge(i, node, capacity=force)
        best = min(best, F(nx.minimum_cut_value(graph, _s="s", _t="t"), scale))
    return best


def reference_bound(
    *, panel: list[Curve], n: int, m: int, alpha: F, native_steps: bool = False
) -> F:
    """Fit weights by a small LP and verify the dual value with rational arithmetic.

    The reference law is the equal mixture of the panel. All subset constraints
    are enumerated for this check. Only rationalized nonnegative multipliers
    enter the final bound. With native_steps, price the outward extension
    on the n-interval FPR grid with lower zero and upper one at the ends.
    """
    laws = [path_law(n=n, m=m, curve=curve) for curve in panel]
    if not all(sum(law.values()) == 1 for law in laws):
        raise ArithmeticError("Rank probabilities do not sum to one.")
    k = len(panel)
    keys = sorted(set().union(*laws))
    masses = [[law.get(p, F(0)) for law in laws] for p in keys]
    # The plateau occupies exactly the interior knots k with k < nq.
    # Only the loss sees this discretization. The rank laws use the true q.
    cost_panel = (
        [(F(max(0, ceil(n * q) - 1), n), w) for q, w in panel]
        if native_steps
        else panel
    )
    gaps = staircase_gaps(cost_panel)
    subsets = []
    for mask in range(1 << k):
        chosen = {j for j in range(k) if mask & (1 << j)}
        span = sum((a for b, a in gaps if chosen & b and chosen - b), F(0))
        subsets.append((span, sorted(set(range(k)) - chosen)))

    rows, cols, values, rhs = [], [], [], []
    for i, probs in enumerate(masses):
        h = sum(probs, F(0)) / k
        if not h:
            continue
        for span, outside in subsets:
            cols.extend([k + i, *outside])
            rows.extend([len(rhs)] * (1 + len(outside)))
            values.append(1.0)
            values.extend(-float(probs[j] / h) for j in outside)
            rhs.append(float(span))
    objective = [float(alpha)] * k + [-float(sum(p) / k) for p in masses]
    matrix = coo_matrix((values, (rows, cols)), shape=(len(rhs), len(objective)))
    result = linprog(c=objective, A_ub=matrix, b_ub=rhs, method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    weights = [F(max(0, round(x * 10**9)), 10**9) for x in result.x[:k]]
    total = -alpha * sum(weights, F(0))
    for probs in masses:
        h = sum(probs, F(0)) / k
        penalties = [w * p for w, p in zip(weights, probs, strict=True)]
        minimum = cut_value(gaps=gaps, h=h, penalties=penalties)
        exhaustive = min(
            h * span + sum(penalties[j] for j in outside) for span, outside in subsets
        )
        if minimum != exhaustive:
            raise ArithmeticError("Cut and subset enumeration disagree.")
        total += minimum
    return total + (F(1, n) if native_steps else F(0))


if __name__ == "__main__":
    curves = [
        (F(a, 20), F(b, 20)) for a, b in [(8, 8), (8, 12), (10, 10), (12, 8), (12, 12)]
    ]
    bound = reference_bound(panel=curves, n=15, m=15, alpha=F(1, 20))
    print("15/15, alpha=.05, equal mixture of five two-turn staircases")
    print(f"Expected area lower bound = {bound} (approximately {float(bound):.10f})")
    steps = reference_bound(panel=curves, n=15, m=15, alpha=F(1, 20), native_steps=True)
    print(f"Native step area lower bound = {steps} (approximately {float(steps):.10f})")
