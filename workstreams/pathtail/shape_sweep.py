"""Rational reference for the two upper-knot sweeps in path-tail §9.7."""

from dataclasses import dataclass
from fractions import Fraction as F


@dataclass(frozen=True, kw_only=True)
class Line:
    """Affine cost on the grid."""

    slope: F
    intercept: F

    def __call__(self, t: F) -> F:
        """Evaluate the line exactly."""
        return self.slope * t + self.intercept


def caps(*, x: list[F], floor: list[F], ceiling: list[F]) -> list[F]:
    """Compute upper caps from chords anchored to the left on a feasible grid."""
    tree: dict[int, Line] = {}
    out = ceiling.copy()

    def insert(*, node: int, lo: int, hi: int, line: Line) -> None:
        """Retain the midpoint winner and recurse only where its rival can win."""
        if node not in tree:
            tree[node] = line
            return
        mid = (lo + hi) // 2
        if line(x[mid]) < tree[node](x[mid]):
            tree[node], line = line, tree[node]
        if line(x[lo]) < tree[node](x[lo]):
            insert(node=node * 2, lo=lo, hi=mid, line=line)
        elif line(x[hi]) < tree[node](x[hi]):
            insert(node=node * 2 + 1, lo=mid + 1, hi=hi, line=line)

    last = len(x) - 1
    for i in range(1, len(x)):
        node, lo, hi = 1, 0, last
        while node in tree:
            out[i] = min(out[i], tree[node](x[i]))
            mid = (lo + hi) // 2
            if i <= mid:
                node, hi = 2 * node, mid
            else:
                node, lo = 2 * node + 1, mid + 1

        left, right = 0, i - 1
        while left < right:
            j = (left + right) // 2
            if (ceiling[i] - floor[j]) * (x[i] - x[j + 1]) <= (
                ceiling[i] - floor[j + 1]
            ) * (x[i] - x[j]):
                right = j
            else:
                left = j + 1
        slope = (ceiling[i] - floor[left]) / (x[i] - x[left])
        insert(
            node=1,
            lo=0,
            hi=last,
            line=Line(slope=slope, intercept=ceiling[i] - slope * x[i]),
        )
    return out


def upper_knots(*, x: list[F], floor: list[F], ceiling: list[F]) -> list[F]:
    """Find sharp upper heights given a feasible concave floor and upper caps.

    The floor is the projected lower hull with endpoints zero and one.
    The first returned height is the head of a possible initial jump.
    """
    forward = caps(x=x, floor=floor, ceiling=ceiling)
    backward = caps(
        x=[-t for t in reversed(x)], floor=floor[::-1], ceiling=ceiling[::-1]
    )
    return [min(a, b) for a, b in zip(forward, reversed(backward), strict=True)]
