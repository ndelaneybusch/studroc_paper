"""Certified coverage of the path-tail tube over every ROC curve.

Evaluates the local-box bound of ``stats/path_tail_band.md`` section 5 and a
sharper version that charges each box only for *entering* the miss region.

Partition FPR into intervals ``B_i`` and TPR into intervals ``C_j``. At a true
point in ``B_i x C_j`` the upper score is at least ``X_i Y_j``, where ``X_i`` and
``Y_j`` are infima over the interval of one-sided binomial p-values computed
from the negative and positive samples, so they are independent. Every
completed ROC visits boxes along a right/up lattice path ``b_1, b_2, ...``.
With ``E_k`` the event that the box product falls below the level::

    P(miss) <= P(E_1) + sum_k P(E_{k+1} and not E_k)
             = P(E_1) + sum_k {P(E_k or E_{k+1}) - P(E_k)}.

Consecutive boxes share one factor, so ``E_k or E_{k+1}`` is the same kind of
product event on the merged interval. All terms are therefore one-class order
statistic crossing probabilities. The maximum over lattice paths is a dynamic
program. Products are bounded on a geometric grid with outward rounding, so the
result is an upper bound up to floating-point error in the crossing kernel.

Run ``uv run python certified_level.py N0 N1 [--cells 20 30 40]``.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import fiducial_core
import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta, norm

ALPHAS = (0.05, 0.2, 0.5)
LOG_STEP = 0.05  # spacing of the geometric p-value grid, in natural-log units
LOG_FLOOR = 14.0  # deepest log level tabulated


@dataclass(frozen=True)
class ClassTable:
    """Laws of interval-infimum p-values for one class.

    Attributes:
        single: ``P(X_i < x_k)`` by interval and p-value grid index.
        merged: The same for the union of intervals ``i`` and ``i + 1``.
    """

    single: NDArray[np.float64]
    merged: NDArray[np.float64]


def partition(*, cells: int, reach: float) -> NDArray[np.float64]:
    """Return symmetric logit-spaced cut points of ``[0, 1]`` with both ends."""
    inner = 1.0 / (1.0 + np.exp(-np.linspace(-reach, reach, cells - 1)))
    return np.concatenate([[0.0], inner, [1.0]])


def class_table(*, n: int, cuts: NDArray) -> ClassTable:
    """Tabulate ``P(inf_{t in [a, b)} P_t(I >= D(t)) < x)`` for one class.

    The infimum is at least ``x`` exactly when each order statistic below ``b``
    is at least its Beta quantile at ``x`` or that quantile is at most ``a``.
    """
    levels = np.exp(-LOG_STEP * np.arange(int(LOG_FLOOR / LOG_STEP) + 1))
    ranks = np.arange(1, n + 1)
    quantiles = [beta.ppf(x, ranks, n + 1 - ranks) for x in levels]
    ones = np.ones(n)

    def row(a: float, b: float) -> list[float]:
        out = []
        for quantile in quantiles:
            bound = np.where(quantile <= a, 0.0, np.minimum(quantile, b))
            inside = bound[-1] > 0.0
            survive = fiducial_core.ell_crossing_probability(bound, ones)
            out.append(1.0 - survive if inside else 0.0)
        return out

    size = len(cuts) - 1
    single = np.array([row(cuts[i], cuts[i + 1]) for i in range(size)])
    merged = np.array([row(cuts[i], cuts[i + 2]) for i in range(size - 1)])
    return ClassTable(
        single=np.clip(single, 0.0, 1.0), merged=np.clip(merged, 0.0, 1.0)
    )


def product_below(
    *, x: NDArray, y: NDArray, depth: int, upper: bool
) -> NDArray[np.float64]:
    """Bound ``P(X Y < level)`` for all row pairs of two tabulated laws.

    Args:
        x: Laws of ``X`` by row on the geometric grid.
        y: Laws of ``Y`` by row on the same grid.
        depth: Grid index of the level.
        upper: Whether to return an upper rather than a lower bound.

    Returns:
        Matrix over rows of ``x`` and rows of ``y``.
    """
    mass = x[:, :depth] - x[:, 1 : depth + 1]
    index = depth - np.arange(depth) - (1 if upper else 0)
    total = mass @ y[:, index].T
    if upper:
        total += (1.0 - x[:, :1]) @ y[:, [depth]].T
    return np.minimum(total + x[:, [depth]], 1.0)


def certified_error(
    *, neg: ClassTable, pos: ClassTable, depth: int, entries: bool
) -> float:
    """Return the maximum over lattice paths of the two-direction error bound."""

    def both(a: str, b: str, *, upper: bool) -> NDArray[np.float64]:
        neg_law, pos_law = getattr(neg, a), getattr(pos, b)
        up = product_below(x=neg_law, y=pos_law[::-1], depth=depth, upper=upper)
        low = product_below(x=neg_law[::-1], y=pos_law, depth=depth, upper=upper)
        return up + low

    box = both("single", "single", upper=True)
    if entries:
        inner = both("single", "single", upper=False)
        right = both("merged", "single", upper=True) - inner[:-1]
        above = both("single", "merged", upper=True) - inner[:, :-1]
    else:
        right, above = box[1:], box[:, 1:]
    rows, cols = box.shape
    value = np.full((rows, cols), -math.inf)
    value[0, 0] = box[0, 0]
    for i in range(rows):
        for j in range(cols):
            if i:
                value[i, j] = max(value[i, j], value[i - 1, j] + right[i - 1, j])
            if j:
                value[i, j] = max(value[i, j], value[i, j - 1] + above[i, j - 1])
    return float(value[-1, -1])


def certified_levels(
    *, neg: ClassTable, pos: ClassTable, entries: bool
) -> dict[float, float]:
    """Return the largest tabulated level certified at each target error."""
    depths = neg.single.shape[1] - 1
    out = {}
    for alpha in ALPHAS:
        low, high = 1, depths  # error decreases with depth
        if certified_error(neg=neg, pos=pos, depth=high, entries=entries) > alpha:
            continue
        while high - low > 1:
            mid = (low + high) // 2
            error = certified_error(neg=neg, pos=pos, depth=mid, entries=entries)
            low, high = (low, mid) if error <= alpha else (mid, high)
        out[alpha] = math.exp(-LOG_STEP * high)
    return out


def main() -> None:
    """Print certified levels for one design over several partitions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n0", type=int)
    parser.add_argument("n1", type=int)
    parser.add_argument("--cells", type=int, nargs="+", default=[12, 20, 32])
    parser.add_argument("--reach", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    records = []
    for cells in args.cells:
        tables = {}
        for n in {args.n0, args.n1}:
            reach = args.reach or math.log(4.0 * n)
            tables[n] = class_table(n=n, cuts=partition(cells=cells, reach=reach))
        for entries in (False, True):
            levels = certified_levels(
                neg=tables[args.n0], pos=tables[args.n1], entries=entries
            )
            scores = {a: round(float(norm.isf(x)), 3) for a, x in levels.items()}
            kind = "entry" if entries else "union"
            print(
                f"{args.n0}/{args.n1} cells {cells:3d} {kind}: z {scores}", flush=True
            )
            records.append(
                {"n0": args.n0, "n1": args.n1, "cells": cells, "kind": kind}
                | {"levels": levels}
            )
    if args.out:
        args.out.write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
