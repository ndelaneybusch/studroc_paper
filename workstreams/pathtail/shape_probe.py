"""Measure how much a declared shape class narrows an existing band for free.

If the truth has at most ``v`` turns and lies in the band, it also lies between
the pointwise infimum and supremum of all such curves inside the band, so the
narrower band covers at least as often. Curves are represented by their values
at the native FPR knots. Turning locations are grouped into blocks inside which
the shape constraint is dropped, so the reported narrowing is a lower bound.
"""

import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import csr_array, diags_array
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "stats/experiments/path_tail_inflection_20261223"
sys.path.insert(0, str(ARCHIVE))

from kernel import band_edges, rank_paths  # noqa: E402


def shapes(*, n: int, turns: int, block: int) -> list[tuple[NDArray, bool]]:
    """List curvature signs at interior knots, with whether ``R(0) = 0``.

    A sign of ``-1`` is concave, ``1`` convex and ``0`` unconstrained.
    """
    concave = -np.ones(n - 1)
    if turns == 0:
        return [(concave, False)]
    result = []
    for start in range(0, n - 1, block):
        for first in (-1, 1):
            signs = np.full(n - 1, float(first))
            signs[start : start + block] = 0
            signs[start + block :] = -first
            result.append((signs, first == 1))
    return result


def project(
    *, low: NDArray, high: NDArray, turns: int, block: int, targets: NDArray
) -> tuple[NDArray, NDArray]:
    """Return shape-restricted lower and upper limits at the target knots."""
    n = len(low) - 1
    second = csr_array(
        diags_array([1.0, -2.0, 1.0], offsets=[0, 1, 2], shape=(n - 1, n + 1))
    )
    slope = csr_array(diags_array([1.0, -1.0], offsets=[0, 1], shape=(n, n + 1)))
    floor, ceiling = np.full(len(targets), np.inf), np.full(len(targets), -np.inf)
    for signs, grounded in shapes(n=n, turns=turns, block=block):
        curvature = diags_array(-signs) @ second
        matrix = csr_array(np.vstack([curvature.toarray(), slope.toarray()]))
        limits = np.column_stack([low, high])
        limits[-1] = 1.0
        if grounded:
            if limits[0, 0] > 0:
                continue
            limits[0] = 0.0
        for j, target in enumerate(targets):
            for sense in (1, -1):
                cost = np.zeros(n + 1)
                cost[target] = sense
                fit = linprog(
                    c=cost,
                    A_ub=matrix,
                    b_ub=np.zeros(matrix.shape[0]),
                    bounds=limits,
                    method="highs",
                )
                if fit.status == 2:
                    break
                if fit.status != 0:
                    raise RuntimeError(fit.message)
                if sense == 1:
                    floor[j] = min(floor[j], fit.fun)
                else:
                    ceiling[j] = max(ceiling[j], -fit.fun)
            else:
                continue
            break
    return floor, ceiling


def main() -> None:
    """Print mean widths relative to the unprojected two-turn band."""
    size, reps, block, stride = map(int, sys.argv[1:5])
    levels = json.loads((ARCHIVE / "levels.json").read_text())[f"{size}/{size}"]
    scores = {2: levels["local_m2"][1], 0: levels["local_m0"][1]}
    scores[1] = 2.02 if size == 50 else scores[2]
    targets = np.arange(0, size, stride)
    start = process_time()
    truths = {
        f"binormal {auc}": lambda x, a=auc: norm.cdf(
            norm.ppf(x) + np.sqrt(2) * norm.ppf(a)
        )
        for auc in (0.8, 0.95, 0.99)
    }
    for name, roc in truths.items():
        paths = rank_paths(
            roc=roc, n0=size, n1=size, reps=reps, rng=np.random.default_rng(31)
        )
        bands = {
            v: band_edges(paths=paths, n0=size, n1=size, level=norm.sf(z), local=True)
            for v, z in scores.items()
        }
        base = (bands[2][1] - bands[2][0])[:, targets].mean()
        text = []
        for v in (1, 0):
            low, high = bands[v]
            plain = (high - low)[:, targets].mean()
            widths = []
            for a, b in zip(low, high, strict=True):
                floor, ceiling = project(
                    low=a, high=b, turns=v, block=block, targets=targets
                )
                if not np.isfinite(floor).all():
                    text.append(f"empty at v={v}")
                    continue
                widths.append(ceiling - floor)
            text.append(
                f"v={v}: level only {plain / base:.3f},"
                f" with shape {np.mean(widths) / base:.3f}"
            )
        print(f"{size}/{size} {name:13s} {'; '.join(text)}", flush=True)
    print(f"cpu_s={process_time() - start:.1f}")


if __name__ == "__main__":
    main()
