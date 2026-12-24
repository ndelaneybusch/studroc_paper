"""Coverage of a runtime router between the concave and two-turn path-tail bands.

The router reports the shape-restricted concave band whenever some concave
curve fits inside the concave-level band, and the two-turn band otherwise.
Truths are admissible for the two-turn class but not concave.

Run ``OMP_NUM_THREADS=1 uv run python router_probe.py``.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from time import process_time

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "stats/experiments/path_tail_inflection_20261223"
sys.path.insert(0, str(ARCHIVE))

from kernel import band_edges, rank_paths  # noqa: E402

SIZE, REPS = 50, 2000


def concave_majorant(*, heights: NDArray) -> NDArray:
    """Return the least concave majorant of knot heights, pinned to one at FPR one."""
    points = heights.copy()
    points[-1] = 1.0
    grid = np.arange(len(points)) / (len(points) - 1)
    hull: list[int] = []
    for k in range(len(points)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (grid[b] - grid[a]) * (points[k] - points[a])
            cross -= (points[b] - points[a]) * (grid[k] - grid[a])
            if cross < 0:
                break
            hull.pop()
        hull.append(k)
    return np.interp(grid, grid[hull], points[hull])


def binormal(*, auc: float, ratio: float = 1.0) -> Callable[[NDArray], NDArray]:
    """Return a binormal ROC with positive-to-negative SD ``ratio``."""
    shift = np.sqrt(1 + ratio**2) * norm.ppf(auc)
    return lambda x: norm.cdf((norm.ppf(x) + shift) / ratio)


def dented(*, start: float, depth: float) -> Callable[[NDArray], NDArray]:
    """Return binormal .8 with a flat from ``start`` and a jump back, two turns."""
    base = binormal(auc=0.8)
    floor = float(base(np.array(start)))
    stop = float(norm.cdf(norm.ppf(floor + depth) - np.sqrt(2) * norm.ppf(0.8)))
    return lambda x: np.where((x >= start) & (x < stop), floor, base(x))


def shifted_t(*, df: float, shift: float) -> Callable[[NDArray], NDArray]:
    """Return the ROC of a Student-t location shift."""
    return lambda x: student.sf(student.isf(x, df) - shift, df)


def main() -> None:
    """Print coverage of each arm and how often the router takes the concave arm."""
    levels = json.loads((ARCHIVE / "levels.json").read_text())[f"{SIZE}/{SIZE}"]
    z0, z2 = levels["local_m0"][1], levels["local_m2"][1]
    truths = {"binormal .8 (concave control)": binormal(auc=0.8)}
    for start, depths in ((0.1, (0.1, 0.2, 0.3)), (0.4, (0.05, 0.1, 0.15))):
        for depth in depths:
            truths[f"dent at {start}, depth {depth}"] = dented(start=start, depth=depth)
    for ratio in (0.5, 2.0, 3.0):
        truths[f"binormal .8, SD ratio {ratio}"] = binormal(auc=0.8, ratio=ratio)
    truths["t2 shift, AUC about .9"] = shifted_t(df=2.0, shift=2.5)
    knots = np.arange(SIZE + 1) / SIZE
    start_clock = process_time()
    print(f"{SIZE}/{SIZE}, {REPS} datasets, z0={z0}, z2={z2}")
    print(
        "truth | two-turn | concave level | routed | concave arm taken"
        " | median largest excursion outside the routed band, when it misses"
    )
    for name, roc in truths.items():
        paths = rank_paths(
            roc=roc, n0=SIZE, n1=SIZE, reps=REPS, rng=np.random.default_rng(2026)
        )
        head = roc(knots)
        head[-1] = 1.0
        low0, high0 = band_edges(
            paths=paths, n0=SIZE, n1=SIZE, level=norm.sf(z0), local=True
        )
        low2, high2 = band_edges(
            paths=paths, n0=SIZE, n1=SIZE, level=norm.sf(z2), local=True
        )
        cover2 = ((low2 <= head) & (high2 >= head)).all(axis=1)
        cover0 = ((low0 <= head) & (high0 >= head)).all(axis=1)
        shaped = np.array([concave_majorant(heights=row) for row in low0])
        taken = (shaped <= high0 + 1e-12).all(axis=1)
        inside = ((shaped <= head + 1e-12) & (high0 >= head)).all(axis=1)
        routed = np.where(taken, inside, cover2)
        excess = np.maximum(shaped - head, head - high0).max(axis=1)[taken & ~inside]
        size = np.median(excess) if len(excess) else float("nan")
        print(
            f"{name:30s} | {cover2.mean():.3f} | {cover0.mean():.3f} |"
            f" {routed.mean():.3f} | {taken.mean():.3f} | {size:.4f}",
            flush=True,
        )
    print(f"cpu_s={process_time() - start_clock:.1f}")


if __name__ == "__main__":
    main()
