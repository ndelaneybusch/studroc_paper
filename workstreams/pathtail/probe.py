"""Replay the archived path-tail scorer on a single CPU thread."""

import sys
from itertools import combinations_with_replacement
from pathlib import Path
from time import process_time

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "stats/experiments/path_tail_inflection_20261223"
sys.path.insert(0, str(ARCHIVE))

from inflection_search import curve_points  # noqa: E402
from kernel import band_edges, path_scores, rank_paths  # noqa: E402


def enumerate_diagonal(*, n: int) -> None:
    """Count disagreements under the uniform label-path law on the diagonal."""
    paths = np.array(
        [(0, *p, n) for p in combinations_with_replacement(range(n + 1), n)],
        dtype=np.int32,
    )
    knots = np.arange(n + 1) / n
    dense = np.linspace(0, 1, 401)
    _, scores = path_scores(
        paths=paths, points=np.column_stack([dense, dense]), n0=n, n1=n
    )
    for alpha in (0.05, 0.2, 0.5):
        level = np.quantile(scores, q=alpha, method="inverted_cdf")
        low, high = band_edges(
            paths=paths, n0=n, n1=n, level=level, local=True, size=1000
        )
        direct = scores < level
        missed = ((low > knots) | (high < knots)).any(axis=1)
        print(
            f"{n=} paths={len(paths)} {alpha=} beta={level:.10g}"
            f" direct_only={(direct & ~missed).sum()}"
            f" edges_only={(missed & ~direct).sum()} both={(direct & missed).sum()}"
        )


def time_batch(*, n: int, reps: int) -> None:
    """Measure archived setup and scoring cost on the same diagonal paths."""
    start = process_time()
    paths = rank_paths(
        roc=lambda x: x, n0=n, n1=n, reps=reps, rng=np.random.default_rng(8675309)
    )
    gen = process_time() - start
    ends = np.array([0.0, 1.0])
    for size in (22, None):
        start = process_time()
        points = curve_points(t=ends, r=ends, n0=n, n1=n, size=size)
        _, local = path_scores(paths=paths, points=points, n0=n, n1=n)
        elapsed = process_time() - start
        print(
            f"{n=} {reps=} {size=} points={len(points)}"
            f" gen_s={gen:.4f} score_s={elapsed:.4f}"
            f" total_ms_per_path={(elapsed + gen) * 1000 / reps:.4f}"
            f" z95={norm.isf(np.quantile(local, q=0.05)):.4f}"
        )


if __name__ == "__main__":
    enumerate_diagonal(n=5)
    for count in (50, 300, 1000, 3000):
        time_batch(n=count, reps=512)
