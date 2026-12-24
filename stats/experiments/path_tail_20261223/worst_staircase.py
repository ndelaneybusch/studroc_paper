"""Search for the staircase ROC that is hardest for the path-tail tube.

Finite staircases attain the same worst-case error as all ROC curves at any
fixed level (``stats/path_tail_band.md`` section 3), and a staircase needs
checking only at its corners, so the search space is a list of jump locations
and heights. The search minimizes the critical level by a random walk with
common random numbers, then re-estimates it on fresh paths. The result is a
lower bound on the worst-case normal score, never a certificate.

Run ``uv run python worst_staircase.py N0 N1 ALPHA [--steps 8 12] [--seconds 45]``.
"""

import argparse
import json
import math
import time

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import binom, norm


class RankPool:
    """Sorted uniform pivots shared by every candidate staircase."""

    def __init__(self, *, n0: int, n1: int, reps: int, seed: int) -> None:
        """Draw ``reps`` independent pivot samples for both classes."""
        rng = np.random.default_rng(seed)
        self.n0, self.n1 = n0, n1
        self.negatives = np.sort(rng.random((reps, n0)), axis=1)
        self.positives = np.sort(rng.random((reps, n1)), axis=1)

    def statistic(self, *, jumps: NDArray, heights: NDArray) -> NDArray[np.float64]:
        """Evaluate every jump top and foot, trimming binomial masses at 1e-12.

        The curve is zero before ``jumps[0]``, equals ``heights[k]`` from
        ``jumps[k]`` on, and jumps to one at FPR one.
        """
        reps = len(self.negatives)
        counts = np.stack(
            [np.zeros(reps, dtype=np.int64)]
            + [(self.positives <= h).sum(axis=1) for h in heights],
            axis=1,
        )
        segment = np.searchsorted(jumps, self.negatives.ravel(), side="right")
        rows = np.repeat(np.arange(reps), self.n0)
        path = np.empty((reps, self.n0 + 2), dtype=np.int64)
        path[:, 0] = 0
        path[:, 1:-1] = counts[rows, segment].reshape(reps, self.n0)
        path[:, -1] = self.n1

        # Terminal foot: at FPR approaching one every fresh negative counts.
        index = np.arange(self.n1 + 1)
        above = binom.sf(index - 1, self.n1, heights[-1])
        worst = above[path[:, self.n0]]
        fresh = np.arange(self.n0 + 1)
        for k, (t, top) in enumerate(zip(jumps, heights, strict=True)):
            weight = binom.pmf(fresh, self.n0, t)
            live = np.flatnonzero(weight > 1e-12)
            lo, hi = live[0], live[-1] + 1
            below = binom.cdf(index, self.n1, top)
            upper = below[path[:, lo + 1 : hi + 1]] @ weight[lo:hi]
            worst = np.minimum(worst, upper)
            foot = heights[k - 1] if k else 0.0
            above = binom.sf(index - 1, self.n1, foot)
            worst = np.minimum(worst, above[path[:, lo:hi]] @ weight[lo:hi])
        return worst


def search(
    *, n0: int, n1: int, alpha: float, steps: int, seconds: float, seed: int
) -> dict:
    """Run one random-walk search and return the best curve on fresh paths."""
    rng = np.random.default_rng(seed)
    pool = RankPool(n0=n0, n1=n1, reps=3000 if n0 + n1 <= 700 else 1200, seed=7)
    point = np.concatenate(
        [np.linspace(-math.log(n), math.log(n), steps) for n in (n0, n1)]
    )
    point += rng.normal(0.0, 0.15, 2 * steps)

    def critical(x: NDArray, data: RankPool) -> float:
        jumps, heights = expit(np.sort(x[:steps])), expit(np.sort(x[steps:]))
        return float(np.quantile(data.statistic(jumps=jumps, heights=heights), alpha))

    best, scale, evaluations = critical(point, pool), 0.4, 0
    stop = time.monotonic() + seconds
    while time.monotonic() < stop:
        move = rng.random(2 * steps) < max(0.15, 1.5 / steps)
        trial = point + scale * move * rng.standard_normal(2 * steps)
        value = critical(trial, pool)
        evaluations += 1
        if value < best:
            point, best, scale = trial, value, min(1.0, scale * 1.3)
        else:
            scale = max(0.05, scale * 0.98)
    # Fresh batches: the pool is optimistic after minimization.
    draws = []
    for batch in range(8):
        fresh = RankPool(n0=n0, n1=n1, reps=pool.negatives.shape[0], seed=900 + batch)
        jumps, heights = expit(np.sort(point[:steps])), expit(np.sort(point[steps:]))
        draws.append(fresh.statistic(jumps=jumps, heights=heights))
    stat = np.concatenate(draws)
    return {
        "n0": n0,
        "n1": n1,
        "alpha": alpha,
        "steps": steps,
        "evaluations": evaluations,
        "searched_z": round(float(norm.isf(best)), 3),
        "fresh_z": round(float(norm.isf(np.quantile(stat, alpha))), 3),
        "fresh_reps": len(stat),
        "jumps": np.round(jumps, 5).tolist(),
        "heights": np.round(heights, 5).tolist(),
    }


def main() -> None:
    """Print one JSON record per number of steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n0", type=int)
    parser.add_argument("n1", type=int)
    parser.add_argument("alpha", type=float)
    parser.add_argument("--steps", type=int, nargs="+", default=[8])
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    for steps in args.steps:
        record = search(
            n0=args.n0,
            n1=args.n1,
            alpha=args.alpha,
            steps=steps,
            seconds=args.seconds,
            seed=args.seed,
        )
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
