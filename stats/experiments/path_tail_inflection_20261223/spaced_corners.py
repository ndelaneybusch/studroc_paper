"""Critical local and raw scores of diagonal staircases with spaced corners.

Corners sit at equal steps of ``2 arcsin sqrt(t)``, the family that
``stats/path_tail_rate.md`` section 7 found worst on the raw scale.

Run ``uv run python spaced_corners.py N REPS K [K ...]``.
"""

import sys

import numpy as np
from kernel import path_scores, rank_paths
from scipy.stats import norm


def main() -> None:
    """Print critical scores at alpha = .05, .2, .5 for each corner count."""
    n, reps = int(sys.argv[1]), int(sys.argv[2])
    for count in map(int, sys.argv[3:]):
        steps = np.sin(np.pi * (np.arange(count) + 0.5) / (2 * count)) ** 2
        heights = np.concatenate([[0.0], steps])
        ends = np.concatenate([[0.0], steps, [1.0]])
        middle = (ends[1:] + ends[:-1]) / 2
        points = np.concatenate(
            [
                np.column_stack([steps, heights[:-1]]),
                np.column_stack([steps, heights[1:]]),
                np.column_stack([middle, heights]),
                [[1.0, heights[-1]]],
            ]
        )
        paths = rank_paths(
            roc=lambda t, s=steps, h=heights: h[np.searchsorted(s, t, side="right")],
            n0=n,
            n1=n,
            reps=reps,
            rng=np.random.default_rng(5),
        )
        scores = path_scores(paths=paths, points=points, n0=n, n1=n)
        text = "  ".join(
            f"{name} "
            + "/".join(f"{norm.isf(np.quantile(s, a)):.2f}" for a in (0.05, 0.2, 0.5))
            for name, s in zip(("raw", "local"), scores, strict=True)
        )
        print(f"{n} per class, {count} corners: {text}", flush=True)


if __name__ == "__main__":
    main()
