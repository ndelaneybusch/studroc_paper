"""Measure how the bracket bound on the miss rate grows with bracket width.

For ROCs ``low <= R <= high`` and band edges that increase in the label path,
the miss rate of ``R`` is at most
the probability that the upper edge of the ``low`` path falls below ``high``
or the lower edge of the ``high`` path rises above ``low``, on shared pivots.
Brackets shift a curve along both axes by a stated number of count standard
deviations in the variance-stabilizing coordinate ``2 asin(sqrt(x))``.
"""

import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest, norm

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "stats/experiments/path_tail_inflection_20261223"
sys.path.insert(0, str(ARCHIVE))

from kernel import band_edges, rank_paths  # noqa: E402

WIDTHS = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4)
SEED = 20261224


def shift(*, x: NDArray, amount: float) -> NDArray:
    """Move probabilities by ``amount`` in ``2 asin(sqrt(x))``, clipped to [0, 1]."""
    angle = np.clip(2 * np.arcsin(np.sqrt(x)) + amount, 0.0, np.pi)
    return np.sin(angle / 2) ** 2


def envelope(
    *, t: NDArray, r: NDArray, n0: int, n1: int, width: float, side: int
) -> tuple[NDArray, NDArray]:
    """Return the polyline shifted up-left (``side=1``) or down-right (``-1``)."""
    share = np.linspace(0, 1, 200, endpoint=False)
    knots = np.append((np.arange(len(t) - 1)[:, None] + share).ravel(), len(t) - 1)
    index = np.arange(len(t))
    dense_t, dense_r = np.interp(knots, index, t), np.interp(knots, index, r)
    if width == 0:
        return dense_t, dense_r
    moved_t = shift(x=dense_t, amount=-side * width / 2 / np.sqrt(n0))
    moved_r = shift(x=dense_r, amount=side * width / 2 / np.sqrt(n1))
    return np.r_[0.0, moved_t, 1.0], np.r_[0.0, moved_r, 1.0]


def evaluate(
    *, curve: tuple[NDArray, NDArray], x: NDArray, foot: bool = False
) -> NDArray[np.float64]:
    """Evaluate a polygon at jump heads or feet, including both endpoints."""
    t, r = curve
    idx = np.searchsorted(t, v=x, side="left" if foot else "right")
    k = np.clip(idx, 1, len(t) - 1)
    width = t[k] - t[k - 1]
    share = np.divide(
        x - t[k - 1], width, out=np.zeros_like(x, dtype=float), where=width > 0
    )
    value = r[k - 1] + share * (r[k] - r[k - 1])
    exact = np.clip(idx if foot else idx - 1, 0, len(t) - 1)
    return np.where(t[exact] == x, r[exact], value)


def cross_misses(
    *,
    grid: NDArray,
    low_curve: tuple[NDArray, NDArray],
    high_curve: tuple[NDArray, NDArray],
    lower_on_high: NDArray,
    upper_on_low: NDArray,
) -> tuple[NDArray, NDArray]:
    """Compare both edges against the most adverse point of each vertical section."""
    head = evaluate(curve=high_curve, x=grid)
    foot = evaluate(curve=low_curve, x=grid, foot=True)
    return (upper_on_low < head).any(axis=1), (lower_on_high > foot).any(axis=1)


def run(
    *, name: str, t: NDArray, r: NDArray, n0: int, n1: int, z: float, reps: int
) -> None:
    """Estimate the joint cross-miss probability on common uniform pivots."""
    grid = np.arange(n0 + 1) / n0
    baseline = None
    for width in WIDTHS:
        curves = {
            s: envelope(t=t, r=r, n0=n0, n1=n1, width=width, side=s) for s in (-1, 1)
        }
        edges = {}
        previous = None
        for side, curve in curves.items():
            paths = rank_paths(
                roc=lambda q, c=curve: evaluate(curve=c, x=q),
                n0=n0,
                n1=n1,
                reps=reps,
                rng=np.random.default_rng(SEED),
            )
            if previous is not None and np.any(previous > paths):
                raise ValueError("The simulated label paths are out of order.")
            previous = paths
            if width == 0 and side == 1:
                edges[side] = edges[-1]
                continue
            edges[side] = band_edges(
                paths=paths, n0=n0, n1=n1, level=norm.sf(z), local=True
            )
        up, down = cross_misses(
            grid=grid,
            low_curve=curves[-1],
            high_curve=curves[1],
            lower_on_high=edges[1][0],
            upper_on_low=edges[-1][1],
        )
        count = int((up | down).sum())
        ci = binomtest(k=count, n=reps).proportion_ci(confidence_level=0.99)
        bound = (up | down).mean()
        baseline = bound if baseline is None else baseline
        print(
            f"{n0}/{n1} {name:8s} width={width:<5} upper={up.mean():.4f}"
            f" lower={down.mean():.4f} joint={count}/{reps} rate={bound:.6f}"
            f" ratio={bound / baseline:.3f} pointwise99=[{ci.low:.6f},{ci.high:.6f}]",
            flush=True,
        )


def main() -> None:
    """Run the diagonal and the stored two-turn curve at two sizes."""
    start = process_time()
    records = [
        json.loads(line)
        for line in (ARCHIVE / "worst_by_inflection.jsonl").read_text().splitlines()
    ]
    for size, z, reps in ((15, 2.05, 20000), (50, 2.12, 8000)):
        stored = [
            q
            for q in records
            if (q["n0"], q["n1"], q["m"], q["scale"]) == (size, size, 2, "local")
        ]
        hardest = max(stored, key=lambda q: q["fresh"]["local"][0])
        line = np.array([0.0, 1.0])
        for name, t, r in (
            ("diagonal", line, line),
            ("two-turn", np.array(hardest["t"]), np.array(hardest["r"])),
        ):
            run(name=name, t=t, r=r, n0=size, n1=size, z=z, reps=reps)
    print(f"cpu_s={process_time() - start:.1f}")


if __name__ == "__main__":
    main()
