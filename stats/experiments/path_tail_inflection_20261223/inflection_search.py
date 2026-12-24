"""Hardest ROC for the path-tail tube among curves with few inflection points.

A curve with at most ``m`` inflections has a slope sequence that changes
monotone direction at most ``m`` times, equivalently a likelihood ratio with at
most ``m`` turning points in the score. Curves are piecewise linear with
``m + 1`` arcs of ``PIECES`` sorted slopes each. Nearly vertical and nearly flat
pieces approximate jumps and gaps. A random walk with common random numbers
maximizes the critical normal score, which is then re-estimated on fresh paths.
The result is a lower bound on the class worst case, not a certificate.

Run ``uv run python inflection_search.py N0 N1 M {raw,local} SEED SECONDS``.
"""

import argparse
import json
import time

import numpy as np
from kernel import path_scores, rank_paths
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import norm

PIECES = 3
ALPHAS = (0.05, 0.2, 0.5)
SPAN = 9.0  # half-range of log slopes


def polygon(*, x: NDArray, arcs: int, first: int) -> tuple[NDArray, NDArray]:
    """Return the vertices of the curve encoded by ``x``.

    Args:
        x: ``arcs * PIECES`` log widths followed by as many raw log slopes.
        arcs: Number of alternately concave and convex arcs.
        first: ``1`` when the first arc is concave, ``0`` when it is convex.

    Returns:
        FPR and TPR vertices from ``(0, 0)`` to ``(1, 1)``.
    """
    size = arcs * PIECES
    slopes = np.clip(x[size:], -SPAN, SPAN).reshape(arcs, PIECES)
    slopes = np.sort(slopes, axis=1)
    for k in range(arcs):
        if (k + first) % 2:
            slopes[k] = slopes[k, ::-1]
    # Pieces carry comparable probability on the two axes together, so a log
    # slope splits each piece's length between horizontal and vertical travel.
    length = np.exp(x[:size] - x[:size].max())
    across = length * expit(-slopes.ravel())
    up = length * expit(slopes.ravel())
    t = np.concatenate([[0.0], np.cumsum(across) / across.sum()])
    r = np.concatenate([[0.0], np.cumsum(up) / up.sum()])
    t[-1] = r[-1] = 1.0
    return t, r


def encode(*, t: NDArray, r: NDArray) -> NDArray:
    """Return parameters whose polygon has the given vertices."""
    across, up = np.maximum(np.diff(t), 1e-7), np.maximum(np.diff(r), 1e-7)
    return np.concatenate([np.log(across + up), np.log(up / across)])


def axis_mesh(*, n: int, size: int | None) -> NDArray:
    """Return check locations on one axis.

    With ``size=None`` the mesh resolves half a count standard deviation in the
    interior, which needs a number of points growing like ``sqrt(n)``.
    """
    reach = np.log(50 * n)
    if size is not None:
        return expit(np.linspace(-reach, reach, size))
    count = int(2 * np.pi * np.sqrt(n)) + 1
    inner = np.sin(np.linspace(0, np.pi / 2, count + 2)[1:-1]) ** 2
    return np.union1d(inner, expit(np.linspace(-reach, reach, 40)))


def curve_points(
    *, t: NDArray, r: NDArray, n0: int, n1: int, size: int | None
) -> NDArray:
    """Return vertices plus mesh points along both axes."""
    grid_t, grid_r = axis_mesh(n=n0, size=size), axis_mesh(n=n1, size=size)
    steady = np.maximum.accumulate(r + 1e-13 * np.arange(len(r)))
    pairs = np.concatenate(
        [
            np.column_stack([t[1:-1], r[1:-1]]),
            np.column_stack([grid_t, np.interp(grid_t, t, r)]),
            np.column_stack([np.interp(grid_r, steady, t), grid_r]),
        ]
    )
    return np.clip(pairs, 0.0, 1.0 - 1e-12)


def critical_scores(
    *, t: NDArray, r: NDArray, n0: int, n1: int, reps: int, seed: int, size: int | None
) -> tuple[NDArray, NDArray]:
    """Return raw and local normal scores of every simulated dataset."""
    paths = rank_paths(
        roc=lambda q: np.interp(q, t, r),
        n0=n0,
        n1=n1,
        reps=reps,
        rng=np.random.default_rng(seed),
    )
    points = curve_points(t=t, r=r, n0=n0, n1=n1, size=size)
    raw, loc = path_scores(paths=paths, points=points, n0=n0, n1=n1)
    return norm.isf(raw), norm.isf(loc)


def main() -> None:
    """Run one search and print a JSON record."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("n0", "n1", "m"):
        parser.add_argument(name, type=int)
    parser.add_argument("scale", choices=("raw", "local"))
    parser.add_argument("seed", type=int)
    parser.add_argument("seconds", type=float)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--start", nargs="*", default=[], help="earlier JSON records")
    args = parser.parse_args()
    n0, n1, which = args.n0, args.n1, int(args.scale == "local")
    rng = np.random.default_rng(args.seed)
    arcs, first = args.m + 1, args.seed % 2
    size = arcs * PIECES
    reps = 3000 if n0 + n1 <= 200 else 1200

    def value(x: NDArray) -> float:
        t, r = polygon(x=x, arcs=arcs, first=first)
        z = critical_scores(t=t, r=r, n0=n0, n1=n1, reps=reps, seed=7, size=22)
        return float(np.quantile(z[which], 1.0 - args.alpha))

    starts = [
        np.concatenate([rng.normal(0, 0.8, size), rng.normal(0, 4.0, size)])
        for _ in range(12)
    ]
    for name in args.start:
        with open(name) as handle:
            record = json.loads(handle.read())
        if record["m"] == args.m and record["seed"] % 2 == first:
            old = encode(t=np.array(record["t"]), r=np.array(record["r"]))
            starts.append(old)
    scores = [value(x) for x in starts]
    x, best, scale, evaluations = starts[int(np.argmax(scores))], max(scores), 0.6, 12
    stop = time.monotonic() + args.seconds
    while time.monotonic() < stop:
        move = rng.random(2 * size) < max(0.12, 2.0 / size)
        step = np.concatenate([np.full(size, 0.6), np.full(size, 2.5)])
        trial = x + scale * step * move * rng.standard_normal(2 * size)
        trial[size:] = np.clip(trial[size:], -SPAN, SPAN)
        score = value(trial)
        evaluations += 1
        if score > best:
            x, best, scale = trial, score, min(1.5, scale * 1.3)
        else:
            scale = max(0.08, scale * 0.985)
    t, r = polygon(x=x, arcs=arcs, first=first)
    fresh = critical_scores(
        t=t,
        r=r,
        n0=n0,
        n1=n1,
        reps=20000 if n0 + n1 <= 200 else 8000,
        seed=99,
        size=None,
    )
    levels = {
        name: [round(float(np.quantile(z, 1 - a)), 3) for a in ALPHAS]
        for name, z in zip(("raw", "local"), fresh, strict=True)
    }
    print(
        json.dumps(
            {"n0": n0, "n1": n1, "m": args.m, "scale": args.scale, "seed": args.seed}
            | {"alpha": args.alpha, "evaluations": evaluations}
            | {"searched": round(best, 3), "fresh": levels}
            | {"t": np.round(t, 5).tolist(), "r": np.round(r, 5).tolist()}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
