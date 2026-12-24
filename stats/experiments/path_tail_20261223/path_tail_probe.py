"""Closed-form path-tail ROC tube: critical levels, coverage, and widths.

For a merged rank path with ``p[i]`` positives ranked above the i-th negative
(``p[0] = 0``, ``p[n0 + 1] = n1``), and independent ``I ~ Bin(n0, t)`` and
``J ~ Bin(n1, r)``, the two tail values at a candidate point ``(t, r)`` are::

    A_U(t, r) = P(J <= p[I + 1]),    A_L(t, r) = P(J >= p[I]).

The tube at local level ``ell`` keeps every ``r`` with both values at least
``ell``. It is the order-statistic tube of the full-bracket fiducial cloud with
an infinite number of draws. A curve ``R`` is covered exactly when its
path-tail statistic, the minimum of both values along the curve, is at least
``ell``.

Tasks, each run as ``uv run python path_tail_probe.py TASK N0 N1 REPS``:

* ``identity``: closed form against simulated spacing brackets.
* ``levels``: critical level by shape, and coverage at the diagonal's level.
* ``coverage``: coverage with the level calibrated at the band's centre curve.
* ``compare``: paired coverage and area against the production bands.

``--shapes`` restricts the last three tasks to a semicolon-separated list.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.stats import binom, norm
from scipy.stats import t as student_t

from studroc_paper.methods import M3Floor, fiducial_band_suite_rs, m3_band_rs

ALPHAS = (0.05, 0.2, 0.5)
Curve = Callable[[NDArray], NDArray]


@dataclass(frozen=True)
class Shape:
    """A true ROC and its interior jumps.

    Attributes:
        roc: Right-continuous ROC function on ``[0, 1]``.
        jumps: Tuples ``(t, left limit, value)`` for each jump before FPR 1.
    """

    roc: Curve
    jumps: tuple[tuple[float, float, float], ...] = ()


def binormal(*, auc: float, sd_ratio: float = 1.0) -> Shape:
    """Return a binormal ROC with positive-to-negative SD ratio ``sd_ratio``."""
    shift = norm.ppf(auc) * np.sqrt(1.0 + sd_ratio**2)
    return Shape(roc=lambda t: norm.sf((norm.isf(t) - shift) / sd_ratio))


def shifted_t(*, auc: float, df: float) -> Shape:
    """Return the ROC of a Student-t location shift with the given AUC."""
    scores = student_t.ppf((np.arange(4000) + 0.5) / 4000, df)
    shift = brentq(lambda d: student_t.cdf(scores + d, df).mean() - auc, 0.0, 1e5)
    return Shape(
        roc=lambda t: np.where(
            np.asarray(t) > 0, student_t.sf(student_t.isf(t, df) - shift, df), 0.0
        )
    )


def staircase(*, steps: NDArray) -> Shape:
    """Return the ROC that jumps to ``steps[k]`` at FPR ``steps[k]``."""
    levels = np.concatenate([[0.0], steps])
    return Shape(
        roc=lambda t: np.where(
            np.asarray(t) >= 1.0, 1.0, levels[np.searchsorted(steps, t, side="right")]
        ),
        jumps=tuple(
            (float(steps[k]), float(levels[k]), float(levels[k + 1]))
            for k in range(len(steps))
        ),
    )


def shape_library(*, n0: int) -> dict[str, Shape]:
    """Return the probe's shapes; the last three are staircases."""
    logit = 1 / (1 + np.exp(-np.linspace(-np.log(n0), np.log(n0), 12)))
    return {
        "diagonal": Shape(roc=lambda t: np.asarray(t, dtype=float)),
        "binormal .8": binormal(auc=0.8),
        "binormal .95": binormal(auc=0.95),
        "binormal .99": binormal(auc=0.99),
        "hetero sd 3, .8": binormal(auc=0.8, sd_ratio=3.0),
        "hetero sd 5, .6": binormal(auc=0.6, sd_ratio=5.0),
        "hetero sd .2, .6": binormal(auc=0.6, sd_ratio=0.2),
        "t2 .95": shifted_t(auc=0.95, df=2),
        "t2 .99": shifted_t(auc=0.99, df=2),
        "t1.1 .95": shifted_t(auc=0.95, df=1.1),
        "one step": Shape(
            roc=lambda t: np.where(
                np.asarray(t) >= 1, 1.0, 0.5 * (np.asarray(t) >= 0.5)
            ),
            jumps=((0.5, 0.0, 0.5),),
        ),
        "5 equal steps": staircase(steps=np.arange(1, 6) / 6),
        "12 logit steps": staircase(steps=logit),
    }


def rank_paths(
    *, roc: Curve, n0: int, n1: int, reps: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Draw rank paths ``p[0..n0 + 1]`` from the exact rank law of ``roc``."""
    negatives = np.sort(rng.random((reps, n0)), axis=1)
    positives = np.sort(rng.random((reps, n1)), axis=1)
    paths = np.zeros((reps, n0 + 2), dtype=np.int64)
    paths[:, -1] = n1
    for path, u, v in zip(paths, negatives, positives, strict=True):
        path[1:-1] = np.searchsorted(v, roc(u), side="right")
    return paths


def check_points(*, shape: Shape, n0: int, n1: int, size: int = 120) -> NDArray:
    """Return ``(t, r)`` points on the completed curve where misses are checked."""
    logit_t = 1 / (1 + np.exp(-np.linspace(-np.log(200 * n0), np.log(200 * n0), size)))
    fine = np.unique(
        np.concatenate(
            [1 / (1 + np.exp(-np.linspace(-30, 30, 40001))), np.linspace(0, 1, 8001)]
        )
    )
    logit_r = 1 / (1 + np.exp(-np.linspace(-np.log(200 * n1), np.log(200 * n1), size)))
    inverse = fine[np.searchsorted(shape.roc(fine), logit_r).clip(0, len(fine) - 1)]
    grid = np.unique(np.concatenate([[0.0], logit_t, inverse, np.linspace(0, 1, 101)]))
    grid = grid[grid < 1.0]
    rows = [np.column_stack([grid, np.clip(shape.roc(grid), 0.0, 1.0)])]
    rows += [np.array([[t, left], [t, value]]) for t, left, value in shape.jumps]
    # Left limit at FPR one, where every fresh negative counts.
    rows += [np.array([[1.0, float(shape.roc(np.array([1.0 - 1e-12]))[0])]])]
    return np.concatenate(rows)


def binomial_tables(
    *, t: NDArray, r: NDArray, n0: int, n1: int
) -> tuple[NDArray, NDArray, NDArray]:
    """Return ``P(I = i)`` by ``t`` and ``P(J <= j)``, ``P(J >= j)`` by ``r``."""
    counts = np.arange(n1 + 1)[None]
    return (
        binom.pmf(np.arange(n0 + 1)[None], n0, t[:, None]),
        binom.cdf(counts, n1, r[:, None]),
        binom.sf(counts - 1, n1, r[:, None]),
    )


def path_tail_statistic(
    *, paths: NDArray, points: NDArray, n0: int, n1: int
) -> NDArray:
    """Return each path's minimum tail value along the checked curve points."""
    weights, _, _ = binomial_tables(t=points[:, 0], r=points[:1, 1], n0=n0, n1=n1)
    _, below, above = binomial_tables(t=points[:1, 0], r=points[:, 1], n0=n0, n1=n1)
    out = np.empty(len(paths))
    for k, path in enumerate(paths):
        upper = np.einsum("ki,ki->k", weights, below[:, path[1:]])
        lower = np.einsum("ki,ki->k", weights, above[:, path[:-1]])
        out[k] = min(upper.min(), lower.min())
    return out


def simulate_statistic(
    *, shape: Shape, n0: int, n1: int, reps: int, seed: int
) -> NDArray[np.float64]:
    """Simulate the path-tail statistic of a curve under its own rank law."""
    paths = rank_paths(
        roc=shape.roc, n0=n0, n1=n1, reps=reps, rng=np.random.default_rng(seed)
    )
    points = check_points(shape=shape, n0=n0, n1=n1)
    return path_tail_statistic(paths=paths, points=points, n0=n0, n1=n1)


def run_identity(*, n0: int, n1: int, reps: int) -> None:
    """Compare the closed-form tail values with simulated spacing brackets."""
    rng = np.random.default_rng(1)
    path = rank_paths(roc=binormal(auc=0.85).roc, n0=n0, n1=n1, reps=1, rng=rng)[0]
    u = rng.random((reps, n0))
    v = np.sort(rng.random((reps, n1)), axis=1)
    v = np.column_stack([np.zeros(reps), v, np.ones(reps)])
    worst = 0.0
    for t in (0.02, 0.1, 0.4, 0.9):
        cell = (u <= t).sum(axis=1)
        low = v[np.arange(reps), path[cell]]
        high = v[np.arange(reps), np.minimum(path[cell + 1] + 1, n1 + 1)]
        weights = binom.pmf(np.arange(n0 + 1), n0, t)
        for r in (0.2, 0.6, 0.9, 0.98):
            exact_low = weights @ binom.sf(path[:-1] - 1, n1, r)
            exact_high = weights @ binom.cdf(path[1:], n1, r)
            worst = max(
                worst,
                abs((low <= r).mean() - exact_low),
                abs((high >= r).mean() - exact_high),
            )
    print(f"largest |simulated - closed form| over 32 tail values: {worst:.5f}")


def run_levels(*, n0: int, n1: int, reps: int, shapes: dict[str, Shape]) -> None:
    """Print critical levels and coverage at the diagonal's level by shape."""
    diagonal = simulate_statistic(
        shape=shape_library(n0=n0)["diagonal"], n0=n0, n1=n1, reps=reps, seed=1
    )
    levels = np.quantile(diagonal, ALPHAS)
    print(f"{n0}/{n1}, {reps} paths; alpha = {ALPHAS}")
    for name, shape in shapes.items():
        stat = simulate_statistic(shape=shape, n0=n0, n1=n1, reps=reps, seed=5)
        critical = "/".join(f"{norm.isf(q):.2f}" for q in np.quantile(stat, ALPHAS))
        cover = "/".join(f"{(stat >= level).mean():.3f}" for level in levels)
        print(f"  {name:17s} critical z {critical}   coverage at diagonal {cover}")


class Tube:
    """Path-tail tail values on the native grid, tabulated over TPR."""

    def __init__(self, *, n0: int, n1: int, size: int = 600) -> None:
        """Build the binomial tables for one design."""
        self.n0, self.n1 = n0, n1
        self.grid = np.arange(n0 + 1) / n0
        logit = np.linspace(-np.log(300 * n1), np.log(300 * n1), size)
        self.r = np.concatenate([[0.0], 1 / (1 + np.exp(-logit)), [1.0]])
        self.weights, self.below, self.above = binomial_tables(
            t=self.grid, r=self.r, n0=n0, n1=n1
        )

    def tails(self, *, path: NDArray) -> tuple[NDArray, NDArray]:
        """Return ``A_U`` and ``A_L`` as grid-by-TPR matrices."""
        return (
            self.weights @ self.below[:, path[1:]].T,
            self.weights @ self.above[:, path[:-1]].T,
        )

    def edges(
        self, *, tails: tuple[NDArray, NDArray], level: float
    ) -> tuple[NDArray, NDArray]:
        """Return the tube, rounded outward to the TPR table."""
        last = len(self.r) - 1
        above = np.minimum((tails[0] >= level).sum(axis=1), last)
        below = np.maximum((tails[1] < level).sum(axis=1) - 1, 0)
        return self.r[below], self.r[above]

    def plug_in_levels(
        self, *, tails: tuple[NDArray, NDArray], rng: np.random.Generator
    ) -> NDArray:
        """Return critical levels simulated at the tube's centre curve."""
        centre = self.r[np.argmin(np.abs(tails[0] - tails[1]), axis=1)]
        centre = np.maximum.accumulate(centre)
        centre[0], centre[-1] = 0.0, 1.0
        null_paths = rank_paths(
            roc=lambda t: np.interp(t, self.grid, centre),
            n0=self.n0,
            n1=self.n1,
            reps=400,
            rng=rng,
        )
        points = np.column_stack([self.grid[:-1], centre[:-1]])
        null = path_tail_statistic(
            paths=null_paths, points=points, n0=self.n0, n1=self.n1
        )
        return np.quantile(null, ALPHAS)


def run_coverage(*, n0: int, n1: int, reps: int, shapes: dict[str, Shape]) -> None:
    """Print coverage when the level is calibrated at each band's centre curve."""
    tube = Tube(n0=n0, n1=n1)
    rng = np.random.default_rng(3)
    for name, shape in shapes.items():
        paths = rank_paths(roc=shape.roc, n0=n0, n1=n1, reps=reps, rng=rng)
        points = check_points(shape=shape, n0=n0, n1=n1)
        stat = path_tail_statistic(paths=paths, points=points, n0=n0, n1=n1)
        levels = np.array(
            [tube.plug_in_levels(tails=tube.tails(path=p), rng=rng) for p in paths]
        )
        cover = (stat[:, None] >= levels).mean(axis=0).round(3)
        print(f"{n0}/{n1} {name:17s} reps {reps} plug-in coverage {cover}")


def run_compare(*, n0: int, n1: int, reps: int, shapes: dict[str, Shape]) -> None:
    """Print paired grid coverage and step-extension area relative to the hybrid."""
    tube = Tube(n0=n0, n1=n1)
    library = shape_library(n0=n0)
    diagonal, worst = (
        np.quantile(
            simulate_statistic(shape=library[k], n0=n0, n1=n1, reps=4000, seed=1),
            ALPHAS,
        )
        for k in ("diagonal", "12 logit steps")
    )
    for name, shape in shapes.items():
        rng = np.random.default_rng(17)
        truth = shape.roc(tube.grid)
        area: dict[tuple[float, str], list[float]] = {}
        hit: dict[tuple[float, str], list[bool]] = {}
        paths = rank_paths(roc=shape.roc, n0=n0, n1=n1, reps=reps, rng=rng)
        for k, path in enumerate(paths):
            steps = np.diff(path)
            labels = np.concatenate([np.r_[np.ones(s, dtype=int), 0] for s in steps])[
                :-1
            ]
            scores = -np.arange(len(labels), dtype=float)
            suite = fiducial_band_suite_rs(
                y_true=labels,
                y_score=scores,
                alphas=list(ALPHAS),
                m3_floors={"raw": False, "hybrid": M3Floor()},
                random_state=k,
            )
            tails = tube.tails(path=path)
            plug_in = tube.plug_in_levels(tails=tails, rng=rng)
            for a, alpha in enumerate(ALPHAS):
                bands = dict(suite.bands[alpha])
                bands["m3"] = m3_band_rs(labels, scores, alpha=alpha)[1:]
                bands["pt-diagonal"] = tube.edges(tails=tails, level=diagonal[a])
                bands["pt-plug-in"] = tube.edges(tails=tails, level=plug_in[a])
                bands["pt-worst"] = tube.edges(tails=tails, level=worst[a])
                for arm, (lower, upper) in bands.items():
                    miss = (truth > upper + 1e-6) | (truth < lower - 1e-6)
                    hit.setdefault((alpha, arm), []).append(not miss[:-1].any())
                    area.setdefault((alpha, arm), []).append(
                        float((upper[1:] - lower[:-1]).mean())
                    )
        for alpha in ALPHAS:
            base = np.mean(area[(alpha, "hybrid")])
            cells = "  ".join(
                f"{arm} {np.mean(area[(level, arm)]) / base:.2f} "
                f"({np.mean(hit[(level, arm)]):.3f})"
                for level, arm in area
                if level == alpha
            )
            print(f"{n0}/{n1} {name:17s} a={alpha} reps {reps}: {cells}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("identity", "levels", "coverage", "compare"))
    parser.add_argument("n0", type=int)
    parser.add_argument("n1", type=int)
    parser.add_argument("reps", type=int)
    parser.add_argument("--shapes", default="")
    args = parser.parse_args()
    if args.task == "identity":
        run_identity(n0=args.n0, n1=args.n1, reps=args.reps)
    else:
        every = shape_library(n0=args.n0)
        chosen = [name.strip() for name in args.shapes.split(";") if name] or every
        runner = {
            "levels": run_levels,
            "coverage": run_coverage,
            "compare": run_compare,
        }
        runner[args.task](
            n0=args.n0,
            n1=args.n1,
            reps=args.reps,
            shapes={name: every[name] for name in chosen},
        )
