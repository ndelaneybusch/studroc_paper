"""Numerical checks for the limit theory in ``stats/path_tail_rate.md``.

Three tasks, each run as ``uv run python rate_checks.py TASK ...``:

* ``flux``: hitting probability of the product of two normal tails along a pair
  of independent stationary Ornstein-Uhlenbeck processes with correlation
  ``exp(-|lag| / 2)``, against the flux formula of section 5.
* ``floor N REPS``: critical normal score of the product envelope
  ``P_t(I >= D_t) P_t(J <= E_t)`` and its reflection along the diagonal, the
  best level any certificate built on that envelope can reach.
* ``stairs N0 N1 REPS BATCHES K [K ...]``: critical normal scores of diagonal
  staircases whose ``K`` corners are equally spaced in the variance-stabilized
  coordinate ``2 asin(sqrt(t))``.
"""

import argparse

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.stats import binom, norm
from worst_staircase import RankPool

ALPHAS = (0.05, 0.2, 0.5)


def hazard_integral(*, z: float) -> float:
    """Return the integral of ``x h(x)^2`` up to ``z`` for the normal hazard ``h``."""

    def integrand(x: float) -> float:
        return x * np.exp(2.0 * (norm.logpdf(x) - norm.logsf(x)))

    return quad(integrand, -12.0, z, limit=200)[0]


def flux_check(*, span: float, mesh: float, reps: int, seed: int) -> None:
    """Print simulated and predicted hitting probabilities for the product field.

    Args:
        span: Logit time travelled by each process.
        mesh: Time step of the exact autoregressive discretization.
        reps: Number of independent process pairs.
        seed: Seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    rho = float(np.exp(-mesh / 2.0))
    scale = float(np.sqrt(1.0 - rho**2))
    x, y = rng.standard_normal(reps), rng.standard_normal(reps)
    product, single = norm.logsf(x) + norm.logsf(y), x.copy()
    for _ in range(int(span / mesh)):
        x = rho * x + scale * rng.standard_normal(reps)
        y = rho * y + scale * rng.standard_normal(reps)
        product = np.minimum(product, norm.logsf(x) + norm.logsf(y))
        single = np.maximum(single, x)
    print(f"span {span} per process, mesh {mesh}, {reps} pairs")
    for z in (2.6, 3.0, 3.4, 3.8, 4.2):
        level = float(norm.sf(z))
        start = level * (1.0 - np.log(level))
        rate = 0.5 * level * hazard_integral(z=z) * 2.0 * span
        one = 0.5 * span * z * norm.pdf(z) + level
        print(
            f"  z {z}: product {np.mean(product < np.log(level)):.4f}"
            f" flux {1.0 - np.exp(-rate - start):.4f}"
            f" | single {np.mean(single > z):.4f} flux {1.0 - np.exp(-one):.4f}"
        )


def product_floor(*, n: int, reps: int, seed: int) -> None:
    """Print critical scores of the diagonal product envelope at equal sizes.

    The envelope is evaluated at every observation with the one-sided limits
    that minimize it there, so the printed scores are lower bounds on the
    scores the continuum envelope requires.

    Args:
        n: Size of each class.
        reps: Number of simulated sample pairs.
        seed: Seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    upper, lower = np.empty(reps), np.empty(reps)
    for k in range(reps):
        u, v = np.sort(rng.random(n)), np.sort(rng.random(n))
        cuts = np.concatenate([u, v])
        neg_left = np.searchsorted(u, cuts, side="left")
        neg_right = np.searchsorted(u, cuts, side="right")
        pos_left = np.searchsorted(v, cuts, side="left")
        pos_right = np.searchsorted(v, cuts, side="right")
        upper[k] = np.min(
            binom.sf(neg_right - 1, n, cuts) * binom.cdf(pos_left, n, cuts)
        )
        lower[k] = np.min(
            binom.cdf(neg_left, n, cuts) * binom.sf(pos_right - 1, n, cuts)
        )
    both = np.minimum(upper, lower)
    scores = {a: round(float(norm.isf(np.quantile(both, a))), 3) for a in ALPHAS}
    print(f"{n}/{n} product envelope on the diagonal, {reps} pairs: z {scores}")


def spaced_corners(*, corners: int) -> NDArray[np.float64]:
    """Return ``corners`` probabilities equally spaced in ``2 asin(sqrt(t))``."""
    angle = np.pi * (np.arange(corners) + 0.5) / corners
    return np.sin(angle / 2.0) ** 2


def staircase_scores(
    *, n0: int, n1: int, reps: int, batches: int, corners: list[int]
) -> None:
    """Print critical scores of variance-spaced diagonal staircases.

    Args:
        n0: Number of negatives.
        n1: Number of positives.
        reps: Rank paths per batch.
        batches: Number of independent batches.
        corners: Numbers of jumps before FPR one to evaluate.
    """
    pools = [RankPool(n0=n0, n1=n1, reps=reps, seed=40 + b) for b in range(batches)]
    for count in corners:
        cuts = spaced_corners(corners=count)
        stat = np.concatenate([p.statistic(jumps=cuts, heights=cuts) for p in pools])
        scores = {a: round(float(norm.isf(np.quantile(stat, a))), 3) for a in ALPHAS}
        print(
            f"{n0}/{n1} corners {count:3d} ({len(stat)} paths): z {scores}", flush=True
        )


def main() -> None:
    """Run one task from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    flux = tasks.add_parser("flux")
    flux.add_argument("--span", type=float, default=12.0)
    flux.add_argument("--mesh", type=float, default=2.5e-4)
    flux.add_argument("--reps", type=int, default=6000)
    floor = tasks.add_parser("floor")
    floor.add_argument("n", type=int)
    floor.add_argument("reps", type=int)
    stairs = tasks.add_parser("stairs")
    stairs.add_argument("n0", type=int)
    stairs.add_argument("n1", type=int)
    stairs.add_argument("reps", type=int)
    stairs.add_argument("batches", type=int)
    stairs.add_argument("corners", type=int, nargs="+")
    args = parser.parse_args()
    if args.task == "flux":
        flux_check(span=args.span, mesh=args.mesh, reps=args.reps, seed=3)
    elif args.task == "floor":
        product_floor(n=args.n, reps=args.reps, seed=5)
    else:
        staircase_scores(
            n0=args.n0,
            n1=args.n1,
            reps=args.reps,
            batches=args.batches,
            corners=args.corners,
        )


if __name__ == "__main__":
    main()
