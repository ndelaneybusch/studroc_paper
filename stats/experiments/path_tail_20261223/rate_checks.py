"""Numerical checks for the limit theory in ``stats/path_tail.md``.

Four tasks, each run as ``uv run python rate_checks.py TASK ...``:

* ``flux``: hitting probability of the product of two normal tails along a pair
  of independent stationary Ornstein-Uhlenbeck processes with correlation
  ``exp(-|lag| / 2)``, against the survival bound of section 6.3 and the
  flux rate of section 6.5.
* ``floor N REPS``: critical normal score of the product envelope
  ``P_t(I >= D_t) P_t(J <= E_t)`` and its reflection along the diagonal, the
  best level any certificate built on that envelope can reach.
* ``stairs N0 N1 REPS BATCHES K [K ...]``: critical normal scores of diagonal
  staircases whose ``K`` corners are equally spaced in the variance-stabilized
  coordinate ``2 asin(sqrt(t))``.
* ``kink``: null law of the limiting score at an interior kink, a bivariate
  normal orthant probability, against the kink cost of section 8.5.
"""

import argparse

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import ndtri_exp
from scipy.stats import binom, multivariate_normal, norm
from worst_staircase import RankPool

ALPHAS = (0.05, 0.2, 0.5)


def hazard_integral(*, z: float) -> float:
    """Return the integral of ``x h(x)^2`` up to ``z`` for the normal hazard ``h``."""

    def integrand(x: float) -> float:
        return x * np.exp(2.0 * (norm.logpdf(x) - norm.logsf(x)))

    return quad(integrand, -12.0, z, limit=200)[0]


def survival_bound(*, z: float, travel: float, coordinates: int) -> float:
    """Return the survival-lemma bound on a one-directional miss probability.

    The test function is ``(1 - exp(S - L))_+`` normalized in ``L2``, where
    ``S`` sums ``-log Q`` over the coordinates and ``L = -log Q(z)``.

    Args:
        z: Normal score of the level.
        travel: Total logit time travelled, summed over coordinates.
        coordinates: One for a single process, two for the product of tails.

    Returns:
        One minus the lower bound ``exp(-entropy - travel * energy)``.
    """
    depth = -float(norm.logsf(z))

    def density(s: float) -> float:
        return (s if coordinates == 2 else 1.0) * np.exp(-s)

    def square(s: float) -> float:
        return np.expm1(s - depth) ** 2

    def hazard_square(v: float) -> float:
        x = -ndtri_exp(-v)
        return np.exp(2.0 * (v - x * x / 2.0)) / (2.0 * np.pi)

    mass = quad(lambda s: square(s) * density(s), 0.0, depth)[0]
    entropy = (
        quad(
            lambda s: square(s) * np.log(square(s) / mass) * density(s),
            0.0,
            depth * (1.0 - 1e-12),
        )[0]
        / mass
    )

    def inner(v: float) -> float:
        weight = -np.expm1(v - depth) if coordinates == 2 else np.exp(v - depth)
        return hazard_square(v) * weight

    energy = 0.5 * np.exp(-depth) * quad(inner, 0.0, depth)[0] / mass
    return float(-np.expm1(-entropy - travel * energy))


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
        pair = survival_bound(z=z, travel=2.0 * span, coordinates=2)
        solo = survival_bound(z=z, travel=span, coordinates=1)
        print(
            f"  z {z}: product {np.mean(product < np.log(level)):.4f}"
            f" bound {pair:.4f} flux {1.0 - np.exp(-rate - start):.4f}"
            f" | single {np.mean(single > z):.4f}"
            f" bound {solo:.4f} flux {1.0 - np.exp(-one):.4f}"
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


def kink_check(*, reps: int, seed: int) -> None:
    """Print the excess miss probability at a kink in units of ``ell log(1/ell)``.

    At a kink whose standardized tangent turns by ``bend``, the limiting score
    is ``P(Z1' > U1, Z2' > U2)`` for standard normal pairs with correlation
    ``cos(bend)``, evaluated at an independent copy ``(U1, U2)``. The single
    tails ``Q(max(U1, U2))`` belong to the adjoining smooth pieces.

    Args:
        reps: Number of simulated pairs.
        seed: Seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    for bend in (np.pi / 2, np.pi / 3, np.pi / 4):
        rho = float(np.cos(bend))
        first = rng.standard_normal(reps)
        second = rho * first + np.sqrt(1.0 - rho**2) * rng.standard_normal(reps)
        single = norm.sf(np.maximum(first, second))
        score = single.copy()
        near = single < 0.02
        law = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
        score[near] = law.cdf(-np.column_stack([first, second])[near])
        cost = 1.0 - bend / np.tan(bend) if bend < np.pi / 2 else 1.0
        cells = []
        for level in (3e-3, 1e-3, 3e-4):
            excess = np.mean(score < level) - np.mean(single < level)
            cells.append(f"{level:g}: {excess / (level * -np.log(level)):.3f}")
        print(f"bend {bend:.3f}, predicted {cost:.3f}; " + "  ".join(cells), flush=True)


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
    kink = tasks.add_parser("kink")
    kink.add_argument("--reps", type=int, default=400000)
    args = parser.parse_args()
    if args.task == "flux":
        flux_check(span=args.span, mesh=args.mesh, reps=args.reps, seed=3)
    elif args.task == "floor":
        product_floor(n=args.n, reps=args.reps, seed=5)
    elif args.task == "kink":
        kink_check(reps=args.reps, seed=1)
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
