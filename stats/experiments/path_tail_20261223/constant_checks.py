"""Check finite path-tail counterexamples and Gaussian energy calculations.

Run with uv run python stats/experiments/path_tail_20261223/constant_checks.py.
"""

from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, exp, pi, sqrt

from scipy.integrate import quad
from scipy.special import expit, ndtri_exp


def coefficients(path: tuple[int, ...]) -> list[Fraction]:
    """Return exact Bernstein coefficients of the upper score on the diagonal."""
    n = len(path)
    return [
        Fraction(
            sum(
                comb(n, i) * comb(n, k - i)
                for i, height in enumerate((*path, n))
                if 0 <= k - i <= height
            ),
            comb(2 * n, k),
        )
        for k in range(2 * n + 1)
    ]


def split(values: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    """Subdivide Bernstein coefficients exactly at the midpoint."""
    left, right = [], []
    while values:
        left.append(values[0])
        right.append(values[-1])
        values = [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]
    return left, right[::-1]


def evaluate(*, values: list[Fraction], t: Fraction) -> Fraction:
    """Evaluate a Bernstein polynomial at a rational argument."""
    n = len(values) - 1
    return sum(
        (v * comb(n, k) * t**k * (1 - t) ** (n - k) for k, v in enumerate(values)),
        start=Fraction(0),
    )


def check_diagonal() -> None:
    """Certify the two tied paths and the 95% failure under a concave perturbation."""
    n = 5
    paths = set(combinations_with_replacement(range(n + 1), n))
    rejected = set()
    tied = {(0, 0, 0, 0, 4), (0, 1, 1, 1, 1)}
    threshold = coefficients((0, 0, 0, 0, 4))
    assert threshold == coefficients((0, 1, 1, 1, 1))[::-1]
    epsilon = Fraction(1, 1000)
    for path in paths:
        values = coefficients(path)
        pieces = [values]
        for _ in range(3):
            pieces = [half for piece in pieces for half in split(piece)]
        low = min(map(min, pieces))
        high = min(evaluate(values=values, t=Fraction(j, 5)) for j in range(1, 5))
        if path in tied:
            assert low > Fraction(155, 1000) and high < Fraction(158, 1000)
        elif path in {(0, 0, 0, 0, 5), (1, 1, 1, 1, 1)}:
            # A strict coefficient increase gives strict dominance in the interior.
            reference = threshold if path[0] == 0 else threshold[::-1]
            assert values != reference
            assert all(x >= y for x, y in zip(values, reference, strict=True))
        elif high < Fraction(152, 1000):
            assert high + n * epsilon / 4 < Fraction(155, 1000)
            rejected.add(path)
        else:
            assert low > Fraction(158, 1000)
    reverse = {tuple(n - height for height in reversed(p)) for p in rejected}
    assert not reverse.intersection(rejected | tied)
    assert len(rejected) == 6
    null_error = Fraction(len(rejected | reverse), len(paths))
    perturbed = (
        Fraction(len(rejected | reverse | tied), len(paths)) * (1 - epsilon) ** n
    )
    assert null_error < Fraction(1, 20) < perturbed
    print(f"Diagonal error {null_error}, perturbed error >= {float(perturbed):.8f}")


def check_length() -> None:
    """Check the smooth length inequality for steep, shallow and changing slopes."""
    for ratio in (0.01, 1.0, 100.0):
        for power in (0.25, 0.75, 1.0, 2.0, 6.0):

            def integrand(x: float, *, p: float = power, scale: float = ratio) -> float:
                """Evaluate length density for a power map of a logit window."""
                u = (x + 8) / 16
                y = 16 * u**p - 8
                slope = p * u ** (p - 1)
                weight = (
                    scale * slope**2 * expit(y) * expit(-y) / (expit(x) * expit(-x))
                )
                return (weight + slope) / (1 + weight)

            value, error = quad(func=integrand, a=-8, b=8, epsrel=1e-10)
            assert error < 1e-7
            if power == 1:
                assert abs(value - 16) < 1e-10
            else:
                assert 0 < value < 16 - error
    print("Logit length checked on 15 curves and class ratios")


def energy_ratio(level_log: float) -> float:
    """Evaluate twice one coordinate energy divided by the predicted leading scale."""

    def integrand(v: float) -> float:
        """Integrate out the second exponential coordinate analytically."""
        x = -ndtri_exp(-v)
        hazard = exp(v - x * x / 2) / sqrt(2 * pi)
        return hazard**2 * (1 - exp(v - level_log))

    integral, error = quad(func=integrand, a=0, b=level_log, epsrel=1e-10)
    assert error < 1e-7 * integral
    return integral / level_log**2


if __name__ == "__main__":
    check_diagonal()
    check_length()
    for value in (5, 10, 20, 50, 100, 500):
        print(f"L={value:3d}, normalized energy {energy_ratio(value):.6f}")
