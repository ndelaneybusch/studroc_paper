"""Verify a strict risk lower bound for the ideal local majorant at 15/15."""

from fractions import Fraction
from math import comb, factorial

N = 15
Q = Fraction("0.5073665")
W = 1 - Q
CUTOFF = Fraction("0.02018221")
FOOT = Fraction("0.00295")


def check_constants() -> None:
    """Bound the normal integral and g(FOOT) by Taylor inequalities."""
    z = Fraction("2.05")
    integral_upper = sum(
        (-1) ** j * z ** (2 * j + 1) / (2**j * factorial(j) * (2 * j + 1))
        for j in range(19)
    )
    density_upper = Fraction("0.398942281")
    assert 2 * Fraction("3.1415926535") * density_upper**2 > 1
    assert Fraction(1, 2) - density_upper * integral_upper > CUTOFF
    log_bound = Fraction("5.84")
    assert sum(log_bound**j / factorial(j) for j in range(18)) * FOOT > 1
    assert FOOT * (1 + log_bound) < CUTOFF


def masses(p: Fraction) -> list[Fraction]:
    """Compute all N-trial binomial masses as rationals."""
    return [comb(N, i) * p**i * (1 - p) ** (N - i) for i in range(N + 1)]


def verify() -> None:
    """Sum disjoint guaranteed misses directly from the path definition."""
    check_constants()
    f = masses(Q)
    h = masses(W)
    tails = [sum(h[j:]) for j in range(N + 1)]
    ends = foot = Fraction(0)
    for d, fd in enumerate(f):
        for e, he in enumerate(h):
            path = [0] + [e] * d + [N] * (N - d) + [N]
            initial = sum(h[: path[1] + 1])
            top = sum(fi for i, fi in enumerate(f) if path[i + 1] == N)
            lower = sum(fi * tails[path[i]] for i, fi in enumerate(f))
            if min(initial, top) < CUTOFF:
                ends += fd * he
            elif lower <= FOOT:
                foot += fd * he
    assert ends + foot > Fraction("0.05034")
    print(f"q={float(Q)} w={float(W)} endpoints={float(ends):.12f}")
    print(f"foot_only_bound={float(foot):.12f} risk_bound={float(ends + foot):.12f}")
    print(f"exact_lower_bound={ends + foot}")


if __name__ == "__main__":
    verify()
