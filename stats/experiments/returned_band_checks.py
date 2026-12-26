"""Check the hybrid ramp, tightened floor cost and grid-specific ELL calibration.

Run with uv run python stats/experiments/returned_band_checks.py.
"""

from fractions import Fraction
from itertools import product
from math import comb, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.stats import betabinom, binom

from studroc_paper.methods.fiducial_band_rs import _require_fiducial_core
from studroc_paper.methods.hybrid_floor import (
    exact_left_cutoff,
    exact_right_start,
    stitch_m3_floor,
)
from studroc_paper.methods.m3_band_rs import _ell_bounds

type Vector = NDArray[np.float64]
type Bounds = tuple[Vector, Vector]


def count_cdf(*, successes: int, per_mille: int) -> Fraction:
    """Return an exact binomial CDF for 500 trials at a rational probability."""
    return Fraction(
        sum(
            comb(500, i) * per_mille**i * (1000 - per_mille) ** (500 - i)
            for i in range(successes + 1)
        ),
        1000**500,
    )


def ramp_check() -> None:
    """Verify both masks and the strict failure bound for the one-turn ramp."""
    left = exact_left_cutoff(n0=500, n_draws=20_000, trim_depth=1, eps=0.001)
    right = exact_right_start(n0=500, run_length=500 - 37, delta=0.025)
    assert left < 25 < right
    assert 20_000 * Fraction(476, 500) ** 500 < Fraction(1, 1000)
    assert 1 - count_cdf(successes=36, per_mille=52) < Fraction(1, 40)
    positives = 1 - Fraction(989, 998) ** 500 - Fraction(899, 998) ** 500
    negatives = count_cdf(successes=25, per_mille=51) - count_cdf(
        successes=36, per_mille=140
    )
    cap = 1 - positives * negatives
    assert cap < Fraction(493333, 1_000_000)
    print(f"Ramp: left <= {left}, right >= {right}, coverage <= {float(cap):.10f}")


def grid_certificate(*, negative: Bounds, grid: Vector) -> Bounds:
    """Relax the negative pivot constraints without changing any knot gathers."""
    low, high = negative
    low_index = np.searchsorted(grid, low, side="right") - 1
    high_index = np.minimum(np.searchsorted(grid, high, side="right"), len(grid) - 1)
    lower, upper = grid[low_index], grid[high_index]
    np.testing.assert_array_equal(
        np.searchsorted(lower, grid), np.searchsorted(low, grid)
    )
    np.testing.assert_array_equal(
        np.searchsorted(upper, grid[:-1], side="right"),
        np.searchsorted(high, grid[:-1]),
    )
    return lower, upper


def equality_check() -> None:
    """Check grid ties and the relaxed probability by enumerating cell assignments."""
    grid = np.arange(5) / 4
    negative = np.array([0.0, 0.25, 0.71, 0.75]), np.array([0.25, 0.49, 0.75, 1.0])
    low, high = grid_certificate(negative=negative, grid=grid)
    samples = np.sort(np.array(list(product(grid[:-1] + 0.125, repeat=4))), axis=1)
    inside = np.ones(len(samples), dtype=bool)
    for t in grid[1:-1]:
        count = (samples < t).sum(axis=1)
        inside &= count >= (negative[1] < t).sum()
        inside &= count <= (negative[0] < t).sum()
    core = _require_fiducial_core()
    np.testing.assert_allclose(core.ell_crossing_probability(low, high), inside.mean())


def closure_check() -> None:
    """Check capped increments against production tightening on all 128 masks."""
    lower = np.array([0, 0.2, 0.3, 0.5, 0.5, 0.85, 1])
    upper = np.array([0.3, 0.4, 0.6, 0.7, 0.85, 0.95, 1])
    x = np.array([0, 0, 0.25, 0.3, 0.55, 0.6, 1])
    y = np.array([0.25, 0.75, 0.75, 0.8, 1, 1, 1])
    for mask in product([False, True], repeat=len(lower)):
        region = np.array(mask)
        lo, hi = stitch_m3_floor(
            lower=lower,
            upper=upper,
            m3_lower=x,
            m3_upper=y,
            region=region,
            closure="tighten",
        )
        expected_low = np.zeros_like(lower)
        expected_high = np.zeros_like(upper)
        for k in np.flatnonzero(region):
            c = max(lower[:k][~region[:k]], default=0.0)
            d = min(upper[k:][~region[k:]], default=1.0)
            expected_low[k] = min(max(lower[k] - x[k], 0), lower[k] - c)
            expected_high[k] = min(max(y[k] - upper[k], 0), d - upper[k])
        np.testing.assert_allclose(lower - lo, expected_low, atol=1e-15)
        np.testing.assert_allclose(hi - upper, expected_high, atol=1e-15)


def areas(*, negative: Bounds, positive: Bounds, grid: Vector) -> Vector:
    """Compute step and continuum mean areas on the diagonal and separation."""
    low, high = negative
    lo, hi = positive
    n, m = len(low), len(lo)
    i = np.arange(1, n + 1)[:, None]
    probabilities = betabinom.pmf(np.arange(m + 1), m, i, n + 1 - i)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-10)
    by_index_low = np.r_[0.0, probabilities @ np.r_[0.0, lo]]
    by_index_high = np.r_[probabilities @ np.r_[hi, 1.0], 1.0]
    lower = by_index_low[np.searchsorted(high, grid[:-1])]
    upper = by_index_high[np.searchsorted(low, grid[1:])]
    separated = np.where(grid[:-1] > high[0], lo[-1], 0.0)
    continuum = by_index_high @ np.diff(np.r_[0, low, 1]) - by_index_low @ np.diff(
        np.r_[0, high, 1]
    )
    return np.array(
        [
            (upper - lower) @ np.diff(grid),
            (1 - separated) @ np.diff(grid),
            continuum,
            1 - (1 - high[0]) * lo[-1],
        ]
    )


def panel_check(*, negative: Bounds, positive: Bounds, grid: Vector) -> None:
    """Sum step-band area and completed-graph coverage on the five G.3 laws."""
    n = 15
    low, high = negative
    lo, hi = positive
    d, e = np.indices((n + 1, n + 1)).reshape(2, -1)
    path = np.where(np.arange(1, n + 1) <= d[:, None], e[:, None], n)
    p = np.column_stack((np.zeros_like(d), path, np.full_like(d, n)))
    lower = np.r_[0.0, lo][p[:, np.searchsorted(high, grid)]]
    upper = np.r_[hi, 1.0][p[:, np.searchsorted(low, grid) + 1]]
    lower[:, -1] = 1
    area = (upper[:, 1:] - lower[:, :-1]) @ np.diff(grid)
    means, coverages = [], []
    for q, w in [(0.4, 0.4), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.6, 0.6)]:
        mass = binom.pmf(d, n, q) * binom.pmf(e, n, w)
        truth = np.where(grid < q, w, 1.0)
        covers = ((lower <= truth) & (truth <= upper)).all(axis=1)
        means.append(mass @ area)
        coverages.append(mass @ covers)
    print(f"Five laws: mean area {np.mean(means):.8f}, min cover {min(coverages):.8f}")


def compare(*, n: int, m: int) -> None:
    """Reallocate the negative grid surplus to the positive ELL band."""
    core = _require_fiducial_core()
    rho = sqrt(m) / (sqrt(n) + sqrt(m))
    grid = np.arange(n + 1) / n
    negative = _ell_bounds(core=core, n=n, alpha_class=1 - 0.95**rho)
    relaxed = grid_certificate(negative=negative, grid=grid)
    probability = core.ell_crossing_probability(*relaxed)
    print(f"{n}/{m}: negative probability {0.95**rho:.7f} -> {probability:.7f}")
    standard = _ell_bounds(core=core, n=m, alpha_class=1 - 0.95 ** (1 - rho))
    adjusted = _ell_bounds(core=core, n=m, alpha_class=1 - 0.95 / probability)
    assert np.all(standard[0] <= adjusted[0]) and np.all(standard[1] >= adjusted[1])
    for positive in (standard, adjusted):
        assert probability * core.ell_crossing_probability(*positive) >= 0.95
        result = areas(negative=negative, positive=positive, grid=grid)
        print(f"Grid: diagonal {result[0]:.8f}, separation {result[1]:.8f}")
        if positive is standard:
            print(f"Continuum: diagonal {result[2]:.8f}, separation {result[3]:.8f}")
        if n == m == 15:
            panel_check(negative=negative, positive=positive, grid=grid)


if __name__ == "__main__":
    ramp_check()
    equality_check()
    closure_check()
    for n, m in [(15, 15), (50, 50), (90, 10), (150, 150), (270, 30)]:
        compare(n=n, m=m)
