"""Exercise finite-panel limits, including indistinguishable rank laws."""

from fractions import Fraction as F

import pytest
from scipy.stats import binom

from workstreams.pathtail import panel_bound, wave


@pytest.mark.parametrize(("alpha", "area"), [(F(1, 20), F(9, 20)), (F(1, 2), F(0))])
def test_identical_rank_laws_force_overlap(alpha: F, area: F) -> None:
    """The span is one half and coverage events must overlap with probability 1−2α."""
    panel = [(F(1, 2), F(0)), (F(1), F(1, 2))]
    for curve in panel:
        assert panel_bound.path_law(n=1, m=1, curve=curve) == {
            (1, 0): F(1, 2),
            (0, 1): F(1, 2),
        }
    assert panel_bound.reference_bound(panel=panel, n=1, m=1, alpha=alpha) == area


def test_native_step_loss_prices_jump_head_under_original_rank_laws() -> None:
    """Price a jump exactly at the sole interior knot.

    The two shared paths have probabilities (.25, .25) and (.25, .75)
    under the two laws, hence combined reference mass .75. Spending .05
    of the first law on the second path saves .10 of overlap, and .05 of
    the second on the first saves .05. The remaining .60 costs .75/2
    per occurrence above the mandatory half-unit of step area.
    """
    panel = [(F(1, 2), F(0)), (F(1), F(1, 4))]
    floor = panel_bound.reference_bound(
        panel=panel, n=2, m=1, alpha=F(1, 20), native_steps=True
    )
    assert floor == F(1, 2) + F(3, 5) * F(3, 8)


def test_five_curve_panel_certifies_the_reported_area() -> None:
    """Check the integer cuts against every subset on crossing staircases."""
    panel = [(q, w) for q in (F(2, 5), F(3, 5)) for w in (F(2, 5), F(3, 5))]
    panel.append((F(1, 2), F(1, 2)))
    floor = panel_bound.reference_bound(panel=panel, n=15, m=15, alpha=F(1, 20))
    assert F("0.15156815") <= floor < F("0.15156816")


def test_calibration_order_statistics_respect_the_table_budget() -> None:
    """Verify the one-based rank and check whether its next neighbor is safe."""
    error = 0.01 / 96
    for alpha, _ in wave.LEVELS:
        n = wave.CALIBRATION_DRAWS
        k = wave.guarded_rank(trials=n, alpha=alpha, error=error)
        assert binom.cdf(k - 1, n=n, p=alpha) <= error
        assert k - 1 <= 0.95 * alpha * n
        assert binom.cdf(k, n=n, p=alpha) > error or k > 0.95 * alpha * n
    assert wave.guarded_rank(trials=10, alpha=0.05, error=error) == 0


def test_surface_proof_uses_fresh_paths_on_every_holdout() -> None:
    """Require independent identifiers and a full look budget for all templates."""
    rows = list(wave.packages())
    assert len({r.stream for r in rows}) == len(rows)
    tests = {(r.n0, r.n1) for r in rows if r.stage == "T" and r.group.endswith("test")}
    assert {(r.n0, r.n1, r.units, r.draws) for r in rows if r.stage == "Y"} == {
        (n, m, 17, 32768) for n, m in tests
    }
    assert sum(error for _, error in wave.SURFACE_LOOKS) <= 0.01
    assert {(r.n0, r.n1) for r in rows if r.stage == "A"} == (
        wave.PILOT.union(wave.SUITE) - {(3000, 3000), (5000, 5000)}
    )
    assert {(r.n0, r.n1, r.units, r.draws) for r in rows if r.stage == "I"} == {
        (n, n, 2, 2048) for n in [15, 50, 150, 500, 1500]
    }


def test_upper_sweep_matches_independent_knot_programs() -> None:
    """Check sharp heights with unequal spacings, tight knots and initial jumps."""
    import numpy as np
    from scipy.optimize import linprog

    from workstreams.pathtail.shape_sweep import upper_knots

    rng = np.random.default_rng(4321)
    for _ in range(20):
        x = [
            F(0),
            *(F(int(i), 40) for i in sorted(rng.choice(39, 6, replace=False) + 1)),
            F(1),
        ]
        floor = [min(2 * t - t * t, t + F(1, 8)) for t in x]
        ceiling = [min(F(1), y + F(int(rng.integers(0, 10)), 40)) for y in floor]
        ceiling = [max(ceiling[: i + 1]) for i in range(len(x))]
        exact = upper_knots(x=x, floor=floor, ceiling=ceiling)
        slopes = (
            np.diff(np.eye(len(x)), axis=0) / np.diff(np.array(x, dtype=float))[:, None]
        )
        constraints = np.diff(slopes, axis=0)
        for c, v in zip(-np.eye(len(x)), exact, strict=True):
            result = linprog(
                c=c,
                A_ub=constraints,
                b_ub=np.zeros(len(x) - 2),
                bounds=list(zip(floor, ceiling, strict=True)),
            )
            assert result.success
            assert -result.fun == pytest.approx(float(v), abs=1e-9)
