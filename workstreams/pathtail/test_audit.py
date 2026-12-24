"""Check the completed-graph convention and the frozen study allocation."""

from collections import Counter

import numpy as np

from workstreams.pathtail import bracket_probe, wave


def test_cross_misses_check_both_ends_of_vertical_sections() -> None:
    """Detect isolated violations and accept exact equality even at display pins."""
    grid = np.array([0, 0.25, 0.5, 0.75, 1.0])
    t = np.repeat(grid, 2)
    heights = np.array([0, 0.1, 0.2, 0.2, 0.3, 0.6, 0.7, 0.7, 0.8, 1])
    lower = np.tile(heights[::2], (5, 1))
    upper = np.tile(heights[1::2], (5, 1))
    upper[1, 0] = 0
    lower[2, 2] = 0.31
    upper[3, 2] = 0.59
    lower[4, -1] = 0.81
    up, down = bracket_probe.cross_misses(
        grid=grid,
        low_curve=(t, heights),
        high_curve=(t, heights),
        lower_on_high=lower,
        upper_on_low=upper,
    )
    assert up.tolist() == [False, True, False, True, False]
    assert down.tolist() == [False, False, True, False, True]


def test_shift_preserves_terminal_foot_and_initial_head() -> None:
    """Keep all the mass when a shift collapses a sloped segment onto an axis."""
    args = dict(
        t=np.array([0.0, 0.99999, 1.0]),
        r=np.array([0.0, 0.54, 1.0]),
        n0=50,
        n1=50,
        width=0.1,
    )
    low = bracket_probe.envelope(**args, side=-1)
    high = bracket_probe.envelope(**args, side=1)
    ends = np.array([0.0, 1.0])
    assert bracket_probe.evaluate(curve=low, x=ends).tolist() == [0.0, 1.0]
    assert bracket_probe.evaluate(curve=high, x=ends, foot=True).tolist() == [0.0, 1.0]
    assert 0.53 < bracket_probe.evaluate(curve=low, x=ends, foot=True)[1] < 0.54
    assert bracket_probe.evaluate(curve=high, x=ends)[0] > 0


def test_held_out_balanced_cells_and_search_comparisons_are_funded() -> None:
    """Verify test precision and the two different kinds of anchor checks."""
    rows = list(wave.packages())
    lhs = {(r.n0, r.n1): r.group for r in rows if r.stage == "L"}
    templates = {(r.n0, r.n1): r.group for r in rows if r.stage == "T"}
    assert lhs == templates
    assert Counter(lhs.values()) == {
        "fit": 128,
        "test": 32,
        "balanced_fit": 12,
        "balanced_test": 4,
    }
    assert {
        (r.n0, r.n1, r.units, r.draws)
        for r in rows
        if r.stage == "T" and r.group == "balanced_test"
    } == {(n, n, 16, 8192) for n in (12, 38, 355, 2750)}
    assert {(r.n0, r.n1) for r in rows if r.stage == "E"} == {
        (300, 300),
        (1000, 1000),
        (3000, 3000),
        (2700, 300),
    }
    assert {
        (r.n0, r.n1)
        for r in rows
        if r.stage == "G" and r.units == 3 and r.draws == 16000
    } == {(r.n0, r.n1) for r in rows if r.stage == "C"}


def test_archived_step_rule_widens_the_g3_witness() -> None:
    """Separate the archived native-grid hull from the exact continuum failure."""
    from scipy.stats import norm

    from workstreams.pathtail.check_witness import N, Q, W, masses, verify

    verify()
    f, h = masses(Q), masses(W)
    paths = np.array(
        [
            [0] + [e] * d + [N] * (N - d) + [N]
            for d in range(N + 1)
            for e in range(N + 1)
        ],
        dtype=np.int32,
    )
    weights = [a * b for a in f for b in h]
    curve = (
        np.array([0, 0, float(Q), float(Q), 1]),
        np.array([0, float(W), float(W), 1, 1]),
    )
    for size in (1000, 1500):
        low, high = bracket_probe.band_edges(
            paths=paths, n0=N, n1=N, level=norm.sf(2.05), local=True, size=size
        )
        up, down = bracket_probe.cross_misses(
            grid=np.arange(N + 1) / N,
            low_curve=curve,
            high_curve=curve,
            lower_on_high=low,
            upper_on_low=high,
        )
        missed = sum(w for w, fail in zip(weights, up | down, strict=True) if fail)
        assert abs(float(missed) - 0.020760114803138056) < 1e-12
