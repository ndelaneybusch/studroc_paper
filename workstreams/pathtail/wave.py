"""Emit the proposed path-tail wave as a CSV of work packages. No workers run."""

import csv
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy.stats import binom, qmc

type Design = tuple[int, int]
PILOT = {(15, 15), (50, 50), (270, 30), (300, 300), (50, 950), (3000, 3000)}
SUITE = [(n, n) for n in (5, 15, 50, 150, 500, 1500, 5000)] + [(900, 100)]
SHAPE = sorted(pair for pair in PILOT.union(SUITE) if min(pair) <= 1500)
SHAPE_CONTROLS = [(n, n) for n in (15, 50, 150, 500, 1500)]
PANEL = sorted(PILOT | {(5, 5), (950, 50)})
CALIBRATION_DRAWS = 49_152
SURFACE_LOOKS = ((2048, 0.0005), (8192, 0.0015), (32768, 0.008))
LEVELS = ((0.05, 10_000), (0.20, 16_000), (0.50, 10_000))


def orientations(pairs: Iterable[Design]) -> list[Design]:
    """Include both minority-class orientations."""
    return [size for a, b in pairs for size in ((a, b), (b, a))]


TRAIN = (
    [(n, n) for n in (5, 15, 50, 150, 300, 500, 1000, 1500, 3000, 5000)]
    + orientations((9 * h, h) for h in (10, 30, 100, 300))
    + orientations((19 * h, h) for h in (5, 50, 150))
    + orientations((4 * h, h) for h in (50, 300))
)
TRANSFER = orientations([(259, 37), (1000, 400)])
KNOTS = [(15, 15), (50, 50), (90, 10)]
BALANCED_ANCHORS = [(300, 300), (1000, 1000), (3000, 3000)]
TRANSFER_CHECKS = [(1000, 1000), (2700, 300)]
BALANCED_FIT = [6, 9, 20, 31, 75, 115, 183, 285, 655, 1120, 2040, 4400]
BALANCED_TEST = [12, 38, 355, 2750]
EXTREME = orientations([(75_000, 5770), (550, 10_450)])


def surface_design() -> list[Design]:
    """Draw a balanced Latin hypercube excluding anchors and suite neighbors."""
    sampler = qmc.LatinHypercube(d=2, seed=20261224)
    rng = np.random.default_rng(20261225)
    reserved = {tuple(sorted(pair)) for pair in TRAIN + TRANSFER + EXTREME}
    for _ in range(10_000):
        sample = sampler.random(n=160)
        small = np.rint(5 * 1000 ** sample[:, 0]).astype(int)
        large = np.rint(small * 19 ** sample[:, 1]).astype(int)
        pairs = list(zip(small.tolist(), large.tolist(), strict=True))
        if len(set(pairs)) != 160 or reserved.intersection(pairs):
            continue
        if any(
            np.any((abs(small - a) <= 0.1 * a) & (abs(large - b) <= 0.1 * b))
            for a, b in map(sorted, SUITE)
        ):
            continue
        if np.any(small == large):
            continue
        rng.shuffle(pairs)
        return [pair if i % 2 else pair[::-1] for i, pair in enumerate(pairs)]
    raise RuntimeError("Could not isolate the surface design from the suite.")


@dataclass(frozen=True, kw_only=True)
class Package:
    """A batch of independent units sharing a protocol and class sizes."""

    stage: str
    n0: int
    n1: int
    units: int
    draws: int
    stream: int
    group: str


def packages() -> Iterator[Package]:
    """Expand planned ceilings, with a stable stream per stage and design."""
    surface = surface_design()
    balanced = [(n, n) for n in BALANCED_FIT + BALANCED_TEST]
    stages = [
        ("P", sorted(PILOT) + EXTREME, 4, 256),
        ("K", KNOTS, 4, 4096),
        ("R", TRAIN + TRANSFER, 2, 0),
        ("S", TRAIN + TRANSFER, 2048, 1024),
        ("F", TRAIN + TRANSFER, 96, 8192),
        ("C", TRAIN + TRANSFER, 12, CALIBRATION_DRAWS),
        ("H", [(15, 15)], 1, 32768),
        ("A", SHAPE, 8, CALIBRATION_DRAWS),
        ("I", SHAPE_CONTROLS, 2, 2048),
        ("L", surface + balanced, 1, 2048),
        ("T", surface + balanced[:12], 16, 512),
        ("T", balanced[12:], 16, 8192),
        ("E", sorted(set(BALANCED_ANCHORS + TRANSFER_CHECKS)), 19, 32768),
        ("Y", surface[128:] + balanced[12:], 17, SURFACE_LOOKS[-1][0]),
        ("G", TRAIN + TRANSFER, 3, 16000),
        ("D", TRAIN + TRANSFER, 256, 2048),
        ("J", TRAIN + TRANSFER, 12, 32768),
        ("V", PANEL, 12, 16000),
        ("B", SUITE, 7, 6000),
        ("X", EXTREME, 4, 2048),
        ("O", [(50, 50), (150, 150), (270, 30)], 8, 4096),
        ("U", sorted(PILOT), 128, 4096),
        ("N", [(n, n) for n in (15, 50, 150, 400, 1000, 3000)], 38, 16384),
        ("W", [(50, 50), (300, 300)], 4, 32768),
    ]
    for stage, designs, units, draws in stages:
        for n0, n1 in designs:
            group = "pilot" if (n0, n1) in PILOT else "anchor"
            if (n0, n1) in SUITE or (n1, n0) in SUITE:
                group += "_suite"
            if stage in {"L", "T", "Y"}:
                group = "fit" if (n0, n1) in surface[:128] else "test"
            if (n0, n1) in balanced:
                group = "balanced_fit" if n0 in BALANCED_FIT else "balanced_test"
            if stage == "E":
                group = "balanced_anchor" if (n0, n1) in BALANCED_ANCHORS else "ratio"
                if (n0, n1) in TRANSFER_CHECKS:
                    group += "_transfer_check"
            if (n0, n1) in TRANSFER:
                group = "transfer"
            if (n0, n1) in EXTREME:
                group = "extreme"
            yield Package(
                stage=stage,
                n0=n0,
                n1=n1,
                units=units,
                draws=draws,
                stream=ord(stage) * 10**10 + n0 * 10**5 + n1,
                group=group,
            )


def guarded_rank(*, trials: int, alpha: float, error: float) -> int:
    """Return a common-panel tolerance rank, or zero for the full band."""
    limit = int(binom.ppf(error, n=trials, p=alpha))
    if binom.cdf(limit, n=trials, p=alpha) <= error:
        limit += 1
    return min(limit, 1 + int(0.95 * alpha * trials))


def check_panel() -> None:
    """Report the exact integer gates and a union bound on planning stalls."""
    stall = 0.0
    for alpha, n in LEVELS:
        rank = guarded_rank(
            trials=CALIBRATION_DRAWS,
            alpha=alpha,
            error=0.01 / (len(TRAIN + TRANSFER) * len(LEVELS)),
        )
        print(f"C {alpha=} guarded rank={rank}", file=sys.stderr)
        for draws, error in SURFACE_LOOKS:
            count = int(binom.ppf(error, n=draws, p=alpha)) - 1
            assert binom.cdf(count, n=draws, p=alpha) <= error
            assert binom.cdf(count + 1, n=draws, p=alpha) > error
            print(f"Y {alpha=} {draws=} max misses={count}", file=sys.stderr)
        floor = 1 - alpha - 0.01
        needed = int(binom.isf(0.01, n=n, p=floor)) + 1
        assert binom.sf(needed - 1, n=n, p=floor) < 0.01
        assert binom.sf(needed - 2, n=n, p=floor) >= 0.01
        prob = binom.cdf(needed - 1, n=n, p=1 - 0.95 * alpha)
        stall += len(PANEL) * 12 * prob
        print(f"{alpha=} pass >= {needed}/{n}, stall={prob:.7g}", file=sys.stderr)
    print(f"Panel stall union bound at 0.95 alpha = {stall:.5f}", file=sys.stderr)


def main() -> None:
    """Validate the design, write CSV to stdout and diagnostics to stderr."""
    rows = list(packages())
    assert len(rows) == len({row.stream for row in rows})
    assert set(PANEL + SUITE) <= set(TRAIN)
    assert set(TRAIN).isdisjoint(TRANSFER + EXTREME)
    assert set(TRANSFER).isdisjoint(EXTREME)
    assert set(BALANCED_ANCHORS + TRANSFER_CHECKS) <= set(TRAIN) - set(SUITE)
    for stage in ("L", "T"):
        study = [row for row in rows if row.stage == stage]
        assert len(study) == 176
        for group, sizes in (
            ("balanced_fit", BALANCED_FIT),
            ("balanced_test", BALANCED_TEST),
        ):
            expected = (
                2048 if stage == "L" else 8192 if group == "balanced_test" else 512
            )
            assert {(r.n0, r.n1, r.draws) for r in study if r.group == group} == {
                (n, n, expected) for n in sizes
            }
        for row in study:
            a, b = sorted((row.n0, row.n1))
            assert 5 <= a <= 5000 and a <= b <= 19 * a
            assert (row.n0, row.n1) not in TRAIN + TRANSFER + EXTREME
            assert all(
                abs(a - h) > 0.1 * h or abs(b - n) > 0.1 * n
                for h, n in map(sorted, SUITE)
            )
    writer = csv.DictWriter(
        sys.stdout, fieldnames=[f.name for f in fields(Package)], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    for stage in dict.fromkeys(row.stage for row in rows):
        batch = [row for row in rows if row.stage == stage]
        draws = sum(row.units * row.draws for row in batch)
        print(f"{stage} packages={len(batch)} paths<={draws:,}", file=sys.stderr)
    print(
        f"Total packages={len(rows)}, paths<={sum(r.units * r.draws for r in rows):,}",
        file=sys.stderr,
    )
    check_panel()


if __name__ == "__main__":
    main()
