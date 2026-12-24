"""Compare returned step bands evaluated on coarser and finer FPR knots.

The step band uses ``[L_i, U_{i+1}]`` between knots, so every knot set is valid
at a given cutoff. Each knot set is also matched to the same miss rate on one
stored two-turn curve, which shows how much width survives recalibration.
"""

import ctypes
import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom, norm

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "stats/experiments/path_tail_inflection_20261223"
sys.path.insert(0, str(ARCHIVE))

from kernel import _LIB, MASS_FLOOR, rank_paths  # noqa: E402

FACTORS = (1, 4, 8)
SCORES = (1.6, 1.75, 1.9, 2.05, 2.2)
TARGET = 0.05
ROWS = 1500


def edges(
    *, paths: NDArray, n0: int, n1: int, z: float, grid: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return monotone local-scale edges at the FPR values in ``grid``."""
    level = float(norm.sf(z))
    logit = np.linspace(-np.log(300 * n1), np.log(300 * n1), ROWS - 2)
    table = np.concatenate([[0.0], 1 / (1 + np.exp(-logit)), [1.0]])
    fresh, counts = np.arange(n0 + 1)[None], np.arange(n1 + 1)[None]
    pmf = np.ascontiguousarray(binom.pmf(fresh, n0, grid[:, None]))
    cdf = np.ascontiguousarray(binom.cdf(fresh, n0, grid[:, None]))
    live = pmf > MASS_FLOOR
    first = live.argmax(axis=1).astype(np.int32)
    last = (n0 - live[:, ::-1].argmax(axis=1)).astype(np.int32)
    below = np.ascontiguousarray(binom.cdf(counts, n1, table[:, None]))
    above = np.ascontiguousarray(binom.sf(counts - 1, n1, table[:, None]))
    lower = np.empty((len(paths), len(grid)), dtype=np.int32)
    upper = np.empty_like(lower)
    floor = level
    for _ in range(200):
        floor = level / (1.0 - np.log(floor))
    arrays = (paths, pmf, cdf, first, last, below, above)
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in arrays]
    _LIB.band_edges(
        len(paths), len(grid), n0, n1, ROWS, *pointers, 1, ctypes.c_double(level),
        ctypes.c_double(floor), lower.ctypes.data_as(ctypes.c_void_p),
        upper.ctypes.data_as(ctypes.c_void_p),
    )  # fmt: skip
    low = np.minimum.accumulate(table[lower][:, ::-1], axis=1)[:, ::-1]
    return low, np.maximum.accumulate(table[upper], axis=1)


def main() -> None:
    """Print miss rates by cutoff and areas at equal cutoff and equal miss rate."""
    start = process_time()
    records = [
        json.loads(line)
        for line in (ARCHIVE / "worst_by_inflection.jsonl").read_text().splitlines()
    ]
    line = np.array([0.0, 1.0])
    for size, stored_z, reps in ((15, 2.05, 4000), (50, 2.12, 2000)):
        hardest = max(
            (
                q
                for q in records
                if (q["n0"], q["n1"], q["m"], q["scale"]) == (size, size, 2, "local")
            ),
            key=lambda q: q["fresh"]["local"][0],
        )
        t, r = np.array(hardest["t"]), np.array(hardest["r"])
        shift = np.sqrt(2) * norm.ppf(0.95)
        curves = {
            "diagonal": lambda x: np.interp(x, line, line),
            "binormal .95": lambda x, d=shift: norm.cdf(norm.ppf(x) + d),
        }

        def draw(*, roc, count: int, seed: int, n: int = size) -> NDArray[np.int32]:
            """Draw rank paths of a curve at the current balanced size."""
            rng = np.random.default_rng(seed)
            return rank_paths(roc=roc, n0=n, n1=n, reps=count, rng=rng)

        hard = draw(roc=lambda x, a=t, b=r: np.interp(x, a, b), count=reps, seed=1)
        easy = {name: draw(roc=f, count=250, seed=2) for name, f in curves.items()}
        for factor in FACTORS:
            grid = np.arange(factor * size + 1) / (factor * size)
            truth = np.interp(grid, t, r)

            def area(
                *, paths: NDArray, z: float, x: NDArray = grid, n: int = size
            ) -> float:
                """Return the mean area of the step band on the current knots."""
                low, high = edges(paths=paths, n0=n, n1=n, z=z, grid=x)
                return float(((high[:, 1:] - low[:, :-1]) * np.diff(x)).sum(1).mean())

            misses = []
            for z in SCORES:
                low, high = edges(paths=hard, n0=size, n1=size, z=z, grid=grid)
                misses.append(((low > truth) | (high < truth)).any(axis=1).mean())
            matched = float(np.interp(-TARGET, -np.array(misses), SCORES))
            text = " ".join(f"{z}:{p:.4f}" for z, p in zip(SCORES, misses, strict=True))
            print(f"{size}/{size} knots={factor}n miss {text} matched_z={matched:.3f}")
            for name, paths in easy.items():
                same = area(paths=paths, z=stored_z)
                equal = area(paths=paths, z=matched)
                print(f"    {name:12s} area same_z={same:.4f} matched={equal:.4f}")
            sys.stdout.flush()
    print(f"cpu_s={process_time() - start:.1f}")


if __name__ == "__main__":
    main()
