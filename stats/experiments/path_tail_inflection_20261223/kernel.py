"""Compiled path-tail scores, band edges, and rank-path simulation."""

import ctypes
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
MASS_FLOOR = 1e-13


def _library() -> ctypes.CDLL:
    """Compile the kernel when missing or stale, then load it."""
    source, binary = HERE / "kernel.c", HERE / "libpathtail.bin"
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        temporary = binary.with_suffix(f".{np.random.default_rng().integers(1 << 30)}")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC"]
            + [str(source), "-o", str(temporary)],
            check=True,
        )
        temporary.replace(binary)
    return ctypes.CDLL(str(binary))


_LIB = _library()


def rank_paths(
    *,
    roc: Callable[[NDArray], NDArray],
    n0: int,
    n1: int,
    reps: int,
    rng: np.random.Generator,
) -> NDArray[np.int32]:
    """Draw rank paths ``p[0..n0 + 1]`` from the exact rank law of ``roc``."""
    heights = roc(np.sort(rng.random((reps, n0)), axis=1))
    positives = np.sort(rng.random((reps, n1)), axis=1)
    paths = np.zeros((reps, n0 + 2), dtype=np.int32)
    paths[:, -1] = n1
    for k in range(reps):
        paths[k, 1:-1] = np.searchsorted(positives[k], heights[k], side="right")
    return paths


def path_scores(
    *, paths: NDArray, points: NDArray, n0: int, n1: int, local: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return each path's minimum raw and local score over ``(t, r)`` points."""
    t, r = points[:, :1], points[:, 1:]
    fresh, counts = np.arange(n0 + 1)[None], np.arange(n1 + 1)[None]
    pmf = np.ascontiguousarray(binom.pmf(fresh, n0, t))
    cdf = np.ascontiguousarray(binom.cdf(fresh, n0, t))
    live = pmf > MASS_FLOOR
    lo = live.argmax(axis=1).astype(np.int32)
    hi = (n0 - live[:, ::-1].argmax(axis=1)).astype(np.int32)
    below = np.ascontiguousarray(binom.cdf(counts, n1, r))
    above = np.ascontiguousarray(binom.sf(counts - 1, n1, r))
    raw, loc = np.empty(len(paths)), np.empty(len(paths))
    paths = np.ascontiguousarray(paths, dtype=np.int32)

    def ptr(array: NDArray) -> ctypes.c_void_p:
        return array.ctypes.data_as(ctypes.c_void_p)

    _LIB.path_scores(
        len(paths), len(points), n0, n1, ptr(paths), ptr(pmf), ptr(cdf), ptr(lo),
        ptr(hi), ptr(below), ptr(above), int(local), ptr(raw), ptr(loc),
    )  # fmt: skip
    return raw, loc


def band_edges(
    *, paths: NDArray, n0: int, n1: int, level: float, local: bool, size: int = 1500
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return native-grid edges, rounded outward to a TPR table of ``size`` rows.

    On the local scale the accepted set need not be an interval, so its outer
    hull is reported and then closed to monotone edges by widening.
    """
    grid = np.arange(n0 + 1)[:, None] / n0
    logit = np.linspace(-np.log(300 * n1), np.log(300 * n1), size - 2)
    table = np.concatenate([[0.0], 1 / (1 + np.exp(-logit)), [1.0]])
    fresh, counts = np.arange(n0 + 1)[None], np.arange(n1 + 1)[None]
    pmf = np.ascontiguousarray(binom.pmf(fresh, n0, grid))
    cdf = np.ascontiguousarray(binom.cdf(fresh, n0, grid))
    live = pmf > MASS_FLOOR
    lo = live.argmax(axis=1).astype(np.int32)
    hi = (n0 - live[:, ::-1].argmax(axis=1)).astype(np.int32)
    below = np.ascontiguousarray(binom.cdf(counts, n1, table[:, None]))
    above = np.ascontiguousarray(binom.sf(counts - 1, n1, table[:, None]))
    paths = np.ascontiguousarray(np.atleast_2d(paths), dtype=np.int32)
    lower = np.empty((len(paths), n0 + 1), dtype=np.int32)
    upper = np.empty_like(lower)
    floor = level
    for _ in range(200):  # fixed point of x (1 - log x) = level
        floor = level / (1.0 - np.log(floor))

    def ptr(array: NDArray) -> ctypes.c_void_p:
        return array.ctypes.data_as(ctypes.c_void_p)

    _LIB.band_edges(
        len(paths), n0 + 1, n0, n1, len(table), ptr(paths), ptr(pmf), ptr(cdf), ptr(lo),
        ptr(hi), ptr(below), ptr(above), int(local), ctypes.c_double(level),
        ctypes.c_double(floor), ptr(lower), ptr(upper),
    )  # fmt: skip
    low, high = table[lower], table[upper]
    low = np.minimum.accumulate(low[:, ::-1], axis=1)[:, ::-1]
    return low, np.maximum.accumulate(high, axis=1)
