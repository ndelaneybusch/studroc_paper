"""Settle three decisions whose evidence was small or used a different target.

``target``: coverage of the returned step band and of the sampled score at the
diagonal's levels, on the same rank paths.
``levels``: critical scores of the stored hard curves with 95% intervals.
``shape``: step area after shape restriction, with standard errors.
``fade``: concave shape gain by size, split at FPR .1 and .9.

Run ``uv run python audit_probe.py {target,levels,shape,fade} N``.
"""

import json
import sys
from time import process_time

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta, binom, norm
from shape_probe import ARCHIVE, project

sys.path.insert(0, str(ARCHIVE.parent / "path_tail_20261223"))

from inflection_search import PIECES, curve_points, polygon  # noqa: E402
from kernel import band_edges, path_scores, rank_paths  # noqa: E402
from path_tail_probe import binormal, check_points, shifted_t  # noqa: E402

SEED = 20261225


def interval(*, count: int, total: int) -> str:
    """Format a rate with its exact 95% interval."""
    low = beta.ppf(0.025, count, total - count + 1) if count else 0.0
    high = beta.ppf(0.975, count + 1, total - count) if count < total else 1.0
    return f"{count / total:.4f} [{low:.4f},{high:.4f}]"


def stored(*, n: int, turns: int) -> list[dict]:
    """Return local-scale search records at a balanced size."""
    text = (ARCHIVE / "worst_by_inflection.jsonl").read_text()
    records = [json.loads(line) for line in text.splitlines()]
    return [
        q
        for q in records
        if (q["n0"], q["n1"], q["m"], q["scale"], q.get("alpha", 0.05))
        == (n, n, turns, "local", 0.05)
    ]


def curves(*, n: int) -> dict:
    """Return named ROCs with their score check points."""
    result = {}
    for ratio in (0.2, 5):
        for auc in (0.65, 0.8, 0.95):
            shape = binormal(auc=auc, sd_ratio=ratio)
            points = check_points(shape=shape, n0=n, n1=n, size=90)
            result[f"normal sd {ratio} auc {auc}"] = (shape.roc, points)
    for auc in (0.8, 0.95):
        shape = shifted_t(auc=auc, df=1.1)
        points = check_points(shape=shape, n0=n, n1=n, size=90)
        result[f"t df 1.1 auc {auc}"] = (shape.roc, points)
    polygons = {}
    rng = np.random.default_rng(2024)
    for k in range(40):
        arcs = int(rng.integers(1, 4))
        size = arcs * PIECES
        x = np.concatenate([rng.normal(0, 1.0, size), rng.normal(0, 3.0, size)])
        polygons[f"random {k}"] = polygon(x=x, arcs=arcs, first=int(rng.integers(2)))
    polygons = {f"random {k}": polygons[f"random {k}"] for k in (28, 29, 39)}
    for turns in (0, 2):
        record = max(stored(n=n, turns=turns), key=lambda q: q["fresh"]["local"][0])
        polygons[f"stored v={turns}"] = (np.array(record["t"]), np.array(record["r"]))
    for name, (t, r) in polygons.items():
        points = curve_points(t=t, r=r, n0=n, n1=n, size=None)
        result[name] = (lambda q, t=t, r=r: np.interp(q, t, r), points)
    return result


def target(*, n: int, reps: int) -> None:
    """Compare returned-edge and sampled-score coverage at diagonal levels."""
    levels = json.loads((ARCHIVE / "levels.json").read_text())[f"{n}/{n}"]
    grid = np.arange(n + 1) / n
    for name, (roc, points) in curves(n=n).items():
        paths = rank_paths(
            roc=roc, n0=n, n1=n, reps=reps, rng=np.random.default_rng(SEED)
        )
        raw, loc = path_scores(paths=paths, points=points[points[:, 0] < 1], n0=n, n1=n)
        head = np.where(grid >= 1, 1.0, roc(np.minimum(grid + 1e-12, 1.0)))
        foot = np.where(grid <= 0, 0.0, roc(np.maximum(grid - 1e-12, 0.0)))
        text = []
        for level in ("raw_diagonal", "local_diagonal"):
            scale, z = levels[level]
            cut = float(norm.sf(z))
            low, high = band_edges(
                paths=paths, n0=n, n1=n, level=cut, local=scale == "local"
            )
            hit = (high >= head).all(axis=1) & (low <= foot)[:, 1:-1].all(axis=1)
            hit &= low[:, 0] <= head[0]
            score = (loc if scale == "local" else raw) >= cut
            text.append(
                f"{scale}: score {interval(count=int(score.sum()), total=reps)}"
                f" band {interval(count=int(hit.sum()), total=reps)}"
            )
        print(f"{n}/{n} {name:20s} {'  '.join(text)}", flush=True)


def levels(*, n: int, reps: int) -> None:
    """Print the .95 critical local score of each stored curve."""
    ranks = binom.ppf([0.025, 0.975], reps, 0.95).astype(int)
    for turns in (0, 1, 2):
        for record in stored(n=n, turns=turns):
            t, r = np.array(record["t"]), np.array(record["r"])
            paths = rank_paths(
                roc=lambda q, t=t, r=r: np.interp(q, t, r),
                n0=n,
                n1=n,
                reps=reps,
                rng=np.random.default_rng(SEED),
            )
            points = curve_points(t=t, r=r, n0=n, n1=n, size=None)
            z = np.sort(
                norm.isf(path_scores(paths=paths, points=points, n0=n, n1=n)[1])
            )
            print(
                f"{n}/{n} v={turns} seed {record['seed']}:"
                f" z={np.quantile(z, 0.95):.3f}"
                f" [{z[ranks[0]]:.3f},{z[min(ranks[1] + 1, reps - 1)]:.3f}]",
                flush=True,
            )


def step_area(*, low: NDArray, high: NDArray) -> float:
    """Integrate the step band ``[low_i, high_{i+1}]`` over equal knot gaps."""
    return float((high[1:] - low[:-1]).mean())


def concave_limits(*, low: NDArray, high: NDArray) -> tuple[NDArray, NDArray]:
    """Return the pointwise extremes of concave knot sequences inside a band.

    The lower limit is the least concave majorant of ``low``. A concave curve
    through ``(t, v)`` lies above every chord from ``(t, v)`` to that majorant,
    so each chord staying below ``high`` caps ``v``. Infinite limits mark an
    empty class.
    """
    n = len(low) - 1
    index = np.arange(n + 1)
    base = low.copy()
    base[-1] = 1.0
    hull = [0]
    for j in range(1, n + 1):
        while len(hull) > 1:
            a, b = hull[-2:]
            if (base[b] - base[a]) * (j - a) > (base[j] - base[a]) * (b - a):
                break
            hull.pop()
        hull.append(j)
    floor = np.interp(index, hull, base[hull])
    if (floor > high + 1e-12).any():
        return np.full(n + 1, np.inf), np.full(n + 1, -np.inf)
    ceiling = high.copy()
    ceiling[-1] = 1.0
    for step in (1, -1):
        bottom, top = floor[::step], high[::step]
        rise, run = top[None] - bottom[:, None], index[None] - index[:, None]
        slope = np.where(run > 0, rise / np.where(run > 0, run, 1), np.inf)
        slope = np.minimum.accumulate(slope, axis=1)
        caps = np.full(n + 1, np.inf)
        for t in range(2, n + 1):
            start = np.arange(t - 1)
            caps[t] = (bottom[start] + slope[start, t - 1] * (t - start)).min()
        ceiling = np.minimum(ceiling, caps[::step])
    return floor, ceiling


def shape(*, n: int, reps: int, reps_one: int, checked: int) -> None:
    """Print shape-step area ratios with paired standard errors."""
    scores = json.loads((ARCHIVE / "levels.json").read_text())[f"{n}/{n}"]
    targets = np.arange(n + 1)
    for auc in (0.8, 0.95, 0.99):
        paths = rank_paths(
            roc=lambda x, a=auc: norm.cdf(norm.ppf(x) + np.sqrt(2) * norm.ppf(a)),
            n0=n,
            n1=n,
            reps=reps,
            rng=np.random.default_rng(SEED),
        )
        edges = {
            v: band_edges(
                paths=paths,
                n0=n,
                n1=n,
                level=float(norm.sf(scores[f"local_m{v}"][1])),
                local=True,
            )
            for v in (0, 2)
        }
        for turns, count in ((0, reps), (1, reps_one)):
            source = edges[0] if turns == 0 else edges[2]
            areas, empty = [], 0
            for i in range(count):
                low, high = source[0][i], source[1][i]
                if turns == 0:
                    floor, ceiling = concave_limits(low=low, high=high)
                if turns == 1 or i < checked:
                    fit = project(
                        low=low, high=high, turns=turns, block=1, targets=targets
                    )
                    if turns == 0:
                        np.testing.assert_allclose(fit, (floor, ceiling), atol=1e-6)
                    floor, ceiling = fit
                plain = step_area(low=low, high=high)
                fitted = plain
                if np.isfinite(floor).all():
                    fitted = step_area(low=floor, high=ceiling)
                else:
                    empty += 1
                two = step_area(low=edges[2][0][i], high=edges[2][1][i])
                areas.append((fitted, plain, two))
            if not areas:
                continue
            a = np.array(areas)
            text = []
            for name, column in (("shape step", 1), ("against two-turn", 2)):
                ratio = a[:, 0].sum() / a[:, column].sum()
                error = np.std(a[:, 0] - ratio * a[:, column], ddof=1)
                error /= a[:, column].mean() * np.sqrt(len(a))
                text.append(f"{name} {ratio:.4f} (se {error:.4f})")
            print(
                f"{n}/{n} auc {auc} v={turns} datasets={count} empty={empty}:"
                f" {', '.join(text)}",
                flush=True,
            )


def fade(*, n: int, reps: int) -> None:
    """Split the concave shape gain between the two ends and the middle.

    Uses the two-turn cutoff at 150 per class for every size, so changes with
    ``n`` come from the shape step alone.
    """
    cut = float(norm.sf(2.19))
    left = np.arange(n) / n
    regions = {
        "all": left >= 0,
        "low end": left < 0.1,
        "middle": (left >= 0.1) & (left < 0.9),
        "high end": left >= 0.9,
    }
    for auc in (0.8, 0.95, 0.99):
        paths = rank_paths(
            roc=lambda x, a=auc: norm.cdf(norm.ppf(x) + np.sqrt(2) * norm.ppf(a)),
            n0=n,
            n1=n,
            reps=reps,
            rng=np.random.default_rng(SEED),
        )
        lows, highs = band_edges(
            paths=paths, n0=n, n1=n, level=cut, local=True, size=6000
        )
        rows, empty = [], 0
        for low, high in zip(lows, highs, strict=True):
            floor, ceiling = concave_limits(low=low, high=high)
            if not np.isfinite(floor).all():
                empty += 1
                floor, ceiling = low, high
            width = high[1:] - low[:-1]
            saved = width - (ceiling[1:] - floor[:-1])
            rows.append([x[r].sum() for r in regions.values() for x in (width, saved)])
        a = np.array(rows)
        text = []
        for k, name in zip(range(0, 2 * len(regions), 2), regions, strict=True):
            ratio = a[:, k + 1].sum() / a[:, k].sum()
            error = np.std(a[:, k + 1] - ratio * a[:, k], ddof=1)
            error /= a[:, k].mean() * np.sqrt(len(a))
            text.append(f"{name} {ratio:.4f} (se {error:.4f})")
        print(
            f"{n}/{n} auc {auc} datasets={reps} empty={empty} saved: {', '.join(text)}",
            flush=True,
        )


def main() -> None:
    """Dispatch one check."""
    start = process_time()
    task, n = sys.argv[1], int(sys.argv[2])
    if task == "target":
        target(n=n, reps=8000 if n == 15 else 4000)
    elif task == "levels":
        levels(n=n, reps=40000)
    elif task == "fade":
        fade(n=n, reps=60 if n < 1000 else 16)
    else:
        reps, reps_one, checked = {15: (200, 5, 5), 50: (200, 0, 2), 150: (60, 0, 0)}[n]
        shape(n=n, reps=reps, reps_one=reps_one, checked=checked)
    print(f"cpu_s={process_time() - start:.1f}")


if __name__ == "__main__":
    main()
