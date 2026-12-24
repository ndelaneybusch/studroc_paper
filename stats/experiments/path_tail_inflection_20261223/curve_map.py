"""Curve-by-curve coverage of the fixed path-tail levels at alpha = .05.

Covers 62 binormal and shifted-t curves plus 40 random curves with at most two
inflection points, drawn independently of any search. Prints the worst curves
for each level in ``levels.json``.

Run ``uv run python curve_map.py N0 N1 REPS``.
"""

import json
import sys
from pathlib import Path

import numpy as np
from inflection_search import PIECES, curve_points, polygon
from kernel import path_scores, rank_paths
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "path_tail_20261223"))
from path_tail_probe import binormal, check_points, shifted_t  # noqa: E402


def main() -> None:
    """Print worst-curve coverage by level and curve group."""
    n0, n1, reps = map(int, sys.argv[1:4])
    levels = json.loads((Path(__file__).parent / "levels.json").read_text())
    levels = levels[f"{n0}/{n1}"]
    curves = {}
    for ratio in (0.2, 0.33, 0.5, 1, 2, 3, 5):
        for auc in (0.55, 0.65, 0.8, 0.9, 0.95, 0.99):
            shape = binormal(auc=auc, sd_ratio=ratio)
            points = check_points(shape=shape, n0=n0, n1=n1, size=90)
            curves[f"normal sd {ratio} auc {auc}"] = (shape.roc, points)
    for df in (1.1, 2, 4, 10):
        for auc in (0.6, 0.8, 0.9, 0.95, 0.99):
            shape = shifted_t(auc=auc, df=df)
            points = check_points(shape=shape, n0=n0, n1=n1, size=90)
            curves[f"t df {df} auc {auc}"] = (shape.roc, points)
    rng = np.random.default_rng(2024)
    for k in range(40):
        arcs = int(rng.integers(1, 4))
        size = arcs * PIECES
        x = np.concatenate([rng.normal(0, 1.0, size), rng.normal(0, 3.0, size)])
        t, r = polygon(x=x, arcs=arcs, first=int(rng.integers(2)))
        points = curve_points(t=t, r=r, n0=n0, n1=n1, size=None)
        curves[f"random {k} m<={arcs - 1}"] = (
            lambda q, t=t, r=r: np.interp(q, t, r),
            points,
        )
    table = {}
    for name, (roc, points) in curves.items():
        points = points[points[:, 0] < 1]
        paths = rank_paths(
            roc=roc, n0=n0, n1=n1, reps=reps, rng=np.random.default_rng(77)
        )
        raw, loc = path_scores(paths=paths, points=points, n0=n0, n1=n1)
        table[name] = [
            float(((loc if scale == "local" else raw) >= norm.sf(z)).mean())
            for scale, z in levels.values()
        ]
    values = np.array(list(table.values()))
    names = list(table)
    model = np.array([not name.startswith("random") for name in names])
    limit = 0.95 - 2.58 * np.sqrt(0.05 * 0.95 / reps)
    print(f"{n0}/{n1}, {reps} datasets per curve")
    for j, level in enumerate(levels):
        worst = np.argsort(values[:, j])[:2]
        print(
            f"  {level:15s} model curves min {values[model, j].min():.3f} "
            f"(clearly below {int((values[model, j] < limit).sum())}/{model.sum()})  "
            f"random min {values[~model, j].min():.3f} "
            f"(clearly below {int((values[~model, j] < limit).sum())}/{(~model).sum()})"
            f"  worst: {', '.join(names[i] for i in worst)}"
        )


if __name__ == "__main__":
    main()
