"""Paired coverage and area on the main suite's families at alpha = .05.

Path-tail arms use fixed local-scale levels: the diagonal's, and guarded levels
for the classes of ROC curves with at most 0 and 2 inflection points (the
searched, hence optimistic-for-the-adversary, scores of ``inflection_search``).

Run ``uv run python suite_paired.py N0 N1 FAMILY N_LHS SEED``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from kernel import band_edges, path_scores
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import run_simulation as suite  # noqa: E402

from studroc_paper.methods import (  # noqa: E402
    M3Floor,
    fiducial_band_suite_rs,
    m3_band_rs,
)


def main() -> None:
    """Evaluate one family at one design and print a JSON record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n0", type=int)
    parser.add_argument("n1", type=int)
    parser.add_argument("family")
    parser.add_argument("n_lhs", type=int)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    n0, n1 = args.n0, args.n1
    levels = json.loads((Path(__file__).parent / "levels.json").read_text())
    levels = levels[f"{n0}/{n1}"]
    rng = np.random.default_rng(args.seed)
    spec = suite.get_dgp_specs()[args.family]
    design = suite.design_dgp(
        dgp_type=args.family, dgp_spec=spec, n_lhs=args.n_lhs, rng=rng
    )
    grid = np.arange(n0 + 1) / n0
    logit = np.linspace(-np.log(200 * n0), np.log(200 * n0), 120)
    fine = 1 / (1 + np.exp(-np.linspace(-20, 20, 3000)))
    records = []
    for i in range(design.n_lhs):
        dgp = spec["make_dgp"](**design.constructor_params(i))
        pos, neg = dgp.sample(n1, n0, rng)
        above = n1 - np.searchsorted(np.sort(pos), np.sort(neg)[::-1], side="left")
        path = np.concatenate([[0], above, [n1]])
        height = np.maximum.accumulate(np.clip(dgp.get_true_roc(fine), 0, 1))
        rows = 1 / (1 + np.exp(-np.linspace(-np.log(200 * n1), np.log(200 * n1), 120)))
        t = np.unique(
            np.concatenate(
                [1 / (1 + np.exp(-logit)), np.interp(rows, height, fine), grid[1:-1]]
            )
        )
        points = np.column_stack([t, np.clip(dgp.get_true_roc(t), 0, 1)])
        raw, loc = path_scores(paths=path[None], points=points, n0=n0, n1=n1)
        record = {"auc": float(design.lhs_params["auc"][i])}
        for name, (scale, z) in levels.items():
            level = norm.sf(z)
            low, high = band_edges(
                paths=path, n0=n0, n1=n1, level=level, local=scale == "local", size=1000
            )
            score = loc[0] if scale == "local" else raw[0]
            record[name] = [
                bool(score >= level),
                float((high[0, 1:] - low[0, :-1]).mean()),
            ]
        labels = np.repeat([0, 1], [n0, n1])
        scores = np.concatenate([neg, pos])
        bands = fiducial_band_suite_rs(
            y_true=labels,
            y_score=scores,
            alphas=[0.05],
            m3_floors={"fiducial": False, "hybrid": M3Floor()},
            random_state=int(rng.integers(1 << 31)),
        ).bands[0.05]
        bands = dict(bands) | {"m3": m3_band_rs(labels, scores, alpha=0.05)[1:]}
        truth = np.clip(dgp.get_true_roc(grid), 0, 1)
        for name, (low, high) in bands.items():
            miss = (truth > high + 1e-6) | (truth < low - 1e-6)
            record[name] = [not miss[1:-1].any(), float((high[1:] - low[:-1]).mean())]
        records.append(record)
    print(json.dumps({"n0": n0, "n1": n1, "family": args.family, "rows": records}))


if __name__ == "__main__":
    main()
