"""Band area on the raw and local scales at levels for the same class.

Compares the two score scales when each is calibrated to the hardest curve
found with at most two inflection points, on smooth curves of increasing AUC.

Run ``uv run python scale_area.py N REPS RAW_Z LOCAL_Z``.
"""

import sys
from pathlib import Path

import numpy as np
from kernel import band_edges, rank_paths
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "path_tail_20261223"))
from path_tail_probe import binormal, shifted_t  # noqa: E402


def main() -> None:
    """Print mean band area by shape on both scales and their ratio."""
    n, reps = int(sys.argv[1]), int(sys.argv[2])
    scores = {False: float(sys.argv[3]), True: float(sys.argv[4])}
    shapes = {
        "diagonal": binormal(auc=0.5),
        "binormal .7": binormal(auc=0.7),
        "binormal .8": binormal(auc=0.8),
        "binormal .9": binormal(auc=0.9),
        "binormal .95": binormal(auc=0.95),
        "binormal .99": binormal(auc=0.99),
        "sd 3, .8": binormal(auc=0.8, sd_ratio=3.0),
        "t2 .95": shifted_t(auc=0.95, df=2),
    }
    print(f"{n}/{n}, {reps} datasets: raw z {scores[False]}, local z {scores[True]}")
    for name, shape in shapes.items():
        paths = rank_paths(
            roc=shape.roc, n0=n, n1=n, reps=reps, rng=np.random.default_rng(5)
        )
        area = {}
        for local, z in scores.items():
            low, high = band_edges(
                paths=paths, n0=n, n1=n, level=float(norm.sf(z)), local=local, size=1000
            )
            area[local] = float((high[:, 1:] - low[:, :-1]).mean())
        ratio = area[False] / area[True]
        print(
            f"  {name:13s} raw {area[False]:.4f}  local {area[True]:.4f}"
            f"  raw/local {ratio:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
