"""Evaluate every stored worst curve at another sample size, on fresh data.

Run ``uv run python transfer.py N0 N1 REPS``.
"""

import json
import sys
from pathlib import Path

import numpy as np
from inflection_search import critical_scores


def main() -> None:
    """Print the largest critical scores by inflection class."""
    n0, n1, reps = map(int, sys.argv[1:4])
    here = Path(__file__).parent
    records = [
        json.loads(line)
        for line in (here / "worst_by_inflection.jsonl").read_text().splitlines()
    ]
    flat = np.array([0.0, 1.0])
    best = {}
    for record in [{"m": -1, "t": flat, "r": flat}, *records]:
        if record["m"] > 4:
            continue
        raw, loc = critical_scores(
            t=np.array(record["t"]),
            r=np.array(record["r"]),
            n0=n0,
            n1=n1,
            reps=reps,
            seed=4242,
            size=None,
        )
        row = np.concatenate([np.quantile(z, [0.95, 0.8, 0.5]) for z in (raw, loc)])
        best[record["m"]] = np.maximum(best.get(record["m"], row), row)
    for m, row in sorted(best.items()):
        name = "diagonal" if m < 0 else f"m <= {m}"
        text = "/".join(f"{v:.2f}" for v in row[:3])
        text += "  local " + "/".join(f"{v:.2f}" for v in row[3:])
        print(f"{n0}/{n1} {name:9s} raw {text}", flush=True)


if __name__ == "__main__":
    main()
