"""Does the shortfall of diagonal calibration vanish with n?

For the stored worst curves with at most 0 and 2 inflections, reports the
lowest coverage at the diagonal's own cutoff, on fresh data at each size. The
worst curve is chosen on one half of the data and scored on the other half.

Run ``uv run python growth.py N REPS``.
"""

import json
import sys
from pathlib import Path

import numpy as np
from inflection_search import critical_scores


def main() -> None:
    """Print the held-out coverage of the selected worst curve by class."""
    n, reps = int(sys.argv[1]), int(sys.argv[2])
    flat = np.array([0.0, 1.0])
    cut = [
        np.quantile(z, [0.95, 0.5])
        for z in critical_scores(
            t=flat, r=flat, n0=n, n1=n, reps=4 * reps, seed=1, size=None
        )
    ]
    text = (Path(__file__).parent / "worst_by_inflection.jsonl").read_text()
    records = [json.loads(line) for line in text.splitlines()]
    for m in (0, 2):
        rows = []
        for record in (r for r in records if r["m"] <= m):
            z = critical_scores(
                t=np.array(record["t"]),
                r=np.array(record["r"]),
                n0=n,
                n1=n,
                reps=reps,
                seed=31,
                size=None,
            )
            rows.append(
                [
                    [[(half <= c).mean() for c in cs] for half in np.array_split(s, 2)]
                    for s, cs in zip(z, cut, strict=True)
                ]
            )
        rows = np.array(rows)  # curve, scale, half, alpha
        out = []
        for scale, name in enumerate(("raw", "local")):
            for a, nominal in enumerate((".95", ".50")):
                pick = rows[:, scale, 0, a].argmin()
                out.append(f"{name} {nominal}: {rows[pick, scale, 1, a]:.3f}")
        print(f"{n} per class, m <= {m}: " + "  ".join(out), flush=True)


if __name__ == "__main__":
    main()
