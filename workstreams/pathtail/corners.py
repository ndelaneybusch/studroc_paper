"""Bracket the ideal majorant's miss risk on two-turn staircases."""

import numpy as np
from scipy.special import betaincinv, xlogy
from scipy.stats import binom, norm


def screen(*, n: int, z: float) -> None:
    """Align both endpoint tail masses just below the cutoff at balanced sizes.

    The graph visits (0,w), (q,w), (q,1). The two endpoint tests are exact.
    At the interior foot, g(A) below beta forces rejection. Its directional
    error is at most beta by pointwise validity. All arithmetic is float64.
    """
    beta = norm.sf(z)
    counts = np.arange(n + 1)
    roots = betaincinv(counts[1:], n + 1 - counts[1:], beta * (1 - 1e-7))
    q = roots[:, None]
    w = 1 - q
    mass_d = binom.pmf(counts, n=n, p=q)
    mass_e = binom.pmf(counts, n=n, p=w)
    d_cdf = binom.cdf(counts, n=n, p=q)
    d_tail = binom.sf(counts - 1, n=n, p=q)
    e_cdf = binom.cdf(counts, n=n, p=w)
    e_tail = binom.sf(counts - 1, n=n, p=w)
    best = -1.0
    for i in range(n):
        endpoints = ((d_tail[i, :, None] < beta) & (counts < n)) | (
            (e_cdf[:, None, :] < beta) & (counts[:, None] > 0)
        )
        f0 = mass_d[i, 0]
        a = (
            f0
            + (d_cdf[i, :, None] - f0) * e_tail[:, None, :]
            + (1 - d_cdf[i, :, None]) * mass_e[:, None, -1:]
        )
        mass = mass_d[i, :, None] * mass_e[:, None, :]
        failure = endpoints | (a - xlogy(a, a) < beta)
        risk = (mass * failure).sum(axis=(1, 2))
        j = int(risk.argmax())
        if risk[j] > best:
            best = risk[j]
            upper = (mass[j] * endpoints[j]).sum() + beta
            pair = (float(q[i, 0]), float(w[j, 0]))
    print(
        f"{n=} {z=} beta={beta:.10g} {pair=} "
        f"lower={best:.9f} upper={upper:.9f} union_cap={3 * beta:.9f}"
    )


if __name__ == "__main__":
    for size, score in ((15, 2.05), (50, 2.12), (50, 1.50), (50, 0.88)):
        screen(n=size, z=score)
