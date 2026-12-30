"""The paper's backtest tests (binomial count, Section 3; bootstrap test of exceedance residuals, Section 4.3)
and the Christoffersen (1998) independence test I add on top."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, chi2


def binomial(hits: np.ndarray, q: float) -> tuple[int, float]:
    """Two-sided binomial test that violations ~ B(card T, 1-q). Returns (count, p-value)."""
    hits = np.asarray(hits, dtype=int)
    v = int(hits.sum())
    return v, float(binomtest(v, len(hits), 1 - q, alternative="two-sided").pvalue)


def bootstrap_mean_zero(r: np.ndarray, reps: int, rng: np.random.Generator) -> float:
    """One-sided bootstrap test of mean zero against mean > 0 (Efron & Tibshirani 1993, p.224).

    The sample is shifted to mean zero so it obeys the null; the p-value is the share of bootstrap t statistics
    at least as large as the observed one.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 2:
        return float("nan")
    t_obs = r.mean() / (r.std(ddof=1) / np.sqrt(n))
    z = r - r.mean()
    idx = rng.integers(0, n, size=(reps, n))
    b = z[idx]
    t_b = b.mean(1) / (b.std(1, ddof=1) / np.sqrt(n))
    return float(np.mean(t_b >= t_obs))


def christoffersen(hits: np.ndarray) -> tuple[int, float]:
    """Likelihood-ratio test that a violation today does not change the chance of one tomorrow.

    Returns (number of back-to-back violations, p-value)."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(k, n_, pr):
        return 0.0 if k == 0 else k * np.log(pr)
    l0 = ll(n00 + n10, None, 1 - p) + ll(n01 + n11, None, p)
    l1 = ll(n00, None, 1 - p01) + ll(n01, None, p01) + ll(n10, None, 1 - p11) + ll(n11, None, p11)
    return int(n11), float(chi2.sf(-2 * (l0 - l1), 1))
