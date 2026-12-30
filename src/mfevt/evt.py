"""Extreme value pieces of the paper: the GPD tail fit, its quantile and expected shortfall, the Hill estimator,
and the composite residual distribution used for multi-day simulation.

Equation numbers refer to the paper (June 1999 version).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import genpareto, norm


@dataclass
class GPDTail:
    u: float        # threshold = (k+1)th largest value
    xi: float       # shape
    beta: float     # scale
    k: int
    n: int

    def quantile(self, q):
        """Equation (10): z_q = u + beta/xi * (((1-q)/(k/n))^(-xi) - 1), for q > 1 - k/n."""
        q = np.asarray(q, dtype=float)
        r = (1 - q) / (self.k / self.n)
        if abs(self.xi) < 1e-9:
            return self.u - self.beta * np.log(r)
        return self.u + self.beta / self.xi * (r ** (-self.xi) - 1)

    def expected_shortfall(self, q):
        """E[Z | Z > z_q] for a GPD tail above u.

        From equation (14): if Z - u | Z > u ~ GPD(xi, beta), then Z - z_q | Z > z_q ~ GPD(xi, beta + xi (z_q - u)),
        whose mean is (beta + xi (z_q - u)) / (1 - xi). So E[Z | Z > z_q] = z_q / (1 - xi) + (beta - xi u) / (1 - xi).
        (The page of the paper that prints this is cut off in the available PDF; Table 3 checks the formula.)
        """
        zq = self.quantile(q)
        return zq / (1 - self.xi) + (self.beta - self.xi * self.u) / (1 - self.xi)

    def tail_prob(self, z):
        """Equation (9): estimate of 1 - F(z) for z > u."""
        z = np.asarray(z, dtype=float)
        return self.k / self.n * (1 + self.xi * (z - self.u) / self.beta) ** (-1 / self.xi)


def _gpd_nll(params, y):
    xi, beta = params
    if beta <= 0:
        return np.inf
    if abs(xi) < 1e-9:
        return len(y) * np.log(beta) + y.sum() / beta
    t = 1 + xi * y / beta
    if np.any(t <= 0):
        return np.inf
    return len(y) * np.log(beta) + (1 + 1 / xi) * np.log(t).sum()


def fit_gpd_excesses(y: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood (xi, beta) for excesses y >= 0 (Smith 1987)."""
    y = np.asarray(y, dtype=float)
    try:
        xi, _, beta = genpareto.fit(y, floc=0)
    except Exception:  # pragma: no cover - fallback for degenerate samples
        xi, beta = 0.1, y.mean()
    res = minimize(_gpd_nll, x0=[xi, beta], args=(y,), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    if res.success and _gpd_nll(res.x, y) <= _gpd_nll([xi, beta], y):
        xi, beta = res.x
    return float(xi), float(beta)


def fit_tail(sample: np.ndarray, k: int) -> GPDTail:
    """Fit a GPD to the k largest values above the (k+1)th largest (the paper's random threshold, p.8)."""
    s = np.sort(np.asarray(sample, dtype=float))[::-1]
    u = s[k]
    xi, beta = fit_gpd_excesses(s[:k] - u)
    return GPDTail(u=float(u), xi=xi, beta=beta, k=k, n=len(s))


def gpd_standard_errors(tail: GPDTail, sample: np.ndarray) -> tuple[float, float]:
    """Standard errors of (xi, beta) from the observed Fisher information (Table 1's note), by a numerical Hessian."""
    s = np.sort(np.asarray(sample, dtype=float))[::-1]
    y = s[: tail.k] - tail.u
    p = np.array([tail.xi, tail.beta])
    h = np.array([1e-4, 1e-4])
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
            H[i, j] = (_gpd_nll(p + ei + ej, y) - _gpd_nll(p + ei - ej, y)
                       - _gpd_nll(p - ei + ej, y) + _gpd_nll(p - ei - ej, y)) / (4 * h[i] * h[j])
    cov = np.linalg.inv(H)
    return float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))


def normal_es_ratio(q) -> np.ndarray:
    """E[Z | Z > z_q] / z_q for a standard normal: phi(z_q) / ((1 - q) z_q)."""
    z = norm.ppf(q)
    return norm.pdf(z) / ((1 - np.asarray(q)) * z)


def normal_es(q) -> np.ndarray:
    z = norm.ppf(q)
    return norm.pdf(z) / (1 - np.asarray(q))


def hill_quantile(sample: np.ndarray, k: int, q: float) -> float:
    """Hill estimator of xi from the k exceedances of z(k+1) and its quantile, equation (13). Needs positive data."""
    s = np.sort(np.asarray(sample, dtype=float))[::-1]
    xi_h = np.mean(np.log(s[:k])) - np.log(s[k])
    return float(s[k] * ((1 - q) / (k / len(s))) ** (-xi_h))


def empirical_quantile(sample: np.ndarray, q: float) -> float:
    """Historical simulation: the order statistic z(n(1-q)+1), e.g. z(11) for q = 0.99 and n = 1000 (p.10)."""
    s = np.sort(np.asarray(sample, dtype=float))[::-1]
    return float(s[int(round(len(s) * (1 - q)))])


class CompositeResiduals:
    """Section 5: bootstrap the residuals, replacing the k largest and k smallest by GPD tails."""

    def __init__(self, z: np.ndarray, k: int):
        self.z = np.asarray(z, dtype=float)
        self.k = k
        self.upper = fit_tail(self.z, k)
        self.lower = fit_tail(-self.z, k)          # left tail fitted on the negated residuals

    def sample(self, size, rng: np.random.Generator) -> np.ndarray:
        draw = rng.choice(self.z, size=size, replace=True)
        up = draw > self.upper.u
        lo = draw < -self.lower.u
        if up.any():
            draw[up] = self.upper.u + genpareto.rvs(self.upper.xi, scale=self.upper.beta, size=up.sum(),
                                                    random_state=rng)
        if lo.any():
            draw[lo] = -self.lower.u - genpareto.rvs(self.lower.xi, scale=self.lower.beta, size=lo.sum(),
                                                     random_state=rng)
        return draw
