"""Stage 1 (Section 2.1): AR(1)-GARCH(1,1) fitted by pseudo maximum likelihood, with one-step forecasts.

Model, equations (4)-(5): mu_t = phi * X_{t-1};  sigma_t^2 = a0 + a1 * eps_{t-1}^2 + b * sigma_{t-1}^2,  eps_t = X_t - mu_t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from arch.univariate import ARX, GARCH, Normal, StudentsT


@dataclass
class GarchFit:
    phi: float
    a0: float
    a1: float
    b: float
    nu: float | None            # Student t degrees of freedom (None for the normal likelihood)
    resid: np.ndarray           # standardized residuals z_t over the window
    mu_next: float
    sigma_next: float
    x_last: float
    eps_last: float
    sigma_last: float
    sigma_path: np.ndarray      # conditional sd over the window
    params: np.ndarray          # raw parameter vector, used to warm start the next day


def fit(window: np.ndarray, likelihood: str = "normal", start: np.ndarray | None = None,
        constant: bool = False) -> GarchFit:
    """constant=True adds an intercept to the mean (not the paper's model; used only for a post-hoc check)."""
    dist = Normal() if likelihood == "normal" else StudentsT()
    model = ARX(window, lags=1, constant=constant, volatility=GARCH(1, 0, 1), distribution=dist)
    res = model.fit(disp="off", starting_values=start, show_warning=False)
    p = res.params.values
    c0 = float(p[0]) if constant else 0.0
    p_ = p[1:] if constant else p
    phi, a0, a1, b = p_[:4]
    nu = float(p_[4]) if likelihood != "normal" else None
    eps = res.resid
    sig = res.conditional_volatility
    ok = ~np.isnan(eps)
    sigma_next = float(np.sqrt(a0 + a1 * eps[-1] ** 2 + b * sig[-1] ** 2))
    return GarchFit(phi=float(phi), a0=float(a0), a1=float(a1), b=float(b), nu=nu,
                    resid=(eps[ok] / sig[ok]), mu_next=float(c0 + phi * window[-1]), sigma_next=sigma_next,
                    x_last=float(window[-1]), eps_last=float(eps[-1]), sigma_last=float(sig[-1]),
                    sigma_path=sig, params=p)


def simulate_sums(g: GarchFit, noise: np.ndarray) -> np.ndarray:
    """Section 5: simulate paths of the fitted AR(1)-GARCH(1,1) from today's state and return h-day sums.

    noise: array (n_paths, h) of draws from the residual distribution.
    """
    n_paths, h = noise.shape
    x_prev = np.full(n_paths, g.x_last)
    eps_prev = np.full(n_paths, g.eps_last)
    sig2_prev = np.full(n_paths, g.sigma_last ** 2)
    total = np.zeros(n_paths)
    for j in range(h):
        sig2 = g.a0 + g.a1 * eps_prev ** 2 + g.b * sig2_prev
        eps = np.sqrt(sig2) * noise[:, j]
        x = g.phi * x_prev + eps
        total += x
        x_prev, eps_prev, sig2_prev = x, eps, sig2
    return total
