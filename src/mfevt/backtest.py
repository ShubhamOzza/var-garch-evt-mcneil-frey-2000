"""Section 3-5 backtest: refit every model every day on the previous n losses and forecast the next day.

For each forecast day it stores the 1-day VaR of the four methods, the 1-day expected shortfall of conditional EVT
and conditional normal, and the 5 and 10 day VaR of conditional EVT by Monte Carlo and by square-root-of-time.
Days are split into blocks run in parallel; inside a block each fit starts from the previous day's parameters.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, t as student_t

from . import evt, garch
from .config import ROOT, load_config


def _forecast_block(x: np.ndarray, dates, idx: list[int], cfg: dict) -> list[dict]:
    m = cfg["method"]
    n, k, qs = m["window"], m["k"], m["quantiles"]
    md = cfg["multiday"]
    hs, mqs, n_paths, k2 = md["horizons"], md["quantiles"], md["n_paths"], md["second_k"]
    start_n = start_t = None
    rows = []
    for t in idx:
        win = x[t - n:t]
        gn = garch.fit(win, "normal", start_n if m["warm_start"] else None)
        start_n = gn.params
        tail = evt.fit_tail(gn.resid, k)
        gt = garch.fit(win, "studentt", start_t if m["warm_start"] else None)
        start_t = gt.params
        utail = evt.fit_tail(win, k)
        row = {"date": dates[t], "loss": x[t], "mu": gn.mu_next, "sigma": gn.sigma_next,
               "u": tail.u, "xi": tail.xi, "beta": tail.beta, "nu": gt.nu}
        tscale = np.sqrt((gt.nu - 2) / gt.nu)
        for q in qs:
            row[f"var_cevt_{q}"] = gn.mu_next + gn.sigma_next * float(tail.quantile(q))
            row[f"var_cnorm_{q}"] = gn.mu_next + gn.sigma_next * norm.ppf(q)
            row[f"var_ct_{q}"] = gt.mu_next + gt.sigma_next * student_t.ppf(q, gt.nu) * tscale
            row[f"var_uevt_{q}"] = float(utail.quantile(q))
            row[f"es_cevt_{q}"] = gn.mu_next + gn.sigma_next * float(tail.expected_shortfall(q))
            row[f"es_cnorm_{q}"] = gn.mu_next + gn.sigma_next * float(evt.normal_es(q))
        # Section 5: composite residual distribution, simulated paths, second GPD on the h-day sums
        rng = np.random.default_rng([md["seed"], t])
        comp = evt.CompositeResiduals(gn.resid, k)
        noise = comp.sample((n_paths, max(hs)), rng)
        sums = _horizon_sums(gn, noise, hs)
        for h in hs:
            tail_h = evt.fit_tail(sums[h], k2)
            for q in mqs:
                row[f"mc_h{h}_{q}"] = float(tail_h.quantile(q))
                row[f"sqrt_h{h}_{q}"] = np.sqrt(h) * row[f"var_cevt_{q}"]
        rows.append(row)
    return rows


def _horizon_sums(g: garch.GarchFit, noise: np.ndarray, horizons) -> dict[int, np.ndarray]:
    n_paths, hmax = noise.shape
    x_prev = np.full(n_paths, g.x_last)
    eps_prev = np.full(n_paths, g.eps_last)
    sig2_prev = np.full(n_paths, g.sigma_last ** 2)
    total = np.zeros(n_paths)
    out = {}
    for j in range(hmax):
        sig2 = g.a0 + g.a1 * eps_prev ** 2 + g.b * sig2_prev
        eps = np.sqrt(sig2) * noise[:, j]
        xj = g.phi * x_prev + eps
        total = total + xj
        if j + 1 in horizons:
            out[j + 1] = total.copy()
        x_prev, eps_prev, sig2_prev = xj, eps, sig2
    return out


def run(losses: pd.Series, first_forecast: str | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Forecast every day from index n (or from `first_forecast`) to the end of `losses`."""
    cfg = cfg or load_config()
    n = cfg["method"]["window"]
    x, dates = losses.to_numpy(dtype=float), losses.index
    first = n if first_forecast is None else max(n, int(dates.searchsorted(pd.Timestamp(first_forecast))))
    days = list(range(first, len(x)))
    blocks = [list(b) for b in np.array_split(days, cfg["method"]["n_jobs"]) if len(b)]
    t0 = time.time()
    parts = Parallel(n_jobs=len(blocks))(delayed(_forecast_block)(x, dates, b, cfg) for b in blocks)
    out = pd.DataFrame([r for p in parts for r in p]).set_index("date")
    out.attrs["seconds"] = time.time() - t0
    return out


def cached(name: str, losses: pd.Series, first_forecast: str | None = None, refit: bool = False) -> pd.DataFrame:
    """Daily forecasts cached in reports/backtest_<name>.csv.gz (committed, so a clone can skip the refit)."""
    f = ROOT / "reports" / f"backtest_{name}.csv.gz"
    if f.exists() and not refit:
        return pd.read_csv(f, index_col=0, parse_dates=True)
    out = run(losses, first_forecast)
    print(f"backtest {name}: {len(out)} days in {out.attrs['seconds']:.0f}s")
    f.parent.mkdir(exist_ok=True)
    out.to_csv(f, float_format="%.6g")
    return out
