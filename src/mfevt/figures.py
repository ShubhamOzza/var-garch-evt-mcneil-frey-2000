"""Figures, each matching one of the paper's (where it has one). Saved to figures/ and copied to docs/figures/."""
from __future__ import annotations

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm, t as student_t  # noqa: E402

from . import evt, garch, vizstyle as vs  # noqa: E402
from .config import ROOT  # noqa: E402

COLOR = {"cevt": vs.SERIES[0], "cnorm": vs.SERIES[1], "ct": vs.SERIES[2], "uevt": vs.SERIES[3]}
MARK = {"cevt": "o", "cnorm": "^", "ct": "D", "uevt": "s"}
LABEL = {"cevt": "Conditional EVT", "cnorm": "Conditional normal", "ct": "Conditional t", "uevt": "Unconditional EVT"}


def _save(fig, name):
    p = ROOT / "figures" / name
    p.parent.mkdir(exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    d = ROOT / "docs" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, d / name)


def window_1987(w: pd.Series):
    """The paper's Figure 1: the Table 1 window and its GARCH conditional sd."""
    vs.apply()
    g = garch.fit(w.to_numpy(), "normal")
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(w.index, w.values, color=vs.SERIES[0], lw=0.8)
    ax[0].set_title("S&P 500 daily losses (%), the Table 1 window")
    ax[1].plot(w.index, g.sigma_path, color=vs.SERIES[0], lw=1.2)
    ax[1].set_title("Conditional standard deviation from the AR(1)-GARCH(1,1) fit (%)")
    _save(fig, "fig1_window_1987.png")


def tails(t1_window: pd.Series, k: int):
    """The paper's Figure 4 (losses side): GPD tail of the residuals against the normal and the scaled t."""
    vs.apply()
    g = garch.fit(t1_window.to_numpy(), "normal")
    gt = garch.fit(t1_window.to_numpy(), "studentt")
    z = np.sort(g.resid)[::-1]
    tail = evt.fit_tail(z, k)
    grid = np.linspace(tail.u, z[0] * 1.1, 200)
    emp = np.arange(1, len(z) + 1) / len(z)
    nu = gt.nu
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(z[:k + 30], emp[:k + 30], s=10, color=vs.INK_2, label="residuals")
    ax.plot(grid, tail.tail_prob(grid), color=vs.SERIES[0], label="GPD tail, equation (9)")
    ax.plot(grid, norm.sf(grid), color=vs.SERIES[1], ls="--", label="standard normal")
    ax.plot(grid, student_t.sf(grid / np.sqrt((nu - 2) / nu), nu), color=vs.SERIES[2], ls=":",
            label=f"t with {nu:.1f} df, variance 1")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.3)
    ax.set_xlabel("standardized residual (loss side)")
    ax.text(0.98, 0.02, "the normal curve keeps falling below the visible range", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=vs.INK_2)
    ax.set_ylabel("P(Z > z)")
    ax.set_title("Loss tail of the residuals, Table 1 window")
    ax.legend()
    _save(fig, "fig4_tail_fit.png")


def simulation(sim: pd.DataFrame):
    """The paper's Figure 5: bias and MSE of 0.99 quantile estimators against k."""
    vs.apply()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    hs = sim[sim.method == "HS"].iloc[0]
    for i, (m, ls) in enumerate((("Hill", "-"), ("GPD", "--"))):
        d = sim[sim.method == m]
        for a, col in zip(ax, ("bias", "mse")):
            a.plot(d.k, d[col], color=vs.SERIES[i], ls=ls, marker="o", ms=3, label=m)
    for a, col in zip(ax, ("bias", "mse")):
        a.axhline(hs[col], color=vs.NEUTRAL, ls=":", label="historical simulation")
        a.set_xlabel("k (number of tail points)")
    ax[1].set_yscale("log")
    ax[0].set_title("Bias of the 0.99 quantile estimate")
    ax[1].set_title("Mean squared error (log scale)")
    ax[1].legend()
    _save(fig, "fig5_threshold_simulation.png")


def crash_1987(bt: pd.DataFrame, q: float = 0.99):
    """The paper's Figures 6-8, drawn for the S&P 500: losses, 99% VaR and violations around October 1987."""
    vs.apply()
    w = bt.loc["1987-09-01":"1990-03-31"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(w.index, w.loss.clip(lower=-6), width=1.0, color=vs.NEUTRAL, label="daily loss (%)")
    ax.plot(w.index, w[f"var_cevt_{q}"], color=COLOR["cevt"], lw=1.2, label="conditional EVT 99% VaR")
    ax.plot(w.index, w[f"var_uevt_{q}"], color=COLOR["uevt"], lw=1.2, ls="--", label="unconditional EVT 99% VaR")
    for m in ("cnorm", "cevt", "uevt"):
        hit = w.loss > w[f"var_{m}_{q}"]
        ax.scatter(w.index[hit], w.loss[hit] + 0.8, marker=MARK[m], facecolors="none", edgecolors=COLOR[m], s=36,
                   label=f"{LABEL[m]} violation")
    ax.set_ylim(-6, 14)
    ax.set_title("S&P 500, Sep 1987 to Mar 1990: losses above 14% are cut off at the top")
    ax.legend(ncol=2)
    _save(fig, "fig6_crash_1987.png")


def es_residuals(bt: pd.DataFrame, series_label: str, q: float = 0.95):
    """The paper's Figure 9: exceedance residuals of the GPD and normal expected shortfall."""
    vs.apply()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, m in zip(ax, ("cevt", "cnorm")):
        hit = bt.loss > bt[f"var_{m}_{q}"]
        r = ((bt.loss - bt[f"es_{m}_{q}"]) / bt.sigma)[hit]
        a.scatter(r.index, r.values, s=6, color=COLOR[m])
        a.axhline(0, color=vs.INK_2, lw=0.8)
        a.set_title(f"{LABEL[m]}: {hit.sum()} residuals, mean {r.mean():+.3f}")
    ax[0].set_ylabel("(loss - ES) / sigma on violation days")
    fig.suptitle(f"{series_label}, q = {q}: exceedance residuals should average zero", fontsize=10)
    _save(fig, "fig9_es_residuals.png")


def extension_rates(bts: dict, q: float = 0.99):
    """Rolling 500-day violation rate of each method out of sample."""
    vs.apply()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, (label, bt) in zip(ax, bts.items()):
        for m in LABEL:
            hit = (bt.loss > bt[f"var_{m}_{q}"]).astype(float)
            a.plot(hit.rolling(500).mean() * 100, color=COLOR[m], lw=1.1, label=LABEL[m])
        a.axhline(100 * (1 - q), color=vs.INK_2, ls=":", lw=1)
        a.set_title(label)
        a.set_ylabel("violations, % of days")
    ax[0].legend()
    fig.suptitle("99% VaR violation rate over the last 500 days, out of sample (dotted line = 1%)", fontsize=10.5)
    _save(fig, "fig_extension_rates.png")


def multiday(t5_by_period: dict, series: dict):
    """Table 5 as a picture: observed / expected violations for Monte Carlo and square-root-of-time, one panel per
    period (the paper's years and the years after it)."""
    vs.apply()
    fig, axes = plt.subplots(1, len(t5_by_period), figsize=(13, 4.0), sharey=True)
    for ax, (period, t5) in zip(np.atleast_1d(axes), t5_by_period.items()):
        rows = []
        for s, lab in series.items():
            for h, cell in t5[s].items():
                for qk, c in cell.items():
                    if qk == "n_test":
                        continue
                    rows.append((f"{lab}\n{h[1:]}d {float(qk):.1%}".replace(".0%", "%"), c["cevt"] / c["expected"], c["sqrt"] / c["expected"]))
        xs = np.arange(len(rows))
        ax.bar(xs - 0.2, [r[1] for r in rows], 0.38, color=vs.SERIES[0], label="Monte Carlo (conditional EVT)")
        ax.bar(xs + 0.2, [r[2] for r in rows], 0.38, color=vs.SERIES[1], label="square-root-of-time")
        ax.axhline(1, color=vs.INK_2, ls=":", lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
        ax.set_title(period)
    np.atleast_1d(axes)[0].set_ylabel("observed / expected violations")
    np.atleast_1d(axes)[-1].legend(loc="upper left")
    fig.suptitle("Multi-day VaR: a ratio of 1 means the forecast is right on average", fontsize=10.5)
    _save(fig, "fig_table5_multiday.png")
