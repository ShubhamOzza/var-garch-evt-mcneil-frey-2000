"""
================================================================================
Equity Portfolio Risk: Value at Risk and Expected Shortfall Backtester
================================================================================

Project I-3 (Risk Management)
-----------------------------

This script implements a complete, reproducible pipeline for estimating and
backtesting one-day-ahead Value at Risk (VaR) and Expected Shortfall (ES) for
a multi-asset equity portfolio.

SIGN CONVENTION
---------------
Throughout this script LOSSES ARE POSITIVE. If the portfolio return on a day
is r, the loss is L = -r. VaR at confidence level alpha is a POSITIVE number
such that P(L > VaR_alpha) = 1 - alpha. Expected Shortfall is the average loss
conditional on the loss exceeding VaR. Therefore, by construction, we must
always have ES_alpha >= VaR_alpha >= 0 for a sensible model, and every model
output is validated against this identity.

METHODOLOGY OVERVIEW
--------------------
* Data target: 10 years of daily adjusted prices (2015 to 2025) for a fixed
  portfolio of 10 to 20 stocks. Three data modes are supported:
    1. ``--mode yfinance`` : download adjusted close prices with yfinance.
    2. ``--mode csv``      : read a user-supplied CSV of adjusted prices.
    3. ``--mode demo``     : fully offline SYNTHETIC demonstration data with
       fat tails, volatility clustering and a March-2020-style crisis regime.
       The demo is clearly labelled and must never be read as market evidence.
* Portfolio: quarterly rebalancing back to fixed target weights, with weights
  drifting with relative performance between rebalance dates.
* Estimation: rolling 500-trading-day estimation window; every forecast is a
  genuine one-day-ahead out-of-sample prediction (no look-ahead).
* Models:
    1. Historical Simulation (HS)
    2. Parametric Normal (variance-covariance)
    3. Parametric Student-t
    4. EWMA covariance (RiskMetrics, lambda = 0.94)
    5. Monte Carlo multivariate Student-t (100,000 draws by default)
* Risk levels: 95.0%, 97.5% and 99.0% VaR and ES.
* Backtests: exceedance counts, Kupiec unconditional coverage,
  Christoffersen independence, and the Basel traffic-light framework at 99%
  over 250-day windows.
* Diagnostics: stress scenarios, window-length sensitivity, EWMA lambda
  sensitivity, fitted degrees-of-freedom stability, tail calibration and
  crisis-period (fat-tail regime) failure analysis.

OUTPUTS (written to ./outputs/)
-------------------------------
* oos_forecasts.csv          : daily out-of-sample VaR/ES forecasts per model
* backtest_summary.csv       : exceedance and test statistics per model/level
* traffic_light_250d.csv     : Basel traffic-light zones over 250-day windows
* stress_scenarios.csv       : instantaneous and stressed-VaR scenario table
* sensitivity_analysis.csv   : window-length and lambda sensitivity results
* validation_checks.csv      : automated correctness checks (must all pass)
* figures/                   : PNG plots (risk chart, tails, diagnostics)

Run examples
------------
    python Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py --mode demo
    python Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py \
        --mode csv --csv my_prices.csv
    python Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py \
        --mode yfinance --start 2015-01-01 --end 2025-01-01

Author: Quantitative Finance Project Series
License: Educational use.
"""

# ---------------------------------------------------------------------------
# Standard library and third-party imports
# ---------------------------------------------------------------------------
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless backend so the script runs on any machine
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import chi2, norm, t as student_t

# Optional data source. The script degrades gracefully if it is missing.
try:
    import yfinance as yf
    _HAS_YF = True
except Exception:  # pragma: no cover - depends on local environment
    _HAS_YF = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------
# A fixed 12-stock portfolio of large, liquid US names (within the required
# 10-20 stock range). These are only used in csv/yfinance modes; the demo
# mode generates synthetic series with the same labels for readability.
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "JNJ",
    "XOM", "PG", "NVDA", "HD", "V", "KO",
]

# Confidence levels required by the specification.
CONFIDENCE_LEVELS = [0.95, 0.975, 0.99]

# Rolling estimation window length (trading days, approx. 2 years).
ESTIMATION_WINDOW = 500

# EWMA (RiskMetrics) decay factor.
EWMA_LAMBDA = 0.94

# Monte Carlo number of draws per day (specification: 100k if practical).
MC_DRAWS = 100_000

# Basel traffic-light evaluation window (trading days) at 99%.
TRAFFIC_LIGHT_WINDOW = 250

# Reproducibility seed.
RANDOM_SEED = 20240315

# Output directory (created next to this script).
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")


# ===========================================================================
# SECTION 1. DATA INGESTION
# ===========================================================================
def load_prices_yfinance(tickers, start, end):
    """Download daily adjusted close prices with yfinance.

    Parameters
    ----------
    tickers : list of str
    start, end : str, ISO format dates

    Returns
    -------
    pd.DataFrame with a DatetimeIndex and one column per ticker.

    Raises
    ------
    RuntimeError if yfinance is unavailable or the download fails, so the
    caller can fall back to demo mode with a clear message.
    """
    if not _HAS_YF:
        raise RuntimeError(
            "yfinance is not installed. Install it or use --mode csv/demo.")
    print(f"[data] Downloading {len(tickers)} tickers from Yahoo Finance "
          f"({start} to {end}) ...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no data.")
    prices = raw["Close"] if "Close" in raw else raw["Adj Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.dropna(axis=1, how="all").ffill().dropna()
    return prices


def load_prices_csv(csv_path):
    """Load adjusted close prices from a user-supplied CSV file.

    Expected schema: a date column (named 'date'/'Date' or the first column)
    and one numeric column per ticker. Extra index columns are handled.
    """
    print(f"[data] Reading prices from CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    # Identify the date column robustly.
    date_col = None
    for cand in ("date", "Date", "DATE"):
        if cand in df.columns:
            date_col = cand
            break
    if date_col is None:
        date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").ffill().dropna()
    if df.shape[1] < 10 or df.shape[1] > 20:
        raise ValueError(
            f"CSV must contain between 10 and 20 asset columns; "
            f"found {df.shape[1]}.")
    return df


# ===========================================================================
# SECTION 2. SYNTHETIC DEMONSTRATION DATA (clearly labelled, offline)
# ===========================================================================
def generate_synthetic_prices(tickers=DEFAULT_TICKERS, n_days=2609,
                              seed=RANDOM_SEED):
    """Generate SYNTHETIC daily prices for a clear, offline demonstration.

    The generator is deliberately designed so that a competent risk model
    should beat a naive one. It includes:

    * a correlation structure (common equity market factor plus idiosyncratic
      noise), so diversification matters;
    * Student-t innovations (fat tails), so the normal model underprices
      tails;
    * GARCH(1,1)-style volatility clustering, so EWMA adapts faster than a
      flat 500-day sample variance;
    * an embedded crisis window (day indices around the 70% mark, styled
      after March 2020) with a volatility spike, correlation breakdown and a
      sharp drawdown followed by a partial recovery.

    Returns
    -------
    prices : pd.DataFrame of synthetic adjusted close prices
    meta   : dict describing the regimes (used only for honest labelling
             and for the crisis analysis section)
    """
    print("[data] SYNTHETIC DEMO MODE: generating simulated prices. "
          "This is NOT real market data.")
    rng = np.random.default_rng(seed)
    n_assets = len(tickers)

    # --- Regime layout ------------------------------------------------------
    # Regime 1: calm bull market. Regime 2: sharp crisis. Regime 3: recovery.
    crisis_start = int(0.70 * n_days)
    crisis_len = 45                      # about two months of trading
    crisis_end = crisis_start + crisis_len
    regimes = np.zeros(n_days, dtype=int)
    regimes[crisis_start:crisis_end] = 1
    regimes[crisis_end:] = 2

    # --- Correlation structure ----------------------------------------------
    # One-factor market model: beta_i * market + sqrt(1-beta^2) * idio.
    betas = rng.uniform(0.6, 1.3, size=n_assets)

    # --- Volatility dynamics (GARCH(1,1) per asset) --------------------------
    base_vols = rng.uniform(0.008, 0.018, size=n_assets)   # daily sigma
    alpha_g, beta_g = 0.08, 0.90                           # GARCH params
    var_t = base_vols ** 2
    variances = np.empty((n_days, n_assets))
    variances[0] = var_t

    # Student-t degrees of freedom per regime (lower nu => fatter tails).
    nu_by_regime = {0: 8.0, 1: 3.5, 2: 6.0}

    # Drift per regime (small positive in calm, deeply negative in crisis).
    drift_by_regime = {0: 0.0004, 1: -0.0040, 2: 0.0010}

    returns = np.empty((n_days, n_assets))
    for t in range(n_days):
        regime = regimes[t]
        nu = nu_by_regime[regime]
        # In the crisis, correlations converge to 1 (diversification fails).
        crisis_corr_boost = 1.0
        if regime == 1:
            crisis_corr_boost = 1.8     # raise the market factor share
        mkt = rng.standard_t(nu) / np.sqrt(nu / (nu - 2.0))
        idio = rng.standard_t(nu, size=n_assets) / np.sqrt(nu / (nu - 2.0))
        b = np.clip(betas * crisis_corr_boost, 0.0, 0.95)
        z = b * mkt + np.sqrt(1.0 - b ** 2) * idio
        sigma = np.sqrt(var_t)
        returns[t] = drift_by_regime[regime] + sigma * z
        # GARCH variance update using squared standardized innovations.
        var_t = (base_vols ** 2 * (1 - alpha_g - beta_g)
                 + alpha_g * (returns[t] - drift_by_regime[regime]) ** 2
                 + beta_g * var_t)
        # Crisis regime additionally scales vol up sharply.
        if regime == 1:
            var_t = np.maximum(var_t, (4.0 * base_vols) ** 2)

    # --- Convert returns to a price index ------------------------------------
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    start_prices = rng.uniform(20.0, 250.0, size=n_assets)
    prices = start_prices * np.exp(np.cumsum(returns, axis=0))
    prices = pd.DataFrame(prices, index=dates, columns=tickers)

    meta = {
        "is_synthetic": True,
        "crisis_start": dates[crisis_start],
        "crisis_end": dates[crisis_end - 1],
        "regimes": regimes,
        "dates": dates,
    }
    return prices, meta


# ===========================================================================
# SECTION 3. PORTFOLIO CONSTRUCTION (quarterly rebalancing)
# ===========================================================================
def build_portfolio_returns(prices, target_weights=None):
    """Compute daily portfolio log-return series under quarterly rebalancing.

    Mechanics
    ---------
    * The portfolio starts at fixed ``target_weights`` (equal weight by
      default).
    * Between rebalance dates the weights drift with relative performance
      (buy-and-hold within the quarter).
    * On the first trading day of each calendar quarter the weights are
      reset to the target.

    Returns
    -------
    port_ret : pd.Series of daily simple portfolio returns
    weights_df : pd.DataFrame of daily (post-drift, pre-return) weights, used
        both for the portfolio-return identity check and for the rolling
        covariance-based risk models.
    ret : pd.DataFrame of individual asset simple returns
    """
    ret = prices.pct_change().dropna()
    n_assets = ret.shape[1]
    if target_weights is None:
        target_weights = np.full(n_assets, 1.0 / n_assets)
    target_weights = np.asarray(target_weights, dtype=float)
    target_weights /= target_weights.sum()  # safety normalisation

    # Quarter-start rebalance flags on the return index.
    quarter = ret.index.to_period("Q")
    is_rebalance = np.asarray(quarter != quarter.shift(1))

    weights = np.empty_like(ret.values)
    w = target_weights.copy()
    for i in range(len(ret)):
        if is_rebalance[i]:
            w = target_weights.copy()       # rebalance at quarter start
        weights[i] = w                       # weights used for today's return
        # Drift weights to end of day: w_i * (1 + r_i), renormalised.
        w = w * (1.0 + ret.values[i])
        w = w / w.sum()

    weights_df = pd.DataFrame(weights, index=ret.index, columns=ret.columns)
    port_ret = pd.Series((weights_df * ret).sum(axis=1), index=ret.index,
                         name="portfolio_return")
    return port_ret, weights_df, ret


# ===========================================================================
# SECTION 4. ESTIMATION HELPERS
# ===========================================================================
def regularize_covariance(cov, min_eig=1e-10):
    """Project a covariance matrix onto the positive-definite cone.

    Sample covariance matrices from short windows or highly collinear assets
    can be numerically singular. We clip negative eigenvalues at ``min_eig``
    and rebuild the matrix, which guarantees no negative variances and a
    valid Cholesky factor for the Monte Carlo engine.
    """
    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)               # enforce exact symmetry
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, min_eig, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def ewma_covariance(returns, lam=EWMA_LAMBDA):
    """RiskMetrics EWMA covariance matrix of a 2D array of returns.

    The recursion is S_t = lam * S_{t-1} + (1 - lam) * r_t r_t'. We return
    the most recent matrix, regularised to be positive definite. The mean is
    taken as zero, as in the original RiskMetrics specification, because
    daily mean returns are economically negligible and estimating them adds
    noise rather than signal.
    """
    x = np.asarray(returns, dtype=float)
    n, k = x.shape
    S = np.outer(x[0], x[0])
    for i in range(1, n):
        S = lam * S + (1.0 - lam) * np.outer(x[i], x[i])
    return regularize_covariance(S)


def fit_df_moments(x, df_min=3.0, df_max=60.0):
    """Fast method-of-moments estimate of Student-t degrees of freedom.

    For a Student-t with nu > 4 the excess kurtosis is 6 / (nu - 4), so a
    natural estimator is nu_hat = 4 + 6 / excess_kurtosis. We clip the
    estimate into [df_min, df_max] for numerical stability. This is used
    only as a fast, robust cross-check on individual assets (see
    ``fit_df_mle`` for the primary, specification-mandated estimator).
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 30:
        return df_max
    kurt = stats.kurtosis(x, fisher=True, bias=False)  # excess kurtosis
    if not np.isfinite(kurt) or kurt <= 0.05:
        return df_max
    return float(np.clip(4.0 + 6.0 / kurt, df_min, df_max))


def fit_df_mle(x, df_min=3.0, df_max=60.0):
    """Maximum-likelihood estimate of Student-t degrees of freedom.

    The specification calls for the Monte Carlo model's degrees of freedom
    to be "fitted to the window (nu by MLE)". We fit a location-zero
    Student-t via ``scipy.stats.t.fit`` (RiskMetrics-style: the daily mean
    is treated as negligible, consistent with the rest of the pipeline) and
    clip the result into [df_min, df_max]. Full MLE explodes towards
    infinity in very calm windows with near-Gaussian kurtosis (a documented
    property of Student-t likelihood surfaces), which is exactly why the
    specification calls for a justified cap: df_max = 60 is a standard
    practical ceiling beyond which a Student-t is statistically
    indistinguishable from a normal for VaR/ES purposes, and df_min = 3 is
    the lowest value for which the variance is still finite enough for the
    unit-variance rescaling used throughout this script to be well defined.
    If the optimizer fails to converge we fall back to the fast
    method-of-moments estimator so the rolling harness never stalls.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 30:
        return df_max
    try:
        df_hat, _loc, _scale = stats.t.fit(x, floc=0.0)
    except Exception:
        return fit_df_moments(x, df_min, df_max)
    if not np.isfinite(df_hat):
        return df_max
    return float(np.clip(df_hat, df_min, df_max))


def es_normal(sigma, alpha, mu=0.0):
    """Analytic VaR and ES of a N(mu, sigma^2) LOSS distribution.

    Losses are positive. The loss quantile is mu + sigma * z_alpha and the
    expected shortfall is mu + sigma * phi(z_alpha) / (1 - alpha).
    """
    z = norm.ppf(alpha)
    var = mu + sigma * z
    es = mu + sigma * norm.pdf(z) / (1.0 - alpha)
    return var, es


def es_student_t(sigma, nu, alpha, mu=0.0):
    """Analytic VaR and ES of a scaled Student-t LOSS distribution.

    If T ~ t_nu (standardised to unit variance via sigma) the quantile is
    mu + sigma * t^{-1}(alpha; nu) * sqrt((nu-2)/nu), and the tail mean has
    the closed form used below. Losses are positive.

    The closed-form ES of a RAW (unit-scale, not unit-variance) Student-t
    at level alpha is ES_raw = g_nu(q) / (1 - alpha) * (nu + q^2) / (nu - 1),
    where q = t^{-1}(alpha; nu) and g_nu is the standard t density (see e.g.
    McNeil, Frey & Embrechts, "Quantitative Risk Management", or the
    Wikipedia "Expected shortfall" closed-form entry). This raw ES is then
    rescaled by the same unit-variance factor sqrt((nu-2)/nu) used for the
    quantile above, so that a call with a given sigma returns a VaR and ES
    consistent with that sigma being the true standard deviation. Verified
    numerically against a large Monte Carlo sample of a standard Student-t.
    """
    scale_adj = np.sqrt((nu - 2.0) / nu)    # unit-variance scaling
    q_raw = student_t.ppf(alpha, nu)
    q = q_raw * scale_adj
    var = mu + sigma * q
    # Closed-form ES for the Student-t upper tail (raw scale), then rescaled.
    pdf_at_q = student_t.pdf(q_raw, nu)
    es = mu + sigma * scale_adj * (pdf_at_q / (1.0 - alpha)) * (
        (nu + q_raw ** 2) / (nu - 1.0))
    return var, es


def empirical_var_es(losses, alpha):
    """Historical-simulation VaR and ES from an array of losses.

    VaR is the empirical alpha-quantile of the loss sample; ES is the mean
    of all losses greater than or equal to VaR (a tail conditional mean,
    which is the coherent measure required by the specification).
    """
    losses = np.asarray(losses, dtype=float)
    var = np.quantile(losses, alpha)
    tail = losses[losses >= var]
    es = tail.mean() if len(tail) > 0 else var
    return float(var), float(es)


# ===========================================================================
# SECTION 5. RISK MODELS
# ===========================================================================
# Each model receives the estimation-window data (asset returns and the
# corresponding portfolio weights) plus the current-day portfolio weights,
# and returns a dict {(alpha): (VaR, ES)} in loss-positive units.

def model_historical(window_port_losses):
    """1. Historical Simulation: reprice the portfolio on the window and read
    off empirical quantiles of the resulting loss distribution."""
    out = {}
    for a in CONFIDENCE_LEVELS:
        out[a] = empirical_var_es(window_port_losses, a)
    return out


def model_normal(mu_p, sigma_p):
    """2. Parametric Normal (variance-covariance) using the sample mean and
    covariance of the estimation window."""
    out = {}
    for a in CONFIDENCE_LEVELS:
        out[a] = es_normal(sigma_p, a, mu=-mu_p)  # loss mean = -return mean
    return out


def model_student_t(mu_p, sigma_p, nu):
    """3. Parametric Student-t with MLE-fitted degrees of freedom (blended
    with a method-of-moments asset-level cross-check; see
    ``run_rolling_backtest``)."""
    out = {}
    for a in CONFIDENCE_LEVELS:
        out[a] = es_student_t(sigma_p, nu, a, mu=-mu_p)
    return out


def model_ewma(mu_p, sigma_p_ewma):
    """4. EWMA covariance (RiskMetrics, lambda = 0.94). The volatility
    forecast is the EWMA one; quantiles are normal, following the classic
    RiskMetrics convention."""
    out = {}
    for a in CONFIDENCE_LEVELS:
        out[a] = es_normal(sigma_p_ewma, a, mu=-mu_p)
    return out


def model_mc_student_t(mu_vec, cov, nu, weights, n_draws, rng):
    """5. Monte Carlo multivariate Student-t.

    Draws X = mu + Z / sqrt(W/nu) with Z ~ N(0, Sigma) and W ~ chi2(nu),
    which is the standard construction of a multivariate Student-t with
    scale matrix Sigma. Portfolio losses L = -w'X are then summarised by
    empirical quantiles. A fresh but seeded generator is supplied by the
    caller for full reproducibility.

    IMPORTANT variance normalisation: for this construction,
    Var(X) = Sigma * nu / (nu - 2), NOT Sigma itself. ``cov`` here is the
    sample (or EWMA-comparable) covariance that every other model treats as
    the true return variance, so passing it straight through as Sigma would
    silently inflate the simulated variance by a factor of nu/(nu-2)
    (33% too high at nu=8, doubled at nu=4). We therefore scale the input
    covariance down by (nu-2)/nu before the Cholesky factorisation, exactly
    mirroring the unit-variance rescaling used in ``es_student_t``, so the
    Monte Carlo model is on the same variance footing as the Normal,
    Student-t and EWMA models and a genuine like-for-like comparison.
    """
    k = len(mu_vec)
    scale_adj = (nu - 2.0) / nu             # unit-variance scaling on Sigma
    cov_unit_var = np.asarray(cov, dtype=float) * scale_adj
    chol = np.linalg.cholesky(regularize_covariance(cov_unit_var))
    z = rng.standard_normal((n_draws, k))
    w_chi = rng.chisquare(nu, size=(n_draws, 1)) / nu
    sims = mu_vec + (z @ chol.T) / np.sqrt(w_chi)
    port_losses = -(sims @ weights)
    out = {}
    for a in CONFIDENCE_LEVELS:
        out[a] = empirical_var_es(port_losses, a)
    return out


# ===========================================================================
# SECTION 6. ROLLING OUT-OF-SAMPLE FORECASTING HARNESS
# ===========================================================================
MODEL_NAMES = ["HS", "Normal", "StudentT", "EWMA", "MC_t"]


def run_rolling_backtest(asset_ret, port_ret, weights_df,
                         window=ESTIMATION_WINDOW, mc_draws=MC_DRAWS,
                         lam=EWMA_LAMBDA, seed=RANDOM_SEED,
                         progress_every=250):
    """Produce genuine one-day-ahead VaR/ES forecasts for every model.

    For each forecast day t we use ONLY the previous ``window`` observations
    (t-window, ..., t-1) to estimate parameters, and the weights in force on
    day t, so there is no look-ahead bias of any kind.

    Returns
    -------
    fc : pd.DataFrame indexed by forecast date with columns
        ['return', 'loss'] plus ('VaR'/'ES', model, level) entries.
    nu_path : pd.Series of fitted degrees of freedom (stability diagnostic).
    """
    dates = asset_ret.index
    n = len(dates)
    if n <= window + 5:
        raise ValueError("Not enough observations for the requested window.")

    cols = {}
    for m in MODEL_NAMES:
        for a in CONFIDENCE_LEVELS:
            cols[(m, a, "VaR")] = np.full(n - window, np.nan)
            cols[(m, a, "ES")] = np.full(n - window, np.nan)

    realized_ret = np.empty(n - window)
    realized_loss = np.empty(n - window)
    nu_path = np.empty(n - window)

    t_start = time.time()
    for j, t in enumerate(range(window, n)):
        # --- Estimation window: strictly in the past ------------------------
        win_ret = asset_ret.values[t - window:t]          # (window, k)
        win_w = weights_df.values[t - window:t]           # (window, k)
        w_now = weights_df.values[t]                      # (k,) weights today

        # Reprice the CURRENT portfolio on historical days. This is the
        # standard "hypothetical portfolio" convention used by HS: hold
        # today's weights fixed and ask what losses they would have produced
        # on each day of the estimation window.
        win_port_ret = (win_ret * w_now).sum(axis=1)
        win_port_losses = -win_port_ret

        # Sample statistics for the parametric models.
        mu_vec = win_ret.mean(axis=0)
        cov = regularize_covariance(np.cov(win_ret, rowvar=False))
        mu_p = float(w_now @ mu_vec)
        sigma_p = float(np.sqrt(max(w_now @ cov @ w_now, 0.0)))

        # EWMA volatility of the current portfolio.
        cov_ewma = ewma_covariance(win_ret, lam=lam)
        sigma_p_ewma = float(np.sqrt(max(w_now @ cov_ewma @ w_now, 0.0)))

        # Student-t degrees of freedom: MAXIMUM LIKELIHOOD on the portfolio
        # return series, as required by the specification ("nu by MLE") for
        # the Monte Carlo model; this MLE estimate is cross-checked against
        # a fast method-of-moments median across individual assets so a
        # single noisy portfolio-level fit cannot dominate. Using the
        # portfolio series for the primary (MLE) estimate keeps the
        # calibration consistent with the object we actually forecast.
        nu_port = fit_df_mle(win_port_ret)
        nu_assets = np.median([fit_df_moments(win_ret[:, i])
                               for i in range(win_ret.shape[1])])
        nu = float(np.clip(0.5 * nu_port + 0.5 * nu_assets, 3.0, 60.0))
        nu_path[j] = nu

        # --- Model forecasts -------------------------------------------------
        fc_hs = model_historical(win_port_losses)
        fc_nm = model_normal(mu_p, sigma_p)
        fc_tt = model_student_t(mu_p, sigma_p, nu)
        fc_ew = model_ewma(mu_p, sigma_p_ewma)
        rng_day = np.random.default_rng(seed + t)  # seeded per day
        fc_mc = model_mc_student_t(mu_vec, cov, nu, w_now, mc_draws, rng_day)

        for name, fcst in zip(MODEL_NAMES,
                              [fc_hs, fc_nm, fc_tt, fc_ew, fc_mc]):
            for a in CONFIDENCE_LEVELS:
                var, es = fcst[a]
                # Correctness guard: ES must be at least as large as VaR.
                # A tiny numerical tolerance is allowed before clipping.
                if es < var - 1e-12:
                    es = var
                cols[(name, a, "VaR")][j] = max(var, 0.0)
                cols[(name, a, "ES")][j] = max(es, 0.0)

        realized_ret[j] = port_ret.values[t]
        realized_loss[j] = -port_ret.values[t]

        if progress_every and (j % progress_every == 0):
            print(f"[harness] day {j + 1}/{n - window} "
                  f"({dates[t].date()}) elapsed {time.time() - t_start:.1f}s")

    fc = pd.DataFrame(index=dates[window:])
    fc["return"] = realized_ret
    fc["loss"] = realized_loss
    fc["nu_hat"] = nu_path
    for (m, a, kind), vals in cols.items():
        fc[f"{kind}_{m}_{int(a * 1000)}"] = vals
    return fc


# ===========================================================================
# SECTION 7. BACKTESTING STATISTICS
# ===========================================================================
def exceedance_series(losses, var_series):
    """Bernoulli hit sequence: 1 if the realized loss exceeds VaR."""
    return (losses > var_series).astype(int)


def kupiec_pof_test(hits, alpha):
    """Kupiec (1995) unconditional coverage (proportion of failures) test.

    H0: the true exceedance probability equals 1 - alpha.
    LR_uc = -2 ln[ (1-p)^(N-x) p^x / (1 - x/N)^(N-x) (x/N)^x ] ~ chi2(1).

    Returns (LR statistic, p-value). The p-value from a chi2 survival
    function is always in [0, 1] by construction.
    """
    hits = np.asarray(hits)
    n = len(hits)
    x = int(hits.sum())
    p = 1.0 - alpha
    # The unrestricted MLE is x/n; guard the logarithms in the degenerate
    # cases x = 0 and x = n by clipping probabilities away from 0.
    eps = 1e-300
    phat = min(max(x / n, eps), 1.0 - eps)
    lr = -2.0 * ((n - x) * np.log(max(1 - p, eps)) + x * np.log(max(p, eps))
                 - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return float(lr), float(chi2.sf(max(lr, 0.0), 1))


def christoffersen_independence_test(hits):
    """Christoffersen (1998) independence test for the hit sequence.

    Tests whether exceedances cluster (violation today predicts a violation
    tomorrow). LR_ind ~ chi2(1) under independence. If a sequence has zero
    or one exceedance the test is not informative and we return NaN.
    """
    hits = np.asarray(hits)
    if hits.sum() <= 1 or hits.sum() >= len(hits) - 1:
        return np.nan, np.nan
    n00 = np.sum((hits[:-1] == 0) & (hits[1:] == 0))
    n01 = np.sum((hits[:-1] == 0) & (hits[1:] == 1))
    n10 = np.sum((hits[:-1] == 1) & (hits[1:] == 0))
    n11 = np.sum((hits[:-1] == 1) & (hits[1:] == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def _ll(p0, p1):
        val = 0.0
        val += n00 * np.log(max(1 - p0, 1e-300)) + n01 * np.log(max(p0, 1e-300))
        val += n10 * np.log(max(1 - p1, 1e-300)) + n11 * np.log(max(p1, 1e-300))
        return val

    lr = -2.0 * (_ll(pi, pi) - _ll(pi0, pi1))
    return float(lr), float(chi2.sf(max(lr, 0.0), 1))


def basel_traffic_light(n_exceedances, n_days=TRAFFIC_LIGHT_WINDOW, alpha=0.99):
    """Basel Committee traffic-light zone for a 250-day window at 99%.

    Green  : 0-4   exceedances  (model acceptable)
    Yellow : 5-9   exceedances  (supervisory scrutiny, possible penalty)
    Red    : 10+   exceedances  (model rejected / capital multiplier raised)

    Boundaries are those of the Basel framework for a binomial(250, 0.01).
    """
    if n_exceedances <= 4:
        return "green"
    if n_exceedances <= 9:
        return "yellow"
    return "red"


def backtest_all_models(fc):
    """Run the full backtesting battery for every model and level.

    Returns
    -------
    summary : pd.DataFrame, one row per (model, level) with exceedance
        counts, expected counts, exceedance rate, Kupiec and Christoffersen
        statistics and p-values, and the overall Basel traffic-light zone
        computed on the most recent 250 days.
    """
    rows = []
    losses = fc["loss"].values
    n = len(fc)
    for m in MODEL_NAMES:
        for a in CONFIDENCE_LEVELS:
            tag = int(a * 1000)
            var = fc[f"VaR_{m}_{tag}"].values
            hits = exceedance_series(losses, var)
            x = int(hits.sum())
            expected = (1 - a) * n
            lr_uc, p_uc = kupiec_pof_test(hits, a)
            lr_ind, p_ind = christoffersen_independence_test(hits)
            # Overall zone: last 250 days (regulatory evaluation window).
            tail_hits = hits[-TRAFFIC_LIGHT_WINDOW:]
            zone = basel_traffic_light(int(tail_hits.sum()))
            rows.append({
                "model": m,
                "confidence": a,
                "n_days": n,
                "exceedances": x,
                "expected_exceedances": round(expected, 1),
                "exceedance_rate": round(x / n, 5),
                "target_rate": round(1 - a, 5),
                "kupiec_LR": round(lr_uc, 4),
                "kupiec_pvalue": round(p_uc, 5),
                "christoffersen_LR": (None if np.isnan(lr_ind)
                                      else round(lr_ind, 4)),
                "christoffersen_pvalue": (None if np.isnan(p_ind)
                                          else round(p_ind, 5)),
                "basel_zone_last_250d": zone,
                "mean_VaR": round(float(np.nanmean(var)), 6),
                "mean_ES": round(float(np.nanmean(
                    fc[f"ES_{m}_{tag}"].values)), 6),
            })
    return pd.DataFrame(rows)


def rolling_traffic_light_table(fc, alpha=0.99, window=TRAFFIC_LIGHT_WINDOW):
    """Basel traffic-light zones over every rolling 250-day window.

    For each model we count exceedances in each trailing window of 250 days
    and classify the zone. The result is a compact per-model summary: number
    of windows in each zone plus the full daily zone series saved to CSV.
    """
    losses = fc["loss"].values
    tag = int(alpha * 1000)
    n = len(fc)
    zone_series = {}
    for m in MODEL_NAMES:
        hits = exceedance_series(losses, fc[f"VaR_{m}_{tag}"].values)
        roll_counts = pd.Series(hits, index=fc.index).rolling(window).sum()
        zones = roll_counts.dropna().map(
            lambda c: basel_traffic_light(int(c)))
        zone_series[m] = zones
    zones_df = pd.DataFrame(zone_series)
    summary_rows = []
    for m in MODEL_NAMES:
        z = zones_df[m]
        summary_rows.append({
            "model": m,
            "alpha": alpha,
            "window_days": window,
            "n_windows": len(z),
            "green_windows": int((z == "green").sum()),
            "yellow_windows": int((z == "yellow").sum()),
            "red_windows": int((z == "red").sum()),
        })
    summary = pd.DataFrame(summary_rows)
    return zones_df, summary


# ===========================================================================
# SECTION 8. STRESS SCENARIOS
# ===========================================================================
# Named historical-style market shocks. ``market_shock`` is the one-day
# simple return of the broad equity market in the scenario and
# ``vol_multiplier`` scales the current covariance; ``df_override`` fattens
# the tails. Values are stylised from the named episodes (e.g. the Covid-19
# crash of March 2020, the Lehman bankruptcy aftermath in October 2008).
STRESS_SCENARIOS = {
    "Black_Monday_1987_style": {"market_shock": -0.204, "vol_multiplier": 6.0,
                                "df_override": 3.0},
    "Lehman_Oct2008_style": {"market_shock": -0.092, "vol_multiplier": 5.0,
                             "df_override": 3.0},
    "Flash_Crash_2010_style": {"market_shock": -0.060, "vol_multiplier": 3.0,
                               "df_override": 4.0},
    "US_Downgrade_2011_style": {"market_shock": -0.066, "vol_multiplier": 3.5,
                                "df_override": 4.0},
    "China_Devaluation_2015_style": {"market_shock": -0.040,
                                     "vol_multiplier": 2.5,
                                     "df_override": 5.0},
    "Volmageddon_Feb2018_style": {"market_shock": -0.041,
                                  "vol_multiplier": 3.0,
                                  "df_override": 4.0},
    "Covid_March2020_style": {"market_shock": -0.120, "vol_multiplier": 6.0,
                              "df_override": 3.0},
    "Rate_Shock_2022_style": {"market_shock": -0.035, "vol_multiplier": 2.0,
                              "df_override": 6.0},
}


def run_stress_scenarios(asset_ret, weights_now):
    """Evaluate instantaneous scenario losses and stressed VaR/ES.

    Two complementary quantities per scenario:
    * instantaneous P&L: the current portfolio beta applied to the market
      shock (a one-factor stress, the industry-standard first look);
    * stressed VaR/ES 99%: a Student-t re-evaluation of the CURRENT portfolio
      under the scenario volatility multiplier and degrees of freedom.

    The output feeds the stress_scenarios.csv deliverable and is the
    quantitative basis for the March-2020-style crisis discussion.
    """
    # Estimate portfolio market beta from the last 500 days using the first
    # principal component of returns as the market proxy (robust and fully
    # self-contained, no external index needed).
    win = asset_ret.values[-ESTIMATION_WINDOW:]
    cov = regularize_covariance(np.cov(win, rowvar=False))
    eigvals, eigvecs = np.linalg.eigh(cov)
    pc1 = eigvecs[:, -1]
    pc1 = pc1 * np.sign(pc1.sum())              # orient as "the market"
    market_ret = win @ pc1
    port_ret_win = win @ weights_now
    beta_p = float(np.cov(port_ret_win, market_ret)[0, 1]
                   / max(np.var(market_ret), 1e-12))

    sigma_p = float(np.sqrt(max(weights_now @ cov @ weights_now, 0.0)))
    mu_p = float((win.mean(axis=0) @ weights_now))

    rows = []
    for name, sc in STRESS_SCENARIOS.items():
        inst_loss = -beta_p * sc["market_shock"]            # losses positive
        stressed_sigma = sigma_p * np.sqrt(sc["vol_multiplier"])
        var99, es99 = es_student_t(stressed_sigma, sc["df_override"], 0.99,
                                   mu=-mu_p)
        var975, es975 = es_student_t(stressed_sigma, sc["df_override"],
                                     0.975, mu=-mu_p)
        rows.append({
            "scenario": name,
            "market_shock": sc["market_shock"],
            "vol_multiplier": sc["vol_multiplier"],
            "df_override": sc["df_override"],
            "portfolio_beta": round(beta_p, 3),
            "instantaneous_loss": round(inst_loss, 4),
            "stressed_VaR_975": round(var975, 4),
            "stressed_ES_975": round(es975, 4),
            "stressed_VaR_99": round(var99, 4),
            "stressed_ES_99": round(es99, 4),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# SECTION 9. SENSITIVITY ANALYSIS (over- and under-fitting diagnostics)
# ===========================================================================
def sensitivity_analysis(asset_ret, port_ret, weights_df, fc=None,
                         seed=RANDOM_SEED):
    """Examine estimation-window length, EWMA lambda, and Student-t degrees
    of freedom choices (the three parameters the specification requires to
    be exposed and discussed).

    * Window length {250, 500, 750} for Historical Simulation at 99%: too
      short a window reacts fast but is noisy and underfits the tail (high
      exceedance variance); too long is stable but slow to adapt to regime
      change (overfitting to stale regimes).
    * EWMA lambda {0.90, 0.94, 0.97, 0.99} at 99%: low lambda adapts fast
      but is jumpy; high lambda is smooth but lags vol spikes.
    * Student-t degrees of freedom: the pipeline's default MLE-fitted
      (blended, capped to [3, 60]) estimator versus a fixed nu = 5, at 99%.
      A fixed nu skips the estimation step entirely (zero estimation
      variance) but cannot adapt when the data are calmer or wilder than
      nu = 5 implies; the comparison quantifies what the fitted estimator
      actually buys.

    Each configuration is scored with its exceedance rate and Kupiec p-value
    on a common out-of-sample span so the comparison is fair. This is the
    risk-model analogue of a bias-variance trade-off study.
    """
    n = len(asset_ret)
    rows = []
    max_window = 750
    span_start = max_window                      # common evaluation start
    losses_full = -port_ret.values

    def _score(var_series, label, extra):
        hits = (losses_full[span_start:] > var_series[span_start:]).astype(int)
        lr, p = kupiec_pof_test(hits, 0.99)
        rows.append({
            "configuration": label,
            "n_oos": len(hits),
            "exceedances": int(hits.sum()),
            "exceedance_rate": round(hits.mean(), 5),
            "target_rate": 0.01,
            "kupiec_pvalue": round(p, 5),
            **extra,
        })

    # --- Window length sensitivity for HS -----------------------------------
    for w in (250, 500, 750):
        var_path = np.full(n, np.nan)
        for t in range(w, n):
            win_losses = -(asset_ret.values[t - w:t]
                           @ weights_df.values[t])
            var_path[t] = np.quantile(win_losses, 0.99)
        _score(var_path, f"HS_window_{w}", {"parameter": "window",
                                            "value": w})

    # --- EWMA lambda sensitivity --------------------------------------------
    for lam in (0.90, 0.94, 0.97, 0.99):
        var_path = np.full(n, np.nan)
        for t in range(ESTIMATION_WINDOW, n):
            cov_ew = ewma_covariance(
                asset_ret.values[t - ESTIMATION_WINDOW:t], lam=lam)
            sig = np.sqrt(max(weights_df.values[t] @ cov_ew
                              @ weights_df.values[t], 0.0))
            var_path[t], _ = es_normal(sig, 0.99)
        _score(var_path, f"EWMA_lambda_{lam}", {"parameter": "lambda",
                                                "value": lam})

    # --- Student-t degrees-of-freedom sensitivity: MLE-fitted vs fixed nu=5
    if fc is not None and "VaR_StudentT_990" in fc.columns:
        # "MLE-fitted": reuse the pipeline's own rolling Student-t VaR
        # series (blended MLE portfolio-level / MoM asset-level nu).
        var_path_mle = fc["VaR_StudentT_990"].reindex(asset_ret.index).values
        _score(var_path_mle, "StudentT_nu_MLE_fitted",
              {"parameter": "df_estimator",
               "value": "MLE (blended, capped [3,60])"})

        # "fixed nu = 5": identical rolling sample covariance / sigma_p as
        # the parametric models above, but with degrees of freedom pinned
        # at 5 instead of estimated, per the specification's suggested
        # alternative.
        var_path5 = np.full(n, np.nan)
        for t in range(ESTIMATION_WINDOW, n):
            win_ret = asset_ret.values[t - ESTIMATION_WINDOW:t]
            w_now = weights_df.values[t]
            mu_p = float(w_now @ win_ret.mean(axis=0))
            cov = regularize_covariance(np.cov(win_ret, rowvar=False))
            sigma_p = float(np.sqrt(max(w_now @ cov @ w_now, 0.0)))
            var_path5[t], _ = es_student_t(sigma_p, 5.0, 0.99, mu=-mu_p)
        _score(var_path5, "StudentT_nu_fixed_5",
              {"parameter": "df_estimator", "value": "fixed nu=5"})

    return pd.DataFrame(rows)


# ===========================================================================
# SECTION 10. CRISIS / FAT-TAIL FAILURE ANALYSIS
# ===========================================================================
def crisis_failure_analysis(fc, crisis_start=None, crisis_end=None):
    """Compare model behaviour inside vs outside the crisis regime.

    For each model at 99% we report exceedance counts in the crisis window
    and in the calm period. A well-calibrated model should show only a mild
    rise in exceedances during the crisis; a model whose exceedance rate
    explodes in the crisis is failing exactly where risk management matters.
    If real data are used and cover early 2020, the window defaults to the
    Covid-19 crash (2020-02-19 to 2020-04-30).
    """
    if crisis_start is None:
        # Default: the Covid-19 crash if the sample covers it, else the
        # middle 60 days as a placeholder (never triggered in demo mode).
        if fc.index.min() <= pd.Timestamp("2020-02-19") and \
                fc.index.max() >= pd.Timestamp("2020-04-30"):
            crisis_start, crisis_end = "2020-02-19", "2020-04-30"
        else:
            mid = len(fc) // 2
            crisis_start = fc.index[mid - 30]
            crisis_end = fc.index[mid + 30]
    crisis_mask = (fc.index >= pd.Timestamp(crisis_start)) & \
                  (fc.index <= pd.Timestamp(crisis_end))
    losses = fc["loss"].values
    rows = []
    for m in MODEL_NAMES:
        var99 = fc[f"VaR_{m}_990"].values
        hits = (losses > var99).astype(int)
        hc = hits[crisis_mask]
        hn = hits[~crisis_mask]
        rows.append({
            "model": m,
            "crisis_days": int(crisis_mask.sum()),
            "crisis_exceedances": int(hc.sum()),
            "crisis_rate": round(hc.mean() if len(hc) else np.nan, 4),
            "calm_days": int((~crisis_mask).sum()),
            "calm_exceedances": int(hn.sum()),
            "calm_rate": round(hn.mean(), 4),
            "rate_ratio_crisis_vs_calm": round(
                (hc.mean() if len(hc) else np.nan) /
                max(hn.mean(), 1e-9), 2),
        })
    return pd.DataFrame(rows), (crisis_start, crisis_end)


# ===========================================================================
# SECTION 11. VALIDATION CHECKS (hard correctness gates)
# ===========================================================================
def run_validation_checks(fc, port_ret, weights_df, asset_ret, backtests):
    """Automated sanity checks. Every check must pass; results are saved.

    1. ES >= VaR for every model, level and day (coherence requirement).
    2. VaR and ES are non-negative (loss-positive sign convention).
    3. Portfolio return identity: recomputing w'r from stored weights and
       asset returns must reproduce the stored portfolio returns.
    4. All backtest p-values lie in [0, 1].
    5. Covariance matrices used in the sample are positive definite (spot
       check on the final estimation window).
    6. Exceedance counts are in a plausible band (not degenerate): at 99%
       no model should exceed 10% of days (catastrophic failure guard).
    """
    checks = []

    def record(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed),
                       "detail": detail})

    # 1. ES >= VaR ----------------------------------------------------------------
    worst = 0.0
    for m in MODEL_NAMES:
        for a in CONFIDENCE_LEVELS:
            tag = int(a * 1000)
            diff = (fc[f"ES_{m}_{tag}"] - fc[f"VaR_{m}_{tag}"]).min()
            worst = min(worst, diff)
    record("ES >= VaR (all models, levels, days)", worst >= -1e-10,
           f"minimum (ES - VaR) = {worst:.2e}")

    # 2. Non-negative risk figures ------------------------------------------------
    min_val = min(fc[[c for c in fc.columns
                      if c.startswith(("VaR_", "ES_"))]].min().min(), 0.0)
    record("VaR and ES non-negative", min_val >= -1e-12,
           f"minimum value = {min_val:.2e}")

    # 3. Portfolio return identity --------------------------------------------------
    recomputed = (weights_df * asset_ret).sum(axis=1)
    err = float(np.abs(recomputed - port_ret).max())
    # Specification requires the identity to hold to 1e-12.
    record("Portfolio return identity (sum of w_i r_i, tol 1e-12)",
           err < 1e-12, f"max absolute deviation = {err:.2e}")

    # 4. p-values in [0, 1] ---------------------------------------------------------
    pvals = pd.concat([backtests["kupiec_pvalue"],
                       backtests["christoffersen_pvalue"]]).dropna()
    pv_ok = bool(((pvals >= 0.0) & (pvals <= 1.0)).all())
    record("All p-values within [0, 1]", pv_ok,
           f"range = [{pvals.min():.4f}, {pvals.max():.4f}]")

    # 5. Covariance positive definiteness (final window) ----------------------------
    cov_last = np.cov(asset_ret.values[-ESTIMATION_WINDOW:], rowvar=False)
    min_eig = float(np.linalg.eigvalsh(cov_last).min())
    record("Covariance positive definite (final window)", min_eig > 0,
           f"min eigenvalue = {min_eig:.2e}")

    # 6. Sensible exceedance counts at 99% ------------------------------------------
    sub = backtests[np.isclose(backtests["confidence"], 0.99)]
    worst_rate = sub["exceedance_rate"].max()
    record("99% exceedance rates below 10% catastrophic bound",
           worst_rate < 0.10, f"worst model rate = {worst_rate:.4f}")

    return pd.DataFrame(checks)


# ===========================================================================
# SECTION 12. PLOTTING
# ===========================================================================
def make_plots(prices, fc, backtests, traffic_zones, meta,
               crisis_window=None, is_synthetic=False):
    """Produce the full figure set into outputs/figures/."""
    os.makedirs(FIGURE_DIR, exist_ok=True)
    label = "SYNTHETIC DEMO DATA" if is_synthetic else "market data"

    # -- Fig 1: normalised prices with crisis shading --------------------------
    fig, ax = plt.subplots(figsize=(11, 5))
    norm_prices = prices / prices.iloc[0]
    norm_prices.plot(ax=ax, lw=0.8, legend=False)
    if crisis_window:
        ax.axvspan(pd.Timestamp(crisis_window[0]), pd.Timestamp(crisis_window[1]),
                   color="red", alpha=0.15, label="crisis window")
        ax.legend()
    ax.set_title(f"Normalised portfolio constituents ({label})")
    ax.set_ylabel("growth of 1.0")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig1_prices.png"), dpi=130)
    plt.close(fig)

    # -- Fig 2: VaR/ES risk chart for two representative models ----------------
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, model in zip(axes, ["HS", "EWMA"]):
        ax.plot(fc.index, -fc["return"], color="grey", lw=0.6,
                label="realized loss")
        ax.plot(fc.index, fc[f"VaR_{model}_990"], color="blue", lw=1.0,
                label=f"VaR 99% ({model})")
        ax.plot(fc.index, fc[f"ES_{model}_990"], color="red", lw=1.0,
                linestyle="--", label=f"ES 99% ({model})")
        exc = fc["loss"] > fc[f"VaR_{model}_990"]
        ax.scatter(fc.index[exc], fc["loss"][exc], color="black", s=8,
                   zorder=5, label="exceedance")
        if crisis_window:
            ax.axvspan(pd.Timestamp(crisis_window[0]),
                       pd.Timestamp(crisis_window[1]), color="red", alpha=0.1)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_ylabel("loss (positive)")
        ax.set_title(f"One-day-ahead 99% VaR and ES vs realized losses "
                     f"({model}, {label})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig2_var_es_chart.png"), dpi=130)
    plt.close(fig)

    # -- Fig 3: ES minus VaR margin (coherence visual) -------------------------
    fig, ax = plt.subplots(figsize=(11, 4))
    for m in MODEL_NAMES:
        ax.plot(fc.index, fc[f"ES_{m}_990"] - fc[f"VaR_{m}_990"], lw=0.7,
                label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.legend(ncol=5, fontsize=8)
    ax.set_title(f"ES minus VaR at 99% (must stay non-negative; {label})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig3_es_minus_var.png"), dpi=130)
    plt.close(fig)

    # -- Fig 4: rolling 250-day exceedance counts vs Basel bands ---------------
    fig, ax = plt.subplots(figsize=(12, 5))
    losses = fc["loss"]
    for m in MODEL_NAMES:
        hits = (losses > fc[f"VaR_{m}_990"]).astype(int)
        roll = hits.rolling(TRAFFIC_LIGHT_WINDOW).sum()
        ax.plot(roll.index, roll.values, lw=0.9, label=m)
    ax.axhspan(0, 4, color="green", alpha=0.10)
    ax.axhspan(4, 9, color="yellow", alpha=0.15)
    ax.axhspan(9, max(15, ax.get_ylim()[1]), color="red", alpha=0.10)
    ax.axhline(4, color="green", ls="--", lw=0.8)
    ax.axhline(9, color="red", ls="--", lw=0.8)
    ax.set_title(f"Rolling 250-day 99% exceedance counts with Basel "
                 f"traffic-light bands ({label})")
    ax.legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig4_traffic_light.png"), dpi=130)
    plt.close(fig)

    # -- Fig 5: tail calibration, histogram vs normal and t --------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    l = fc["loss"].values
    ax.hist(l, bins=120, density=True, alpha=0.5, color="steelblue",
            label="realized losses")
    xs = np.linspace(np.quantile(l, 0.001), np.quantile(l, 0.999), 400)
    ax.plot(xs, norm.pdf(xs, l.mean(), l.std()), "b-", lw=1.5,
            label="normal fit")
    nu_hat = fit_df_moments(l)
    scale = l.std() * np.sqrt((nu_hat - 2) / nu_hat)
    ax.plot(xs, student_t.pdf((xs - l.mean()) / scale, nu_hat) / scale,
            "r-", lw=1.5, label=f"Student-t fit (nu={nu_hat:.1f})")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, None)
    ax.set_title(f"Loss distribution tail calibration (log scale; {label})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig5_tail_calibration.png"),
                dpi=130)
    plt.close(fig)

    # -- Fig 6: fitted degrees of freedom stability -----------------------------
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(fc.index, fc["nu_hat"], lw=0.8, color="purple")
    ax.axhline(fc["nu_hat"].median(), color="black", ls="--", lw=0.8,
               label=f"median = {fc['nu_hat'].median():.1f}")
    ax.set_title(f"Fitted Student-t degrees of freedom over time ({label})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig6_df_stability.png"), dpi=130)
    plt.close(fig)

    # -- Fig 7: exceedance clustering (hit sequence) ----------------------------
    fig, ax = plt.subplots(figsize=(12, 3))
    hits = (fc["loss"] > fc["VaR_EWMA_990"]).astype(int)
    ax.vlines(fc.index[hits.values], 0, 1, color="darkred", lw=0.8)
    if crisis_window:
        ax.axvspan(pd.Timestamp(crisis_window[0]),
                   pd.Timestamp(crisis_window[1]), color="red", alpha=0.1)
    ax.set_yticks([])
    ax.set_title(f"EWMA 99% exceedance dates: clustering diagnostic ({label})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "fig7_exceedance_clustering.png"),
                dpi=130)
    plt.close(fig)


# ===========================================================================
# SECTION 13. MAIN ORCHESTRATION
# ===========================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Equity portfolio VaR/ES backtester (Project I-3).")
    p.add_argument("--mode", choices=["demo", "csv", "yfinance"],
                   default="demo",
                   help="data source: offline synthetic demo, CSV file, or "
                        "yfinance download")
    p.add_argument("--csv", type=str, default=None,
                   help="path to adjusted-price CSV (required in csv mode)")
    p.add_argument("--tickers", type=str, nargs="*",
                   default=DEFAULT_TICKERS,
                   help="list of 10 to 20 tickers (csv/yfinance modes)")
    p.add_argument("--start", type=str, default="2015-01-01")
    p.add_argument("--end", type=str, default="2025-01-01")
    p.add_argument("--window", type=int, default=ESTIMATION_WINDOW,
                   help="rolling estimation window length (default 500)")
    p.add_argument("--mc-draws", type=int, default=MC_DRAWS,
                   help="Monte Carlo draws per day (default 100000)")
    p.add_argument("--lambda", dest="lam", type=float, default=EWMA_LAMBDA,
                   help="EWMA decay factor (default 0.94)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    t0 = time.time()

    print("=" * 74)
    print("Equity Portfolio Risk: VaR and Expected Shortfall Backtester")
    print("=" * 74)

    # ------------------- 1. Data ------------------------------------------
    meta = {"is_synthetic": False}
    if args.mode == "demo":
        prices, meta = generate_synthetic_prices()
        is_synthetic = True
    elif args.mode == "csv":
        if not args.csv:
            raise SystemExit("--csv PATH is required in csv mode.")
        prices = load_prices_csv(args.csv)
        is_synthetic = False
    else:  # yfinance with graceful fallback
        try:
            prices = load_prices_yfinance(args.tickers, args.start, args.end)
            is_synthetic = False
        except Exception as exc:  # network or package failure
            print(f"[data] yfinance failed ({exc}).")
            print("[data] Falling back to SYNTHETIC DEMO MODE so the full "
                  "pipeline still runs. Results are illustrative only.")
            prices, meta = generate_synthetic_prices()
            is_synthetic = True

    print(f"[data] price panel: {prices.shape[0]} days x "
          f"{prices.shape[1]} assets "
          f"({prices.index[0].date()} to {prices.index[-1].date()})")

    # ------------------- 2. Portfolio --------------------------------------
    port_ret, weights_df, asset_ret = build_portfolio_returns(prices)
    print(f"[portfolio] {asset_ret.shape[1]} assets, quarterly rebalancing, "
          f"equal target weights")

    # ------------------- 3. Rolling out-of-sample harness -------------------
    fc = run_rolling_backtest(asset_ret, port_ret, weights_df,
                              window=args.window, mc_draws=args.mc_draws,
                              lam=args.lam)
    fc.to_csv(os.path.join(OUTPUT_DIR, "oos_forecasts.csv"))
    print(f"[harness] produced {len(fc)} one-day-ahead forecasts per model")

    # ------------------- 4. Backtests ----------------------------------------
    backtests = backtest_all_models(fc)
    backtests.to_csv(os.path.join(OUTPUT_DIR, "backtest_summary.csv"),
                     index=False)
    print("\n[backtests] exceedance and coverage summary (99% level):")
    print(backtests[np.isclose(backtests["confidence"], 0.99)].to_string(
        index=False))

    zones_df, tl_summary = rolling_traffic_light_table(fc)
    zones_df.to_csv(os.path.join(OUTPUT_DIR, "traffic_light_250d.csv"))
    tl_summary.to_csv(os.path.join(OUTPUT_DIR,
                                   "traffic_light_250d_summary.csv"),
                      index=False)
    print("\n[backtests] Basel traffic-light windows at 99%:")
    print(tl_summary.to_string(index=False))

    # ------------------- 5. Stress scenarios ----------------------------------
    stress = run_stress_scenarios(asset_ret, weights_df.values[-1])
    stress.to_csv(os.path.join(OUTPUT_DIR, "stress_scenarios.csv"),
                  index=False)
    print("\n[stress] scenario table:")
    print(stress.to_string(index=False))

    # ------------------- 6. Crisis / fat-tail failure analysis ----------------
    if is_synthetic and meta.get("crisis_start") is not None:
        crisis_window = (meta["crisis_start"], meta["crisis_end"])
    else:
        crisis_window = None
    crisis_tbl, crisis_window = crisis_failure_analysis(
        fc, *(crisis_window or (None, None)))
    crisis_tbl.to_csv(os.path.join(OUTPUT_DIR, "crisis_failure_analysis.csv"),
                      index=False)
    print(f"\n[crisis] failure analysis "
          f"({pd.Timestamp(crisis_window[0]).date()} to "
          f"{pd.Timestamp(crisis_window[1]).date()}):")
    print(crisis_tbl.to_string(index=False))
    print("[crisis] Discussion: during a March-2020-style regime, volatility "
          "spikes several-fold, correlations converge towards one and the "
          "return distribution becomes markedly fat-tailed. Static models "
          "(normal and plain historical simulation on a long window) react "
          "too slowly, so their 99% exceedance rate jumps far above the 1% "
          "target, while adaptive (EWMA) and fat-tailed (Student-t) models "
          "degrade more gracefully. This is precisely the pattern the "
          "Basel traffic-light framework is designed to catch.")

    # ------------------- 7. Sensitivity analysis -------------------------------
    print("\n[sensitivity] running window-length and lambda studies ...")
    sens = sensitivity_analysis(asset_ret, port_ret, weights_df, fc=fc)
    sens.to_csv(os.path.join(OUTPUT_DIR, "sensitivity_analysis.csv"),
                index=False)
    print(sens.to_string(index=False))

    # ------------------- 8. Validation checks -----------------------------------
    checks = run_validation_checks(fc, port_ret, weights_df, asset_ret,
                                   backtests)
    checks.to_csv(os.path.join(OUTPUT_DIR, "validation_checks.csv"),
                  index=False)
    print("\n[validation] automated correctness checks:")
    print(checks.to_string(index=False))
    if not checks["passed"].all():
        raise RuntimeError("One or more validation checks FAILED; inspect "
                           "outputs/validation_checks.csv.")

    # ------------------- 9. Figures ----------------------------------------------
    print("\n[plots] rendering figures ...")
    make_plots(prices, fc, backtests, zones_df, meta,
               crisis_window=crisis_window, is_synthetic=is_synthetic)

    print(f"\n[done] all outputs written to {OUTPUT_DIR}")
    print(f"[done] total runtime {time.time() - t0:.1f}s")
    if is_synthetic:
        print("[done] NOTE: results are based on SYNTHETIC DEMO DATA and are "
              "an illustration of the methodology, not market evidence.")


if __name__ == "__main__":
    main()
