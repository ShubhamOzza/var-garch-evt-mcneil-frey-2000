# Equity Portfolio Risk: VaR and Expected Shortfall (Project I-3)

A complete, reproducible pipeline for one-day-ahead Value at Risk (VaR) and
Expected Shortfall (ES) estimation and regulatory-style backtesting of a
quarterly rebalanced equity portfolio.

## Quick start

```bash
pip install -r requirements.txt

# Offline synthetic demonstration (no internet needed, ~3 minutes):
python Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py --mode demo

# Real data from Yahoo Finance (2015 to 2025 by default):
python Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py --mode yfinance

# Your own adjusted-price CSV:
python Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py \
    --mode csv --csv my_prices.csv
```

Useful flags: `--window 500` (estimation window), `--mc-draws 100000`
(Monte Carlo draws per day; reduce to 10000 for a fast smoke test),
`--lambda 0.94` (EWMA decay), `--tickers ...`, `--start`, `--end`.

If the yfinance download fails (no network, package missing), the script
automatically falls back to the clearly labelled synthetic demo mode so the
full pipeline still runs end to end.

## File map

| File | Purpose |
|---|---|
| `Equity_Portfolio_VaR_Expected_Shortfall_Backtester.py` | Main engine: data ingestion (demo/CSV/yfinance), quarterly rebalanced portfolio, rolling 500-day out-of-sample harness, 5 models (Historical Simulation, Normal, Student-t, EWMA 0.94, Monte Carlo multivariate t with 100k draws), VaR/ES at 95%, 97.5%, 99%, Kupiec and Christoffersen tests, Basel traffic light over 250-day windows, 8 stress scenarios, sensitivity analysis, automated validation checks, 7 figures, summary CSVs. |
| `Word_Document_Content.md` | Academic report content: abstract, methodology, application, interpretation, validation, limitations, conclusion. |
| `LinkedIn_Project_Portfolio_Entry.md` | Portfolio-ready title, description, skills list, media recommendations. |
| `Plain_English_Project_Notes.md` | Non-technical explanation and interview-ready talking points. |
| `README.md` | This file. |
| `requirements.txt` | Python dependencies. |
| `outputs/oos_forecasts.csv` | Daily out-of-sample VaR/ES per model and level, realized returns/losses, fitted degrees of freedom. |
| `outputs/backtest_summary.csv` | Exceedance counts, rates, Kupiec and Christoffersen statistics and p-values, Basel zone, mean VaR/ES per model and level. |
| `outputs/traffic_light_250d.csv` | Daily Basel zone per model over rolling 250-day windows. |
| `outputs/traffic_light_250d_summary.csv` | Count of green/yellow/red windows per model. |
| `outputs/stress_scenarios.csv` | Instantaneous loss and stressed 97.5%/99% VaR and ES for 8 scenarios. |
| `outputs/crisis_failure_analysis.csv` | Crisis vs calm exceedance rates per model (fat-tail regime failure). |
| `outputs/sensitivity_analysis.csv` | Window-length (250/500/750), EWMA lambda (0.90 to 0.99), and Student-t degrees-of-freedom (MLE-fitted vs fixed nu=5) sensitivity. |
| `outputs/validation_checks.csv` | Automated correctness gates; all must pass. |
| `outputs/figures/fig1` to `fig7` | Prices, VaR/ES risk charts, ES minus VaR margin, traffic light, tail calibration, degrees-of-freedom stability, exceedance clustering. |
| `outputs/demo_run_log.txt` | Console log of the full synthetic demo run. |

## CSV input schema (for `--mode csv`)

One date column plus 10 to 20 numeric adjusted-price columns:

```
date,AAPL,MSFT,GOOGL,...
2015-01-02,27.85,42.14,26.32,...
2015-01-05,27.01,41.74,26.11,...
```

The date column may be named `date`, `Date`, or simply be the first column.
Missing values are forward-filled; non-trading days should be absent.

## Methodology notes

* **Sign convention:** losses are positive; VaR and ES are positive loss
  magnitudes, and ES >= VaR is enforced and verified on every day.
* **Out-of-sample integrity:** each forecast uses only the trailing 500
  trading days; Historical Simulation reprices the current weights on the
  window (hypothetical portfolio convention).
* **Portfolio rule:** equal target weights, rebalanced on the first trading
  day of each quarter, buy-and-hold drift between rebalances. The return
  identity (portfolio return equals the weight-times-return sum) is checked
  to machine precision.
* **Degrees of freedom:** maximum likelihood on the portfolio return series
  (the specification's required estimator for the Monte Carlo model),
  blended with a fast method-of-moments cross-check across individual
  assets, clipped to [3, 60], tracked as a stability diagnostic. A
  sensitivity comparison against a fixed nu = 5 is reported separately.
* **Validation gates:** ES >= VaR, non-negative risk figures, portfolio
  return identity, p-values in [0, 1], positive-definite covariance,
  non-degenerate exceedance rates. The script raises an error if any fail.

## Important disclaimer

The `--mode demo` outputs are generated from a **synthetic** data process
with known properties. They are included so the full pipeline can be run and
verified offline, and they must never be cited as evidence about real
markets. Use `--mode csv` or `--mode yfinance` for real-data analysis.
