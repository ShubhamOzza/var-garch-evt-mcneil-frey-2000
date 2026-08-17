# LinkedIn Project Portfolio Entry

## Title
Equity Portfolio Risk Engine: VaR and Expected Shortfall Backtester (5 Models, Basel Traffic Light, 2,000+ Out-of-Sample Days)

## Description

How much can a portfolio lose tomorrow, and how bad does it get when things go wrong? I built a complete, production-style market risk measurement and validation pipeline in Python to answer exactly that.

**What I built:**
- A rolling, genuinely out-of-sample backtesting engine: every forecast uses only the prior 500 trading days, producing one-day-ahead VaR and Expected Shortfall at 95%, 97.5%, and 99% for a quarterly rebalanced 12-stock equity portfolio over roughly 2,000 forecast days.
- Five competing risk models: Historical Simulation, parametric Normal, parametric Student-t, EWMA covariance (RiskMetrics, lambda = 0.94), and a Monte Carlo multivariate Student-t engine running 100,000 seeded draws per day.
- A full regulatory-grade validation layer: exceedance counts, Kupiec unconditional coverage tests, Christoffersen independence tests, and the Basel traffic-light framework over rolling 250-day windows.
- Eight historical-style stress scenarios (1987, 2008, 2010, 2011, 2015, 2018, Covid March 2020, 2022) plus a dedicated crisis-regime failure analysis quantifying how each model degrades when volatility spikes and correlations converge.
- Fit diagnostics that mirror over- and under-fitting analysis in machine learning: estimation-window sensitivity, EWMA lambda sensitivity, fitted degrees-of-freedom stability, and tail calibration.
- Automated correctness gates: the pipeline refuses to report success unless ES >= VaR everywhere, covariance matrices are positive definite, p-values are valid, and the portfolio accounting identity holds to machine precision.

**Key takeaway:** the normal model understated 99% tail risk by nearly half, and every model priced off a slow-moving 500-day covariance estimate, including the fat-tailed Student-t and Monte Carlo specifications, produced clustered breaches during the crisis regime. Only the volatility-adaptive EWMA model avoided that clustering, showing that reacting fast to a vol spike matters more than assuming fatter tails. The work ships with a fully labelled synthetic demo mode for offline reproducibility and a one-switch path to real market data via CSV or yfinance.

Clean, heavily commented, reproducible code. Every figure and table regenerates with a single command.

## Skills (comma-separated)

Value at Risk, Expected Shortfall, Market Risk Management, Backtesting, Kupiec Test, Christoffersen Test, Basel Traffic Light Framework, EWMA Covariance, RiskMetrics, Monte Carlo Simulation, Multivariate Student-t, Historical Simulation, Stress Testing, Tail Risk, Python, NumPy, pandas, SciPy, Matplotlib, yfinance, Time Series Analysis, Portfolio Construction, Risk Model Validation, Quantitative Finance, Regulatory Capital

## Media Recommendations

1. **Hero image:** the VaR/ES risk chart (outputs/figures/fig2_var_es_chart.png) showing 99% VaR and ES bands against realized losses with exceedances marked and the crisis window shaded. It tells the whole story in one glance.
2. **Second image:** the rolling Basel traffic-light chart (fig4_traffic_light.png) with green, yellow, and red bands. Instantly recognizable to anyone in risk.
3. **Third image or carousel slide:** the tail calibration plot (fig5_tail_calibration.png, log scale) contrasting the normal and Student-t fits.
4. **Optional carousel:** add fig6 (degrees-of-freedom stability) and fig7 (exceedance clustering) with one-line captions each.
5. **Attach or link:** the backtest_summary.csv table as a document post, and the repository or script itself for technical reviewers.
