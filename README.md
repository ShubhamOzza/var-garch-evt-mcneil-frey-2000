# GARCH + EVT Value-at-Risk: replicating McNeil & Frey (2000)

A replication of Alexander McNeil and Rüdiger Frey, *Estimation of Tail-Related Risk Measures for Heteroscedastic Financial Time Series: An Extreme Value Approach* (Journal of Empirical Finance, 2000). Their method forecasts tomorrow's Value-at-Risk in two steps:
1. An AR(1)-GARCH(1,1) model filters out changing volatility.
2. A generalised Pareto distribution is fitted to the tail of what's left.

The notebook re-runs the paper's daily backtest and then extends it to 2026: [`McNeil_Frey_2000_Replication.ipynb`](McNeil_Frey_2000_Replication.ipynb).

## What was replicated

The backtest in the paper's Table 2 compares four methods at the 95%, 99% and 99.5% levels:
- conditional EVT (the paper's method),
- conditional normal,
- conditional t,
- unconditional EVT.

Each is refitted every day on the previous 1,000 losses. Two of the paper's five series have free data for the same dates: the S&P 500 (Jan 1960 – Jun 1993) and the dollar-sterling rate (Jan 1980 – May 1996).

| Check | Result |
|---|---|
| Test-set lengths | 7,427 vs the paper's 7,414 (S&P 500); 3,282 vs 3,274 ($/£, once US holidays are filled as the paper's data evidently did) |
| Accept/reject verdict at 5% | same as the paper in 23 of 24 cells; the exception is 49 vs 50 violations, right on the 5% line |
| Violation counts | all 24 within 2 binomial standard deviations of the paper's, 19 within 1 |
| Main finding | conditional EVT never rejected; conditional normal rejected at 99% and 99.5% on both series |

One small pattern is reported, not adjusted: on the S&P 500 the conditional normal and t models give slightly fewer violations than the paper's. Re-running every daily fit from a cold start changed nothing.

![October 1987](figures/crash_1987.png)

## Beyond the paper

- **Independence test (Christoffersen 1998).** The unconditional EVT method's violations cluster (p < 0.01 on both series); the conditional methods' don't.
- **Out of sample, Jul 1993 – Sep 2026 (S&P 500) and Jun 1996 – Sep 2026 ($/£).** Conditional EVT remains the only method that passes at every level on the S&P 500, though only just at 99.5% (p = 0.052). Conditional normal fails at 99% and 99.5% on both series.

![Rolling violation rates](figures/extension_rates.png)

## Data

- S&P 500 daily closes, Yahoo Finance (`^GSPC`), 1960–2026, cached in `data/sp500_daily.csv`
- US dollars per pound, FRED series DEXUSUK, cached in `data/dexusuk.csv`
- The daily backtest output (about 26,000 days, four models each) is cached in `data/backtest_*.csv`. Delete these files to refit from scratch, which takes about 25 minutes.

The paper's DAX, BMW and gold series aren't included: no free daily data covers its dates.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook McNeil_Frey_2000_Replication.ipynb
```

## References

- McNeil, A. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance*, 7(3–4), 271–300.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
