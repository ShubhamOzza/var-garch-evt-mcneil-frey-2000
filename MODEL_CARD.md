# Model card: GARCH plus extreme value VaR and expected shortfall

This card describes the forecasting method in this repository, what it was tested on, and where it should not be trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

A one-day and multi-day forecast of Value at Risk and expected shortfall for a single return series, following McNeil and Frey (2000). Each day an AR(1)-GARCH(1,1) model is fitted by normal pseudo maximum likelihood to the last 1,000 daily losses; a generalised Pareto distribution is fitted to the 100 largest standardised residuals; VaR and expected shortfall are the GARCH mean plus the GARCH volatility times the GPD quantile and tail mean. Multi-day VaR comes from 1,000 simulated paths of the fitted model with a second GPD on the simulated sums. The window and tail size are the paper's.

## Intended use

- Teaching and research: seeing how volatility conditioning and a fitted tail change risk forecasts on real data.
- A benchmark against which other daily VaR models can be backtested.

## Out of scope

- Regulatory capital or limit setting. The method was tested on one index and one exchange rate, not on a bank's portfolio, and the code has no review or controls around it.
- Portfolios of many assets. The model is univariate; it says nothing about how positions move together.
- Horizons beyond ten days, and multi-day forecasts after 1993 without further work: out of sample the multi-day Monte Carlo forecast produced more violations than expected in every cell tested.

## Data

S&P 500 daily closes from Yahoo Finance (1960 to 2026) and the FRED dollar-sterling noon rate (1980 to 2026). No synthetic data is used for any result; synthetic samples appear only in unit tests and in the paper's simulation study of Section 2.3, which is labelled as a simulation.

## Evaluation

Daily backtests with the paper's two-sided binomial test at 95%, 99% and 99.5%, the one-sided bootstrap test of expected shortfall residuals, counts of multi-day violations against their expected number, and the Christoffersen independence test. The test periods are the paper's own and a later period, 1993/96 to 2026, whose settings and pass bars were committed in `config.yaml` before it was run.

## Limitations

- Every forecast assumes the last 1,000 days describe tomorrow. After a break as sudden as 19 October 1987 the first forecast is far too low; the method adapts from the next day on.
- The GPD is fitted to 100 points, so the 99.5% quantile and the expected shortfall carry real estimation error that the point forecast does not show.
- Out of sample there is some clustering of S&P violations at 99%, so a daily refit still lags the fastest volatility spikes.
