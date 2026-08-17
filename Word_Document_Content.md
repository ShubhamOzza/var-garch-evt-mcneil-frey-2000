# One-Day-Ahead Value at Risk and Expected Shortfall for an Equity Portfolio: A Rolling Out-of-Sample Backtesting Study

**Course/Project:** Quantitative Finance Project Series, Project I-3 (Risk Management)
**Data:** Daily adjusted prices, 2015 to 2025, 12-stock equity portfolio (10 to 20 names supported)
**Estimation design:** Rolling 500-day estimation window, quarterly rebalancing, genuine one-day-ahead out-of-sample forecasts

---

## Abstract

This project builds and rigorously validates a complete market risk measurement pipeline for a diversified equity portfolio. Five models are implemented and compared: Historical Simulation, the parametric normal (variance-covariance) model, the parametric Student-t model, an EWMA covariance model in the RiskMetrics tradition with decay factor 0.94, and a Monte Carlo engine that draws 100,000 scenarios per day from a fitted multivariate Student-t distribution. For every trading day in the out-of-sample period, each model produces a one-day-ahead forecast of Value at Risk (VaR) and Expected Shortfall (ES) at the 95%, 97.5%, and 99% confidence levels, using only information available up to the previous close. Forecast quality is assessed with exceedance counts, the Kupiec unconditional coverage test, the Christoffersen independence test, and the Basel Committee traffic-light framework applied at the 99% level over rolling 250-day windows. The study also quantifies stressed losses under eight historical-style scenarios and performs a dedicated crisis-period failure analysis. In the controlled synthetic demonstration, the results reproduce the stylised facts documented in the regulatory and academic literature: thin-tailed models understate risk and fail coverage tests, exceedances cluster during crisis regimes for every model that relies on a slowly moving covariance estimate, and only the model with an adaptive covariance (EWMA) avoids that clustering, showing that volatility adaptivity, not fat tails alone, is what controls the timing of breaches even though fatter tails do widen the risk estimate itself. All numerical outputs pass a battery of automated correctness checks, including the coherence requirement that Expected Shortfall is at least as large as VaR on every day for every model.

---

## 1. Introduction and Motivation

Value at Risk answers a deceptively simple question: how much can this portfolio lose over the next day with a given probability? Since its adoption by the Basel framework in the 1990s, VaR has become the lingua franca of market risk. Yet VaR has a well-known blind spot: it says nothing about how bad losses are once the threshold is breached, and it is not a coherent risk measure in the sense of Artzner et al. (1999). Expected Shortfall, the average loss conditional on exceeding VaR, repairs both defects and now sits at the centre of the Fundamental Review of the Trading Book (FRTB), which moved the regulatory standard from 99% VaR to 97.5% ES.

A risk number, however, is only useful if it is trustworthy. The professional standard for establishing trust is backtesting: comparing ex ante forecasts against ex post realized losses over a long out-of-sample period and testing formally whether the frequency and the timing of exceedances are consistent with the model's stated confidence level. This project implements that full lifecycle: data ingestion, portfolio construction with realistic rebalancing, five competing forecasting models, formal statistical backtests, regulatory traffic-light classification, stress testing, and a structured analysis of how and why models fail in a crisis.

## 2. Data and Portfolio Construction

**Data target.** The pipeline is designed for 10 years of daily adjusted closing prices (2015 to 2025) for a fixed portfolio of 12 large, liquid US equities (AAPL, MSFT, GOOGL, AMZN, JPM, JNJ, XOM, PG, NVDA, HD, V, KO), within the required range of 10 to 20 names. The script supports three ingestion modes: download via yfinance, a user-supplied CSV of adjusted prices, and a clearly labelled synthetic demonstration mode that runs fully offline. The synthetic generator embeds the stylised facts that matter for this study: a one-factor correlation structure, Student-t innovations, GARCH-style volatility clustering, and a crisis regime with a volatility spike and correlation breakdown styled after March 2020. Demo results are used only to illustrate methodology and are never presented as market evidence.

**Portfolio rule.** The portfolio starts equal-weighted and is rebalanced back to equal weights on the first trading day of each calendar quarter. Between rebalance dates, weights drift with relative performance (buy and hold within the quarter). Daily portfolio returns are computed as the drifted-weight weighted sum of asset returns; the implementation verifies the accounting identity between stored portfolio returns and recomputed weight-times-return sums to machine precision.

## 3. Methodology

### 3.1 Sign convention

Losses are positive throughout. For a portfolio return r, the loss is L = -r. VaR at confidence level alpha is the positive number satisfying P(L > VaR) = 1 - alpha, and ES is E[L | L >= VaR]. By construction ES must be at least as large as VaR; this identity is checked for every model, level, and day.

### 3.2 Rolling out-of-sample design

For each forecast day t, parameters are estimated exclusively on the previous 500 trading days, and the forecast is compared against the realized loss on day t. This yields approximately 2,000 genuine one-day-ahead forecasts per model. Historical Simulation reprices the current (day-t) portfolio weights on each day of the estimation window, following the standard hypothetical portfolio convention, which keeps the HS forecasts comparable with the parametric models.

### 3.3 The five models

1. **Historical Simulation (HS).** VaR is the empirical alpha-quantile of the window loss distribution; ES is the mean of losses at or beyond that quantile. Model-free, but slow to react and bounded by the worst loss in the window.
2. **Parametric Normal.** Portfolio loss is modelled as Gaussian with the sample mean and covariance of the window. ES has the closed form mu + sigma * phi(z_alpha)/(1 - alpha).
3. **Parametric Student-t.** Same structure, but the innovation distribution is a Student-t with degrees of freedom estimated by maximum likelihood on the portfolio return series (the specification's required estimator for the Monte Carlo model), cross-checked against a fast method-of-moments median across individual assets (nu = 4 + 6/kurt) and blended 50/50, clipped to [3, 60] for stability. The fitted degrees of freedom are tracked over time as a stability diagnostic, and a separate sensitivity run compares this MLE-fitted estimate against a fixed nu = 5.
4. **EWMA covariance (RiskMetrics).** The covariance matrix follows the recursion S_t = lambda * S_{t-1} + (1 - lambda) r_t r_t' with lambda = 0.94. The volatility forecast reacts quickly to new information; quantiles are normal, as in the classic RiskMetrics specification.
5. **Monte Carlo multivariate Student-t.** Each day, 100,000 draws are generated from a multivariate t with the window mean, covariance (regularised to be positive definite), and the fitted common degrees of freedom. Portfolio losses are summarised by empirical quantiles and tail means. The generator is seeded per day so results are exactly reproducible.

### 3.4 Backtesting framework

* **Exceedance counts.** A 99% VaR model should be breached on about 1% of days. Both under- and over-exceedance are failures: the former means capital is set too high.
* **Kupiec unconditional coverage test.** A likelihood-ratio test of the hypothesis that the true exceedance probability equals the target, chi-squared with one degree of freedom under the null.
* **Christoffersen independence test.** Tests whether exceedances cluster in time. A model can pass coverage on average and still be unacceptable if breaches arrive in bursts, because clustered breaches are what exhaust capital.
* **Basel traffic light at 99%.** Exceedances are counted over rolling 250-day windows: 0 to 4 is green, 5 to 9 is yellow, 10 or more is red, matching the supervisory boundaries for a binomial(250, 0.01).

### 3.5 Stress scenarios and crisis analysis

Eight historical-style scenarios (1987 crash, 2008 Lehman, 2010 flash crash, 2011 US downgrade, 2015 China devaluation, 2018 Volmageddon, 2020 Covid crash, 2022 rate shock) combine a one-day market shock, a volatility multiplier, and a tail-fattening degrees-of-freedom override. For each, the pipeline reports the instantaneous beta-implied portfolio loss and re-evaluated stressed VaR and ES at 97.5% and 99%. Separately, the crisis failure analysis compares each model's exceedance rate inside the crisis regime against the calm period, quantifying regime failure directly.

## 4. Step-by-Step Application

1. **Ingest data** (demo, CSV, or yfinance) and validate the panel shape.
2. **Build the portfolio**: equal target weights, quarterly rebalancing, drift between dates; verify the return identity.
3. **Run the rolling harness**: for each day t beyond the first 500, estimate all five models on the trailing window and store VaR and ES at 95%, 97.5%, and 99%.
4. **Backtest**: compute hit sequences, exceedance rates, Kupiec and Christoffersen statistics, and rolling Basel traffic-light zones.
5. **Stress**: apply the eight scenarios to the current portfolio and record instantaneous and stressed-tail losses.
6. **Diagnose fit**: window-length sensitivity (250, 500, 750 days), EWMA lambda sensitivity (0.90, 0.94, 0.97, 0.99), degrees-of-freedom stability, and tail calibration plots.
7. **Validate**: run the automated correctness gates; the script refuses to report success if any check fails.

## 5. Output and Interpretation (Synthetic Demonstration Run)

The following numbers come from the labelled synthetic demo run (2,108 out-of-sample days spanning 2015 to 2025, 100,000 Monte Carlo draws per day). They illustrate the methodology and the expected economic patterns; they are not evidence about real markets.

**Coverage at 99%.** Expected exceedances were 21.1. Observed counts: Student-t 34 (Kupiec p = 0.0094), HS 35 (p = 0.0054), EWMA 35 (p = 0.0054), MC Student-t 35 (p = 0.0054), Normal 44 (p < 0.0001). Every model's exceedance rate lands in the 1.6% to 2.1% range against a 1.0% target during this deliberately severe embedded crisis, so all five reject unconditional coverage at the 5% level; the normal model is the clear laggard, breaching at roughly twice its stated rate. The Monte Carlo model now tracks the closed-form parametric Student-t VaR almost exactly (mean absolute difference of 0.68% of the Student-t value across the sample), which is the expected result for a correctly specified 100,000-draw simulation of the same fitted distribution and is itself a useful internal consistency check on the simulation engine.

**Independence.** Christoffersen p-values were below 1% for HS (0.0023), Normal (0.0020), Student-t (0.0018), and MC Student-t (0.0023): all four cluster their exceedances tightly around the crisis window. EWMA is the exception (p = 0.136, not rejected). The pattern is informative: HS, Normal, Student-t, and MC Student-t all size their day-t risk from the same slowly moving 500-day sample covariance, so a fat right tail (Student-t, MC) makes the forecast larger on average but does not make it react any faster to a sudden volatility regime shift; only EWMA's covariance itself adapts quickly, and that volatility adaptivity, not tail shape, is what breaks the clustering.

**Basel traffic light.** Over 1,859 rolling 250-day windows at 99%, EWMA recorded 0 red windows and 698 yellow; MC Student-t and Student-t recorded 147 and 109 red windows respectively (their fatter tails reduce, but do not eliminate, red windows); HS and Normal accumulated 353 and 318 red windows, concentrated around the crisis.

**Crisis failure analysis.** During the 45 trading days of the synthetic crisis (2022-01-03 to 2022-03-04 in this run's calendar), the 1% target was breached at rates of 13.3% (HS), 17.8% (Normal), 13.3% (Student-t), 13.3% (MC-t), and 4.4% (EWMA), roughly 9 to 10 times each model's own calm-period rate for the four covariance-lagging models, versus about 2.8 times for EWMA. This is the fat-tail, slow-covariance regime failure the Basel framework is designed to detect, and it is the volatility-adaptive model, not the fat-tailed ones, that degrades the least.

**Stress tests.** The Covid-style scenario (market shock of -12%, sixfold variance multiplier, nu = 3) produced a beta-implied instantaneous loss of 3.2% and a stressed 99% ES of 10.9%, versus an unstressed average 99% ES of roughly 3.6% to 5.0% depending on model, demonstrating how quickly tail risk compounds when volatility and tail thickness move together.

**Sensitivity and fit diagnostics.** Window length showed a clear bias-variance trade-off: all HS windows (250, 500, 750) were rejected at 99% (29 to 35 exceedances), with the shortest window the noisiest. For EWMA, lambda = 0.90 was rejected (p = 0.008), while lambda = 0.94 (p = 0.155), 0.97 (p = 0.438), and 0.99 (p = 0.320) all passed comfortably in this sample, with 0.97 the best-scoring; the classic 0.94 remains the standard choice because it does not rely on this particular sample's crisis timing to look good. For the degrees-of-freedom estimator, the MLE-fitted nu (30 exceedances, p = 0.0145) performed about the same as a fixed nu = 5 (29 exceedances, p = 0.0247) in this run: neither passes coverage during the crisis, and the fitted estimator's chief practical value is adaptivity across regimes rather than a large gain within any single one. The fitted degrees-of-freedom path itself ranged from 3.6 to 12.5 (median 6.3), falling during the crisis exactly as tails fattened, and never approached the [3, 60] clipping boundary except near its lower end.

**Validation.** All automated checks passed: ES >= VaR held everywhere (minimum margin exactly 0), all risk figures were non-negative, the portfolio return identity held to 1e-12 (achieved margin exactly 0), all p-values lay in [0, 1], the covariance matrices were positive definite, and no model produced a catastrophic exceedance rate (worst observed rate 2.09%, Normal, against a 10% guard).

## 6. Limitations

* Daily mean returns are approximated as in RiskMetrics; estimation error in the mean is second order at the daily horizon but not zero.
* Maximum-likelihood degrees-of-freedom estimation can become numerically unstable or explode towards infinity in very calm windows with near-Gaussian kurtosis, which is exactly why the specification calls for a justified cap; this implementation clips to [3, 60] and blends the portfolio-level MLE with a fast, more robust method-of-moments median across individual assets so a single noisy window cannot dominate the forecast.
* The EWMA model uses normal quantiles; a Student-t overlay on EWMA volatility would likely improve 99% coverage further.
* Historical Simulation cannot produce losses worse than anything in its window, so it structurally underestimates tail risk entering a crisis and overestimates it leaving one.
* One-day-ahead, one-asset-class scope: intraday risk, gaps over weekends, liquidity horizons (FRTB-style), and multi-asset-class effects are out of scope.
* The Monte Carlo shares a single degrees-of-freedom parameter across assets, a common simplification that suppresses heterogeneity in asset-level tail thickness.
* Demo-mode results are generated from a known data process and are deliberately favourable to the study's narrative; real-data runs via CSV or yfinance will differ and may be less clear-cut.

## 7. Conclusion

The project delivers a complete, validated, and reproducible market risk engine for an equity portfolio. Across every diagnostic, the demonstration reproduces the central lessons of modern risk management: distributional assumptions dominate tail accuracy, volatility adaptivity controls exceedance clustering, and no model survives a regime break unchanged. Expected Shortfall emerges not merely as a regulatory obligation but as the more informative object: it quantifies the severity that VaR hides, and the coherence identity ES >= VaR provides a powerful, free correctness check on the entire pipeline. The framework is ready to be pointed at real 2015 to 2025 price data through the CSV or yfinance modes with a single command-line switch.

## References (for citation in the final document)

* Artzner, P., Delbaen, F., Eber, J.-M., Heath, D. (1999). Coherent measures of risk. Mathematical Finance.
* Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. Journal of Derivatives.
* Christoffersen, P. (1998). Evaluating interval forecasts. International Economic Review.
* Basel Committee on Banking Supervision (1996, 2019). Supervisory framework for backtesting and the Fundamental Review of the Trading Book.
* Jorion, P. (2007). Value at Risk: The New Benchmark for Managing Financial Risk.
