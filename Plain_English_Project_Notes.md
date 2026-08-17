# Plain English Project Notes: Portfolio VaR and Expected Shortfall

## What we made

A Python program that answers two questions a risk manager asks every morning:

1. **How much can this portfolio lose tomorrow?** That is Value at Risk (VaR). "99% VaR of 4%" means: on 99 days out of 100, the portfolio should not lose more than 4% in a day.
2. **When it does lose more, how bad does it get?** That is Expected Shortfall (ES), the average loss on the bad days beyond the VaR line. Regulators now prefer ES because VaR is blind to how deep the bad days go.

The program does not just produce these numbers. It also **grades them**, the same way bank regulators do, by comparing forecasts against what actually happened over about 2,000 days.

## The concept in one paragraph

Imagine you keep a diary. Every evening you write down how much you think you could lose tomorrow with 99% confidence. The next evening you check whether reality stayed under your line. After 2,000 days, you should have been wrong about 20 times (1% of days). If you were wrong 40 times, your method is too optimistic. If your wrong days all bunch together in one terrible month, your method reacts too slowly when markets panic. This project builds that diary with five different forecasting methods, then scores each one with the exact statistical tests regulators use.

## How we made it, step by step

1. **Data.** Ten years of daily prices for 12 stocks. The program can pull real data from Yahoo Finance or read a CSV. It also has a clearly labelled demo mode that simulates realistic fake data (fat tails, volatility clusters, a crisis like March 2020) so anyone can run it offline.
2. **Portfolio.** Equal weights, rebalanced every quarter, drifting in between, like a real portfolio that is tidied up four times a year.
3. **Five forecasting models.**
   - *Historical Simulation*: "what would today's portfolio have done on each of the last 500 days?" Read the answer off the bad end of that list.
   - *Normal model*: assume losses follow the classic bell curve.
   - *Student-t model*: a bell curve with fatter tails, because markets crash more often than the bell curve predicts.
   - *EWMA*: like the normal model, but recent days count much more than old days (decay factor 0.94), so it reacts quickly when volatility jumps.
   - *Monte Carlo*: simulate 100,000 random tomorrows from a fat-tailed distribution and look at the worst ones.
4. **Rolling forecasts.** Every forecast uses only the previous 500 days. No peeking at the future. About 2,000 honest one-day-ahead predictions per model.
5. **Backtests.** Count the misses, then apply three official tests: the Kupiec test (did we miss the right number of times?), the Christoffersen test (did misses bunch together?), and the Basel traffic light (green/yellow/red zones regulators use to punish bad models).
6. **Stress tests.** Replay eight famous bad days (1987, 2008, Covid 2020, and so on) against the current portfolio.
7. **Self-checks.** The program verifies its own arithmetic: ES must never be below VaR, the portfolio return must equal the sum of its parts, probabilities must be valid, and so on. If any check fails, it stops and says so.

## What we found (demo mode)

The fake-but-realistic data confirmed the textbook story, with one twist that turned out to be the more interesting lesson. The bell-curve model understated 99% risk by about half. During the 45-day crisis, four of the five models (Historical Simulation, Normal, Student-t, and Monte Carlo) were all breached 13 to 18% of the time instead of 1%, roughly 9 to 10 times their own calm-period miss rate. Only the fast-reacting EWMA model held up much better, breached just 4.4% of the time (about 3 times its calm rate). The fat tails of the Student-t and Monte Carlo models made their risk numbers bigger, but bigger was not enough: what actually stopped the misses from bunching up was a volatility estimate that reacts quickly, not a fatter tail on a slow-reacting one. That is the single most important lesson in market risk: **models fail exactly when you need them most, so you must measure the failure, not just the forecast, and you have to check which fix (fatter tails or faster reaction) is actually doing the work.**

## Interview-ready explanation

If asked "walk me through this project," say:

> "I built a rolling out-of-sample backtesting engine for portfolio VaR and Expected Shortfall. Every day it estimated five risk models on the trailing 500 days only, forecast one-day-ahead 95, 97.5, and 99 percent VaR and ES, and recorded hits. I validated with Kupiec coverage tests, Christoffersen independence tests, and the Basel traffic light over 250-day windows, plus stress scenarios and a crisis failure analysis. The interesting finding was the split between level failures and clustering failures: the normal model missed roughly twice as often as it should, and every model whose risk number was driven by a slow 500-day covariance estimate had misses that bunched into the crisis, which is what actually burns capital. Only EWMA, because its covariance itself reacts quickly, avoided that clustering; a fatter tail alone, as in the Student-t and Monte Carlo models, made the risk number bigger but did not fix the timing problem. I also hard-coded coherence checks, so the pipeline validates ES >= VaR, positive definite covariances, and the portfolio accounting identity before it reports anything."

Follow-up questions you can now handle:

- **Why is ES preferred over VaR?** ES sees the size of tail losses, is a coherent risk measure, and is the FRTB standard at 97.5%.
- **Why 500 days?** A bias-variance trade-off: shorter windows react fast but are noisy; longer windows are stable but stale. The project tests 250, 500, and 750 explicitly.
- **Why lambda 0.94?** The RiskMetrics industry standard for daily data; the project also tests 0.90 to 0.99 to show sensitivity.
- **What is a red zone?** Ten or more misses in 250 days at 99% confidence; under Basel rules the bank's capital multiplier goes up.
- **How would you improve it?** Filtered Historical Simulation, GARCH volatility, Student-t quantiles on EWMA, and component VaR for position sizing.
