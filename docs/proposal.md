# Proposal: rebuilding McNeil and Frey (2000) in full

Paper: McNeil, A. J. and Frey, R. (2000), "Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach", Journal of Empirical Finance 7, 271-300. I work from the June 1999 version posted on Frey's page at WU Vienna, which is the copy I can get.

## What the paper is about

A bank wants to know how much it could lose tomorrow on a bad day. Two facts make that hard. Volatility moves around, so a quiet week and a crash week need different answers. And daily losses have fatter tails than a normal distribution, so the worst days are worse than a bell curve suggests. Most methods in 1999 handled one of these and ignored the other. Historical simulation and plain extreme value theory ignore the changing volatility; GARCH with normal errors ignores the fat tails.

McNeil and Frey do both, in two steps. First they fit an AR(1)-GARCH(1,1) model to the last 1,000 daily losses by pseudo maximum likelihood, which strips out the changing volatility and leaves residuals that should be close to independent. Then they fit a generalized Pareto distribution to the 100 largest residuals. Tomorrow's Value at Risk is the GARCH mean plus the GARCH volatility times the tail quantile of the residuals, and expected shortfall works the same way.

They test this on five daily series by refitting every day and counting how often the next day's loss beats the forecast (Table 2), test the expected shortfall forecasts with a bootstrap (Table 4), and extend it to 5 and 10 day horizons by simulation against the square-root-of-time rule (Table 5). Along the way they show the method on one window of the S&P 500 (Table 1), work out how much bigger expected shortfall is than VaR under a fat tail (Table 3), and run a simulation to choose how many tail points to use (Section 2.3, Figure 5).

## Why I picked it up again

I rebuilt Table 2 in October and matched the paper's verdict in 23 of 24 cells. That version stopped at Table 2 and a one-day extension. It left out most of the paper: Table 1, the threshold simulation, expected shortfall (Tables 3 and 4) and the multi-day horizon (Table 5). Expected shortfall is the part regulators moved to after 2016, so leaving it out left out the most useful idea in the paper. This time I want every table that can be rebuilt from free data, in a package with tests, and the October numbers recomputed by the same code.

## What I plan to do

1. Section 2.1 and Table 1: fit AR(1)-GARCH(1,1) on the paper's 1,000 day S&P 500 window around the 1987 crash and the GPD to both tails of the residuals with k = 100. The paper does not give the window's dates, so I take them from Figure 1, where the crash sits at about day 563 of the window.
2. Table 3: the expected shortfall to quantile ratio for a GPD tail and a normal tail. This is pure arithmetic on Table 1's numbers, so it should match to the printed two decimals.
3. Section 2.3 and Figure 5: simulate 1,000 samples of 1,000 points from a t distribution with 4 degrees of freedom and compare the bias and mean squared error of the GPD, Hill and empirical estimators of the 99% quantile as k changes.
4. Table 2: daily backtest of conditional EVT, conditional normal, conditional t and unconditional EVT at 95%, 99% and 99.5% on the S&P 500 (1960 to 1993) and the dollar-sterling rate (1980 to 1996), with the paper's binomial test.
5. Table 4: the one-sided bootstrap test that the exceedance residuals of the expected shortfall forecasts have mean zero, for the GPD and the normal model.
6. Table 5: 5 and 10 day VaR at 95% and 99% from 1,000 simulated paths per day with a second GPD fit, against square-root-of-time scaling.
7. My checks: the Christoffersen (1998) independence test on violations, sensitivity of Table 1 to the window position, and the whole method run unchanged on July 1993 to 2026 for the S&P 500 and June 1996 to 2026 for sterling.

Rough pseudo code for the backtest:

```
for each day t from n to m-1:
    window = losses[t-n+1 .. t]                     # n = 1000
    fit AR(1)-GARCH(1,1) by normal likelihood -> mu[t+1], sigma[t+1], residuals z
    u = z(k+1), fit GPD(xi, beta) to the k largest z minus u      # k = 100
    z_q  = u + beta/xi * (((1-q)/(k/n))^(-xi) - 1)                 # equation (10)
    VaR  = mu[t+1] + sigma[t+1] * z_q                              # equation (2)
    ES   = mu[t+1] + sigma[t+1] * E[Z | Z > z_q]                   # equation (3)
    compare with losses[t+1]: violation if the loss is above VaR
count violations, binomial test; bootstrap test on (loss - ES)/sigma on violation days
```

## Problems I expect

- Only two of the five series are free for the paper's dates. Yahoo has the S&P 500 back to 1960 and FRED has the dollar-sterling rate from 1971. The DAX from 1973, BMW and the London gold price are not free for those years, so I leave them out and say so. That cuts each table to two of its five columns.
- My copy of the paper is cut off at the bottom of pages 5, 14 and 24. On page 14 that hides the closed form for E[Z | Z > z_q]. Equation (14) is intact, and the formula follows from it in one line, so I derive it and check it against Table 3: if my formula gives 1.52, 1.42 and 1.39 from Table 1's parameters, it is the paper's formula.
- Table 1's window has no dates in the paper. I measure the crash's position in Figure 1 and check how much Table 1 moves if I am off by a few days.
- The daily refit is slow (about 25 minutes for the two series in October) and Table 5 adds 1,000 simulated paths every day. I will run the days in parallel and cache the fits.
- Table 2 and the one-day extension were already run in October, so they are not blind. I will say that in the pre-registration and treat Tables 1, 3, 4, 5, the simulation study and the expected shortfall and multi-day extension as the new, pre-registered part.
