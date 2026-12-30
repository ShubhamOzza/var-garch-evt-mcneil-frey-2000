# Research log

I kept this log while working on the replication. Each entry matches one commit, so the commit history and this file tell the same story.

## 1. Starting point

The repo already held an October 2026 version: one notebook that rebuilt the paper's Table 2 on the two series with free data (S&P 500 1960 to 1993, dollar-sterling 1980 to 1996), a close-up of October 1987, the Christoffersen independence test and a one-day backtest from 1993 to 2026. It matched the paper's accept or reject verdict in 23 of 24 cells.

That version covered about a third of the paper. Table 1, the threshold simulation in Section 2.3, the expected shortfall work (Tables 3 and 4) and the multi-day horizon (Table 5) were not there, there were no tests, and every number in the text was typed by hand. I read the paper again end to end and wrote down what has to be rebuilt (docs/proposal.md) and every number to compare against (paper/targets.json, with page and table).

Two things I found while reading:

- My PDF (the June 1999 version on Frey's page) is cut off at the bottom of pages 5, 14 and 24. Page 14 loses the closed form for E[Z | Z > z_q]. Equation (14) survives, so I will derive the formula and check it against Table 3.
- Table 1 comes from "an arbitrary thousand day excerpt" of the S&P 500 with no dates. I measured Figure 1 at 400 dpi: in both panels the crash spike sits at index 563 of the 1,000 days.

The old notebook moved to notebooks/_october_version.ipynb so its numbers can be compared with the new code. The tutor notes and LinkedIn draft are local only.

## 2. Pre-registration

Before computing anything new I wrote every setting into config.yaml and committed it on its own: the window (1,000 days) and tail size (k = 100) from the paper, the test periods, the seeds, the tolerance for each table and the five claims I test on both periods. Table 2 and the one-day extension had already been run in October, so the file says plainly that their tolerance rule was set after seeing them. Everything else (Tables 1, 3, 4, 5, the Section 2.3 simulation, the expected shortfall and multi-day extension) was registered blind.

## 3. The package and its tests

I split the October notebook's code into a package, src/mfevt, with one module per stage of the paper: data.py (Yahoo and FRED downloads, cached), garch.py (AR(1)-GARCH(1,1) by normal pseudo likelihood, Section 2.1), evt.py (GPD fit at the (k+1)th order statistic, equations 9 and 10, the expected shortfall formula, Hill and historical simulation), backtest.py (daily refits, Sections 3 to 5), stattests.py (binomial test, the one-sided bootstrap of Section 4.3, Christoffersen), simulation.py (Section 2.3) and replicate.py, which builds each table next to the paper's numbers and scores it.

The expected shortfall formula had to be derived because its page is cut off in my copy. From equation (14), excesses over z_q are again GPD with scale beta + xi(z_q - u), so E[Z | Z > z_q] = z_q/(1 - xi) + (beta - xi u)/(1 - xi). A unit test checks it against a numerical integral, and another checks that it gives the paper's Table 3 (1.52, 1.42, 1.39) from the paper's Table 1 parameters. It does.

Tests use synthetic data only to check formulas: the GPD quantile against scipy, parameter recovery, Hill on an exact Pareto, the bootstrap's size under the null, Christoffersen on clustered hits, and a no look-ahead test (changing the day being forecast does not change its forecast).

Code: src/mfevt/*.py, tests/test_mfevt.py.

## 4. The full run

I ran every backtest from scratch: the two series over the paper's periods and over the years after it, four VaR methods at three levels each day, expected shortfall for two of them, and 1,000 simulated ten-day paths per day for Table 5. On eight cores this took about seven minutes, far less than the October notebook needed, because each block of days now runs in parallel. The daily forecasts are saved in reports/ so the notebook and the tests can read them without refitting.

What I saw first:

- Test lengths come out at 7,427 days for the S&P 500 and 3,282 for sterling against the paper's 7,414 and 3,274. The paper does not say which holidays its data sources skip, and a dozen days either way does not move any count by much.
- Table 2 gives the paper's accept or reject verdict in 23 of 24 cells, and all 24 counts are within two binomial standard deviations of the paper's after rescaling to its test length. The one different verdict is unconditional EVT at 99.5% on the S&P 500, where p sits next to the 5% line on both sides.
- Tables 4 and 5 give the same verdicts and the same winner in every cell, and all five claims hold on the paper's period.
- Table 1 misses one registered check. The loss-side threshold is about 11% below the paper's, while the shape and scale are well inside two standard errors. Moving the window ten days either way changes the threshold by less than one percent, so my guess at the window from Figure 1 is not the cause. After seeing this I tried, as a post-hoc check only, the same GARCH fit with an intercept in the mean: the loss tail then matches the paper almost exactly, but the gain tail moves further away. The paper's equation (5) has no intercept, so I keep the registered model and report both.
- After 1993, square-root-of-time scaling beats the Monte Carlo method in most multi-day cells, the opposite of the paper. This is the one claim that fails out of sample.

I also fixed three charts: the simulation's error panel needed a log scale (the Hill estimator's error grows by a factor of ten and flattened everything else), the extension panels had overlapping titles, and the multi-day chart now shows both periods.

A note on warm starts: `arch` ignores the previous day's parameters when they sit outside its constraints and starts from its own values, so some days run cold. That changes run time, not the fitted optimum.

The October notebook, its daily CSVs and its four figures are now superseded: the package recomputes all of them, so they moved to a local archive folder outside the repo.

Code: src/mfevt/run_all.py (prose values for the documents), garch.py (optional intercept for the post-hoc check), replicate.py, figures.py.

## 5. The write-up

I wrote the notebook in the paper's order: the paper in one page, the data, the design table, one section per table with a note before each step and a reading after it, my independence check, the extension, then the re-evaluation and a wrap up that answers the title question. Fast steps run live (the Table 1 fit, Table 3's arithmetic, the violation recount, which the notebook checks against results.json). The slow ones read the saved forecasts. Every number in the text, the README and the project page is a token filled from results.json, targets.json or config.yaml; the paper's pooled headline counts went into targets.json for that reason.

While writing I checked each sentence against the results and fixed three that said more than the numbers did: a kurtosis claim that now has its own value, a p-value of 0.052 that rounded to "0.05" and read as a rejection, and a line about the t model that understated how badly it does after 1993. Then I ran the humanizer pass and the linter on every prose file.

Code: tools/make_notebook.py, README.template.md, docs/index.template.html, MODEL_CARD.md.

## 6. Portfolio card

The portfolio card is written by tools/make_card.py from results.json, and its thumbnail is drawn from the saved S&P 500 losses and 99% forecasts between September 1987 and March 1988, so the picture is real data and the text has no typed numbers.

Code: tools/make_card.py.
