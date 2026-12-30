# Can a bank forecast its worst days? A replication of McNeil & Frey (2000)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of McNeil and Frey (2000), "Estimation of tail-related risk measures for heteroscedastic financial
time series: an extreme value approach" (Journal of Empirical Finance 7, 271-300), done for my portfolio of paper
replications.

The paper forecasts tomorrow's Value at Risk and expected shortfall in two steps: an AR(1)-GARCH(1,1) model takes
out the changing volatility, and a generalised Pareto distribution models the tail of what is left. I rebuilt every
table that free data allows, on the S&P 500 (1960-01-01 to 1993-06-30)
and the dollar-sterling rate (1980-01-01 to 1996-05-31), refitting every
model every day as the paper does. Then I ran the same code on the years after the paper, to
2026-09-30, and added an independence test the paper does not have.

**Start with the notebook:** [`notebooks/McNeil_Frey_2000_Replication.ipynb`](notebooks/McNeil_Frey_2000_Replication.ipynb).
It explains every step, what it shows and how it compares with the paper. Every number here and there is read from
`reports/results.json`; the tests fail if either document falls out of date.

Project page: https://shubhamozza.github.io/var-garch-evt-mcneil-frey-2000/

## Results in one table

| Paper's table | What it tests | Mine against the paper's |
|---|---|---|
| Table 1 | GPD fit to the residual tails of one 1987 window | 5 of 6 registered checks pass (loss threshold -10.8% off) |
| Table 2 | one-day VaR backtest, 4 methods x 3 levels x 2 series | same verdict in 23 of 24 cells; all 24 counts within 2 sd |
| Table 3 | expected shortfall / VaR ratio | matches to the printed digits (largest gap 0.0043) |
| Table 4 | bootstrap test of expected shortfall | same verdict in 6 of 6 cells |
| Table 5 | 5 and 10 day VaR, Monte Carlo against square-root-of-time | same winner in 8 of 8 cells |
| Section 2.3 | how many tail points to use | GPD error lowest at k = 90; all three findings hold |

The paper's claims, tested on its own period and on the years after it (the test and its pass bar were set in
`config.yaml` before the run):

| Claim | Paper's period | 1993/96 to 2026 |
|---|---|---|
| Conditional EVT is not rejected in any Table 2 cell | holds | holds |
| Conditional normal is rejected at 0.99 and 0.995 on both series | holds | holds |
| Normal expected shortfall residuals are rejected with p < 0.01 in every cell | holds | holds |
| GPD expected shortfall residuals have a higher p-value than normal ones in every cell | holds | holds |
| Monte Carlo h-day VaR is closer to the expected count than square-root-of-time in most cells | holds | fails |

The one-day results carry over to 1993-2026: the paper's method is rejected in
0 of 6 cells there, GARCH with normal errors in
4. The multi-day claim does not: after 1993 the square-root rule is closer to
the expected count in 7 of 8 cells.

## Table 2 in full (each cell: mine (p-value) / paper (p-value))

| Series | q | Expected | Conditional EVT | Conditional normal | Conditional t | Unconditional EVT |
|---|---|---|---|---|---|---|
| S&P 500 | 0.95 | 371 | 368 (0.89) / 366 (0.81) | 348 (0.22) / 384 (0.49) | 371 (1.00) / 404 (0.08) | 402 (0.10) / 402 (0.10) |
| S&P 500 | 0.99 | 74 | 72 (0.86) / 73 (0.91) | 95 (0.02) / 104 (0.00) | 74 (1.00) / 78 (0.68) | 85 (0.22) / 86 (0.18) |
| S&P 500 | 0.995 | 37 | 42 (0.41) / 43 (0.36) | 58 (0.00) / 63 (0.00) | 42 (0.41) / 45 (0.22) | 49 (0.06) / 50 (0.04) |
| $/£ | 0.95 | 164 | 166 (0.87) / 151 (0.32) | 175 (0.38) / 169 (0.69) | 187 (0.07) / 186 (0.08) | 163 (0.97) / 156 (0.55) |
| $/£ | 0.99 | 33 | 36 (0.54) / 35 (0.72) | 62 (0.00) / 56 (0.00) | 38 (0.33) / 40 (0.22) | 36 (0.54) / 35 (0.72) |
| $/£ | 0.995 | 16 | 18 (0.62) / 21 (0.26) | 41 (0.00) / 41 (0.00) | 18 (0.62) / 21 (0.26) | 21 (0.26) / 21 (0.26) |

## What matched and what did not

- Matched: Table 2's verdicts except one cell (S&P 500, q = 0.995, unconditional evt: 49 (0.06) against 50 (0.04), a p-value at the 5% line in both),
  Table 3 exactly, Table 4's verdicts, Table 5's winners, the Section 2.3 simulation, and the October 1987 picture
  (the conditional forecast jumps the day after the crash; the unconditional one barely moves and its violations
  cluster).
- Not matched: Table 1's loss threshold (1.084 against
  1.215). Moving the window does not explain it. A post-hoc fit with an intercept in
  the mean matches the loss tail almost exactly but moves the gain tail away, so the paper probably centred its
  data in a way its equation (5) does not show.
- Failed out of sample: the multi-day claim. The same code reproduces the paper's multi-day winners on its own
  period, so the failure comes from the data after 1993.

Changes after pre-registration: none to the design. The intercept fit is a post-hoc check reported beside the
registered result.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/McNeil_Frey_2000_Replication.ipynb` | the write-up, executed, in the paper's order |
| `src/mfevt/` | the package: `data`, `garch` (Section 2.1), `evt` (Section 2.2, the GPD, Hill, expected shortfall), `backtest` (Sections 3-5), `stattests`, `simulation` (Section 2.3), `replicate` (tables next to the paper), `run_all` |
| `config.yaml` | every setting, tolerance and claim, committed before the new results |
| `paper/targets.json` | the paper's numbers with table and page |
| `reports/` | `results.json`, the Section 2.3 simulation, and the daily forecasts of all four backtests |
| `figures/` | every chart, made by `mfevt.figures` |
| `docs/proposal.md`, `HISTORY.md`, `MODEL_CARD.md` | the plan, the research log, the method's scope |
| `tests/` | closed forms, the tests' size, no look-ahead, Table 3, tolerance, README and notebook sync |
| `tools/render.py`, `tools/make_notebook.py` | build README, project page and notebook text from `results.json` |

## How to run it

```
pip install -r requirements.txt
cd src
python -m mfevt.run_all            # uses the saved daily forecasts in reports/ (about a minute)
python -m mfevt.run_all --refit    # refits every day from scratch (about 7 minutes on 8 cores)
cd ..
python tools/render.py && python tools/make_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/McNeil_Frey_2000_Replication.ipynb
pytest
```

No login or GPU is needed. Seeds for the simulation, bootstrap and multi-day paths are in `config.yaml`, so the run
repeats exactly.

## Data

- S&P 500: Yahoo Finance, `^GSPC` daily close, downloaded with `yfinance`.
- Dollar-sterling: FRED series DEXUSUK (noon buying rates in New York); US holidays carried forward.
- Both are cached in `data/` with the download date in `data/SOURCES.json`.
- The paper also uses the DAX, BMW and the London gold price; none is free for the paper's years, so those columns
  are not replicated.
- The paper's PDF is not in the repo; it is linked below.

## Limitations

- Two of the paper's five series, so pooled claims ("never fails", "16 of 20") are tested on fewer cells.
- Table 1's window is inferred from Figure 1; the paper gives no dates.
- My copy of the paper cuts off the expected shortfall formula; I derived it from equation (14) and checked it on
  Table 3.
- The multi-day comparisons overlap, so like the paper I compare counts without a formal test.

## Links

- Paper (June 1999 working paper version): https://www.wu.ac.at/fileadmin/wu/d/i/statmath/Publications/Publications_Frey/Journal_Papers/evt-garch.pdf
- Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/
