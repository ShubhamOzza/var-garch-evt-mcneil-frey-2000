# Can a bank forecast its worst days? A replication of McNeil & Frey (2000)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of McNeil and Frey (2000), "Estimation of tail-related risk measures for heteroscedastic financial
time series: an extreme value approach" (Journal of Empirical Finance 7, 271-300), done for my portfolio of paper
replications.

The paper forecasts tomorrow's Value at Risk and expected shortfall in two steps: an AR(1)-GARCH(1,1) model takes
out the changing volatility, and a generalised Pareto distribution models the tail of what is left. I rebuilt every
table that free data allows, on the S&P 500 ({{config.replication.sp500.start}} to {{config.replication.sp500.end}})
and the dollar-sterling rate ({{config.replication.gbp.start}} to {{config.replication.gbp.end}}), refitting every
model every day as the paper does. Then I ran the same code on the years after the paper, to
{{results.prose.ext_last}}, and added an independence test the paper does not have.

**Start with the notebook:** [`notebooks/McNeil_Frey_2000_Replication.ipynb`](notebooks/McNeil_Frey_2000_Replication.ipynb).
It explains every step, what it shows and how it compares with the paper. Every number here and there is read from
`reports/results.json`; the tests fail if either document falls out of date.

Project page: https://shubhamozza.github.io/var-garch-evt-mcneil-frey-2000/

## Results in one table

| Paper's table | What it tests | Mine against the paper's |
|---|---|---|
| Table 1 | GPD fit to the residual tails of one 1987 window | {{results.prose.t1_ok}} of {{results.prose.t1_checks}} registered checks pass (loss threshold {{results.prose.t1_thr_gap_pct:.1f}}% off) |
| Table 2 | one-day VaR backtest, 4 methods x 3 levels x 2 series | same verdict in {{results.prose.t2_same}} of {{results.prose.t2_cells}} cells; all {{results.prose.t2_2sd}} counts within 2 sd |
| Table 3 | expected shortfall / VaR ratio | matches to the printed digits (largest gap {{results.table3.max_abs_diff:.4f}}) |
| Table 4 | bootstrap test of expected shortfall | same verdict in {{results.prose.t4_same}} of {{results.prose.t4_cells}} cells |
| Table 5 | 5 and 10 day VaR, Monte Carlo against square-root-of-time | same winner in {{results.prose.t5_same_winner}} of {{results.prose.t5_cells}} cells |
| Section 2.3 | how many tail points to use | GPD error lowest at k = {{results.prose.sim_gpd_k}}; all three findings hold |

The paper's claims, tested on its own period and on the years after it (the test and its pass bar were set in
`config.yaml` before the run):

{{table:claims}}

The one-day results carry over to 1993-2026: the paper's method is rejected in
{{results.prose.ext_cevt_rejected}} of 6 cells there, GARCH with normal errors in
{{results.prose.ext_cnorm_rejected}}. The multi-day claim does not: after 1993 the square-root rule is closer to
the expected count in {{results.prose.t5_ext_sqrt_closer}} of {{results.prose.t5_cells}} cells.

## Table 2 in full (each cell: mine (p-value) / paper (p-value))

{{table:table2_replication}}

## What matched and what did not

- Matched: Table 2's verdicts except one cell ({{results.prose.t2_mismatch}}, a p-value at the 5% line in both),
  Table 3 exactly, Table 4's verdicts, Table 5's winners, the Section 2.3 simulation, and the October 1987 picture
  (the conditional forecast jumps the day after the crash; the unconditional one barely moves and its violations
  cluster).
- Not matched: Table 1's loss threshold ({{results.table1.losses.threshold:.3f}} against
  {{targets.table1.losses.threshold}}). Moving the window does not explain it. A post-hoc fit with an intercept in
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

- Two of the paper's five series, so pooled claims ("never fails", "{{targets.headline.table5_mc_closer}} of {{targets.headline.table5_cells}}") are tested on fewer cells.
- Table 1's window is inferred from Figure 1; the paper gives no dates.
- My copy of the paper cuts off the expected shortfall formula; I derived it from equation (14) and checked it on
  Table 3.
- The multi-day comparisons overlap, so like the paper I compare counts without a formal test.

## Links

- Paper (June 1999 working paper version): {{config.paper.url}}
- Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/
