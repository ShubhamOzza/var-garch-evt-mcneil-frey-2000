"""Write notebooks/McNeil_Frey_2000_Replication.ipynb (executed afterwards with nbconvert).

Fast steps (the Table 1 fit, Table 3's arithmetic, the violation counts) run live in the notebook. The daily
backtests and the Section 2.3 simulation take minutes, so the notebook reads the forecasts that
`python -m mfevt.run_all` saved in reports/ and recounts from them. Numbers in the prose are {{tokens}} filled from
reports/results.json, paper/targets.json and config.yaml by tools/render.py, so no result is typed by hand.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "McNeil_Frey_2000_Replication.ipynb"

CELLS = [
("md", """# Can a bank forecast its worst days? A replication of McNeil & Frey (2000)

Replication of McNeil, A. J. and Frey, R. (2000), "Estimation of tail-related risk measures for heteroscedastic
financial time series: an extreme value approach", Journal of Empirical Finance 7, 271-300. Built for my portfolio
of paper replications.

Short version. The paper forecasts tomorrow's Value at Risk (VaR) and expected shortfall in two steps: a GARCH model
takes out the changing volatility, and extreme value theory models the tail of what is left. I rebuilt every table
that free data allows, on the S&P 500 from {{config.replication.sp500.start}} to {{config.replication.sp500.end}}
({{results.prose.n_sp:,}} daily losses) and the dollar-sterling rate from {{config.replication.gbp.start}} to
{{config.replication.gbp.end}} ({{results.prose.n_gbp:,}} losses). I refit every model every day, as the paper does,
and then ran the same code, unchanged, on the years after the paper up to {{results.prose.ext_last}}.

Main results. The daily backtest (Table 2) gives the paper's verdict in {{results.prose.t2_same}} of
{{results.prose.t2_cells}} cells, the expected shortfall test (Table 4) in {{results.prose.t4_same}} of
{{results.prose.t4_cells}}, and the multi-day test (Table 5) picks the paper's winner in
{{results.prose.t5_same_winner}} of {{results.prose.t5_cells}}. All {{results.prose.claims_n}} of the paper's claims
hold on its own period, and {{results.prose.claims_ext}} of {{results.prose.claims_n}} hold after it. The one that
fails out of sample is the multi-day claim. Section 14 goes through what replicates and what does not."""),

("md", """## 0. Setup

The package `mfevt` holds the code, one module per stage of the paper. `config.yaml` holds every setting,
`paper/targets.json` the numbers I copied from the paper, and `reports/results.json` everything the run produced."""),

("code", """import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, pandas as pd
from IPython.display import Image, display

from mfevt import data, garch, evt, stattests, replicate as R
from mfevt.config import load_config, load_targets

cfg, tg = load_config(), load_targets()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
tab = lambda name: pd.DataFrame(res["tables"][name]["rows"])
fig = lambda name: display(Image(str(ROOT / "figures" / name)))
pd.set_option("display.width", 160)"""),

("md", """## 1. The paper in one page

A risk manager wants a number for tomorrow: the loss that will be beaten on only 1 day in 100 (the 99% VaR), and
the average loss on those bad days (the expected shortfall). Two facts get in the way. Volatility moves, so a calm
month and a crash month need different answers. And daily losses have fat tails, so the worst days are much worse
than a normal curve allows. In 1999 most methods dealt with one of these and ignored the other: historical
simulation and plain extreme value theory ignore the moving volatility, and GARCH with normal errors ignores the
fat tails.

McNeil and Frey handle both. Their test, step by step:

1. Take the last n = {{config.method.window}} daily losses and fit an AR(1)-GARCH(1,1) model by normal pseudo
   maximum likelihood (Section 2.1, equations 4 and 5). This gives tomorrow's mean and volatility and a set of
   standardised residuals that should be close to independent.
2. Fit a generalised Pareto distribution (GPD) to the k = {{config.method.k}} largest residuals, using the
   (k+1)th largest as the threshold (Section 2.2, equations 9 and 10; Table 1 shows one such fit).
3. VaR is the GARCH mean plus the GARCH volatility times the GPD quantile; expected shortfall uses the GPD's tail
   mean in the same way (equations 2 and 3, Section 4).
4. Repeat every day and count how often the next day's loss beats the forecast. Under a correct model the count is
   binomial (Section 3, Table 2). Test the expected shortfall forecasts with a bootstrap (Section 4.3, Table 4).
5. For 5 and 10 day horizons, simulate the fitted model forward and fit a second GPD to the simulated sums, and
   compare with scaling the one-day VaR by the square root of the horizon (Section 5, Table 5).

```
for each day t:
    window = losses[t-1000 .. t-1]
    fit AR(1)-GARCH(1,1)          -> mu[t], sigma[t], residuals z
    u = z(101); fit GPD(xi, beta) to the 100 largest z minus u
    z_q = u + beta/xi * (((1-q)/(k/n))^(-xi) - 1)        # equation (10)
    VaR[t] = mu[t] + sigma[t] * z_q
    ES[t]  = mu[t] + sigma[t] * E[Z | Z > z_q]
    violation[t] = losses[t] > VaR[t]
binomial test on the violation count; bootstrap test on (loss - ES)/sigma on violation days
```

The paper's headline: across five series and three levels, its method is never rejected (Table 2), while GARCH with
normal errors fails {{targets.headline.cnorm_failures_all_series}} times and unconditional EVT
{{targets.headline.uevt_failures_all_series}} times; normal expected shortfall is always rejected (Table 4); and
Monte Carlo beats square-root-of-time in {{targets.headline.table5_mc_closer}} of {{targets.headline.table5_cells}}
multi-day backtests (Table 5).

What is the same and what is different here:

| | Paper | This replication |
|---|---|---|
| Series | S&P 500, DAX, BMW, $/£, gold | S&P 500 and $/£ (the other three are not free for those years) |
| S&P 500 data | daily index, Jan 1960 to Jun 1993 | Yahoo ^GSPC close, same dates |
| $/£ data | Jan 1980 to May 1996 | FRED DEXUSUK noon rate, same dates, US holidays carried forward |
| Window and tail | n = {{config.method.window}}, k = {{config.method.k}} | the same |
| GARCH fit | AR(1)-GARCH(1,1), normal PML | the same (Python `arch` package) |
| Table 1 window | "an arbitrary thousand day excerpt", no dates | dates read off Figure 1, checked for sensitivity |
| Expected shortfall formula | printed on a page my copy cuts off | derived from equation (14) and checked on Table 3 |
| Extension | none | the same code on 1993/96 to 2026 |

Background I leaned on from my own library: Tsay, Analysis of Financial Time Series (3rd ed.), Chapter 7, for VaR
under GARCH (7.3), multi-period VaR and the square-root rule (7.3.1, 7.6.2), quantiles from order statistics
(7.4.1), expected shortfall (7.2.3) and the peaks-over-threshold method with the GPD (7.7); and Wasserman, All of
Statistics, Chapter 8, for the bootstrap behind Table 4."""),

("md", """## 2. The data

Two free series cover the paper's dates. The S&P 500 comes from Yahoo Finance and the dollar-sterling rate from
FRED. Both are downloaded by `mfevt.data` and cached in `data/` with the download date in `data/SOURCES.json`. A
loss is minus 100 times the daily log return, so a positive number is a percentage fall. FRED leaves US holidays
blank; I carry the previous rate forward so every weekday has a value, which gives a zero loss on those days. The
cell below loads both series and prints their size, the worst day and how fat the tails are."""),

("code", """x = {s: data.replication_losses(s, cfg) for s in R.SERIES}
display(pd.DataFrame(res["data"]).T)
display(pd.concat({R.SERIES[s]: x[s].sample(4, random_state=1).sort_index() for s in R.SERIES}).to_frame())"""),

("md", """The S&P 500 has {{results.prose.n_sp:,}} daily losses and sterling {{results.prose.n_gbp:,}}. The worst S&P day is
{{results.data.sp500.worst_date}}, a loss of {{results.data.sp500.worst_loss:.1f}}%, the October 1987 crash. Excess
kurtosis is {{results.data.sp500.excess_kurtosis:.0f}} for the S&P 500 (zero for a normal distribution) and
{{results.data.gbp.excess_kurtosis:.1f}} for sterling. Most of the S&P number comes from that one day, but without
it the figure is still {{results.data.sp500.excess_kurtosis_ex_worst:.1f}}, so both series are far from normal."""),

("md", """## 3. Design choices

Every setting is in `config.yaml`, committed before any new result was computed. Table 2 and a one-day extension
had been run in October 2026, so their tolerance rule was set after seeing them; the file says so.

| Choice | What I did | Why |
|---|---|---|
| Series | S&P 500 and $/£ only | the only two of the paper's five with free data for its dates |
| Window, tail size | n = {{config.method.window}}, k = {{config.method.k}} | the paper's values (Section 3) |
| Quantiles | {{config.method.quantiles}} | the paper's Table 2 |
| GARCH likelihood | normal (pseudo ML), no intercept in the mean | equations (4) and (5) |
| Conditional t benchmark | GARCH with Student t errors | the paper's third benchmark |
| Table 1 window | crash at day {{config.table1.crash_position}} of the window | measured from Figure 1; the paper gives no dates |
| Bootstrap | {{config.expected_shortfall.bootstrap_reps:,}} draws, one-sided | Section 4.3 (Efron and Tibshirani's test) |
| Multi-day paths | {{config.multiday.n_paths}} per day, second GPD at the 101st order statistic | Section 5 |
| Simulation study | {{config.simulation.n_samples}} samples of {{config.simulation.n}} from t({{config.simulation.df}}) | Section 2.3 |
| Table 2 tolerance | counts within {{config.tolerance.count_sd_multiple}} binomial sd after rescaling | test lengths differ by a few days |
| Table 1 tolerance | xi and beta within {{config.tolerance.table1_se_multiple}} of the paper's standard errors, threshold within {{config.tolerance.table1_threshold_rel:.0%}} | the window is a guess, so exact digits are not expected |
| Seeds | fixed per stage in config | the run repeats exactly |

There is no training and test split in the usual sense. Each forecast uses only the {{config.method.window}} days
before it, the model is refit every day, and nothing is tuned: k and n come from the paper. A unit test checks that
changing the day being forecast does not change its forecast."""),

("md", """## 4. Stage one: GARCH on the 1987 window (Section 2.1, Figure 1)

The paper shows its method on one thousand-day stretch of the S&P 500 that contains the 1987 crash. It does not
give the dates, so I measured Figure 1: the crash spike sits at day {{config.table1.crash_position}} of the window
in both panels. The cell below cuts that window from my data and fits the AR(1)-GARCH(1,1) model by normal pseudo
likelihood. It prints the window's dates and the fitted parameters, and draws the losses and the fitted volatility,
which is the paper's Figure 1."""),

("code", """w = R.table1_window(x["sp500"], cfg)
g = garch.fit(w.to_numpy(), "normal")
print(f"window {w.index[0].date()} to {w.index[-1].date()}, {len(w)} days")
print(f"phi = {g.phi:.4f}, alpha0 = {g.a0:.4f}, alpha1 = {g.a1:.4f}, beta = {g.b:.4f}, alpha1 + beta = {g.a1 + g.b:.4f}")
fig("fig1_window_1987.png")"""),

("md", """The window runs from {{results.table1.start}} to {{results.table1.end}}. The fitted persistence, alpha1 plus
beta, is {{results.table1.garch.persistence:.3f}}, just under one, so a shock to volatility fades slowly, as is
usual for daily stock returns. The fitted volatility peaks at {{results.table1.garch.peak_sigma:.1f}}% right after
the crash and takes months to settle, which matches the lower panel of the paper's Figure 1. The paper does
not print its GARCH parameters, so the shape of this curve is the only check at this stage."""),

("md", """## 5. Stage two: the GPD tail of the residuals (Table 1)

The GARCH residuals should be close to independent, but their tails are still fatter than normal. The paper fits a
GPD to the 100 largest residuals on each side, above the 101st largest, by maximum likelihood, with standard errors
from the observed information. I do the same and set my numbers next to Table 1. Because the window's dates are my
reading of a figure, I also refit with the window moved {{results.prose.t1_sens_offsets}} days, to see how much
that guess matters."""),

("code", """display(tab("table1"))
display(pd.DataFrame(res["table1"]["sensitivity"]).round(3))
fig("fig4_tail_fit.png")"""),

("md", """Shape and scale match well. On the loss side my xi is {{results.table1.losses.xi:.3f}} against the paper's
{{targets.table1.losses.xi}}, {{results.prose.t1_xi_gap_se:.2f}} of its standard errors away, and beta is
{{results.prose.t1_beta_gap_se:.2f}} standard errors away. The gain side is just as close. The loss threshold is the
one registered check that fails: {{results.table1.losses.threshold:.3f}} against {{targets.table1.losses.threshold}},
{{results.prose.t1_thr_gap_pct:.1f}}%, outside the {{config.tolerance.table1_threshold_rel:.0%}} tolerance. In total
{{results.prose.t1_ok}} of {{results.prose.t1_checks}} checks pass.

My window guess is not the reason. Moving the window ten days either way keeps the loss threshold between
{{results.prose.t1_sens_thr_lo:.3f}} and {{results.prose.t1_sens_thr_hi:.3f}}. The two thresholds also miss in
opposite directions (losses low, gains high), which looks like the residuals are shifted rather than scaled. As a
post-hoc check, chosen after seeing this gap, I refit with an intercept in the mean equation. The loss tail then
gives a threshold of {{results.prose.ph_loss_u:.3f}}, xi {{results.prose.ph_loss_xi:.3f}} and beta
{{results.prose.ph_loss_beta:.3f}}, very close to Table 1, but the gain threshold falls to
{{results.prose.ph_gain_u:.3f}}, further from the paper's {{targets.table1.gains.threshold}}. So the paper probably
centred the data in some way that equation (5) does not show. I keep the model as printed.

The chart shows why the GPD is needed: the normal curve falls far below the largest residuals, while the GPD and a
t distribution with about four degrees of freedom both follow them."""),

("md", """## 6. Expected shortfall against VaR (Table 3)

Expected shortfall is the average loss beyond the VaR. With a GPD tail its ratio to the quantile has a closed form.
The paper prints it on a page my copy cuts off, so I derived it from equation (14): the excesses over z_q are again
GPD, with scale beta + xi (z_q - u), so E[Z | Z > z_q] = z_q / (1 - xi) + (beta - xi u) / (1 - xi). Table 3 is pure
arithmetic on Table 1's parameters, so if my formula is the paper's it must reproduce Table 3 to the printed digits.
The cell computes it from the paper's parameters, from mine, and for a normal tail."""),

("code", """p = tg["table1"]["losses"]
tail = evt.GPDTail(u=p["threshold"], xi=p["xi"], beta=p["beta"], k=cfg["method"]["k"], n=cfg["method"]["window"])
qs = tg["table3"]["q"]
print("GPD ratio from the paper's Table 1:", [round(float(tail.expected_shortfall(q) / tail.quantile(q)), 3) for q in qs])
print("normal ratio:                     ", [round(float(evt.normal_es_ratio(q)), 3) for q in qs])
tab("table3")"""),

("md", """From the paper's parameters the formula gives Table 3 exactly: the largest gap from a printed value is
{{results.table3.max_abs_diff:.4f}}, below the rounding of two decimals. So the derived formula is the paper's.
From my own Table 1 the 99% ratio is {{results.prose.t3_our_99:.2f}} against {{results.prose.t3_paper_99}}. Under a fat tail the average loss beyond the 99% VaR is
{{results.table3.gpd_from_paper_params.1:.2f}} times the VaR, and the ratio tends to 1 / (1 - xi) = {{results.table3.gpd_limit:.2f}} far out in the tail. For a normal tail the
ratio falls towards 1, so a normal model understates expected shortfall even when it gets VaR right."""),

("md", """## 7. How many tail points? The simulation in Section 2.3 (Figure 5)

The paper uses k = 100 everywhere and justifies it with a simulation: draw {{config.simulation.n_samples}} samples
of {{config.simulation.n}} points from a t distribution with {{config.simulation.df}} degrees of freedom, estimate
the 99% quantile with the GPD, the Hill estimator and historical simulation, and compare bias and mean squared
error as k changes. It is too slow to run inside the notebook, so the cell reads the table `run_all` saved."""),

("code", """sim = pd.read_csv(ROOT / "reports" / "simulation_2_3.csv")
display(sim.pivot(index="k", columns="method", values="mse").round(4).T)
fig("fig5_threshold_simulation.png")"""),

("md", """The paper's three findings all come back. The GPD's error is lowest at k = {{results.prose.sim_gpd_k}}, close
to the paper's "about 100", and it hardly moves from k = 60 to 300 (at most {{results.prose.sim_gpd_robust_pct:.0f}}%
above its minimum). The Hill estimator is best at small k (lowest at k = {{results.prose.sim_hill_k}}) and then
breaks down; by k = 160 its error is {{results.prose.sim_hill_blowup:.0f}} times its minimum. Historical simulation's
error is {{results.prose.sim_hs_over_gpd:.2f}} times the GPD's best. So k = 100 is a safe choice for the GPD, and the
choice of k matters far less for it than for Hill."""),

("md", """## 8. The daily backtest (Table 2)

This is the main test. For every day of the test period I refit the GARCH model and the GPD on the previous
{{config.method.window}} days and forecast the next day's VaR in four ways: the paper's method (conditional EVT),
GARCH with normal errors, GARCH with t errors, and a GPD fitted to the raw losses (unconditional EVT). A violation
is a day when the loss beats the forecast. If a method is right, violations are binomial with probability 1 - q, and
the paper reports the two-sided binomial p-value. The daily fits are saved in `reports/`; the cell recounts the
violations from them live and checks the recount against `results.json`."""),

("code", """bt = {s: pd.read_csv(ROOT / "reports" / f"backtest_{s}_replication.csv.gz", index_col=0, parse_dates=True) for s in R.SERIES}
live = {s: R.violations_table(bt[s], cfg) for s in R.SERIES}
assert all(live[s]["cells"] == res["replication"]["table2"][s]["cells"] for s in R.SERIES)
print({R.SERIES[s]: (live[s]["first"], live[s]["last"], live[s]["n_test"]) for s in R.SERIES})
tab("table2_replication")   # each cell: mine (p-value) / paper (p-value)"""),

("md", """My test periods have {{results.prose.test_sp:,}} S&P days and {{results.prose.test_gbp:,}} sterling days against
the paper's {{results.prose.paper_test_sp:,}} and {{results.prose.paper_test_gbp:,}}; the sources skip slightly
different holidays. After rescaling to the paper's length, all {{results.prose.t2_2sd}} of {{results.prose.t2_cells}}
counts are within two binomial standard deviations of the paper's and {{results.prose.t2_1sd}} within one. The
farthest is {{results.prose.t2_worst_cell}} ({{results.prose.t2_worst_ours}} against
{{results.prose.t2_worst_paper}}).

The verdicts agree in {{results.prose.t2_same}} of {{results.prose.t2_cells}} cells. The one that differs is
{{results.prose.t2_mismatch}}, a p-value right at the 5% line in both versions. The pattern is the paper's:
conditional EVT is never rejected; GARCH with normal errors is rejected in
{{results.prose.rep_cnorm_rejected}} cells, every 99% and 99.5% cell, because its tail is too thin; the t model and
unconditional EVT pass here but sit closer to the edge."""),

("md", """## 9. The October 1987 crash up close (Figures 6 to 8)

A count over 30 years can hide how a method behaves when it matters. The paper zooms in on the crash. The figure
shows the S&P losses from September 1987, the two EVT forecasts at 99%, and the days each method was beaten."""),

("code", """print(bt["sp500"].loc["1987-10-15":"1987-10-23", ["loss", "sigma", "var_cevt_0.99", "var_uevt_0.99", "var_cnorm_0.99"]].round(2))
fig("fig6_crash_1987.png")"""),

("md", """On 19 October 1987 the loss was {{results.october_crash.loss:.1f}}%. The paper's method had forecast a 99% VaR
of {{results.october_crash.cevt_var99:.1f}}% and unconditional EVT {{results.october_crash.uevt_var99:.1f}}%; nothing
built on the previous thousand days could have expected a fall that size. The two methods part ways on the
following days. The conditional forecast for the next day jumps to {{results.october_crash.cevt_var99_next:.1f}}% and stays high
for weeks, so the aftershocks are mostly covered. The unconditional forecast barely moves, and its violations come
in clusters through the rest of 1987, which is why the paper conditions on volatility."""),

("md", """## 10. Testing expected shortfall (Table 4)

A VaR count says nothing about how large the losses are on violation days. Section 4.3 tests that. On each
violation day, take (loss minus forecast expected shortfall) divided by the forecast volatility. If the expected
shortfall is right these exceedance residuals have mean zero. The paper uses a one-sided bootstrap test against a
positive mean, because the danger is understating the loss. I run it with {{config.expected_shortfall.bootstrap_reps:,}}
draws for the GPD and the normal model."""),

("code", """display(tab("table4_replication"))
fig("fig9_es_residuals.png")"""),

("md", """The GPD p-values give the paper's verdict in {{results.prose.t4_same}} of {{results.prose.t4_cells}} cells:
rejected at 99% and 99.5% on the S&P 500, where the paper also rejects, and not rejected for sterling. The normal
model's p-values are never above {{results.prose.t4_normal_max_p_rep:.4f}}, so it fails everywhere, as the paper
says. The chart shows why: on sterling at 95% the normal model's residuals average well above zero, so on bad days
the loss is larger than it predicted, while the GPD residuals centre on zero."""),

("md", """## 11. Multi-day VaR (Table 5)

Regulators asked for 10-day VaR. The common shortcut multiplies the one-day number by the square root of 10, which is
only right if returns are independent and normal. The paper instead simulates {{config.multiday.n_paths}} paths of
the fitted GARCH model forward from each day, drawing the shocks from the residuals with GPD tails glued on
(Section 5's algorithm), and fits a second GPD to the simulated sums. I compare both methods with the realised 5 and
10 day losses. The comparisons overlap, so as in the paper there is no formal test, just counts against the expected
number."""),

("code", """display(tab("table5_replication"))
fig("fig_table5_multiday.png")"""),

("md", """The Monte Carlo method is closer to the expected count in {{results.prose.t5_rep_mc_closer}} of
{{results.prose.t5_cells}} cells on the paper's period, and my winner matches the paper's in all
{{results.prose.t5_same_winner}}. On the S&P 500 the square-root rule is badly wrong, with roughly twice the expected
number of 99% violations: daily volatility does not stay at today's level for ten days, and the GARCH paths account
for that. For sterling both methods are close and the square-root rule does slightly better at 99%, which the paper
also found. The right panel is the post-1993 result in Section 13."""),

("md", """## 12. My check: do violations come in clusters?

The binomial test only counts. A method can have the right count and still be wrong if its violations bunch
together, because then a bad day predicts another one. I add the Christoffersen (1998) independence test, which asks
whether a violation today changes the chance of one tomorrow, on the 99% forecasts of both periods."""),

("code", """tab("independence")   # each cell: back-to-back violations (p-value)"""),

("md", """On the paper's period the conditional methods show no clustering (p = {{results.prose.ind_rep_cevt_p_sp:.2f}}
for the paper's method on the S&P 500), while unconditional EVT clusters strongly (p below 0.001): a forecast that ignores volatility gets hit several days in a row, as in October 1987. After 1993 the
paper's method shows some clustering on the S&P 500 ({{results.prose.ind_ext_cevt_b2b_sp}} back-to-back violations,
p = {{results.prose.ind_ext_cevt_p_sp:.3f}}), so even a daily refit can lag the fastest volatility spikes, like
those of 2008 and 2020."""),

("md", """## 13. Extension: the same method after the paper (1993/96 to 2026)

The paper's tests end in 1993 and 1996. The cell below shows Tables 2, 4 and 5 for the S&P 500 from
{{results.prose.ext_first_sp}} and for sterling from {{results.prose.ext_first_gbp}}, both to
{{results.prose.ext_last}}, with the same code and settings. Each starts with {{config.method.window}} days of
history before its first forecast, so nothing before the paper's end date is reused as a test day. This part was
pre-registered blind (except the one-day Table 2, run in October)."""),

("code", """display(tab("table2_extension"))
display(tab("table4_extension"))
display(tab("table5_extension"))
fig("fig_extension_rates.png")"""),

("md", """The daily result holds up. Over {{results.prose.ext_test_sp:,}} S&P days and {{results.prose.ext_test_gbp:,}}
sterling days the paper's method is rejected in {{results.prose.ext_cevt_rejected}} of 6 cells (lowest p
{{results.prose.ext_cevt_min_p:.3f}}), while GARCH with normal errors is rejected in
{{results.prose.ext_cnorm_rejected}}, the t model in {{results.prose.ext_ct_rejected}} and unconditional EVT in
{{results.prose.ext_uevt_rejected}}. The t model passed every cell on the paper's period but now fails in all three S&P
500 cells. The rolling chart shows where all the methods struggle: 2008 to 2009 and 2020, when even the
conditional EVT violation rate climbs above 1% for a while.

Expected shortfall mostly holds too: the GPD residuals are rejected in {{results.prose.t4_gpd_rejected_ext}} of 6
cells and the normal model in all of them.

The multi-day claim does not hold. After 1993 the Monte Carlo method is closer to the expected count in only
{{results.prose.t5_ext_mc_closer}} of {{results.prose.t5_cells}} cells, and it overshoots: too many violations in
every cell, worst at 99%. The square-root rule, so poor on 1960 to 1993, is now much closer to right. One reason I can see
is that the post-1993 S&P has short volatility bursts that fade within days; GARCH paths carry today's high
volatility forward and the second GPD, fitted to only {{config.multiday.n_paths}} simulated sums, adds noise at 99%.
I have not tested this explanation, so I report the failure as it is."""),

("code", """tab("claims")"""),

("md", """## 14. Re-evaluation

I went back through the paper section by section, checked each step of the code against the section or equation
it implements, and set every target next to my result. This is what came out of that pass.

### What replicates

The core result replicates on both free series. The daily backtest gives the paper's verdict in
{{results.prose.t2_same}} of {{results.prose.t2_cells}} cells with every count within two standard deviations; the
expected shortfall test agrees in {{results.prose.t4_same}} of {{results.prose.t4_cells}}; the multi-day winner in
{{results.prose.t5_same_winner}} of {{results.prose.t5_cells}}; Table 3 to the printed digits; and the simulation
study's three findings. All {{results.prose.claims_n}} claims hold on the paper's period. Out of sample, the one-day
VaR and expected shortfall results still hold.

### What does not replicate

- Table 1's loss threshold is {{results.prose.t1_thr_gap_pct:.1f}}% off, outside my registered tolerance, while
  shape and scale are within it.
- One Table 2 cell gives the opposite verdict ({{results.prose.t2_mismatch}}).
- After 1993 the Monte Carlo multi-day method loses to the square-root rule in
  {{results.prose.t5_ext_sqrt_closer}} of {{results.prose.t5_cells}} cells, so the paper's Section 5 claim fails out
  of sample.

### Why, in order of how much I think it matters

1. The multi-day failure comes from the data after 1993: the same code reproduces the paper's multi-day winners
   on its own period. Something about volatility after 1993 makes GARCH paths overstate the
   persistence of high-volatility days.
2. The Table 1 threshold gap most likely comes from how the paper centred the series. With an intercept the loss
   side matches almost exactly; without it, the gains side does. The paper's printed model has no intercept, so I
   cannot tell which version produced Table 1.
3. Data and test length. My S&P series is Yahoo's close and my sterling series is the FRED noon rate; the paper's
   sources are not named. A dozen days' difference in length is enough to move a p-value near 5% across the line.
4. Only two of five series. The paper's claims are pooled over five; I test them on two, so a claim like "{{targets.headline.table5_mc_closer}} of
   {{targets.headline.table5_cells}}" is tested as a majority of {{results.prose.t5_cells}}.

### What I got wrong along the way

The October version stopped at Table 2 and typed every number by hand. I first read the missing page as hiding a
formula I could not recover; equation (14) gave it in one line, and Table 3 confirmed it. My first simulation chart
used a linear scale on which the GPD and historical simulation could not be told apart. All of it is in HISTORY.md.

### Against my proposal

| Proposal step | Status |
|---|---|
| Table 1 on the 1987 window | done; {{results.prose.t1_ok}} of {{results.prose.t1_checks}} checks pass |
| Table 3 | done; matches to the printed digits |
| Section 2.3 simulation | done; all three findings hold |
| Table 2, both series | done; {{results.prose.t2_same}} of {{results.prose.t2_cells}} verdicts |
| Table 4 | done; {{results.prose.t4_same}} of {{results.prose.t4_cells}} verdicts |
| Table 5 | done; {{results.prose.t5_same_winner}} of {{results.prose.t5_cells}} winners |
| Christoffersen test, window sensitivity, 1993-2026 extension | done |
| DAX, BMW, gold | not done; no free data for the paper's years |

### Changes after pre-registration

None to the design. The intercept fit in Section 5 is a post-hoc check added after seeing the threshold gap, and
it is reported beside the registered result, not instead of it.

### The ML life cycle, item by item

| Step | Where |
|---|---|
| Question | Section 1: does GARCH plus EVT give honest one-day and multi-day tail forecasts? |
| Data and profiling | Section 2 |
| Cleaning | Section 2: holidays carried forward for sterling; nothing else removed |
| Time order, no look-ahead | every forecast uses only the previous {{config.method.window}} days; unit test |
| Baselines | conditional normal, conditional t, unconditional EVT |
| Tuning | none; n and k fixed by the paper, k checked by the Section 2.3 simulation |
| Uncertainty | binomial p-values, bootstrap p-values, standard errors in Table 1 |
| Stress periods | October 1987 (Section 9), 2008 and 2020 (Section 13) |
| Out-of-sample test | Section 13, run once with the registered settings |
| Overfitting check | nothing was fitted to the test days; window sensitivity in Section 5 |
| Fairness, monitoring | not applicable: no people are scored and nothing is deployed |

### If I took this further

Test the multi-day explanation directly, by comparing the simulated and realised persistence of volatility after
1993. Add the 2016 Basel backtest for expected shortfall alongside the paper's bootstrap. Try the paper's method on
a portfolio rather than one index."""),

("md", """## 15. Wrap up

Can a bank forecast its worst days this way? For one day ahead, yes, and the evidence is strong. GARCH plus a GPD
tail passes the paper's backtest in every cell on both free series, over the paper's years and over the thirty
years since, while GARCH with normal errors fails every high-level cell in both periods. Its expected shortfall
forecasts are mostly right where the normal model's never are. For ten days ahead the paper's Monte Carlo method
beat the square-root rule before 1993 but not after it, so that part of the paper does not carry over to newer
data. The main caveat is coverage: two of the paper's five series, and a Table 1 window I had to infer from a
figure."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
