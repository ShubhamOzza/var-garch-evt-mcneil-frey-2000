# Research log

I kept this log while working on the replication. Each entry matches one commit, so the commit history and this file tell the same story.

## 1. Starting point

The repo already held an October 2026 version: one notebook that rebuilt the paper's Table 2 on the two series with free data (S&P 500 1960 to 1993, dollar-sterling 1980 to 1996), a close-up of October 1987, the Christoffersen independence test and a one-day backtest from 1993 to 2026. It matched the paper's accept or reject verdict in 23 of 24 cells.

That version covered about a third of the paper. Table 1, the threshold simulation in Section 2.3, the expected shortfall work (Tables 3 and 4) and the multi-day horizon (Table 5) were not there, there were no tests, and every number in the text was typed by hand. I read the paper again end to end and wrote down what has to be rebuilt (docs/proposal.md) and every number to compare against (paper/targets.json, with page and table).

Two things I found while reading:

- My PDF (the June 1999 version on Frey's page) is cut off at the bottom of pages 5, 14 and 24. Page 14 loses the closed form for E[Z | Z > z_q]. Equation (14) survives, so I will derive the formula and check it against Table 3.
- Table 1 comes from "an arbitrary thousand day excerpt" of the S&P 500 with no dates. I measured Figure 1 at 400 dpi: in both panels the crash spike sits at index 563 of the 1,000 days.

The old notebook moved to notebooks/_october_version.ipynb so its numbers can be compared with the new code. The tutor notes and LinkedIn draft are local only.
