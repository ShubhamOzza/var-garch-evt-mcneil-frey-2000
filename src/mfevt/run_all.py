"""Run the whole replication and write reports/results.json, the tables and the figures.

    python -m mfevt.run_all              use cached daily backtests in reports/ when present
    python -m mfevt.run_all --refit      refit every day from scratch (about 5 minutes on 8 cores)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import backtest, data, figures, replicate as R, simulation
from .config import ROOT, load_config, load_targets


def _r(v, d=2):
    return round(float(v), d)


def _fmt_cell(v, p):
    return f"{v} ({p:.2f})"


def build_tables(res: dict, tg: dict, cfg: dict) -> dict:
    T = {}
    t1 = res["table1"]
    T["table1"] = {"columns": ["Tail", "Threshold (paper)", "Threshold (mine)", "xi (paper)", "xi (mine)",
                               "beta (paper)", "beta (mine)"],
                   "rows": [{"Tail": side.capitalize(),
                             "Threshold (paper)": f"{tg['table1'][side]['threshold']:.3f}",
                             "Threshold (mine)": f"{t1[side]['threshold']:.3f}",
                             "xi (paper)": f"{tg['table1'][side]['xi']:.3f} ({tg['table1'][side]['xi_se']:.3f})",
                             "xi (mine)": f"{t1[side]['xi']:.3f} ({t1[side]['xi_se']:.3f})",
                             "beta (paper)": f"{tg['table1'][side]['beta']:.3f} ({tg['table1'][side]['beta_se']:.3f})",
                             "beta (mine)": f"{t1[side]['beta']:.3f} ({t1[side]['beta_se']:.3f})"}
                            for side in ("losses", "gains")]}
    t3 = res["table3"]
    T["table3"] = {"columns": ["q", "GPD (paper)", "GPD (from the paper's Table 1)", "GPD (from my Table 1)",
                               "Normal (paper)", "Normal (mine)"],
                   "rows": [{"q": f"{q:g}", "GPD (paper)": f"{tg['table3']['gpd'][i]:.2f}",
                             "GPD (from the paper's Table 1)": f"{t3['gpd_from_paper_params'][i]:.2f}",
                             "GPD (from my Table 1)": f"{t3['gpd_from_our_params'][i]:.2f}",
                             "Normal (paper)": f"{tg['table3']['normal'][i]:.2f}",
                             "Normal (mine)": f"{t3['normal'][i]:.2f}"} for i, q in enumerate(t3["q"])]}
    for period in ("replication", "extension"):
        rows = []
        for s, lab in R.SERIES.items():
            t2 = res[period]["table2"][s]
            for qk, cell in t2["cells"].items():
                row = {"Series": lab, "q": qk, "Expected": f"{cell['expected']:.0f}"}
                for m, ml in R.METHODS.items():
                    mine = _fmt_cell(*cell[m])
                    if period == "replication":
                        pv, pp = tg["table2"]["series"][s]["cells"][qk][m]
                        mine = f"{mine} / {pv} ({pp:.2f})"
                    row[ml] = mine
                rows.append(row)
        T[f"table2_{period}"] = {"columns": ["Series", "q", "Expected"] + list(R.METHODS.values()), "rows": rows}
        rows = []
        for s, lab in R.SERIES.items():
            for qk, cell in res[period]["table4"][s].items():
                row = {"Series": lab, "q": qk,
                       "GPD p (mine)": f"{cell['cevt']['p']:.2f}", "Normal p (mine)": f"{cell['cnorm']['p']:.3f}"}
                if period == "replication":
                    row["GPD p (paper)"] = f"{tg['table4'][s][qk]:.2f}"
                rows.append(row)
        cols = ["Series", "q", "GPD p (mine)"] + (["GPD p (paper)"] if period == "replication" else []) + ["Normal p (mine)"]
        T[f"table4_{period}"] = {"columns": cols, "rows": rows}
        rows = []
        for s, lab in R.SERIES.items():
            for h, cell in res[period]["table5"][s].items():
                for qk, c in cell.items():
                    if qk == "n_test":
                        continue
                    row = {"Series": lab, "Horizon": f"{h[1:]} days", "q": qk, "Expected": f"{c['expected']:.0f}",
                           "Monte Carlo (mine)": c["cevt"], "Square root of time (mine)": c["sqrt"]}
                    if period == "replication":
                        p = tg["table5"][h][s][qk]
                        row["Monte Carlo (paper)"] = p["cevt"]
                        row["Square root of time (paper)"] = p["sqrt"]
                    rows.append(row)
        cols = ["Series", "Horizon", "q", "Expected", "Monte Carlo (mine)"]
        cols += (["Monte Carlo (paper)"] if period == "replication" else []) + ["Square root of time (mine)"]
        cols += (["Square root of time (paper)"] if period == "replication" else [])
        T[f"table5_{period}"] = {"columns": cols, "rows": rows}
    rows = []
    for period, lab in (("replication", "Paper's period"), ("extension", "1993/96 to 2026")):
        for s, sl in R.SERIES.items():
            ind = res[period]["independence"][s]
            rows.append({"Period": lab, "Series": sl, **{ml: f"{ind[m]['back_to_back']} (p {ind[m]['p']:.3f})"
                                                        for m, ml in R.METHODS.items()}})
    T["independence"] = {"columns": ["Period", "Series"] + list(R.METHODS.values()), "rows": rows}
    rows = []
    for c, text in cfg["claims"].items():
        rows.append({"Claim": text,
                     "Paper's period": "holds" if res["replication"]["claims"][c] else "fails",
                     "1993/96 to 2026": "holds" if res["extension"]["claims"][c] else "fails"})
    T["claims"] = {"columns": ["Claim", "Paper's period", "1993/96 to 2026"], "rows": rows}
    return T


def main(refit: bool = False) -> dict:
    cfg, tg = load_config(), load_targets()
    res: dict = {}
    x = {s: data.replication_losses(s, cfg) for s in R.SERIES}
    xe = {s: data.extension_losses(s, cfg) for s in R.SERIES}
    res["data"] = {s: {"n_losses": len(x[s]), "first": str(x[s].index[0].date()), "last": str(x[s].index[-1].date()),
                       "worst_loss": float(x[s].max()), "worst_date": str(x[s].idxmax().date()),
                       "excess_kurtosis": float(x[s].kurt()), "skew": float(x[s].skew())} for s in R.SERIES}

    res["table1"] = R.table1(x["sp500"], cfg, tg)
    res["table3"] = R.table3(res["table1"], cfg, tg)
    sim = simulation.run(cfg)
    sim.to_csv(ROOT / "reports" / "simulation_2_3.csv", index=False)
    res["simulation"] = R.simulation_summary(sim, cfg)

    bt = {s: backtest.cached(f"{s}_replication", x[s], refit=refit) for s in R.SERIES}
    bte = {s: backtest.cached(f"{s}_extension", xe[s], cfg["extension"][s]["start"], refit=refit) for s in R.SERIES}
    for period, b in (("replication", bt), ("extension", bte)):
        p = {"table2": {s: R.violations_table(b[s], cfg) for s in R.SERIES},
             "table4": {s: R.es_table(b[s], cfg) for s in R.SERIES},
             "table5": {s: R.multiday_table(b[s], cfg) for s in R.SERIES},
             "independence": {s: R.independence(b[s], cfg) for s in R.SERIES}}
        p["claims"] = R.claims(p["table2"], p["table4"], p["table5"], cfg)
        res[period] = p
    rep = res["replication"]
    rep["table2_vs_paper"] = {s: R.compare_table2(rep["table2"][s], tg["table2"]["series"][s], cfg) for s in R.SERIES}
    rep["table2_summary"] = {k: int(sum(rep["table2_vs_paper"][s][k] for s in R.SERIES))
                             for k in ("n_cells", "n_same_verdict", "n_within_1sd", "n_within_2sd")}
    a = cfg["tolerance"]["alpha"]
    rep["table4_vs_paper"] = {
        "n_cells": 6,
        "n_same_verdict": int(sum((rep["table4"][s][qk]["cevt"]["p"] <= a) == (tg["table4"][s][qk] <= a)
                                  for s in R.SERIES for qk in tg["table4"][s])),
    }
    rep["table5_vs_paper"] = {
        "n_cells": 8,
        "n_same_winner": int(sum(
            rep["table5"][s][h][qk]["mc_closer"] == (abs(tg["table5"][h][s][qk]["cevt"] - tg["table5"][h][s][qk]["expected"])
                                                      < abs(tg["table5"][h][s][qk]["sqrt"] - tg["table5"][h][s][qk]["expected"]))
            for s in R.SERIES for h in ("h5", "h10") for qk in ("0.95", "0.99"))),
    }
    res["tables"] = build_tables(res, tg, cfg)
    res["october_crash"] = {
        "loss": float(bt["sp500"].loc["1987-10-19", "loss"]),
        "cevt_var99": float(bt["sp500"].loc["1987-10-19", "var_cevt_0.99"]),
        "cevt_var99_next": float(bt["sp500"].loc["1987-10-20", "var_cevt_0.99"]),
        "uevt_var99": float(bt["sp500"].loc["1987-10-19", "var_uevt_0.99"]),
    }

    figures.window_1987(R.table1_window(x["sp500"], cfg))
    figures.tails(R.table1_window(x["sp500"], cfg), cfg["method"]["k"])
    figures.simulation(sim)
    figures.crash_1987(bt["sp500"])
    figures.es_residuals(bt["gbp"], "$/£ 1980-1996")
    figures.extension_rates({"S&P 500, Jul 1993 - Sep 2026": bte["sp500"], "$/£, Jun 1996 - Sep 2026": bte["gbp"]})
    figures.multiday(rep["table5"], R.SERIES)

    out = ROOT / "reports" / "results.json"
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    print("wrote", out.relative_to(ROOT))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    main(refit=ap.parse_args().refit)
