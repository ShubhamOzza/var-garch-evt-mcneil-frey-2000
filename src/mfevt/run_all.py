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


def prose(res: dict, tg: dict, cfg: dict) -> dict:
    """Flat values for the text of the notebook, README and project page (template tokens cannot address keys
    such as "0.95", so every number the prose needs gets a plain name here)."""
    rep, ext, t1, sim = res["replication"], res["extension"], res["table1"], res["simulation"]
    a = cfg["tolerance"]["alpha"]
    mism = [f"{R.SERIES[s]}, q = {r['q']:g}, {R.METHODS[r['method']].lower()}: {r['ours']} ({r['p_ours']:.2f}) against "
            f"{r['paper']} ({r['p_paper']:.2f})"
            for s in R.SERIES for r in rep["table2_vs_paper"][s]["rows"] if not r["same_verdict"]]
    worst = max((abs(r["gap_sd"]), R.SERIES[s], r) for s in R.SERIES for r in rep["table2_vs_paper"][s]["rows"])

    def rejected(period, m, qs=("0.95", "0.99", "0.995")):
        return int(sum(res[period]["table2"][s]["cells"][q][m][1] <= a for s in R.SERIES for q in qs))

    def es_p(period, m):
        return [res[period]["table4"][s][q][m]["p"] for s in R.SERIES for q in res[period]["table4"][s]]

    sens = t1["sensitivity"]
    out = {
        "n_sp": res["data"]["sp500"]["n_losses"], "n_gbp": res["data"]["gbp"]["n_losses"],
        "test_sp": rep["table2"]["sp500"]["n_test"], "test_gbp": rep["table2"]["gbp"]["n_test"],
        "paper_test_sp": tg["table2"]["series"]["sp500"]["n_test"], "paper_test_gbp": tg["table2"]["series"]["gbp"]["n_test"],
        "ext_test_sp": ext["table2"]["sp500"]["n_test"], "ext_test_gbp": ext["table2"]["gbp"]["n_test"],
        "ext_first_sp": ext["table2"]["sp500"]["first"], "ext_first_gbp": ext["table2"]["gbp"]["first"],
        "ext_last": ext["table2"]["sp500"]["last"],
        "t1_ok": t1["n_ok"], "t1_checks": 6,
        "t1_thr_gap_pct": t1["checks"]["losses"]["threshold_gap_pct"],
        "t1_xi_gap_se": t1["checks"]["losses"]["xi_gap_in_se"], "t1_beta_gap_se": t1["checks"]["losses"]["beta_gap_in_se"],
        "t1_sens_xi_lo": min(x["xi_losses"] for x in sens), "t1_sens_xi_hi": max(x["xi_losses"] for x in sens),
        "t1_sens_thr_lo": min(x["threshold_losses"] for x in sens), "t1_sens_thr_hi": max(x["threshold_losses"] for x in sens),
        "t1_sens_offsets": f"{min(cfg['table1']['sensitivity_offsets'])} to +{max(cfg['table1']['sensitivity_offsets'])}",
        "ph_loss_u": t1["post_hoc_constant"]["losses"]["threshold"], "ph_loss_xi": t1["post_hoc_constant"]["losses"]["xi"],
        "ph_loss_beta": t1["post_hoc_constant"]["losses"]["beta"], "ph_gain_u": t1["post_hoc_constant"]["gains"]["threshold"],
        "ph_gain_xi": t1["post_hoc_constant"]["gains"]["xi"], "ph_gain_beta": t1["post_hoc_constant"]["gains"]["beta"],
        "t3_our_99": res["table3"]["gpd_from_our_params"][1], "t3_paper_99": tg["table3"]["gpd"][1],
        "t2_same": rep["table2_summary"]["n_same_verdict"], "t2_cells": rep["table2_summary"]["n_cells"],
        "t2_1sd": rep["table2_summary"]["n_within_1sd"], "t2_2sd": rep["table2_summary"]["n_within_2sd"],
        "t2_mismatch": "; ".join(mism) if mism else "none",
        "t2_worst_gap_sd": worst[0], "t2_worst_cell": f"{worst[1]}, q = {worst[2]['q']:g}, {R.METHODS[worst[2]['method']].lower()}",
        "t2_worst_ours": worst[2]["ours"], "t2_worst_paper": worst[2]["paper"],
        "rep_cnorm_rejected": rejected("replication", "cnorm"), "rep_uevt_rejected": rejected("replication", "uevt"),
        "rep_cevt_rejected": rejected("replication", "cevt"), "rep_ct_rejected": rejected("replication", "ct"),
        "ext_cnorm_rejected": rejected("extension", "cnorm"), "ext_uevt_rejected": rejected("extension", "uevt"),
        "ext_cevt_rejected": rejected("extension", "cevt"), "ext_ct_rejected": rejected("extension", "ct"),
        "ext_cevt_min_p": min(res["extension"]["table2"][s]["cells"][q]["cevt"][1] for s in R.SERIES
                              for q in res["extension"]["table2"][s]["cells"]),
        "t4_same": rep["table4_vs_paper"]["n_same_verdict"], "t4_cells": rep["table4_vs_paper"]["n_cells"],
        "t4_normal_max_p_rep": max(es_p("replication", "cnorm")), "t4_normal_max_p_ext": max(es_p("extension", "cnorm")),
        "t4_gpd_min_p_ext": min(es_p("extension", "cevt")),
        "t4_gpd_rejected_ext": int(sum(p <= a for p in es_p("extension", "cevt"))),
        "t4_gpd_rejected_rep": int(sum(p <= a for p in es_p("replication", "cevt"))),
        "t5_same_winner": rep["table5_vs_paper"]["n_same_winner"], "t5_cells": rep["table5_vs_paper"]["n_cells"],
        "t5_rep_mc_closer": rep["claims"]["c5_closer"], "t5_ext_mc_closer": ext["claims"]["c5_closer"],
        "t5_ext_sqrt_closer": ext["claims"]["c5_cells"] - ext["claims"]["c5_closer"],
        "claims_rep": rep["claims"]["n_hold"], "claims_ext": ext["claims"]["n_hold"], "claims_n": len(cfg["claims"]),
        "ind_rep_uevt_p_sp": rep["independence"]["sp500"]["uevt"]["p"], "ind_rep_cevt_p_sp": rep["independence"]["sp500"]["cevt"]["p"],
        "ind_ext_cevt_p_sp": ext["independence"]["sp500"]["cevt"]["p"], "ind_ext_cevt_p_gbp": ext["independence"]["gbp"]["cevt"]["p"],
        "ind_ext_uevt_p_sp": ext["independence"]["sp500"]["uevt"]["p"],
        "ind_ext_cevt_b2b_sp": ext["independence"]["sp500"]["cevt"]["back_to_back"],
        "sim_gpd_k": sim["gpd_argmin_k"], "sim_hill_k": sim["hill_argmin_k"], "sim_truth": sim["truth"],
        "sim_hs_over_gpd": sim["hs_mse"] / sim["gpd_min_mse"], "sim_hill_blowup": sim["hill_min_mse_k160_plus"] / sim["hill_min_mse"],
        "sim_gpd_robust_pct": 100 * sim["gpd_max_rel_above_min_60_300"],
    }
    return out


def main(refit: bool = False) -> dict:
    cfg, tg = load_config(), load_targets()
    res: dict = {}
    x = {s: data.replication_losses(s, cfg) for s in R.SERIES}
    xe = {s: data.extension_losses(s, cfg) for s in R.SERIES}
    res["data"] = {s: {"n_losses": len(x[s]), "first": str(x[s].index[0].date()), "last": str(x[s].index[-1].date()),
                       "worst_loss": float(x[s].max()), "worst_date": str(x[s].idxmax().date()),
                       "excess_kurtosis": float(x[s].kurt()), "skew": float(x[s].skew()),
                       "excess_kurtosis_ex_worst": float(x[s].drop(x[s].idxmax()).kurt())} for s in R.SERIES}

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

    res["prose"] = prose(res, tg, cfg)

    figures.window_1987(R.table1_window(x["sp500"], cfg))
    figures.tails(R.table1_window(x["sp500"], cfg), cfg["method"]["k"])
    figures.simulation(sim)
    figures.crash_1987(bt["sp500"])
    figures.es_residuals(bt["gbp"], "$/£ 1980-1996")
    figures.extension_rates({"S&P 500, Jul 1993 - Sep 2026": bte["sp500"], "$/£, Jun 1996 - Sep 2026": bte["gbp"]})
    figures.multiday({"Paper's period (1960-1993, 1980-1996)": rep["table5"],
                      "After the paper (1993/96 to 2026)": res["extension"]["table5"]}, R.SERIES)

    out = ROOT / "reports" / "results.json"
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    print("wrote", out.relative_to(ROOT))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    main(refit=ap.parse_args().refit)
