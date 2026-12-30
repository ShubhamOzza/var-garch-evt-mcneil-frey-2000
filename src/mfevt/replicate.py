"""Build every table of the paper from the data and the daily backtests, next to the paper's numbers, and score
each against the tolerance and claims registered in config.yaml."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evt, garch, stattests
from .config import load_config, load_targets

METHODS = {"cevt": "Conditional EVT", "cnorm": "Conditional normal", "ct": "Conditional t", "uevt": "Unconditional EVT"}
SERIES = {"sp500": "S&P 500", "gbp": "$/£"}


def _qkey(q: float) -> str:
    return f"{q:g}"


# ---------------------------------------------------------------- Table 1 (Section 2.2)
def table1_window(x: pd.Series, cfg: dict, offset: int = 0) -> pd.Series:
    c = cfg["table1"]
    i = int(x.index.get_loc(pd.Timestamp(c["crash_date"])))
    start = i - c["crash_position"] + offset
    return x.iloc[start:start + cfg["method"]["window"]]


def table1(x: pd.Series, cfg: dict, tg: dict) -> dict:
    k = cfg["method"]["k"]
    tol = cfg["tolerance"]

    def fit_window(offset, constant=False):
        w = table1_window(x, cfg, offset)
        g = garch.fit(w.to_numpy(), "normal", constant=constant)
        out = {"start": str(w.index[0].date()), "end": str(w.index[-1].date()),
               "garch": {"phi": g.phi, "a0": g.a0, "a1": g.a1, "b": g.b, "persistence": g.a1 + g.b,
                         "peak_sigma": float(np.nanmax(g.sigma_path))}}
        for side, z in (("losses", g.resid), ("gains", -g.resid)):
            tail = evt.fit_tail(z, k)
            se_xi, se_beta = evt.gpd_standard_errors(tail, z)
            out[side] = {"threshold": tail.u, "xi": tail.xi, "xi_se": se_xi, "beta": tail.beta, "beta_se": se_beta}
        return out, g

    main, g = fit_window(0)
    checks = {}
    for side in ("losses", "gains"):
        p, o = tg["table1"][side], main[side]
        checks[side] = {
            "threshold_ok": abs(o["threshold"] / p["threshold"] - 1) <= tol["table1_threshold_rel"],
            "xi_ok": abs(o["xi"] - p["xi"]) <= tol["table1_se_multiple"] * p["xi_se"],
            "beta_ok": abs(o["beta"] - p["beta"]) <= tol["table1_se_multiple"] * p["beta_se"],
            "xi_gap_in_se": (o["xi"] - p["xi"]) / p["xi_se"],
            "beta_gap_in_se": (o["beta"] - p["beta"]) / p["beta_se"],
            "threshold_gap_pct": 100 * (o["threshold"] / p["threshold"] - 1),
        }
    main["checks"] = checks
    main["all_ok"] = all(v for s in checks.values() for kk, v in s.items() if kk.endswith("_ok"))
    main["n_ok"] = sum(v for s in checks.values() for kk, v in s.items() if kk.endswith("_ok"))
    sens = []
    for off in cfg["table1"]["sensitivity_offsets"]:
        o, _ = fit_window(off)
        sens.append({"offset": off, "xi_losses": o["losses"]["xi"], "beta_losses": o["losses"]["beta"],
                     "threshold_losses": o["losses"]["threshold"], "xi_gains": o["gains"]["xi"]})
    main["sensitivity"] = sens
    # Post-hoc check, added after seeing the threshold gap: the same fit with an intercept in the mean equation
    ph, _ = fit_window(0, constant=True)
    main["post_hoc_constant"] = {side: {kk: ph[side][kk] for kk in ("threshold", "xi", "beta")} for side in ("losses", "gains")}
    main["sens_xi_losses_range"] = [min(s["xi_losses"] for s in sens), max(s["xi_losses"] for s in sens)]
    return main


# ---------------------------------------------------------------- Table 3 (Section 4.2)
def table3(t1: dict, cfg: dict, tg: dict) -> dict:
    t3 = tg["table3"]
    qs = t3["q"]
    p = tg["table1"]["losses"]
    k, n = cfg["method"]["k"], cfg["method"]["window"]
    paper_tail = evt.GPDTail(u=p["threshold"], xi=p["xi"], beta=p["beta"], k=k, n=n)
    gpd = [float(paper_tail.expected_shortfall(q) / paper_tail.quantile(q)) for q in qs]
    nrm = [float(evt.normal_es_ratio(q)) for q in qs]
    o = t1["losses"]
    our_tail = evt.GPDTail(u=o["threshold"], xi=o["xi"], beta=o["beta"], k=k, n=n)
    ours = [float(our_tail.expected_shortfall(q) / our_tail.quantile(q)) for q in qs]
    diffs = [abs(a - b) for a, b in zip(gpd + nrm + [1 / (1 - p["xi"])], t3["gpd"] + t3["normal"] + [t3["gpd_limit"]])]
    return {"q": qs, "gpd_from_paper_params": gpd, "normal": nrm, "gpd_limit": 1 / (1 - p["xi"]),
            "gpd_from_our_params": ours, "our_limit": 1 / (1 - o["xi"]),
            "max_abs_diff": max(diffs), "pass": max(diffs) <= cfg["tolerance"]["table3_abs"]}


# ---------------------------------------------------------------- Section 2.3 simulation
def simulation_summary(sim: pd.DataFrame, cfg: dict) -> dict:
    tol = cfg["tolerance"]
    gpd = sim[sim.method == "GPD"].set_index("k")
    hill = sim[sim.method == "Hill"].set_index("k")
    hs = sim[sim.method == "HS"].iloc[0]
    k_star = int(gpd.mse.idxmin())
    robust = gpd.loc[(gpd.index >= 60) & (gpd.index <= 300), "mse"]
    hill_min, hill_kmin = float(hill.mse.min()), int(hill.mse.idxmin())
    hill_high = hill.loc[hill.index >= 160, "mse"].min()
    out = {"truth": sim.attrs.get("truth"), "gpd_argmin_k": k_star, "gpd_min_mse": float(gpd.mse.min()),
           "gpd_mse_k100": float(gpd.loc[100, "mse"]), "gpd_max_rel_above_min_60_300": float(robust.max() / gpd.mse.min() - 1),
           "hill_argmin_k": hill_kmin, "hill_min_mse": hill_min, "hill_min_mse_k160_plus": float(hill_high),
           "hs_mse": float(hs.mse), "hs_bias": float(hs.bias), "gpd_bias_k100": float(gpd.loc[100, "bias"])}
    lo, hi = tol["sim_gpd_argmin_range"]
    out["checks"] = {
        "gpd_argmin_in_range": lo <= k_star <= hi,
        "gpd_robust": out["gpd_max_rel_above_min_60_300"] <= tol["sim_gpd_robust_rel"],
        "hill_blows_up": hill_high >= (1 + tol["sim_hill_blowup_rel"]) * hill_min,
        "hs_worse_than_evt": out["hs_mse"] > max(out["gpd_min_mse"], hill_min),
    }
    out["all_ok"] = all(out["checks"].values())
    return out


# ---------------------------------------------------------------- Table 2 (Section 3)
def violations_table(bt: pd.DataFrame, cfg: dict) -> dict:
    out = {"n_test": len(bt), "first": str(bt.index[0].date()), "last": str(bt.index[-1].date()), "cells": {}}
    for q in cfg["method"]["quantiles"]:
        cell = {"expected": len(bt) * (1 - q)}
        for m in METHODS:
            v, p = stattests.binomial((bt.loss > bt[f"var_{m}_{q}"]).to_numpy(), q)
            cell[m] = [v, p]
        out["cells"][_qkey(q)] = cell
    return out


def compare_table2(ours: dict, paper: dict, cfg: dict) -> dict:
    tol = cfg["tolerance"]
    n_o, n_p = ours["n_test"], paper["n_test"]
    rows, n_match, n1, n2 = [], 0, 0, 0
    for qk, pc in paper["cells"].items():
        q = float(qk)
        sd = np.sqrt(n_p * q * (1 - q))
        for m in METHODS:
            v, p = ours["cells"][qk][m]
            pv, pp = pc[m]
            gap = (v * n_p / n_o - pv) / sd
            same = (p <= tol["alpha"]) == (pp <= tol["alpha"])
            n_match += same
            n1 += abs(gap) <= 1
            n2 += abs(gap) <= tol["count_sd_multiple"]
            rows.append({"q": q, "method": m, "ours": v, "p_ours": p, "paper": pv, "p_paper": pp,
                         "gap_sd": gap, "same_verdict": bool(same)})
    return {"rows": rows, "n_cells": len(rows), "n_same_verdict": int(n_match), "n_within_1sd": int(n1),
            "n_within_2sd": int(n2), "all_within_tol": n2 == len(rows)}


# ---------------------------------------------------------------- Table 4 (Section 4.3)
def es_table(bt: pd.DataFrame, cfg: dict) -> dict:
    e = cfg["expected_shortfall"]
    out = {}
    for q in cfg["method"]["quantiles"]:
        cell = {}
        for m in e["models"]:
            hit = bt.loss > bt[f"var_{m}_{q}"]
            r = ((bt.loss - bt[f"es_{m}_{q}"]) / bt.sigma)[hit].to_numpy()
            rng = np.random.default_rng([e["seed"], int(q * 1000), len(m)])
            cell[m] = {"n": int(hit.sum()), "mean_resid": float(r.mean()),
                       "p": stattests.bootstrap_mean_zero(r, e["bootstrap_reps"], rng)}
        out[_qkey(q)] = cell
    return out


# ---------------------------------------------------------------- Table 5 (Section 5)
def multiday_table(bt: pd.DataFrame, cfg: dict) -> dict:
    md = cfg["multiday"]
    out = {}
    for h in md["horizons"]:
        fwd = bt.loss[::-1].rolling(h).sum()[::-1]          # loss over days t .. t+h-1, forecast made at t-1
        ok = fwd.notna()
        cell = {"n_test": int(ok.sum())}
        for q in md["quantiles"]:
            exp = ok.sum() * (1 - q)
            mc = int((fwd[ok] > bt.loc[ok, f"mc_h{h}_{q}"]).sum())
            sq = int((fwd[ok] > bt.loc[ok, f"sqrt_h{h}_{q}"]).sum())
            cell[_qkey(q)] = {"expected": float(exp), "cevt": mc, "sqrt": sq,
                              "mc_closer": bool(abs(mc - exp) < abs(sq - exp))}
        out[f"h{h}"] = cell
    return out


def independence(bt: pd.DataFrame, cfg: dict) -> dict:
    q = cfg["christoffersen_q"]
    out = {}
    for m in METHODS:
        n11, p = stattests.christoffersen((bt.loss > bt[f"var_{m}_{q}"]).to_numpy())
        out[m] = {"back_to_back": n11, "p": p}
    return out


# ---------------------------------------------------------------- claims
def claims(t2: dict, t4: dict, t5: dict, cfg: dict) -> dict:
    a, a_es = cfg["tolerance"]["alpha"], cfg["tolerance"]["normal_es_alpha"]
    s = list(t2)
    c1 = all(t2[x]["cells"][qk]["cevt"][1] > a for x in s for qk in t2[x]["cells"])
    c2 = all(t2[x]["cells"][qk]["cnorm"][1] <= a for x in s for qk in ("0.99", "0.995"))
    c3 = all(t4[x][qk]["cnorm"]["p"] < a_es for x in s for qk in t4[x])
    c4 = all(t4[x][qk]["cevt"]["p"] > t4[x][qk]["cnorm"]["p"] for x in s for qk in t4[x])
    cells = [t5[x][h][qk]["mc_closer"] for x in s for h in t5[x] for qk in t5[x][h] if qk != "n_test"]
    c5 = sum(cells) > len(cells) / 2
    return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "c5_closer": int(sum(cells)), "c5_cells": len(cells),
            "n_hold": int(sum([c1, c2, c3, c4, c5]))}
