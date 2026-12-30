"""Section 2.3: bias and mean squared error of three estimators of the 0.99 quantile of a t(4) sample of 1,000
points, as the number of tail points k changes (the paper's Figure 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student_t

from . import evt
from .config import load_config


def _one_sample(j: int, cfg: dict) -> list[dict]:
    s = cfg["simulation"]
    rng = np.random.default_rng([s["seed"], j])
    z = student_t.rvs(s["df"], size=s["n"], random_state=rng)
    q = s["q"]
    rows = [{"sample": j, "k": 0, "method": "HS", "est": evt.empirical_quantile(z, q)}]
    for k in s["k_grid"]:
        if k <= s["n"] * (1 - q):          # the paper keeps only k > 1000(1 - q), so the target is past the threshold
            continue
        rows.append({"sample": j, "k": k, "method": "GPD", "est": float(evt.fit_tail(z, k).quantile(q))})
        rows.append({"sample": j, "k": k, "method": "Hill", "est": evt.hill_quantile(z, k, q)})
    return rows


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    s = cfg["simulation"]
    parts = Parallel(n_jobs=cfg["method"]["n_jobs"])(delayed(_one_sample)(j, cfg) for j in range(s["n_samples"]))
    est = pd.DataFrame([r for p in parts for r in p])
    truth = student_t.ppf(s["q"], s["df"])
    est["err"] = est["est"] - truth
    out = est.groupby(["method", "k"]).agg(bias=("err", "mean"), mse=("err", lambda e: np.mean(e ** 2))).reset_index()
    out.attrs["truth"] = float(truth)
    return out
