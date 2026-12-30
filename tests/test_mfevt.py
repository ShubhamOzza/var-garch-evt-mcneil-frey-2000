import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy.stats import genpareto, norm

from mfevt import evt, garch, stattests
from mfevt.config import ROOT, load_config, load_targets

PY = sys.executable


# ---------- closed forms (synthetic data is fine here: these are unit tests of formulas)
def test_gpd_quantile_matches_scipy():
    tail = evt.GPDTail(u=1.2, xi=0.25, beta=0.6, k=100, n=1000)
    for q in (0.95, 0.99, 0.995):
        p_exceed_u = 0.1
        cond = 1 - (1 - q) / p_exceed_u                     # P(excess <= y | Z > u)
        assert tail.quantile(q) == pytest.approx(1.2 + genpareto.ppf(cond, 0.25, scale=0.6), rel=1e-10)


def test_gpd_expected_shortfall_matches_numerical_integral():
    tail = evt.GPDTail(u=1.215, xi=0.224, beta=0.568, k=100, n=1000)
    for q in (0.95, 0.99):
        zq = float(tail.quantile(q))
        # E[Z | Z > zq] = zq + integral of the conditional survival function
        surv = lambda z: tail.tail_prob(z) / (1 - q)  # noqa: E731
        val, _ = integrate.quad(surv, zq, np.inf)
        assert tail.expected_shortfall(q) == pytest.approx(zq + val, rel=1e-6)


def test_normal_es_ratio():
    for q in (0.95, 0.99):
        z = norm.ppf(q)
        val, _ = integrate.quad(lambda x: x * norm.pdf(x), z, np.inf)
        assert evt.normal_es_ratio(q) == pytest.approx(val / (1 - q) / z, rel=1e-8)


def test_gpd_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    y = genpareto.rvs(0.2, scale=0.5, size=20000, random_state=rng)
    xi, beta = evt.fit_gpd_excesses(y)
    assert xi == pytest.approx(0.2, abs=0.03) and beta == pytest.approx(0.5, rel=0.05)


def test_hill_on_exact_pareto():
    rng = np.random.default_rng(1)
    z = (1 - rng.random(200000)) ** (-1 / 3)        # Pareto with tail index 3, xi = 1/3
    q = 0.999
    assert evt.hill_quantile(z, 2000, q) == pytest.approx((1 - q) ** (-1 / 3), rel=0.05)


# ---------- tests
def test_binomial_counts_and_pvalue():
    hits = np.zeros(1000, dtype=int)
    hits[:10] = 1
    v, p = stattests.binomial(hits, 0.99)
    assert v == 10 and p == pytest.approx(1.0, abs=1e-9)


def test_bootstrap_is_calibrated_under_null():
    rng = np.random.default_rng(3)
    ps = [stattests.bootstrap_mean_zero(rng.standard_normal(60), 999, rng) for _ in range(200)]
    assert 0.03 < np.mean(np.array(ps) <= 0.05) < 0.09


def test_christoffersen_detects_clusters():
    clustered = np.zeros(2000, dtype=int)
    for s in range(0, 2000, 200):
        clustered[s:s + 3] = 1
    assert stattests.christoffersen(clustered)[1] < 0.001


# ---------- no look-ahead: the forecast for day t only uses days before t
def test_forecast_uses_only_the_window():
    rng = np.random.default_rng(4)
    x = rng.standard_t(5, size=1101)
    a = garch.fit(x[100:1100], "normal")
    y = x.copy()
    y[1100] = 1e6                                     # change the day being forecast
    b = garch.fit(y[100:1100], "normal")
    assert a.sigma_next == b.sigma_next and a.mu_next == b.mu_next


# ---------- the paper's own arithmetic (Table 3 is pure algebra on Table 1)
def test_table3_formula_reproduces_paper():
    tg, cfg = load_targets(), load_config()
    p = tg["table1"]["losses"]
    tail = evt.GPDTail(u=p["threshold"], xi=p["xi"], beta=p["beta"], k=cfg["method"]["k"], n=cfg["method"]["window"])
    for q, want in zip(tg["table3"]["q"], tg["table3"]["gpd"]):
        assert round(float(tail.expected_shortfall(q) / tail.quantile(q)), 2) == want
    for q, want in zip(tg["table3"]["q"], tg["table3"]["normal"]):
        assert round(float(evt.normal_es_ratio(q)), 2) == want


# ---------- results and documents
RESULTS = ROOT / "reports" / "results.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="run python -m mfevt.run_all first")
def test_replication_within_registered_tolerance():
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert r["table3"]["pass"]
    s = r["replication"]["table2_summary"]
    assert s["n_within_2sd"] >= s["n_cells"] - 1      # the October run had all 24 within 2 sd


@pytest.mark.skipif(not RESULTS.exists(), reason="run python -m mfevt.run_all first")
def test_test_lengths_close_to_paper():
    r, tg = json.loads(RESULTS.read_text(encoding="utf-8")), load_targets()
    for s in ("sp500", "gbp"):
        assert abs(r["replication"]["table2"][s]["n_test"] - tg["table2"]["series"][s]["n_test"]) <= 20


@pytest.mark.skipif(not RESULTS.exists(), reason="run python -m mfevt.run_all first")
def test_readme_and_docs_are_rendered_from_results():
    out = subprocess.run([PY, str(ROOT / "tools" / "render.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


@pytest.mark.skipif(not RESULTS.exists(), reason="run python -m mfevt.run_all first")
def test_notebook_text_in_sync_with_results():
    out = subprocess.run([PY, str(ROOT / "tools" / "make_notebook.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


def test_render_writes_yes_no_values_as_words():
    sys.path.insert(0, str(ROOT / "tools"))
    from render import render_text
    assert render_text("{{results.a?holds|fails}} {{results.b?holds|fails}}",
                       {"results": {"a": True, "b": False}}) == "holds fails"
