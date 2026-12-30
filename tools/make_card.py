"""Write reports/card.json, the portfolio card, from results.json and the saved daily forecasts.

The text comes from tokens and the thumbnail is drawn from the real S&P 500 losses and 99% VaR forecasts around
October 1987, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Rebuilt the paper's Tables 1 to 5 on the S&P 500 (1960-1993) and dollar-sterling, refitting GARCH and a "
        "GPD tail every day. Same daily verdict as the paper in {{results.prose.t2_same}} of "
        "{{results.prose.t2_cells}} cells and same expected shortfall verdict in {{results.prose.t4_same}} of "
        "{{results.prose.t4_cells}}. Run unchanged to {{results.prose.ext_last}}: the one-day results hold, the "
        "multi-day claim fails in {{results.prose.t5_ext_sqrt_closer}} of {{results.prose.t5_cells}} cells.")


def thumb() -> str:
    bt = pd.read_csv(ROOT / "reports" / "backtest_sp500_replication.csv.gz", index_col=0, parse_dates=True)
    w = bt.loc["1987-09-01":"1988-03-31"]
    top = 14.0                                      # losses above this are clipped, as in the notebook figure
    x = np.linspace(20, 300, len(w))
    y = lambda v: 140 - np.clip(v, 0, top) / top * 110  # noqa: E731
    bars = "".join(f'<rect x="{xi:.1f}" y="{y(v):.1f}" width="1.6" height="{140 - y(v):.1f}"/>'
                   for xi, v in zip(x, w.loss) if v > 0)
    line = " ".join(f"{xi:.1f},{y(v):.1f}" for xi, v in zip(x, w["var_cevt_0.99"]))
    flat = " ".join(f"{xi:.1f},{y(v):.1f}" for xi, v in zip(x, w["var_uevt_0.99"]))
    return ('<svg viewBox="0 0 320 160" preserveAspectRatio="none">'
            '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
            'text-anchor="middle">S&amp;P 500 LOSSES vs 99% VaR, SEP 1987 - MAR 1988</text>'
            f'<g fill="#9aa5b1">{bars}</g>'
            f'<polyline points="{flat}" fill="none" stroke="#B5432F" stroke-width="1.6" stroke-dasharray="4,3"/>'
            f'<polyline points="{line}" fill="none" stroke="#1F5C3E" stroke-width="2"/></svg>')


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication",
            "title": "Can a Bank Forecast Its Worst Days? Replicating McNeil & Frey (2000)",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "arch", "SciPy", "EVT"],
            "page": "projects/var-garch-evt-mcneil-frey-2000.html",
            "thumb": thumb()}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
