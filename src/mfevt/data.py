"""Daily prices from Yahoo (S&P 500) and FRED (dollar-sterling), cached in data/, turned into percentage losses."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROOT, load_config


def _sp500_prices(cfg: dict) -> pd.Series:
    f = ROOT / "data" / "sp500_daily.csv"
    if not f.exists():
        import yfinance as yf
        c = cfg["data"]["sp500"]
        px = yf.download(c["ticker"], start=c["download_start"], end=c["download_end"],
                         auto_adjust=False, progress=False)["Close"].squeeze()
        px.rename("Close").to_frame().to_csv(f)
    return pd.read_csv(f, index_col=0, parse_dates=True)["Close"]


def _gbp_prices(cfg: dict) -> pd.Series:
    f = ROOT / "data" / "dexusuk.csv"
    if not f.exists():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={cfg['data']['gbp']['fred_id']}"
        pd.read_csv(url, index_col=0, parse_dates=True).to_csv(f)
    s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce")


def prices(series: str, cfg: dict | None = None) -> pd.Series:
    cfg = cfg or load_config()
    return _sp500_prices(cfg) if series == "sp500" else _gbp_prices(cfg)


def losses(series: str, start: str, end: str, cfg: dict | None = None) -> pd.Series:
    """Negative log returns in percent (positive = the price fell), from the first price on or after `start`."""
    cfg = cfg or load_config()
    px = prices(series, cfg).loc[start:end]
    if series == "gbp" and cfg["data"]["gbp"]["holidays"] == "ffill":
        px = px.ffill()
    px = px.dropna()
    x = -cfg["data"]["loss_scale"] * np.log(px).diff()
    return x.dropna().rename("loss")


def replication_losses(series: str, cfg: dict | None = None) -> pd.Series:
    cfg = cfg or load_config()
    p = cfg["replication"][series]
    return losses(series, p["start"], p["end"], cfg)


def extension_losses(series: str, cfg: dict | None = None) -> pd.Series:
    """Losses from `history_from`, so the first forecast on `start` has a full window behind it."""
    cfg = cfg or load_config()
    p = cfg["extension"][series]
    return losses(series, p["history_from"], p["end"], cfg)
