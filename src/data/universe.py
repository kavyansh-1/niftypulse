"""
universe.py
-----------
Fetches and caches the Nifty 500 constituent list from NSE.

NSE serves the CSV from:
  https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv

The CSV columns (as of 2024-25) are:
  Company Name, Industry, Symbol, Series, ISIN Code

We append ".NS" to form Yahoo Finance tickers.

Assumptions
-----------
- If the network fetch fails we fall back to the cached local file, so the
  pipeline can run offline after the first successful fetch.
- Survivorship bias: this list is the *current* Nifty 500 snapshot.
  Historical constituents are not available from NSE for free.  The README
  documents this limitation clearly.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nseindia.com/",
}


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def fetch_nifty500(
    config_path: str = "configs/config.yaml",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        symbol       : NSE ticker without suffix  (e.g. "RELIANCE")
        yf_ticker    : Yahoo Finance ticker        (e.g. "RELIANCE.NS")
        company_name : Full name
        industry     : NSE sector/industry label
        isin         : ISIN code

    Uses the local cache unless force_refresh=True or the cache is missing.
    """
    cfg = load_config(config_path)
    local_path = Path(cfg["data"]["universe_local"])
    local_path.parent.mkdir(parents=True, exist_ok=True)

    if local_path.exists() and not force_refresh:
        logger.info("Loading universe from cache: %s", local_path)
        df = pd.read_csv(local_path)
        return df

    url = cfg["data"]["universe_url"]
    logger.info("Fetching Nifty 500 universe from NSE: %s", url)

    try:
        resp = requests.get(url, headers=_HEADERS, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(
            pd.io.common.StringIO(resp.text),
            skipinitialspace=True,
        )
    except Exception as exc:
        if local_path.exists():
            logger.warning(
                "Fetch failed (%s). Falling back to cached file.", exc
            )
            return pd.read_csv(local_path)
        raise RuntimeError(
            f"Could not fetch universe and no cache found at {local_path}"
        ) from exc

    # Normalise column names (NSE sometimes changes capitalisation)
    raw.columns = raw.columns.str.strip().str.lower().str.replace(" ", "_")

    rename_map = {
        "company_name": "company_name",
        "companyname": "company_name",
        "industry": "industry",
        "symbol": "symbol",
        "series": "series",
        "isin_code": "isin",
        "isin": "isin",
    }
    raw = raw.rename(columns=rename_map)

    # Keep only equity series (EQ) if the column exists
    if "series" in raw.columns:
        raw = raw[raw["series"].str.strip() == "EQ"].copy()

    df = pd.DataFrame(
        {
            "symbol": raw["symbol"].str.strip(),
            "yf_ticker": raw["symbol"].str.strip() + ".NS",
            "company_name": raw["company_name"].str.strip(),
            "industry": raw.get("industry", pd.Series(["Unknown"] * len(raw))).str.strip(),
            "isin": raw.get("isin", pd.Series([""] * len(raw))).str.strip(),
        }
    ).drop_duplicates("symbol").reset_index(drop=True)

    df.to_csv(local_path, index=False)
    logger.info("Saved %d symbols to %s", len(df), local_path)
    return df


def get_pilot_symbols(
    config_path: str = "configs/config.yaml",
    n: int | None = None,
) -> list[str]:
    """Return yf_ticker list for the pilot run (first N symbols)."""
    cfg = load_config(config_path)
    n = n or cfg["data"]["pilot_symbols"]
    df = fetch_nifty500(config_path)
    tickers = df["yf_ticker"].tolist()[:n]
    return tickers


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = fetch_nifty500()
    print(f"Universe: {len(df)} symbols")
    print(df.head(10).to_string(index=False))
