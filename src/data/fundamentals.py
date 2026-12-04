"""
fundamentals.py
---------------
Point 2 of professor's spec: "What to Buy"

Fetches and scores fundamentals for NSE stocks using yfinance.
Applies the professor's checklist:

  Profitability & Capital Efficiency
    ROE > 15%
    ROCE > 15-20%  (approximated as EBIT / Invested Capital)
    Operating & Net Profit Margins (scored + 5-year trend chart)

  Revenue & Earnings Growth
    Revenue CAGR > 10-15% over last 4 years  (+ 5-year bar chart)
    EPS growth (trailing vs forward)

  Balance Sheet & Cash Flow
    Debt/Equity < 1.0
    Interest Coverage > 3x  (EBITDA / interest expense)
    Positive Free Cash Flow  (+ 5-year trend)
    Current Ratio > 1.5

  Valuation & Ownership
    P/E < 40, PEG < 2
    Promoter holding > 35%
    Institutional backing > 10%

Each criterion gives 1 point. Max score = 14.
Score >= 10 : Strong Buy candidate
Score  7-9  : Watch
Score <  7  : Skip
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent.parent
_UNIVERSE_CSV = ROOT / "data" / "universe" / "nifty500.csv"


def load_universe() -> pd.DataFrame:
    """Load the full Nifty 500 universe. Returns DataFrame with symbol, yf_ticker, company_name, industry."""
    if _UNIVERSE_CSV.exists():
        return pd.read_csv(_UNIVERSE_CSV)
    # fallback minimal list
    syms = [
        "RELIANCE","HDFCBANK","INFY","TCS","ICICIBANK","SBIN","LT","BAJFINANCE",
        "HINDUNILVR","AXISBANK","KOTAKBANK","WIPRO","SUNPHARMA","MARUTI","NTPC",
        "TATAMOTORS","ONGC","POWERGRID","TECHM","ULTRACEMCO","ADANIENT","BPCL",
        "COALINDIA","DRREDDY","GRASIM","HEROMOTOCO","HINDALCO","ITC","JSWSTEEL","TITAN",
    ]
    return pd.DataFrame({"symbol": syms, "yf_ticker": [s+".NS" for s in syms],
                         "company_name": syms, "industry": [""] * len(syms)})


def get_all_tickers() -> list[str]:
    """Return all yfinance tickers from the universe CSV."""
    df = load_universe()
    return df["yf_ticker"].dropna().tolist()


def _safe(val, default=np.nan):
    try:
        if val is None:
            return default
        f = float(val)
        return f if not np.isnan(f) else default
    except Exception:
        return default


def _revenue_cagr(financials: pd.DataFrame, years: int = 4) -> float:
    """Compute revenue CAGR from yfinance annual financials."""
    rev_rows = [r for r in financials.index if "Revenue" in str(r) and "Cost" not in str(r)]
    if not rev_rows:
        return np.nan
    rev = financials.loc[rev_rows[0]].dropna().sort_index()
    if len(rev) < 2:
        return np.nan
    oldest = float(rev.iloc[0])
    newest = float(rev.iloc[-1])
    n = min(years, len(rev) - 1)
    if oldest <= 0 or n <= 0:
        return np.nan
    return float((newest / oldest) ** (1 / n) - 1)


def fetch_5yr_trends(ticker: str) -> dict:
    """
    Fetch 5-year annual trends for:
      - Revenue (Total Revenue)
      - Net Income / Net Margin
      - Free Cash Flow
      - Operating Margin

    Returns dict of {metric: pd.Series(year->value)}
    """
    trends = {
        "revenue": pd.Series(dtype=float),
        "net_income": pd.Series(dtype=float),
        "fcf": pd.Series(dtype=float),
        "op_margin": pd.Series(dtype=float),
        "net_margin": pd.Series(dtype=float),
    }
    try:
        t = yf.Ticker(ticker)
        fin = t.financials   # annual income statement
        cf  = t.cashflow     # annual cash flow

        if fin is not None and not fin.empty:
            # Revenue
            rev_rows = [r for r in fin.index if "Total Revenue" in str(r)]
            if rev_rows:
                rev = fin.loc[rev_rows[0]].dropna().sort_index()
                trends["revenue"] = rev / 1e7  # convert to Cr

            # Net Income
            ni_rows = [r for r in fin.index if "Net Income" in str(r)
                       and "Minority" not in str(r)]
            if ni_rows:
                ni = fin.loc[ni_rows[0]].dropna().sort_index()
                trends["net_income"] = ni / 1e7

            # Operating Margin
            op_rows = [r for r in fin.index if "Operating Income" in str(r)
                       or "EBIT" in str(r) and "EBITDA" not in str(r)]
            if op_rows and rev_rows:
                op   = fin.loc[op_rows[0]].dropna().sort_index()
                rev2 = fin.loc[rev_rows[0]].dropna().sort_index()
                common = op.index.intersection(rev2.index)
                if len(common) > 0:
                    trends["op_margin"] = (op[common] / rev2[common] * 100).sort_index()

            # Net Margin
            if ni_rows and rev_rows:
                ni2  = fin.loc[ni_rows[0]].dropna().sort_index()
                rev3 = fin.loc[rev_rows[0]].dropna().sort_index()
                common2 = ni2.index.intersection(rev3.index)
                if len(common2) > 0:
                    trends["net_margin"] = (ni2[common2] / rev3[common2] * 100).sort_index()

        if cf is not None and not cf.empty:
            fcf_rows = [r for r in cf.index if "Free Cash Flow" in str(r)]
            if fcf_rows:
                fcf = cf.loc[fcf_rows[0]].dropna().sort_index()
                trends["fcf"] = fcf / 1e7  # Cr
    except Exception as e:
        log.debug("5yr trend fetch failed for %s: %s", ticker, e)

    return trends


def fetch_fundamentals(ticker: str) -> dict:
    """
    Fetch all fundamental data for a single NSE ticker (e.g. 'RELIANCE.NS').
    Returns a scored dict.
    """
    result = {
        "ticker": ticker, "error": None,
        "roe": np.nan, "roce": np.nan, "op_margin": np.nan, "net_margin": np.nan,
        "revenue_cagr": np.nan, "eps_growth": np.nan, "de_ratio": np.nan,
        "interest_cov": np.nan, "fcf": np.nan, "current_ratio": np.nan,
        "pe": np.nan, "peg": np.nan, "promoter_hold": np.nan, "inst_hold": np.nan,
        "market_cap": np.nan, "price": np.nan, "book_value": np.nan, "pb": np.nan,
        "score": 0, "max_score": 14, "grade": "—", "checks": {},
    }

    try:
        t    = yf.Ticker(ticker)
        info = t.info or {}

        result["roe"]           = _safe(info.get("returnOnEquity"))
        result["op_margin"]     = _safe(info.get("operatingMargins"))
        result["net_margin"]    = _safe(info.get("profitMargins"))
        result["de_ratio"]      = _safe(info.get("debtToEquity"))
        result["current_ratio"] = _safe(info.get("currentRatio"))
        result["pe"]            = _safe(info.get("trailingPE"))
        result["peg"]           = _safe(info.get("pegRatio"))
        result["promoter_hold"] = _safe(info.get("heldPercentInsiders"))
        result["inst_hold"]     = _safe(info.get("heldPercentInstitutions"))
        result["market_cap"]    = _safe(info.get("marketCap"))
        result["price"]         = _safe(info.get("currentPrice") or info.get("regularMarketPrice"))
        result["book_value"]    = _safe(info.get("bookValue"))
        result["pb"]            = _safe(info.get("priceToBook"))
        result["fcf"]           = _safe(info.get("freeCashflow"))

        trailing_eps = _safe(info.get("trailingEps"))
        forward_eps  = _safe(info.get("forwardEps"))
        if not np.isnan(trailing_eps) and not np.isnan(forward_eps) and trailing_eps != 0:
            result["eps_growth"] = (forward_eps - trailing_eps) / abs(trailing_eps)

        # ROCE: EBIT / Invested Capital
        try:
            bs  = t.balance_sheet
            fin = t.financials
            if bs is not None and not bs.empty and fin is not None and not fin.empty:
                ebit_rows = [r for r in fin.index if "EBIT" in str(r) and "EBITDA" not in str(r)]
                ta_rows   = [r for r in bs.index if "Total Assets" in str(r)]
                cl_rows   = [r for r in bs.index if "Current Liabilities" in str(r)]
                if ebit_rows and ta_rows and cl_rows:
                    ebit = float(fin.loc[ebit_rows[0]].iloc[0])
                    ta   = float(bs.loc[ta_rows[0]].iloc[0])
                    cl   = float(bs.loc[cl_rows[0]].iloc[0])
                    ic   = ta - cl
                    if ic > 0:
                        result["roce"] = ebit / ic
        except Exception:
            pass

        # Revenue CAGR
        try:
            fin = t.financials
            if fin is not None and not fin.empty:
                result["revenue_cagr"] = _revenue_cagr(fin)
        except Exception:
            pass

        # Interest coverage: EBITDA / interest expense
        try:
            ebitda  = _safe(info.get("ebitda"))
            int_exp = abs(_safe(info.get("interestExpense"), 0))
            if not np.isnan(ebitda) and int_exp > 0:
                result["interest_cov"] = ebitda / int_exp
        except Exception:
            pass

        # Scoring
        checks = {}
        checks["ROE > 15%"]           = bool(not np.isnan(result["roe"])          and result["roe"] > 0.15)
        checks["ROCE > 15%"]          = bool(not np.isnan(result["roce"])         and result["roce"] > 0.15)
        checks["Op Margin > 10%"]     = bool(not np.isnan(result["op_margin"])    and result["op_margin"] > 0.10)
        checks["Net Margin > 5%"]     = bool(not np.isnan(result["net_margin"])   and result["net_margin"] > 0.05)
        checks["Revenue CAGR > 10%"]  = bool(not np.isnan(result["revenue_cagr"])and result["revenue_cagr"] > 0.10)
        checks["EPS Growth > 0%"]     = bool(not np.isnan(result["eps_growth"])   and result["eps_growth"] > 0)
        de = result["de_ratio"]
        checks["D/E < 1.0"]           = bool(not np.isnan(de) and de < 100)
        checks["Interest Cov > 3x"]   = bool(not np.isnan(result["interest_cov"])and result["interest_cov"] > 3)
        checks["Positive FCF"]        = bool(not np.isnan(result["fcf"])          and result["fcf"] > 0)
        checks["Current Ratio > 1.5"] = bool(not np.isnan(result["current_ratio"])and result["current_ratio"] > 1.5)
        checks["P/E < 40"]            = bool(not np.isnan(result["pe"])           and 0 < result["pe"] < 40)
        checks["PEG < 2"]             = bool(not np.isnan(result["peg"])          and 0 < result["peg"] < 2)
        checks["Promoter > 35%"]      = bool(not np.isnan(result["promoter_hold"])and result["promoter_hold"] > 0.35)
        checks["Inst Holding > 10%"]  = bool(not np.isnan(result["inst_hold"])    and result["inst_hold"] > 0.10)

        score = sum(1 for v in checks.values() if v)
        result["score"]  = score
        result["checks"] = checks
        result["grade"]  = ("⭐ Strong Buy" if score >= 10 else
                            "👀 Watch"      if score >= 7  else
                            "❌ Skip")

    except Exception as e:
        result["error"] = str(e)
        log.warning("fundamentals fetch failed for %s: %s", ticker, e)

    return result


def screen_universe(tickers: list[str], min_score: int = 7,
                    max_workers: int = 8) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fetch_fundamentals, t): t for t in tickers}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception:
                pass
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results)
    df = df[df["score"] >= min_score].sort_values("score", ascending=False)
    return df.reset_index(drop=True)


def format_fundamental_row(row: dict) -> dict:
    def pct(v): return f"{v*100:.1f}%" if not np.isnan(v) else "N/A"
    def num(v, d=2): return f"{v:.{d}f}" if not np.isnan(v) else "N/A"
    def cr(v): return f"₹{v/1e7:.0f}Cr" if not np.isnan(v) and v > 0 else "N/A"
    de = row.get("de_ratio", np.nan)
    return {
        "Ticker"    : row.get("ticker","").replace(".NS",""),
        "Score"     : f"{row.get('score',0)}/14",
        "Grade"     : row.get("grade","—"),
        "ROE"       : pct(row.get("roe",np.nan)),
        "ROCE"      : pct(row.get("roce",np.nan)),
        "Op Margin" : pct(row.get("op_margin",np.nan)),
        "Rev CAGR"  : pct(row.get("revenue_cagr",np.nan)),
        "EPS Growth": pct(row.get("eps_growth",np.nan)),
        "D/E"       : f"{de/100:.2f}x" if not np.isnan(de) else "N/A",
        "Int Cover" : num(row.get("interest_cov",np.nan),1),
        "FCF"       : cr(row.get("fcf",np.nan)),
        "P/E"       : num(row.get("pe",np.nan),1),
        "PEG"       : num(row.get("peg",np.nan),2),
        "Promoter"  : pct(row.get("promoter_hold",np.nan)),
        "Inst Hold" : pct(row.get("inst_hold",np.nan)),
        "Mkt Cap"   : cr(row.get("market_cap",np.nan)),
    }


Fetches and scores fundamentals for NSE stocks using yfinance.
Applies the professor's checklist:

  Profitability & Capital Efficiency
    ROE > 15%
    ROCE > 15-20%  (approximated as EBIT / Invested Capital)
    Operating Margin trend (last 5 years)
    Net Profit Margin trend

  Revenue & Earnings Growth
    Revenue CAGR > 10-15% over last 4 years
    EPS growth (trailing vs forward)

  Balance Sheet & Cash Flow
    Debt/Equity < 1.0
    Interest Coverage > 3x  (EBITDA / interest expense)
    Positive Free Cash Flow
    Current Ratio > 1.5

  Valuation & Ownership
    P/E reasonable (< 40 for most sectors)
    PEG < 2
    Promoter holding > 35%
    Institutional backing > 10%

Each criterion gives 1 point. Max score = 14.
Score >= 10 : Strong Buy candidate
Score  7-9  : Watch
Score <  7  : Skip
"""
from __future__ import annotations

import logging
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)


def _safe(val, default=np.nan):
    try:
        if val is None:
            return default
        f = float(val)
        return f if not np.isnan(f) else default
    except Exception:
        return default


def _revenue_cagr(financials: pd.DataFrame, years: int = 4) -> float:
    """Compute revenue CAGR from yfinance annual financials."""
    rev_rows = [r for r in financials.index if "Revenue" in str(r)
                and "Cost" not in str(r)]
    if not rev_rows:
        return np.nan
    rev = financials.loc[rev_rows[0]].dropna().sort_index()
    if len(rev) < 2:
        return np.nan
    oldest = float(rev.iloc[0])
    newest = float(rev.iloc[-1])
    n = min(years, len(rev) - 1)
    if oldest <= 0 or n <= 0:
        return np.nan
    return float((newest / oldest) ** (1 / n) - 1)


def fetch_fundamentals(ticker: str) -> dict:
    """
    Fetch all fundamental data for a single NSE ticker (e.g. 'RELIANCE.NS').
    Returns a scored dict.
    """
    result = {
        "ticker"         : ticker,
        "error"          : None,
        # Raw metrics
        "roe"            : np.nan,
        "roce"           : np.nan,
        "op_margin"      : np.nan,
        "net_margin"     : np.nan,
        "revenue_cagr"   : np.nan,
        "eps_growth"     : np.nan,
        "de_ratio"       : np.nan,
        "interest_cov"   : np.nan,
        "fcf"            : np.nan,
        "current_ratio"  : np.nan,
        "pe"             : np.nan,
        "peg"            : np.nan,
        "promoter_hold"  : np.nan,
        "inst_hold"      : np.nan,
        "market_cap"     : np.nan,
        "price"          : np.nan,
        "book_value"     : np.nan,
        "pb"             : np.nan,
        # Score
        "score"          : 0,
        "max_score"      : 14,
        "grade"          : "—",
        "checks"         : {},
    }

    try:
        t    = yf.Ticker(ticker)
        info = t.info or {}

        # ── raw metrics ──────────────────────────────────────────────────────
        result["roe"]           = _safe(info.get("returnOnEquity"))
        result["op_margin"]     = _safe(info.get("operatingMargins"))
        result["net_margin"]    = _safe(info.get("profitMargins"))
        result["de_ratio"]      = _safe(info.get("debtToEquity"))
        result["current_ratio"] = _safe(info.get("currentRatio"))
        result["pe"]            = _safe(info.get("trailingPE"))
        result["peg"]           = _safe(info.get("pegRatio"))
        result["promoter_hold"] = _safe(info.get("heldPercentInsiders"))
        result["inst_hold"]     = _safe(info.get("heldPercentInstitutions"))
        result["market_cap"]    = _safe(info.get("marketCap"))
        result["price"]         = _safe(info.get("currentPrice") or info.get("regularMarketPrice"))
        result["book_value"]    = _safe(info.get("bookValue"))
        result["pb"]            = _safe(info.get("priceToBook"))
        result["fcf"]           = _safe(info.get("freeCashflow"))

        # EPS growth: (forwardEps - trailingEps) / |trailingEps|
        trailing_eps = _safe(info.get("trailingEps"))
        forward_eps  = _safe(info.get("forwardEps"))
        if not np.isnan(trailing_eps) and not np.isnan(forward_eps) and trailing_eps != 0:
            result["eps_growth"] = (forward_eps - trailing_eps) / abs(trailing_eps)

        # ROCE approximation: EBIT / Invested Capital
        # Invested Capital = Total Assets - Current Liabilities (from balance sheet)
        try:
            bs = t.balance_sheet
            fin = t.financials
            if bs is not None and not bs.empty and fin is not None and not fin.empty:
                ebit_rows = [r for r in fin.index if "EBIT" in str(r) and "EBITDA" not in str(r)]
                ta_rows   = [r for r in bs.index if "Total Assets" in str(r)]
                cl_rows   = [r for r in bs.index if "Current Liabilities" in str(r)]
                if ebit_rows and ta_rows and cl_rows:
                    ebit = float(fin.loc[ebit_rows[0]].iloc[0])
                    ta   = float(bs.loc[ta_rows[0]].iloc[0])
                    cl   = float(bs.loc[cl_rows[0]].iloc[0])
                    ic   = ta - cl
                    if ic > 0:
                        result["roce"] = ebit / ic
        except Exception:
            pass

        # Revenue CAGR
        try:
            fin = t.financials
            if fin is not None and not fin.empty:
                result["revenue_cagr"] = _revenue_cagr(fin)
        except Exception:
            pass

        # Interest coverage: EBITDA / interest expense
        try:
            ebitda    = _safe(info.get("ebitda"))
            int_exp   = abs(_safe(info.get("interestExpense"), 0))
            if not np.isnan(ebitda) and int_exp > 0:
                result["interest_cov"] = ebitda / int_exp
        except Exception:
            pass

        # ── scoring ──────────────────────────────────────────────────────────
        checks = {}

        # 1. ROE > 15%
        checks["ROE > 15%"]           = bool(not np.isnan(result["roe"])
                                             and result["roe"] > 0.15)
        # 2. ROCE > 15%
        checks["ROCE > 15%"]          = bool(not np.isnan(result["roce"])
                                             and result["roce"] > 0.15)
        # 3. Operating margin > 10%
        checks["Op Margin > 10%"]     = bool(not np.isnan(result["op_margin"])
                                             and result["op_margin"] > 0.10)
        # 4. Net margin > 5%
        checks["Net Margin > 5%"]     = bool(not np.isnan(result["net_margin"])
                                             and result["net_margin"] > 0.05)
        # 5. Revenue CAGR > 10%
        checks["Revenue CAGR > 10%"]  = bool(not np.isnan(result["revenue_cagr"])
                                             and result["revenue_cagr"] > 0.10)
        # 6. EPS growth positive
        checks["EPS Growth > 0%"]     = bool(not np.isnan(result["eps_growth"])
                                             and result["eps_growth"] > 0)
        # 7. D/E < 1.0  (yfinance returns D/E as %, so 100 = 1.0x)
        de = result["de_ratio"]
        checks["D/E < 1.0"]           = bool(not np.isnan(de) and de < 100)
        # 8. Interest coverage > 3x
        checks["Interest Cov > 3x"]   = bool(not np.isnan(result["interest_cov"])
                                             and result["interest_cov"] > 3)
        # 9. Positive FCF
        checks["Positive FCF"]        = bool(not np.isnan(result["fcf"])
                                             and result["fcf"] > 0)
        # 10. Current ratio > 1.5
        checks["Current Ratio > 1.5"] = bool(not np.isnan(result["current_ratio"])
                                             and result["current_ratio"] > 1.5)
        # 11. P/E < 40
        checks["P/E < 40"]            = bool(not np.isnan(result["pe"])
                                             and 0 < result["pe"] < 40)
        # 12. PEG < 2
        checks["PEG < 2"]             = bool(not np.isnan(result["peg"])
                                             and 0 < result["peg"] < 2)
        # 13. Promoter holding > 35%
        checks["Promoter > 35%"]      = bool(not np.isnan(result["promoter_hold"])
                                             and result["promoter_hold"] > 0.35)
        # 14. Institutional holding > 10%
        checks["Inst Holding > 10%"]  = bool(not np.isnan(result["inst_hold"])
                                             and result["inst_hold"] > 0.10)

        score = sum(1 for v in checks.values() if v)
        result["score"]  = score
        result["checks"] = checks
        result["grade"]  = (
            "⭐ Strong Buy" if score >= 10 else
            "👀 Watch"     if score >= 7  else
            "❌ Skip"
        )

    except Exception as e:
        result["error"] = str(e)
        log.warning("fundamentals fetch failed for %s: %s", ticker, e)

    return result


def screen_universe(
    tickers: list[str],
    min_score: int = 7,
    max_workers: int = 8,
) -> pd.DataFrame:
    """
    Screen a list of NSE tickers (with .NS suffix) for fundamental quality.
    Returns DataFrame sorted by score descending, filtered to min_score.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fetch_fundamentals, t): t for t in tickers}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception:
                pass

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df[df["score"] >= min_score].sort_values("score", ascending=False)
    return df.reset_index(drop=True)


def format_fundamental_row(row: dict) -> dict:
    """Format a fundamentals dict for display in the dashboard."""
    def pct(v): return f"{v*100:.1f}%" if not np.isnan(v) else "N/A"
    def num(v, d=2): return f"{v:.{d}f}" if not np.isnan(v) else "N/A"
    def cr(v): return f"₹{v/1e7:.0f}Cr" if not np.isnan(v) and v > 0 else "N/A"

    de = row.get("de_ratio", np.nan)
    de_str = f"{de/100:.2f}x" if not np.isnan(de) else "N/A"

    return {
        "Ticker"       : row.get("ticker","").replace(".NS",""),
        "Score"        : f"{row.get('score',0)}/14",
        "Grade"        : row.get("grade","—"),
        "ROE"          : pct(row.get("roe", np.nan)),
        "ROCE"         : pct(row.get("roce", np.nan)),
        "Op Margin"    : pct(row.get("op_margin", np.nan)),
        "Rev CAGR"     : pct(row.get("revenue_cagr", np.nan)),
        "EPS Growth"   : pct(row.get("eps_growth", np.nan)),
        "D/E"          : de_str,
        "Int Cover"    : num(row.get("interest_cov", np.nan), 1),
        "FCF"          : cr(row.get("fcf", np.nan)),
        "P/E"          : num(row.get("pe", np.nan), 1),
        "PEG"          : num(row.get("peg", np.nan), 2),
        "Promoter"     : pct(row.get("promoter_hold", np.nan)),
        "Inst Hold"    : pct(row.get("inst_hold", np.nan)),
        "Mkt Cap"      : cr(row.get("market_cap", np.nan)),
    }
