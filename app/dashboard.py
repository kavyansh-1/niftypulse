"""
NiftyPulse Dashboard — Simple Version
======================================
3 pages only:
  1. Scanner      — When to buy  (SMA crossover + volume, all 4 TFs)
  2. Fundamentals — What to buy  (14-point scorecard + 5yr charts)
  3. Best Picks   — Combined list (technical signal + fundamental score)

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations
import json, pickle, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

try:
    import streamlit as st
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("pip install streamlit plotly"); sys.exit(1)
try:
    import yaml; HAS_YAML = True
except ImportError:
    HAS_YAML = False

ROOT = Path(__file__).resolve().parent.parent

# ── colours ───────────────────────────────────────────────────────────────────
BG, CARD, BORDER = "#0d1117", "#161b22", "#30363d"
GREEN, RED, BLUE  = "#39d353", "#f85149", "#58a6ff"
YELLOW, MUTED, TEXT = "#d29922", "#8b949e", "#e6edf3"
ORANGE = "#f0883e"

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NiftyPulse",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]
    {{background:{BG}!important; color:{TEXT}}}
[data-testid="stSidebar"]
    {{background:#0d1117!important; border-right:1px solid {BORDER}}}
.block-container {{padding:.6rem 1.2rem 1rem!important}}
[data-testid="metric-container"] {{
    background:{CARD}; border:1px solid {BORDER};
    border-radius:8px; padding:12px 16px
}}
[data-testid="metric-container"] label {{color:{MUTED}; font-size:.72rem}}
[data-testid="stMetricValue"] {{color:{TEXT}; font-size:1.5rem; font-weight:700}}
[data-testid="stMetricDelta"] {{font-size:.78rem}}
#MainMenu,footer,[data-testid="stToolbar"] {{display:none!important}}
[data-baseweb="select"]>div {{background:{CARD}; border-color:{BORDER}; color:{TEXT}}}
::-webkit-scrollbar {{width:5px}}
::-webkit-scrollbar-thumb {{background:{BORDER}; border-radius:4px}}
div[data-testid="stDataFrame"] {{background:{CARD}}}
.stButton button {{
    background:{BLUE}; color:{BG}; font-weight:600;
    border:none; border-radius:6px; padding:8px 20px
}}
.stButton button:hover {{background:#79b8ff}}
</style>
""", unsafe_allow_html=True)

# ── universe ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_universe() -> pd.DataFrame:
    p = ROOT / "data" / "universe" / "nifty500.csv"
    if p.exists():
        return pd.read_csv(p)
    syms = ["RELIANCE","HDFCBANK","INFY","TCS","ICICIBANK","SBIN","LT",
            "BAJFINANCE","HINDUNILVR","AXISBANK","KOTAKBANK","WIPRO",
            "SUNPHARMA","MARUTI","NTPC","TATAMOTORS","TECHM","TITAN",
            "ULTRACEMCO","ADANIENT","BPCL","COALINDIA","DRREDDY","GRASIM"]
    return pd.DataFrame({"symbol": syms,
                         "yf_ticker": [s+".NS" for s in syms],
                         "company_name": syms,
                         "industry": [""]*len(syms)})

@st.cache_data(ttl=3600)
def all_tickers() -> list[str]:
    return load_universe()["yf_ticker"].dropna().tolist()

# ── plotly helpers ─────────────────────────────────────────────────────────────
def _pb(**kw):
    d = dict(paper_bgcolor=BG, plot_bgcolor=CARD,
             font=dict(color=TEXT, family="Inter,sans-serif", size=11),
             margin=dict(l=10, r=10, t=36, b=10))
    d.update(kw); return d

def _ax(**kw):
    d = dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER)
    d.update(kw); return d

# ── sidebar ───────────────────────────────────────────────────────────────────
def sidebar() -> tuple[str, str]:
    with st.sidebar:
        # Logo
        st.markdown(
            f'<div style="padding:16px 0 20px">'
            f'<div style="font-size:1.4rem;font-weight:800;color:{BLUE}">📈 NiftyPulse</div>'
            f'<div style="font-size:.72rem;color:{MUTED};margin-top:2px">'
            f'Nifty 500 Stock Screener</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Navigation — just 3 options, clean radio
        st.markdown(
            f'<div style="font-size:.7rem;color:{MUTED};text-transform:uppercase;'
            f'letter-spacing:.08em;margin-bottom:6px">Navigation</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "",
            options=["🔍  Scanner", "📊  Fundamentals", "🏆  Best Picks"],
            label_visibility="collapsed",
        )

        st.markdown(f'<hr style="border-color:{BORDER};margin:16px 0">', unsafe_allow_html=True)

        # Timeframe selector — used by Scanner & Best Picks
        st.markdown(
            f'<div style="font-size:.7rem;color:{MUTED};text-transform:uppercase;'
            f'letter-spacing:.08em;margin-bottom:6px">Timeframe</div>',
            unsafe_allow_html=True,
        )
        tf = st.radio(
            "",
            options=["5m", "15m", "1h", "1d"],
            index=3,
            horizontal=True,
            label_visibility="collapsed",
        )

        st.markdown(f'<hr style="border-color:{BORDER};margin:16px 0">', unsafe_allow_html=True)

        # Status
        st.markdown(
            f'<div style="font-size:.72rem;color:{MUTED}">'
            f'<span style="display:inline-block;width:7px;height:7px;border-radius:50%;'
            f'background:{GREEN};margin-right:5px;vertical-align:middle"></span>'
            f'<b style="color:{GREEN}">Paper Trading</b><br>'
            f'<span style="margin-left:12px">{datetime.now().strftime("%d %b %Y  %H:%M")} IST</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p style="font-size:.65rem;color:{MUTED};margin-top:10px;line-height:1.4">'
            f'Not financial advice.<br>Always do your own research.</p>',
            unsafe_allow_html=True,
        )
    return page, tf


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: SCANNER — When to Buy
# ═══════════════════════════════════════════════════════════════════════════════

def page_scanner(tf: str):
    st.markdown(
        f'<h1 style="font-size:1.6rem;font-weight:700;margin-bottom:4px">🔍 Stock Scanner</h1>'
        f'<p style="color:{MUTED};font-size:.85rem;margin-bottom:16px">'
        f'Find stocks with SMA crossover signals confirmed by volume — '
        f'<b style="color:{TEXT}">when</b> to buy</p>',
        unsafe_allow_html=True,
    )

    # ── controls ──
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        signal_type = st.selectbox(
            "Signal to find",
            ["🟢 Any bullish signal",
             "🟢 Golden Cross — 5 & 20 SMA (short-term)",
             "🟢 Golden Cross — 50 & 200 SMA (long-term)",
             "🔴 Any bearish signal",
             "🔴 Death Cross — 5 & 20 SMA (short-term)",
             "🔴 Death Cross — 50 & 200 SMA (long-term)"],
        )
    with c2:
        n_scan = st.select_slider(
            "Number of stocks to scan",
            options=[20, 50, 100, 200, 495],
            value=50,
        )
    with c3:
        vol_only = st.checkbox("Volume ✓ only", value=True,
                               help="Only show stocks where last bar volume > 1.5× average")

    scan_clicked = st.button("🔍 Scan Now", type="primary", use_container_width=False)

    # ── explanation box ──
    if not scan_clicked:
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:8px;'
            f'padding:16px 20px;margin-top:8px">'
            f'<div style="font-weight:600;margin-bottom:8px">How signals work</div>'
            f'<div style="font-size:.82rem;color:{MUTED};line-height:1.7">'
            f'🟢 <b style="color:{TEXT}">Golden Cross (5/20 SMA)</b> — '
            f'5-day average crosses above 20-day average. Short-term bullish. '
            f'Good for swing trades (hold 3–7 days).<br>'
            f'🟢 <b style="color:{TEXT}">Golden Cross (50/200 SMA)</b> — '
            f'50-day average crosses above 200-day average. Long-term bullish. '
            f'Good for positional trades (hold weeks–months).<br>'
            f'📈 <b style="color:{TEXT}">Volume confirmation</b> — '
            f'Last bar volume > 1.5× the 20-bar average. '
            f'High volume on a crossover = stronger signal.'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        return

    # ── run scan ──
    signal_map = {
        "🟢 Any bullish signal"                      : ["golden_cross_short", "golden_cross_long"],
        "🟢 Golden Cross — 5 & 20 SMA (short-term)" : ["golden_cross_short"],
        "🟢 Golden Cross — 50 & 200 SMA (long-term)": ["golden_cross_long"],
        "🔴 Any bearish signal"                      : ["death_cross_short", "death_cross_long"],
        "🔴 Death Cross — 5 & 20 SMA (short-term)"  : ["death_cross_short"],
        "🔴 Death Cross — 50 & 200 SMA (long-term)" : ["death_cross_long"],
    }
    wanted_signals = signal_map[signal_type]
    tickers = all_tickers()[:n_scan]

    from src.signals.technical import fetch_and_signal
    from concurrent.futures import ThreadPoolExecutor, as_completed

    prog = st.progress(0, text=f"Scanning {n_scan} stocks on {tf}…")
    results, done = [], 0
    with ThreadPoolExecutor(max_workers=15) as ex:
        futures = {ex.submit(fetch_and_signal, t, tf): t for t in tickers}
        for fut in as_completed(futures):
            try: results.append(fut.result())
            except Exception: pass
            done += 1
            prog.progress(done / n_scan, text=f"Scanned {done} / {n_scan}…")
    prog.empty()

    df = pd.DataFrame(results)
    if df.empty:
        st.error("No data returned. Check your internet connection."); return

    # filter
    df = df[df["signal"].isin(wanted_signals)]
    if vol_only:
        df = df[df["vol_confirm"] == True]

    df = df.sort_values("vol_ratio", ascending=False).reset_index(drop=True)

    if df.empty:
        st.warning(
            f"No stocks matched on **{tf}** with current filters.  \n"
            f"Try: a different timeframe, remove volume filter, or scan more stocks."
        )
        return

    # ── summary numbers ──
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Signals found",    str(len(df)))
    k2.metric("Vol confirmed",    str(int(df["vol_confirm"].sum())))
    k3.metric("Avg vol ratio",    f"{df['vol_ratio'].mean():.2f}×")
    k4.metric("Timeframe",        tf)

    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

    # ── results table ──
    signal_label = {
        "golden_cross_short": "🟢 Golden Cross 5/20",
        "golden_cross_long" : "🟢 Golden Cross 50/200",
        "death_cross_short" : "🔴 Death Cross 5/20",
        "death_cross_long"  : "🔴 Death Cross 50/200",
        "none"              : "—",
    }
    trend_icon = {"bullish": "🟢", "bearish": "🔴", "neutral": "⬜"}

    disp = pd.DataFrame({
        "Symbol"       : df["ticker"].str.replace(".NS", "", regex=False),
        "Signal"       : df["signal"].map(signal_label).fillna("—"),
        "Short Trend"  : df["short_trend"].map(trend_icon).fillna("⬜"),
        "Long Trend"   : df["long_trend"].map(trend_icon).fillna("⬜"),
        "Vol Ratio"    : df["vol_ratio"].apply(lambda v: f"{v:.2f}×" if pd.notna(v) else "—"),
        "Price"        : df["close"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "SMA 5"        : df["sma5"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "SMA 20"       : df["sma20"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "Bars ago"     : df["crossover_bars_ago"].fillna("—"),
    })

    st.dataframe(
        disp,
        use_container_width=True,
        hide_index=True,
        height=min(60 + len(disp) * 38, 480),
    )

    # ── chart for top result ──
    if len(df) > 0:
        top = df.iloc[0]["ticker"]
        st.markdown(
            f'<div style="font-size:.85rem;font-weight:600;margin:12px 0 4px">'
            f'📊 Chart — {top.replace(".NS", "")}  '
            f'<span style="color:{MUTED};font-weight:400">({tf})</span></div>',
            unsafe_allow_html=True,
        )
        _sma_chart(top, tf)


@st.cache_data(ttl=300)
def _sma_chart(ticker: str, tf: str):
    try:
        import yfinance as yf
        cfg = {"5m":("5m","5d"), "15m":("15m","5d"),
               "1h":("1h","30d"), "1d":("1d","2y")}
        interval, period = cfg.get(tf, ("1d","2y"))
        raw = yf.download(ticker, interval=interval, period=period,
                          auto_adjust=True, progress=False, timeout=10)
        if raw.empty: st.warning("No data for chart."); return
        raw.columns = [c.lower() if isinstance(c, str) else c[0].lower()
                       for c in raw.columns]
        close  = raw["close"].astype(float)
        volume = raw["volume"].astype(float)
        dates  = raw.index

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.72, 0.28], vertical_spacing=0.02)

        # Price + SMAs
        fig.add_trace(go.Scatter(x=dates, y=close, name="Price",
            line=dict(color=TEXT, width=1.8)), row=1, col=1)

        sma_cfg = [(5,GREEN,"SMA 5"),(20,BLUE,"SMA 20"),
                   (50,YELLOW,"SMA 50"),(200,ORANGE,"SMA 200")]
        for window, clr, name in sma_cfg:
            if len(close) >= window:
                fig.add_trace(go.Scatter(
                    x=dates, y=close.rolling(window).mean(), name=name,
                    line=dict(color=clr, width=1.4,
                              dash="solid" if window <= 20 else "dot")), row=1, col=1)

        # Volume
        vol_ma = volume.rolling(20).mean()
        fig.add_trace(go.Bar(x=dates, y=volume, name="Volume",
            marker_color=[GREEN if v > a else MUTED
                          for v, a in zip(volume, vol_ma.fillna(0))],
            opacity=0.5), row=2, col=1)
        fig.add_trace(go.Scatter(x=dates, y=vol_ma, name="Vol MA20",
            line=dict(color=RED, width=1.2, dash="dot")), row=2, col=1)

        fig.update_layout(**_pb(
            xaxis2=_ax(), yaxis=_ax(title="Price (₹)"),
            yaxis2=_ax(title="Volume"),
            legend=dict(orientation="h", y=1.04,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
            height=400,
        ))
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Chart error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: FUNDAMENTALS — What to Buy
# ═══════════════════════════════════════════════════════════════════════════════

def page_fundamentals():
    st.markdown(
        f'<h1 style="font-size:1.6rem;font-weight:700;margin-bottom:4px">📊 Fundamentals</h1>'
        f'<p style="color:{MUTED};font-size:.85rem;margin-bottom:16px">'
        f'14-point scorecard to check if a stock is worth buying — '
        f'<b style="color:{TEXT}">what</b> to buy</p>',
        unsafe_allow_html=True,
    )

    # ── single stock lookup ──
    c1, c2 = st.columns([3, 1])
    with c1:
        symbol = st.text_input(
            "Enter stock symbol",
            placeholder="e.g.  HDFCBANK  or  TCS  or  INFY",
            label_visibility="collapsed",
        )
    with c2:
        go_btn = st.button("Check Stock →", type="primary", use_container_width=True,
                           disabled=not symbol.strip())

    if go_btn and symbol.strip():
        sym    = symbol.strip().upper()
        ticker = sym if sym.endswith(".NS") else sym + ".NS"
        with st.spinner(f"Fetching data for {sym}…"):
            from src.data.fundamentals import fetch_fundamentals, fetch_5yr_trends
            r      = fetch_fundamentals(ticker)
            trends = fetch_5yr_trends(ticker)
        _show_scorecard(r, trends)
        return

    # ── batch screener ──
    st.markdown(f'<hr style="border-color:{BORDER};margin:12px 0">', unsafe_allow_html=True)
    st.markdown(
        f'<div style="font-size:.85rem;font-weight:600;margin-bottom:8px">'
        f'Or screen multiple stocks at once</div>',
        unsafe_allow_html=True,
    )
    bc1, bc2, bc3 = st.columns([2, 1, 1])
    with bc1:
        n_screen = st.select_slider("Stocks to screen", [20, 50, 100, 200], value=50)
    with bc2:
        min_score = st.number_input("Min score (out of 14)", 0, 14, 8)
    with bc3:
        st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
        screen_btn = st.button("🔎 Screen Now", use_container_width=True)

    if screen_btn:
        with st.spinner(f"Screening {n_screen} stocks… (~30-60s)"):
            from src.data.fundamentals import screen_universe, format_fundamental_row
            df_fund = screen_universe(all_tickers()[:n_screen],
                                      min_score=min_score, max_workers=10)

        if df_fund.empty:
            st.warning(f"No stocks scored ≥ {min_score}. Try lowering the minimum.")
            return

        st.success(f"✅ {len(df_fund)} stocks scored ≥ {min_score}/14")

        rows = [format_fundamental_row(r) for _, r in df_fund.iterrows()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                     hide_index=True, height=min(60+len(rows)*38, 500))

        # Simple score chart
        fig = go.Figure(go.Bar(
            x=df_fund["ticker"].str.replace(".NS","",regex=False),
            y=df_fund["score"],
            marker_color=[GREEN if s>=10 else BLUE if s>=7 else RED
                          for s in df_fund["score"]],
            text=df_fund["grade"], textposition="outside",
            textfont=dict(color=TEXT, size=9),
        ))
        fig.add_hline(y=10, line_dash="dash", line_color=YELLOW,
                      annotation_text=" Strong Buy threshold")
        fig.update_layout(**_pb(
            title=dict(text="Fundamental Score by Stock", x=0),
            xaxis=_ax(tickangle=-40),
            yaxis=_ax(title="Score /14", range=[0, 16]),
            height=320,
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Show criteria reference
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:8px;'
            f'padding:16px 20px;margin-top:4px;font-size:.82rem">'
            f'<div style="font-weight:600;margin-bottom:10px">What gets scored (14 points total)</div>'
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;color:{MUTED}">'
            f'<span>✦ ROE &gt; 15%</span>'
            f'<span>✦ ROCE &gt; 15%</span>'
            f'<span>✦ Operating Margin &gt; 10%</span>'
            f'<span>✦ Net Margin &gt; 5%</span>'
            f'<span>✦ Revenue CAGR &gt; 10%</span>'
            f'<span>✦ EPS Growth &gt; 0%</span>'
            f'<span>✦ Debt / Equity &lt; 1.0</span>'
            f'<span>✦ Interest Coverage &gt; 3×</span>'
            f'<span>✦ Positive Free Cash Flow</span>'
            f'<span>✦ Current Ratio &gt; 1.5</span>'
            f'<span>✦ P/E &lt; 40</span>'
            f'<span>✦ PEG &lt; 2</span>'
            f'<span>✦ Promoter Holding &gt; 35%</span>'
            f'<span>✦ Institutional Holding &gt; 10%</span>'
            f'</div>'
            f'<div style="margin-top:10px;color:{MUTED}">'
            f'Score ≥ 10/14 → <b style="color:{GREEN}">⭐ Strong Buy</b> &nbsp;|&nbsp; '
            f'7–9 → <b style="color:{BLUE}">👀 Watch</b> &nbsp;|&nbsp; '
            f'&lt; 7 → <b style="color:{RED}">❌ Skip</b>'
            f'</div></div>',
            unsafe_allow_html=True,
        )


def _show_scorecard(r: dict, trends: dict):
    if r.get("error"):
        st.error(f"Could not fetch data: {r['error']}"); return

    sym   = r["ticker"].replace(".NS", "")
    score = r["score"]
    grade_clr = GREEN if score >= 10 else BLUE if score >= 7 else RED

    # ── header ──
    st.markdown(
        f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;'
        f'padding:16px 20px;margin:12px 0">'
        f'<div style="display:flex;align-items:center;gap:14px">'
        f'<div style="font-size:1.6rem;font-weight:800">{sym}</div>'
        f'<div style="background:{grade_clr}22;color:{grade_clr};padding:4px 14px;'
        f'border-radius:999px;font-size:.9rem;font-weight:700">{r["grade"]}</div>'
        f'<div style="color:{MUTED};font-size:.85rem;margin-left:4px">'
        f'Score: <b style="color:{TEXT};font-size:1.1rem">{score}</b> / 14</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── checklist + key metrics side by side ──
    left, right = st.columns([1, 1])

    with left:
        st.markdown(f'<div style="font-size:.8rem;font-weight:600;color:{MUTED};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Checklist</div>', unsafe_allow_html=True)
        checks = r.get("checks", {})
        rows_html = ""
        for name, passed in checks.items():
            icon  = f'<span style="color:{GREEN}">✅</span>' if passed \
                    else f'<span style="color:{RED}">❌</span>'
            clr   = TEXT if passed else MUTED
            rows_html += (f'<div style="padding:4px 0;font-size:.82rem;'
                          f'color:{clr};border-bottom:1px solid {BORDER}">'
                          f'{icon}&nbsp; {name}</div>')
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BORDER};'
            f'border-radius:8px;padding:10px 14px">{rows_html}</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(f'<div style="font-size:.8rem;font-weight:600;color:{MUTED};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Key Metrics</div>', unsafe_allow_html=True)

        def pct(v): return f"{v*100:.1f}%" if not np.isnan(v) else "N/A"
        def num(v, d=1): return f"{v:.{d}f}" if not np.isnan(v) else "N/A"
        de = r.get("de_ratio", np.nan)

        metrics = [
            ("Return on Equity",     pct(r.get("roe", np.nan))),
            ("ROCE",                 pct(r.get("roce", np.nan))),
            ("Operating Margin",     pct(r.get("op_margin", np.nan))),
            ("Net Margin",           pct(r.get("net_margin", np.nan))),
            ("Revenue CAGR (4yr)",   pct(r.get("revenue_cagr", np.nan))),
            ("EPS Growth",           pct(r.get("eps_growth", np.nan))),
            ("Debt / Equity",        f"{de/100:.2f}x" if not np.isnan(de) else "N/A"),
            ("Interest Coverage",    num(r.get("interest_cov", np.nan))),
            ("P/E Ratio",            num(r.get("pe", np.nan))),
            ("PEG Ratio",            num(r.get("peg", np.nan), 2)),
            ("Promoter Holding",     pct(r.get("promoter_hold", np.nan))),
            ("Institutional Hold",   pct(r.get("inst_hold", np.nan))),
        ]
        rows_html2 = ""
        for name, val in metrics:
            rows_html2 += (f'<div style="display:flex;justify-content:space-between;'
                           f'padding:4px 0;font-size:.82rem;border-bottom:1px solid {BORDER}">'
                           f'<span style="color:{MUTED}">{name}</span>'
                           f'<span style="color:{TEXT};font-weight:600">{val}</span></div>')
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BORDER};'
            f'border-radius:8px;padding:10px 14px">{rows_html2}</div>',
            unsafe_allow_html=True,
        )

    # ── 5-year trend charts — 2 × 2 grid ──
    st.markdown(
        f'<div style="font-size:.85rem;font-weight:600;margin:16px 0 8px">'
        f'5-Year Financial Trends</div>',
        unsafe_allow_html=True,
    )
    t1, t2 = st.columns(2)
    t3, t4 = st.columns(2)

    def _bar_chart(series: pd.Series, title: str, unit: str, container):
        if series.empty:
            container.caption(f"{title}: no data"); return
        years = [str(d)[:4] for d in series.index]
        vals  = series.values
        fig   = go.Figure(go.Bar(
            x=years, y=vals,
            marker_color=[GREEN if v >= 0 else RED for v in vals],
            text=[f"{v:.0f}{unit}" for v in vals],
            textposition="outside", textfont=dict(color=TEXT, size=9),
        ))
        fig.add_hline(y=0, line_dash="dot", line_color=MUTED, line_width=1)
        fig.update_layout(**_pb(
            title=dict(text=title, font=dict(size=11), x=0),
            xaxis=_ax(), yaxis=_ax(title=unit),
            height=210, margin=dict(l=8,r=8,t=30,b=8),
        ))
        container.plotly_chart(fig, use_container_width=True,
                               config={"displayModeBar": False})

    def _line_chart(s1: pd.Series, n1: str, s2: pd.Series, n2: str,
                   title: str, unit: str, container):
        if s1.empty and s2.empty:
            container.caption(f"{title}: no data"); return
        fig = go.Figure()
        for s, nm, clr in [(s1, n1, BLUE), (s2, n2, GREEN)]:
            if not s.empty:
                fig.add_trace(go.Scatter(
                    x=[str(d)[:4] for d in s.index], y=s.values,
                    name=nm, line=dict(color=clr, width=2),
                    mode="lines+markers", marker=dict(size=6),
                ))
        fig.add_hline(y=0, line_dash="dot", line_color=MUTED, line_width=1)
        fig.update_layout(**_pb(
            title=dict(text=title, font=dict(size=11), x=0),
            xaxis=_ax(), yaxis=_ax(title=unit),
            legend=dict(orientation="h", y=1.12,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
            height=210, margin=dict(l=8,r=8,t=30,b=8),
        ))
        container.plotly_chart(fig, use_container_width=True,
                               config={"displayModeBar": False})

    _bar_chart(trends.get("revenue", pd.Series(dtype=float)),
               "Revenue (₹ Cr)", "Cr", t1)
    _line_chart(trends.get("op_margin", pd.Series(dtype=float)), "Op Margin",
                trends.get("net_margin", pd.Series(dtype=float)), "Net Margin",
                "Profit Margins (%)", "%", t2)
    _bar_chart(trends.get("fcf", pd.Series(dtype=float)),
               "Free Cash Flow (₹ Cr)", "Cr", t3)
    _bar_chart(trends.get("net_income", pd.Series(dtype=float)),
               "Net Income (₹ Cr)", "Cr", t4)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: BEST PICKS — Combined Point 1 + Point 2
# ═══════════════════════════════════════════════════════════════════════════════

def page_best_picks(tf: str):
    st.markdown(
        f'<h1 style="font-size:1.6rem;font-weight:700;margin-bottom:4px">🏆 Best Picks</h1>'
        f'<p style="color:{MUTED};font-size:.85rem;margin-bottom:16px">'
        f'Stocks with <b style="color:{GREEN}">bullish technical signal</b> '
        f'<b style="color:{MUTED}">AND</b> '
        f'<b style="color:{BLUE}">strong fundamentals</b> — the final buy list</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        n_scan     = st.select_slider("Stocks to scan", [20, 50, 100, 200], value=50)
    with c2:
        min_score  = st.number_input("Min fundamental score", 0, 14, 8,
                                     help="Out of 14. 10+ = Strong Buy")
    with c3:
        require_vol = st.checkbox("Volume confirmed", value=True)

    find_btn = st.button("🏆 Find Best Stocks Now", type="primary")

    if not find_btn:
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:8px;'
            f'padding:16px 20px;margin-top:8px;font-size:.84rem;line-height:1.8">'
            f'<b>How it works in 2 steps:</b><br>'
            f'<b style="color:{GREEN}">Step 1</b> — Scans {n_scan} Nifty 500 stocks '
            f'for golden cross signals on <b>{tf}</b> timeframe<br>'
            f'<b style="color:{BLUE}">Step 2</b> — For each bullish stock, '
            f'checks 14 fundamental criteria<br>'
            f'<b style="color:{TEXT}">Result</b> — Only stocks that pass both: '
            f'technically ready <b>and</b> fundamentally strong'
            f'</div>',
            unsafe_allow_html=True,
        )
        return

    tickers = all_tickers()[:n_scan]

    # Step 1 — Technical
    from src.signals.technical import fetch_and_signal
    from src.data.fundamentals import fetch_fundamentals, format_fundamental_row
    from concurrent.futures import ThreadPoolExecutor, as_completed

    p1 = st.progress(0, text="Step 1 — Scanning for golden cross signals…")
    tech, done = [], 0
    with ThreadPoolExecutor(max_workers=15) as ex:
        futs = {ex.submit(fetch_and_signal, t, tf): t for t in tickers}
        for fut in as_completed(futs):
            try: tech.append(fut.result())
            except Exception: pass
            done += 1
            p1.progress(done/n_scan, text=f"Step 1 — Technical: {done}/{n_scan}")
    p1.empty()

    df_tech = pd.DataFrame(tech)
    if df_tech.empty:
        st.error("No data returned."); return

    bullish = df_tech[df_tech["signal"].isin(
        ["golden_cross_short", "golden_cross_long"]
    )].copy()
    if require_vol:
        bullish = bullish[bullish["vol_confirm"] == True]

    if bullish.empty:
        st.info(
            f"No golden cross signals found on **{tf}** in {n_scan} stocks.  \n"
            f"Try: a different timeframe, more stocks, or uncheck Volume confirmed."
        )
        return

    st.info(f"Found **{len(bullish)}** stocks with bullish signals. Checking fundamentals…")

    # Step 2 — Fundamentals
    p2 = st.progress(0, text="Step 2 — Checking fundamentals…")
    fund, done = [], 0
    total = len(bullish)
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs2 = {ex.submit(fetch_fundamentals, t): t
                 for t in bullish["ticker"].tolist()}
        for fut in as_completed(futs2):
            try: fund.append(fut.result())
            except Exception: pass
            done += 1
            p2.progress(done/total, text=f"Step 2 — Fundamentals: {done}/{total}")
    p2.empty()

    df_fund = pd.DataFrame(fund)
    df_fund = df_fund[df_fund["score"] >= min_score]

    if df_fund.empty:
        st.warning(
            f"No bullish stocks passed fundamental score ≥ {min_score}.  \n"
            f"Lower the minimum score and try again."
        )
        return

    # Merge
    df_tech["sym"]  = df_tech["ticker"].str.replace(".NS","",regex=False)
    df_fund["sym"]  = df_fund["ticker"].str.replace(".NS","",regex=False)
    merged = pd.merge(
        df_fund, df_tech[["sym","signal","short_trend","long_trend",
                           "vol_confirm","vol_ratio","close","crossover_bars_ago"]],
        on="sym", how="inner"
    ).sort_values("score", ascending=False).reset_index(drop=True)

    # ── result ──
    st.success(
        f"🏆 **{len(merged)} stocks** pass both technical signal "
        f"AND fundamental score ≥ {min_score}/14"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Score",   f"{merged['score'].max()}/14")
    k2.metric("Avg Score",    f"{merged['score'].mean():.1f}/14")
    k3.metric("Strong Buy (≥10)", str(len(merged[merged["score"]>=10])))
    k4.metric("Watch (7-9)",      str(len(merged[(merged["score"]>=7) & (merged["score"]<10)])))

    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

    signal_lbl = {
        "golden_cross_short": "🟢 5/20 Golden",
        "golden_cross_long" : "🟢 50/200 Golden",
    }
    def pct(v): return f"{v*100:.1f}%" if not np.isnan(v) else "N/A"

    disp = pd.DataFrame({
        "Symbol"      : merged["sym"],
        "Grade"       : merged["grade"],
        "Score"       : merged["score"].apply(lambda v: f"{v}/14"),
        "Signal"      : merged["signal"].map(signal_lbl).fillna("—"),
        "Vol ✓"       : merged["vol_confirm"].map({True:"✅",False:"❌"}),
        "Price"       : merged["close"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "ROE"         : merged["roe"].apply(pct),
        "P/E"         : merged["pe"].apply(lambda v: f"{v:.1f}" if not np.isnan(v) else "N/A"),
        "Promoter"    : merged["promoter_hold"].apply(pct),
        "Mkt Cap"     : merged["market_cap"].apply(
            lambda v: f"₹{v/1e9:.0f}Bn" if not np.isnan(v) and v>0 else "N/A"),
    })

    st.dataframe(disp, use_container_width=True, hide_index=True,
                 height=min(60 + len(disp)*38, 520))

    # Score chart
    fig = go.Figure(go.Bar(
        x=merged["sym"], y=merged["score"],
        marker_color=[GREEN if s>=10 else BLUE if s>=7 else RED
                      for s in merged["score"]],
        text=merged["grade"], textposition="outside",
        textfont=dict(color=TEXT, size=9),
    ))
    fig.add_hline(y=10, line_dash="dash", line_color=YELLOW,
                  annotation_text=" Strong Buy (10+)")
    fig.update_layout(**_pb(
        title=dict(text="Fundamental Score — Best Picks", x=0),
        xaxis=_ax(tickangle=-35), yaxis=_ax(title="Score /14", range=[0,16]),
        height=300,
    ))
    st.plotly_chart(fig, use_container_width=True)

    # SMA chart for top pick
    top = merged.iloc[0]
    st.markdown(
        f'<div style="font-size:.85rem;font-weight:600;margin:12px 0 4px">'
        f'📊 Top Pick: <b>{top["sym"]}</b> — '
        f'{top["grade"]}  Score {top["score"]}/14'
        f'</div>',
        unsafe_allow_html=True,
    )
    _sma_chart(top["ticker"], tf)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    page, tf = sidebar()

    if   "Scanner"      in page: page_scanner(tf)
    elif "Fundamentals" in page: page_fundamentals()
    elif "Best Picks"   in page: page_best_picks(tf)


if __name__ == "__main__":
    main()
