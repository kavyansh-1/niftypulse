"""
NiftyPulse Dashboard v4 — Clean Professional Theme
====================================================
3 pages:
  🔍 Scanner      — SMA crossover signals, all 4 TFs, 495 stocks
  📊 Fundamentals — 14-point scorecard + 5-year trend charts
  🏆 Best Picks   — Technical signal + Fundamentals combined

Theme: White/light professional, blue accent, clean typography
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

# ── Light professional colour palette ─────────────────────────────────────────
BG       = "#F8FAFC"       # page background — near white
CARD     = "#FFFFFF"       # card background
BORDER   = "#E2E8F0"       # subtle border
ACCENT   = "#2563EB"       # primary blue
GREEN    = "#16A34A"       # bullish / pass
RED      = "#DC2626"       # bearish / fail
YELLOW   = "#D97706"       # warning / watch
MUTED    = "#64748B"       # secondary text
TEXT     = "#0F172A"       # primary text
LIGHT    = "#F1F5F9"       # row stripes / hover
ORANGE   = "#EA580C"       # SMA 200

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NiftyPulse",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
  /* ── Global ── */
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
      background: {BG} !important;
      color: {TEXT};
      font-family: "Inter", "Segoe UI", sans-serif;
  }}

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {{
      background: {CARD} !important;
      border-right: 1px solid {BORDER} !important;
  }}

  /* ── Block padding ── */
  .block-container {{ padding: 1.2rem 1.6rem 2rem !important; }}

  /* ── Metric cards ── */
  [data-testid="metric-container"] {{
      background: {CARD};
      border: 1px solid {BORDER};
      border-radius: 10px;
      padding: 14px 18px;
      box-shadow: 0 1px 3px rgba(0,0,0,.06);
  }}
  [data-testid="metric-container"] label {{
      color: {MUTED}; font-size: .73rem; font-weight: 600;
      text-transform: uppercase; letter-spacing: .04em;
  }}
  [data-testid="stMetricValue"] {{
      color: {TEXT}; font-size: 1.6rem; font-weight: 700;
  }}
  [data-testid="stMetricDelta"] {{ font-size: .78rem; }}

  /* ── Buttons ── */
  .stButton > button {{
      background: {ACCENT} !important;
      color: white !important;
      border: none !important;
      border-radius: 8px !important;
      font-weight: 600 !important;
      padding: 0.5rem 1.4rem !important;
      transition: opacity .15s;
  }}
  .stButton > button:hover {{ opacity: .88; }}

  /* ── Selectbox / input ── */
  [data-baseweb="select"] > div {{
      background: {CARD} !important;
      border-color: {BORDER} !important;
      border-radius: 8px !important;
      color: {TEXT} !important;
  }}
  [data-testid="stTextInput"] input {{
      background: {CARD};
      border: 1.5px solid {BORDER};
      border-radius: 8px;
      color: {TEXT};
      padding: 0.5rem 0.8rem;
  }}

  /* ── DataFrames ── */
  div[data-testid="stDataFrame"] {{
      border: 1px solid {BORDER} !important;
      border-radius: 10px !important;
      overflow: hidden;
  }}

  /* ── Hide clutter ── */
  #MainMenu, footer, [data-testid="stToolbar"] {{ display: none !important; }}

  /* ── Scrollbar ── */
  ::-webkit-scrollbar {{ width: 5px; height: 5px; }}
  ::-webkit-scrollbar-track {{ background: {BG}; }}
  ::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 4px; }}

  /* ── Info / success / warning boxes ── */
  [data-testid="stInfo"] {{
      background: #EFF6FF; border-left: 4px solid {ACCENT};
      border-radius: 6px; color: {TEXT};
  }}
  [data-testid="stSuccess"] {{
      background: #F0FDF4; border-left: 4px solid {GREEN};
      border-radius: 6px; color: {TEXT};
  }}
  [data-testid="stWarning"] {{
      background: #FFFBEB; border-left: 4px solid {YELLOW};
      border-radius: 6px; color: {TEXT};
  }}

  /* ── Radio buttons in sidebar ── */
  .stRadio label {{ color: {TEXT} !important; font-weight: 500; }}
  .stRadio div[role="radiogroup"] {{ gap: 2px; }}

  /* ── Divider ── */
  hr {{ border: none; border-top: 1px solid {BORDER}; margin: 1rem 0; }}
</style>
""", unsafe_allow_html=True)

# ── Plotly theme ───────────────────────────────────────────────────────────────
def _pb(**kw):
    d = dict(
        paper_bgcolor=CARD,
        plot_bgcolor="#FAFCFF",
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(l=12, r=12, t=36, b=12),
    )
    d.update(kw)
    return d

def _ax(**kw):
    d = dict(gridcolor="#EEF2FF", zerolinecolor=BORDER,
             linecolor=BORDER, tickfont=dict(color=MUTED))
    d.update(kw)
    return d

# ── Universe ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_universe() -> pd.DataFrame:
    p = ROOT / "data" / "universe" / "nifty500.csv"
    if p.exists():
        return pd.read_csv(p)
    syms = ["RELIANCE","HDFCBANK","INFY","TCS","ICICIBANK","SBIN","LT","BAJFINANCE",
            "HINDUNILVR","AXISBANK","KOTAKBANK","WIPRO","SUNPHARMA","MARUTI","NTPC",
            "TATAMOTORS","TECHM","TITAN","ULTRACEMCO","ADANIENT","BPCL","DRREDDY"]
    return pd.DataFrame({"symbol": syms, "yf_ticker": [s+".NS" for s in syms],
                         "company_name": syms, "industry": [""]*len(syms)})

@st.cache_data(ttl=3600)
def all_tickers() -> list[str]:
    return load_universe()["yf_ticker"].dropna().tolist()

# ── Sidebar ────────────────────────────────────────────────────────────────────
def sidebar() -> tuple[str, str]:
    with st.sidebar:
        # Logo
        st.markdown(
            f'<div style="padding:20px 4px 24px">'
            f'<div style="font-size:1.5rem;font-weight:800;color:{ACCENT}">'
            f'📈 NiftyPulse</div>'
            f'<div style="font-size:.75rem;color:{MUTED};margin-top:3px">'
            f'Nifty 500 Stock Screener</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(f'<div style="font-size:.7rem;font-weight:700;color:{MUTED};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px">'
                    f'Pages</div>', unsafe_allow_html=True)

        page = st.radio(
            "", ["🔍  Scanner", "📊  Fundamentals", "🏆  Best Picks"],
            label_visibility="collapsed",
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:.7rem;font-weight:700;color:{MUTED};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Timeframe</div>', unsafe_allow_html=True)
        tf = st.radio("", ["5m","15m","1h","1d"], index=3,
                      horizontal=True, label_visibility="collapsed")

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown(
            f'<div style="font-size:.78rem;color:{MUTED};line-height:1.6">'
            f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
            f'background:{GREEN};margin-right:6px;vertical-align:middle"></span>'
            f'<b style="color:{TEXT}">Paper Trading</b><br>'
            f'<span style="margin-left:14px;font-size:.72rem">'
            f'{datetime.now().strftime("%d %b  %H:%M")} IST</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p style="font-size:.68rem;color:{MUTED};margin-top:10px">'
            f'Not financial advice.<br>Always do your own research.</p>',
            unsafe_allow_html=True,
        )
    return page, tf

# ── Page header helper ─────────────────────────────────────────────────────────
def _header(icon: str, title: str, subtitle: str):
    st.markdown(
        f'<div style="margin-bottom:20px">'
        f'<h1 style="font-size:1.75rem;font-weight:800;color:{TEXT};margin:0">'
        f'{icon} {title}</h1>'
        f'<p style="color:{MUTED};font-size:.88rem;margin:4px 0 0">{subtitle}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ── Info card helper ───────────────────────────────────────────────────────────
def _card(html: str, padding: str = "14px 18px"):
    st.markdown(
        f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;'
        f'padding:{padding};box-shadow:0 1px 4px rgba(0,0,0,.05)">{html}</div>',
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: SCANNER
# ═══════════════════════════════════════════════════════════════════════════════
def page_scanner(tf: str):
    _header("🔍","Stock Scanner","Find stocks showing SMA crossover signals with volume confirmation")

    # Controls row
    c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
    with c1:
        signal_choice = st.selectbox("Signal type", [
            "🟢 Any Bullish Signal",
            "🟢 Golden Cross — 5 & 20 SMA  (short term)",
            "🟢 Golden Cross — 50 & 200 SMA  (long term)",
            "🔴 Any Bearish Signal",
            "🔴 Death Cross — 5 & 20 SMA  (short term)",
            "🔴 Death Cross — 50 & 200 SMA  (long term)",
        ], label_visibility="visible")
    with c2:
        n_scan = st.select_slider("Stocks to scan",
                                  [20, 50, 100, 200, 495], value=50)
    with c3:
        vol_only = st.checkbox("Vol confirmed ✓", value=True,
                               help="Only stocks where volume > 1.5× 20-bar avg")
    with c4:
        st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
        scan_btn = st.button("Scan →", type="primary", use_container_width=True)

    # How-it-works card (shown until scan is run)
    if not scan_btn:
        _card(
            f'<div style="font-weight:700;font-size:.9rem;margin-bottom:10px;color:{TEXT}">'
            f'How signals work</div>'
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;font-size:.82rem">'
            f'<div><b style="color:{GREEN}">🟢 Golden Cross (5/20 SMA)</b><br>'
            f'<span style="color:{MUTED}">5-day avg crosses above 20-day avg.<br>'
            f'Short-term bullish. Good for swing trades.</span></div>'
            f'<div><b style="color:{GREEN}">🟢 Golden Cross (50/200 SMA)</b><br>'
            f'<span style="color:{MUTED}">50-day avg crosses above 200-day avg.<br>'
            f'Long-term bullish. Good for positional trades.</span></div>'
            f'<div><b style="color:{RED}">🔴 Death Cross (5/20 SMA)</b><br>'
            f'<span style="color:{MUTED}">5-day avg crosses below 20-day avg.<br>'
            f'Short-term bearish. Consider exiting.</span></div>'
            f'<div><b style="color:{YELLOW}">📈 Volume confirmation</b><br>'
            f'<span style="color:{MUTED}">Last bar volume &gt; 1.5× the 20-bar average.<br>'
            f'High volume = stronger, more reliable signal.</span></div>'
            f'</div>',
        )
        return

    # ── Run scan ──
    signal_map = {
        "🟢 Any Bullish Signal"                           : ["golden_cross_short","golden_cross_long"],
        "🟢 Golden Cross — 5 & 20 SMA  (short term)"     : ["golden_cross_short"],
        "🟢 Golden Cross — 50 & 200 SMA  (long term)"    : ["golden_cross_long"],
        "🔴 Any Bearish Signal"                           : ["death_cross_short","death_cross_long"],
        "🔴 Death Cross — 5 & 20 SMA  (short term)"      : ["death_cross_short"],
        "🔴 Death Cross — 50 & 200 SMA  (long term)"     : ["death_cross_long"],
    }
    wanted = signal_map[signal_choice]
    tickers = all_tickers()[:n_scan]

    from src.signals.technical import fetch_and_signal
    from concurrent.futures import ThreadPoolExecutor, as_completed

    prog = st.progress(0, text=f"Scanning {n_scan} stocks on {tf}…")
    results, done = [], 0
    with ThreadPoolExecutor(max_workers=15) as ex:
        futs = {ex.submit(fetch_and_signal, t, tf): t for t in tickers}
        for fut in as_completed(futs):
            try: results.append(fut.result())
            except Exception: pass
            done += 1
            prog.progress(done/n_scan, text=f"Scanned {done} / {n_scan}…")
    prog.empty()

    df = pd.DataFrame(results)
    if df.empty:
        st.error("No data returned. Check internet connection."); return

    df = df[df["signal"].isin(wanted)]
    if vol_only:
        df = df[df["vol_confirm"] == True]
    df = df.sort_values("vol_ratio", ascending=False).reset_index(drop=True)

    if df.empty:
        st.warning("No signals found with these filters. Try a different timeframe or remove volume filter.")
        return

    # KPI strip
    n_bull = len(df[df["signal"].isin(["golden_cross_short","golden_cross_long"])])
    n_bear = len(df[df["signal"].isin(["death_cross_short","death_cross_long"])])
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Signals found",    str(len(df)))
    k2.metric("🟢 Bullish",        str(n_bull))
    k3.metric("🔴 Bearish",        str(n_bear))
    k4.metric("📈 Vol confirmed",  str(int(df["vol_confirm"].sum())))

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

    # Results table
    sig_lbl = {
        "golden_cross_short":"🟢 Golden Cross 5/20",
        "golden_cross_long" :"🟢 Golden Cross 50/200",
        "death_cross_short" :"🔴 Death Cross 5/20",
        "death_cross_long"  :"🔴 Death Cross 50/200",
        "none":"—",
    }
    trend_icon = {"bullish":"🟢 Bullish","bearish":"🔴 Bearish","neutral":"⬜ Neutral"}

    disp = pd.DataFrame({
        "Symbol"      : df["ticker"].str.replace(".NS","",regex=False),
        "Signal"      : df["signal"].map(sig_lbl).fillna("—"),
        "Short Trend" : df["short_trend"].map(trend_icon).fillna("—"),
        "Long Trend"  : df["long_trend"].map(trend_icon).fillna("—"),
        "Vol Ratio"   : df["vol_ratio"].apply(lambda v: f"{v:.2f}×" if pd.notna(v) else "—"),
        "Price"       : df["close"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "SMA 5"       : df["sma5"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "SMA 20"      : df["sma20"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "Bars ago"    : df["crossover_bars_ago"].fillna("—"),
    })

    st.dataframe(disp, use_container_width=True, hide_index=True,
                 height=min(60+len(disp)*38, 480))

    # SMA chart for top result — always shown
    if len(df) > 0:
        top = df.iloc[0]["ticker"]
        st.markdown(
            f'<div style="font-size:.9rem;font-weight:700;color:{TEXT};margin:16px 0 6px">'
            f'📊 Chart: <span style="color:{ACCENT}">{top.replace(".NS","")}</span> '
            f'<span style="color:{MUTED};font-weight:400;font-size:.8rem">({tf} · Top result)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        _sma_chart(top, tf)


@st.cache_data(ttl=300)
def _sma_chart(ticker: str, tf: str):
    try:
        import yfinance as yf
        cfg = {"5m":("5m","5d"),"15m":("15m","5d"),
               "1h":("1h","30d"),"1d":("1d","2y")}
        interval, period = cfg.get(tf, ("1d","2y"))
        raw = yf.download(ticker, interval=interval, period=period,
                          auto_adjust=True, progress=False, timeout=10)
        if raw.empty: st.warning("No chart data."); return
        raw.columns=[c.lower() if isinstance(c,str) else c[0].lower() for c in raw.columns]
        close = raw["close"].astype(float)
        volume = raw["volume"].astype(float)
        dates = raw.index

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.72,0.28], vertical_spacing=0.02)

        fig.add_trace(go.Scatter(x=dates,y=close,name="Price",
            line=dict(color=TEXT,width=2)), row=1,col=1)

        for w,c,nm,dash in [(5,GREEN,"SMA 5","solid"),(20,ACCENT,"SMA 20","solid"),
                             (50,YELLOW,"SMA 50","dot"),(200,ORANGE,"SMA 200","dot")]:
            if len(close) >= w:
                fig.add_trace(go.Scatter(x=dates,y=close.rolling(w).mean(),name=nm,
                    line=dict(color=c,width=1.6,dash=dash)),row=1,col=1)

        vol_ma = volume.rolling(20).mean()
        fig.add_trace(go.Bar(x=dates,y=volume,name="Volume",
            marker_color=[GREEN if v>a else "#CBD5E1"
                          for v,a in zip(volume,vol_ma.fillna(0))],
            opacity=0.7),row=2,col=1)
        fig.add_trace(go.Scatter(x=dates,y=vol_ma,name="Vol MA20",
            line=dict(color=RED,width=1.5,dash="dot")),row=2,col=1)

        fig.update_layout(**_pb(
            xaxis2=_ax(), yaxis=_ax(title="Price (₹)"),
            yaxis2=_ax(title="Volume"),
            legend=dict(orientation="h",y=1.04,
                        bgcolor="rgba(255,255,255,0)",font=dict(size=10)),
            height=440,
        ))
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Chart error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: FUNDAMENTALS
# ═══════════════════════════════════════════════════════════════════════════════
def page_fundamentals():
    _header("📊","Fundamentals","14-point scorecard to decide what to buy")

    # Search bar — prominent, full width
    sc1, sc2 = st.columns([5,1])
    with sc1:
        sym_input = st.text_input(
            "", placeholder="Type a stock symbol  —  e.g.  HDFCBANK  or  TCS  or  INFY",
            label_visibility="collapsed",
        )
    with sc2:
        go_btn = st.button("Check →", type="primary",
                           use_container_width=True,
                           disabled=not sym_input.strip())

    if go_btn and sym_input.strip():
        sym    = sym_input.strip().upper()
        ticker = sym if sym.endswith(".NS") else sym+".NS"
        with st.spinner(f"Fetching data for {sym}…"):
            from src.data.fundamentals import fetch_fundamentals, fetch_5yr_trends
            r      = fetch_fundamentals(ticker)
            trends = fetch_5yr_trends(ticker)
        _scorecard(r, trends)
        return

    st.markdown("<hr>", unsafe_allow_html=True)

    # Batch screener
    st.markdown(
        f'<div style="font-size:.9rem;font-weight:700;color:{TEXT};margin-bottom:10px">'
        f'Or screen multiple stocks at once</div>',
        unsafe_allow_html=True,
    )
    b1,b2,b3 = st.columns([3,2,2])
    with b1:
        n_screen = st.select_slider("Stocks to screen",[20,50,100,200],value=50)
    with b2:
        min_score = st.number_input("Min score (out of 14)",0,14,8)
    with b3:
        st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
        screen_btn = st.button("Screen Now →", use_container_width=True)

    if screen_btn:
        with st.spinner(f"Screening {n_screen} stocks… (~30-60s)"):
            from src.data.fundamentals import screen_universe, format_fundamental_row
            df_fund = screen_universe(all_tickers()[:n_screen],
                                      min_score=min_score, max_workers=10)
        if df_fund.empty:
            st.warning(f"No stocks scored ≥ {min_score}. Lower the minimum score.")
            return

        st.success(f"✅ {len(df_fund)} stocks scored ≥ {min_score}/14")

        rows = [format_fundamental_row(r) for _, r in df_fund.iterrows()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                     hide_index=True, height=min(60+len(rows)*38,500))

        fig = go.Figure(go.Bar(
            x=df_fund["ticker"].str.replace(".NS","",regex=False),
            y=df_fund["score"],
            marker_color=[GREEN if s>=10 else ACCENT if s>=7 else RED
                          for s in df_fund["score"]],
            text=df_fund["grade"], textposition="outside",
            textfont=dict(color=MUTED,size=9),
        ))
        fig.add_hline(y=10, line_dash="dash", line_color=YELLOW,
                      annotation_text=" Strong Buy ≥ 10",
                      annotation_font=dict(color=YELLOW))
        fig.update_layout(**_pb(
            title=dict(text="Fundamental Score by Stock",x=0),
            xaxis=_ax(tickangle=-40),
            yaxis=_ax(title="Score /14",range=[0,16]),
            height=320,
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Criteria reference card
        _card(
            f'<div style="font-weight:700;font-size:.9rem;margin-bottom:12px;color:{TEXT}">'
            f'14 Criteria Checked</div>'
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px 24px;font-size:.81rem">'
            + "".join(
                f'<div style="color:{MUTED}">✦ {c}</div>'
                for c in ["ROE > 15%","ROCE > 15%","Operating Margin > 10%",
                          "Net Margin > 5%","Revenue CAGR > 10%","EPS Growth > 0%",
                          "Debt/Equity < 1.0","Interest Coverage > 3×",
                          "Positive Free Cash Flow","Current Ratio > 1.5",
                          "P/E < 40","PEG < 2",
                          "Promoter Holding > 35%","Institutional Hold > 10%"]
            )
            + f'</div>'
            f'<div style="margin-top:12px;padding-top:10px;border-top:1px solid {BORDER};'
            f'font-size:.81rem;color:{MUTED}">'
            f'Score ≥ 10 → <b style="color:{GREEN}">⭐ Strong Buy</b> &nbsp;|&nbsp; '
            f'7–9 → <b style="color:{ACCENT}">👀 Watch</b> &nbsp;|&nbsp; '
            f'&lt; 7 → <b style="color:{RED}">❌ Skip</b>'
            f'</div>',
        )


def _scorecard(r: dict, trends: dict):
    if r.get("error"):
        st.error(f"Could not fetch data: {r['error']}"); return

    sym   = r["ticker"].replace(".NS","")
    score = r["score"]
    grade_clr = GREEN if score>=10 else ACCENT if score>=7 else RED

    # Header
    st.markdown(
        f'<div style="background:{CARD};border:1px solid {BORDER};border-radius:12px;'
        f'padding:18px 22px;margin:12px 0;box-shadow:0 1px 4px rgba(0,0,0,.06)">'
        f'<div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">'
        f'<div style="font-size:1.8rem;font-weight:800;color:{TEXT}">{sym}</div>'
        f'<div style="background:{grade_clr}18;color:{grade_clr};padding:5px 16px;'
        f'border-radius:999px;font-size:.9rem;font-weight:700;border:1.5px solid {grade_clr}44">'
        f'{r["grade"]}</div>'
        f'<div style="font-size:1rem;color:{MUTED}">'
        f'Score: <span style="color:{TEXT};font-size:1.3rem;font-weight:700">{score}</span>'
        f'<span style="color:{MUTED}"> / 14</span></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Score bar (visual)
    st.markdown(
        f'<div style="background:{LIGHT};border-radius:999px;height:10px;'
        f'margin:0 0 16px;overflow:hidden">'
        f'<div style="background:{grade_clr};width:{score/14*100:.0f}%;'
        f'height:10px;border-radius:999px;transition:width .4s"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Two columns: checklist + metrics
    left, right = st.columns(2)

    with left:
        st.markdown(f'<div style="font-size:.78rem;font-weight:700;color:{MUTED};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Checklist</div>', unsafe_allow_html=True)
        checks = r.get("checks", {})
        rows_html = ""
        for name, passed in checks.items():
            ic  = f'<span style="color:{GREEN};font-size:.85rem">✅</span>' if passed \
                  else f'<span style="color:{RED};font-size:.85rem">❌</span>'
            clr = TEXT if passed else MUTED
            rows_html += (
                f'<div style="display:flex;align-items:center;gap:8px;padding:5px 0;'
                f'border-bottom:1px solid {BORDER};font-size:.82rem;color:{clr}">'
                f'{ic}<span>{name}</span></div>'
            )
        _card(rows_html, "10px 14px")

    with right:
        st.markdown(f'<div style="font-size:.78rem;font-weight:700;color:{MUTED};'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Key Numbers</div>', unsafe_allow_html=True)

        def pct(v): return f"{v*100:.1f}%" if not np.isnan(v) else "—"
        def num(v,d=1): return f"{v:.{d}f}" if not np.isnan(v) else "—"
        de = r.get("de_ratio",np.nan)

        metrics = [
            ("Return on Equity",   pct(r.get("roe",np.nan))),
            ("ROCE",               pct(r.get("roce",np.nan))),
            ("Operating Margin",   pct(r.get("op_margin",np.nan))),
            ("Net Margin",         pct(r.get("net_margin",np.nan))),
            ("Revenue CAGR (4yr)", pct(r.get("revenue_cagr",np.nan))),
            ("EPS Growth",         pct(r.get("eps_growth",np.nan))),
            ("Debt / Equity",      f"{de/100:.2f}×" if not np.isnan(de) else "—"),
            ("Interest Coverage",  num(r.get("interest_cov",np.nan))),
            ("P/E Ratio",          num(r.get("pe",np.nan))),
            ("PEG Ratio",          num(r.get("peg",np.nan),2)),
            ("Promoter Holding",   pct(r.get("promoter_hold",np.nan))),
            ("Institutional Hold", pct(r.get("inst_hold",np.nan))),
        ]
        rows2 = "".join(
            f'<div style="display:flex;justify-content:space-between;padding:5px 0;'
            f'border-bottom:1px solid {BORDER};font-size:.82rem">'
            f'<span style="color:{MUTED}">{nm}</span>'
            f'<span style="color:{TEXT};font-weight:600">{val}</span></div>'
            for nm, val in metrics
        )
        _card(rows2, "10px 14px")

    # 5-year trend charts
    st.markdown(
        f'<div style="font-size:.88rem;font-weight:700;color:{TEXT};margin:20px 0 10px">'
        f'5-Year Financial Trends</div>',
        unsafe_allow_html=True,
    )

    t1, t2 = st.columns(2)
    t3, t4 = st.columns(2)

    def _bar(s, title, unit, col):
        if s is None or s.empty:
            col.caption(f"{title}: no data available"); return
        yrs = [str(d)[:4] for d in s.index]
        vals = s.values
        fig  = go.Figure(go.Bar(
            x=yrs, y=vals,
            marker_color=[GREEN if v>=0 else RED for v in vals],
            text=[f"{v:,.0f}" for v in vals],
            textposition="outside", textfont=dict(size=10, color=MUTED),
        ))
        fig.add_hline(y=0, line_color=BORDER, line_width=1)
        fig.update_layout(**_pb(
            title=dict(text=title, font=dict(size=12,color=TEXT), x=0),
            xaxis=_ax(), yaxis=_ax(title=unit),
            height=230, margin=dict(l=8,r=8,t=34,b=8),
        ))
        col.plotly_chart(fig, use_container_width=True,
                         config={"displayModeBar":False})

    def _line2(s1, n1, s2, n2, title, unit, col):
        if (s1 is None or s1.empty) and (s2 is None or s2.empty):
            col.caption(f"{title}: no data available"); return
        fig = go.Figure()
        for s, nm, clr in [(s1,n1,ACCENT),(s2,n2,GREEN)]:
            if s is not None and not s.empty:
                fig.add_trace(go.Scatter(
                    x=[str(d)[:4] for d in s.index], y=s.values, name=nm,
                    line=dict(color=clr, width=2.5),
                    mode="lines+markers", marker=dict(size=7),
                ))
        fig.add_hline(y=0, line_color=BORDER, line_width=1)
        fig.update_layout(**_pb(
            title=dict(text=title, font=dict(size=12,color=TEXT), x=0),
            xaxis=_ax(), yaxis=_ax(title=unit),
            legend=dict(orientation="h",y=1.12,
                        bgcolor="rgba(255,255,255,0)",font=dict(size=10)),
            height=230, margin=dict(l=8,r=8,t=34,b=8),
        ))
        col.plotly_chart(fig, use_container_width=True,
                         config={"displayModeBar":False})

    _bar(trends.get("revenue"), "Revenue  (₹ Cr)", "₹ Cr", t1)
    _line2(trends.get("op_margin"), "Operating Margin",
           trends.get("net_margin"), "Net Margin",
           "Profit Margins  (%)", "%", t2)
    _bar(trends.get("fcf"), "Free Cash Flow  (₹ Cr)", "₹ Cr", t3)
    _bar(trends.get("net_income"), "Net Income  (₹ Cr)", "₹ Cr", t4)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: BEST PICKS
# ═══════════════════════════════════════════════════════════════════════════════
def page_best_picks(tf: str):
    _header("🏆","Best Picks",
            "Stocks with a bullish SMA signal AND strong fundamentals — your final buy list")

    c1, c2, c3 = st.columns(3)
    with c1:
        n_scan    = st.select_slider("Stocks to scan",[20,50,100,200],value=50)
    with c2:
        min_score = st.number_input("Min fundamental score",0,14,8,
                                    help="10+ = Strong Buy, 7-9 = Watch")
    with c3:
        req_vol   = st.checkbox("Volume confirmed ✓", value=True)

    find_btn = st.button("🏆 Find Best Stocks Now", type="primary")

    if not find_btn:
        _card(
            f'<div style="font-weight:700;font-size:.9rem;margin-bottom:12px;color:{TEXT}">'
            f'How Best Picks works</div>'
            f'<div style="display:flex;gap:20px;flex-wrap:wrap;font-size:.82rem">'
            f'<div style="flex:1;min-width:200px">'
            f'<div style="color:{GREEN};font-weight:700;margin-bottom:4px">'
            f'Step 1 — Technical</div>'
            f'<div style="color:{MUTED}">Scans {n_scan} stocks for golden cross '
            f'signals on {tf}. Filters for volume confirmation.</div></div>'
            f'<div style="color:{BORDER}">│</div>'
            f'<div style="flex:1;min-width:200px">'
            f'<div style="color:{ACCENT};font-weight:700;margin-bottom:4px">'
            f'Step 2 — Fundamental</div>'
            f'<div style="color:{MUTED}">Only for the bullish stocks, '
            f'checks 14 fundamental criteria. Keeps score ≥ {min_score}.</div></div>'
            f'<div style="color:{BORDER}">│</div>'
            f'<div style="flex:1;min-width:200px">'
            f'<div style="color:{YELLOW};font-weight:700;margin-bottom:4px">'
            f'Result</div>'
            f'<div style="color:{MUTED}">The intersection — stocks that are '
            f'technically ready AND fundamentally strong.</div></div>'
            f'</div>',
        )
        return

    tickers = all_tickers()[:n_scan]
    from src.signals.technical import fetch_and_signal
    from src.data.fundamentals import fetch_fundamentals, format_fundamental_row
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Step 1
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
        ["golden_cross_short","golden_cross_long"]
    )].copy()
    if req_vol:
        bullish = bullish[bullish["vol_confirm"] == True]

    if bullish.empty:
        st.info(f"No golden cross signals on **{tf}** in {n_scan} stocks. "
                "Try a different timeframe or scan more stocks.")
        return

    st.info(f"Found **{len(bullish)}** stocks with bullish signals → checking fundamentals…")

    # Step 2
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
        st.warning(f"No bullish stocks passed score ≥ {min_score}. Lower the minimum."); return

    # Merge
    df_tech["sym"] = df_tech["ticker"].str.replace(".NS","",regex=False)
    df_fund["sym"] = df_fund["ticker"].str.replace(".NS","",regex=False)
    merged = pd.merge(
        df_fund,
        df_tech[["sym","signal","short_trend","long_trend",
                 "vol_confirm","vol_ratio","close","crossover_bars_ago"]],
        on="sym", how="inner",
    ).sort_values("score", ascending=False).reset_index(drop=True)

    # Result
    st.success(
        f"🏆 **{len(merged)} stocks** pass both technical signal "
        f"AND fundamental score ≥ {min_score}/14"
    )

    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Best Score",       f"{merged['score'].max()}/14")
    k2.metric("Avg Score",        f"{merged['score'].mean():.1f}/14")
    k3.metric("Strong Buy (≥10)", str(len(merged[merged["score"]>=10])))
    k4.metric("Watch (7–9)",      str(len(merged[(merged["score"]>=7)&(merged["score"]<10)])))

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

    def pct(v): return f"{v*100:.1f}%" if not np.isnan(v) else "—"
    sig_lbl = {
        "golden_cross_short":"🟢 5/20 Golden",
        "golden_cross_long" :"🟢 50/200 Golden",
    }

    disp = pd.DataFrame({
        "Symbol"    : merged["sym"],
        "Grade"     : merged["grade"],
        "Score"     : merged["score"].apply(lambda v: f"{v}/14"),
        "Signal"    : merged["signal"].map(sig_lbl).fillna("—"),
        "Vol ✓"     : merged["vol_confirm"].map({True:"✅",False:"—"}),
        "Price"     : merged["close"].apply(lambda v: f"₹{v:.1f}" if pd.notna(v) else "—"),
        "ROE"       : merged["roe"].apply(pct),
        "P/E"       : merged["pe"].apply(lambda v: f"{v:.1f}" if not np.isnan(v) else "—"),
        "Promoter"  : merged["promoter_hold"].apply(pct),
        "Mkt Cap"   : merged["market_cap"].apply(
            lambda v: f"₹{v/1e9:.0f}Bn" if not np.isnan(v) and v>0 else "—"),
    })

    st.dataframe(disp, use_container_width=True, hide_index=True,
                 height=min(60+len(disp)*38, 520))

    # Score chart
    fig = go.Figure(go.Bar(
        x=merged["sym"],
        y=merged["score"],
        marker_color=[GREEN if s>=10 else ACCENT if s>=7 else RED
                      for s in merged["score"]],
        text=[f'{r["grade"]}' for _,r in merged.iterrows()],
        textposition="outside", textfont=dict(size=9,color=MUTED),
    ))
    fig.add_hline(y=10, line_dash="dash", line_color=YELLOW,
                  annotation_text=" Strong Buy (10+)",
                  annotation_font=dict(color=YELLOW))
    fig.update_layout(**_pb(
        title=dict(text="Fundamental Score — Best Picks",x=0),
        xaxis=_ax(tickangle=-35),
        yaxis=_ax(title="Score /14",range=[0,16]),
        height=310,
    ))
    st.plotly_chart(fig, use_container_width=True)

    # SMA chart for top pick
    top = merged.iloc[0]
    st.markdown(
        f'<div style="font-size:.9rem;font-weight:700;color:{TEXT};margin:16px 0 6px">'
        f'📊 Top Pick: <span style="color:{ACCENT}">{top["sym"]}</span> — '
        f'{top["grade"]}  Score {top["score"]}/14</div>',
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
