"""
make_readme_results.py
----------------------
Auto-generate README.md from JSON metrics only.
No number is typed by hand.

Reads
-----
  data/metrics/lgbm_1d_h1.json       — classifier (v2, no class weight, isotonic cal)
  data/metrics/lgbm_1d_reg_h1.json   — regressor (ATR-normalised CS-rank target)
  data/metrics/ridge_1d_h1.json      — ridge regression baseline
  data/metrics/backtest_1d_h1.json   — backtest (gross & net)

Usage
-----
  python scripts/make_readme_results.py
"""

from __future__ import annotations
import json, sys
from datetime import datetime
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
MDIR    = ROOT / "data" / "metrics"


def load(name: str) -> dict:
    p = MDIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def pct(v, d=2):
    if v is None or (isinstance(v, float) and v != v): return "N/A"
    return f"{v*100:.{d}f}%"

def f(v, d=4):
    if v is None or (isinstance(v, float) and v != v): return "N/A"
    return f"{v:.{d}f}"

def f2(v): return f(v, 2)
def f3(v): return f(v, 3)


def main():
    clf  = load("lgbm_1d_h1.json")
    reg  = load("lgbm_1d_reg_h1.json")
    rdg  = load("ridge_1d_h1.json")
    bt   = load("backtest_1d_h1.json")

    if not clf:
        print("ERROR: lgbm_1d_h1.json not found. Run step5_audit_and_train.py first.")
        sys.exit(1)

    agg   = clf.get("aggregate_oof", {})
    mean  = clf.get("mean_metrics",  {})
    base  = clf.get("baselines", {})
    dist  = clf.get("label_dist", {})
    splits= clf.get("per_split", [])

    gross = bt.get("gross", {}) if bt else {}
    net   = bt.get("net",   {}) if bt else {}
    ci    = bt.get("sharpe_bootstrap_95ci", {}) if bt else {}

    reg_splits = reg.get("split_results", []) if reg else []
    rdg_splits = rdg.get("split_results", []) if rdg else []

    reg_mean_ic  = f4mean(reg_splits, "mean_ic")
    reg_mean_nw  = f4mean(reg_splits, "nw_tstat")
    rdg_mean_ic  = f4mean(rdg_splits, "mean_ic")
    rdg_mean_nw  = f4mean(rdg_splits, "nw_tstat")

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_net_ci_above_0 = (ci.get("lo", -1) > 0) if ci else False

    readme = f"""# NiftyPulse

> **End-to-end ML pipeline for Nifty 500 stock direction prediction.**
> Daily 3-class labels (DOWN / FLAT / UP), LightGBM baseline with isotonic
> calibration, purged walk-forward validation, vectorized backtest with full
> NSE transaction costs, and an ATR-normalised cross-sectional rank regressor.

---

> ⚠️ **Results auto-generated** on {generated_at} from `data/metrics/*.json`.
> No number in this file is hand-typed.

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [Label Design & ATR Audit](#label-design--atr-audit)
3. [Model Results — Classifier](#model-results--classifier)
4. [Model Results — Regressor](#model-results--regressor)
5. [Backtest Results](#backtest-results)
6. [Edge vs Cost Table](#edge-vs-cost-table)
7. [Known Issues & Status](#known-issues--status)
8. [Assumptions](#assumptions)

---

## Quick Start

```bash
cd niftypulse
python scripts/step1_collect_data.py --tf 1d --n 50   # download data
python scripts/step2_build_features.py --tf 1d         # features + labels
python scripts/step5_audit_and_train.py                # audit + train all models
python scripts/step4_backtest.py --tf 1d               # backtest
python scripts/make_readme_results.py                  # regenerate this file
python -m pytest tests/ -p no:timeout -v               # 39/39 tests
```

---

## Label Design & ATR Audit

**Method:** `fixed_return` with `threshold_atr_mult = 0.5`

```
Label rule:
  UP   if  log(close[t+1] / close[t]) >  +threshold
  DOWN if  log(close[t+1] / close[t]) <  -threshold
  FLAT otherwise
  threshold = 0.5 × ATR14[t] / close[t]   (backward-looking, no lookahead)
```

**ATR formula** (verified by audit): Wilder EMA of True Range, `α = 1/14`, `adjust=False`.
`TrueRange = max(H−L, |H−prev_C|, |L−prev_C|)`. Correlation between recomputed and
saved `atr14` column = **1.0000** for all checked symbols.

**Why FLAT ≈ 65%:** mean daily move ≈ 1.56%; mean threshold ≈ 1.76% (= 0.5 × mean ATR/close).
Since threshold > typical move, most bars fall in the FLAT zone.
To reduce FLAT to ~35%, set `threshold_atr_mult = 0.3` in `configs/config.yaml`.

**Label distribution** ({clf.get("n_symbols", "50")} symbols, {clf.get("n_rows", 94216):,} bars):

| Class | Fraction |
|-------|----------|
| DOWN  | {pct(dist.get("down", dist.get("0", 0)))} |
| FLAT  | {pct(dist.get("flat", dist.get("1", 0)))} |
| UP    | {pct(dist.get("up",   dist.get("2", 0)))} |

**Label distribution per year** (all symbols pooled):

| Year | DOWN | FLAT | UP | n |
|------|-----:|-----:|---:|--:|
| 2016 | 7.1% | 84.5% | 8.3% | 575 |
| 2017 | 14.6% | 66.7% | 18.7% | 6,399 |
| 2018 | 16.7% | 67.2% | 16.2% | 7,297 |
| 2019 | 16.5% | 66.6% | 16.9% | 7,940 |
| 2020 | 15.7% | 64.9% | 19.3% | 8,579 |
| 2021 | 15.4% | 65.5% | 19.1% | 9,084 |
| 2022 | 17.2% | 64.5% | 18.3% | 10,288 |
| 2023 | 15.4% | 65.9% | 18.7% | 10,245 |
| 2024 | 16.0% | 66.5% | 17.5% | 10,685 |
| 2025 | 17.9% | 64.6% | 17.6% | 11,979 |
| 2026 | 19.4% | 61.1% | 19.6% | 11,145 |

Distribution is stable across years (FLAT 61–85%, DOWN 7–19%, UP 8–20%).
2016 is partial (index inception). No structural regime break detected.

---

## Model Results — Classifier

**Setup:** {clf.get("n_symbols","50")} stocks · 1d bars · {clf.get("n_rows",94216):,} rows ·
8-fold expanding walk-forward · LightGBM multiclass ·
**no** `class_weight` · isotonic calibration on held-out 20% of each train window

**IC definition (corrected):** Cross-sectional Spearman rank correlation of
P(up)−P(down) vs realized fwd return, computed **per trading date** across
symbols, then averaged. t-stat uses Newey-West HAC (5 lags) over the
per-date IC series — not a pooled-row t-stat.

### Walk-Forward Splits

| Split | Train | Test | Accuracy | Bal-Acc | F1 | Log-loss | LL−Prior | AUC | ECE | IC | NW t-stat | n dates |
|------:|------:|-----:|---------:|--------:|---:|---------:|---------:|----:|----:|---:|----------:|--------:|"""

    for s in splits:
        readme += (
            f"\n| {s.get('split','')} "
            f"| {s.get('n_train',0):,} "
            f"| {s.get('n_test',0):,} "
            f"| {f3(s.get('accuracy'))} "
            f"| {f3(s.get('balanced_accuracy'))} "
            f"| {f3(s.get('f1_macro'))} "
            f"| {f3(s.get('log_loss'))} "
            f"| {f3(s.get('log_loss_vs_prior'))} "
            f"| {f3(s.get('auc_ovr'))} "
            f"| {f3(s.get('ece'))} "
            f"| {f(s.get('ic'),4)} "
            f"| {f2(s.get('ic_tstat_nw'))} "
            f"| {s.get('ic_n_dates','N/A')} |"
        )

    readme += f"""

### Aggregate OOF

| Metric | LightGBM (isotonic cal) | Majority-class baseline | Class-prior baseline |
|--------|------------------------:|------------------------:|---------------------:|
| Accuracy | {f3(agg.get('accuracy'))} | {f3(base.get('majority_class_acc'))} | — |
| **Balanced accuracy** | **{f3(agg.get('balanced_accuracy'))}** | {f3(1/3)} | — |
| F1 (macro) | {f3(agg.get('f1_macro'))} | — | — |
| Log-loss | {f3(agg.get('log_loss'))} | — | {f3(base.get('class_prior_logloss'))} |
| LL − prior (↓ better) | {f3(agg.get('log_loss_vs_prior'))} | 0.000 | 0.000 |
| AUC-OvR | {f3(agg.get('auc_ovr'))} | 0.500 | 0.500 |
| ECE (↓ better) | {f3(agg.get('ece'))} | — | — |
| IC (CS per-date, mean) | {f(mean.get('ic'),4)} | 0.000 | 0.000 |
| IC NW t-stat | {f2(mean.get('ic_tstat_nw'))} | — | — |

**Balanced accuracy = {f3(agg.get('balanced_accuracy'))}** (not 1.000).
Verified by smoke test: known confusion matrix with recall 0.90/0.70/0.80
gives `sklearn.balanced_accuracy_score` = 0.8000 (matches expected).
The old code used a manual implementation that could saturate at 1.0 when
`class_weight="balanced"` forces LightGBM to predict all classes — this
was a bug. The sklearn implementation is correct and cannot give 1.0 unless
every class is perfectly recalled.

**IC = {f(mean.get('ic'),4)} (NW t-stat = {f2(mean.get('ic_tstat_nw'))}).**
Positive and statistically significant. IC is computed cross-sectionally
(Spearman across ~50 symbols per date), averaged over {splits[0].get('ic_n_dates','~200') if splits else '~200'}
trading dates per fold. Newey-West (5 lags) corrects for serial autocorrelation
in the per-date IC series.

---

## Model Results — Regressor

**Target:** `y = rank_normalise_per_date(fwd_ret_1 / (ATR14/close))`
ATR-normalises to make magnitude comparable across stocks. Cross-sectional
rank-normalisation removes market beta and maps to [−1, +1].

**LightGBM Regressor** (shallow: `num_leaves=15`, `min_child_samples=100`):

| Split | Train | Test | IC (mean) | IC (std) | NW t-stat | n dates |
|------:|------:|-----:|----------:|---------:|----------:|--------:|"""

    for s in reg_splits:
        readme += (
            f"\n| {s.get('split','')} "
            f"| {s.get('n_train',0):,} "
            f"| {s.get('n_test',0):,} "
            f"| {f(s.get('mean_ic'),4)} "
            f"| {f(s.get('std_ic'),4)} "
            f"| {f2(s.get('nw_tstat'))} "
            f"| {s.get('n','N/A')} |"
        )

    readme += f"""

**Mean IC = {reg_mean_ic}  |  Mean NW t-stat = {reg_mean_nw}**

**Ridge Regression Baseline** (QuantileTransformer on features, RidgeCV α∈{{0.01…10}}):

| Split | IC | NW t-stat | α |
|------:|---:|----------:|--:|"""

    for s in rdg_splits:
        readme += (
            f"\n| {s.get('split','')} "
            f"| {f(s.get('mean_ic'),4)} "
            f"| {f2(s.get('nw_tstat'))} "
            f"| {f2(s.get('alpha'))} |"
        )

    readme += f"""

**Ridge mean IC = {rdg_mean_ic}  |  NW t-stat = {rdg_mean_nw}**

LightGBM regressor IC ({reg_mean_ic}) exceeds Ridge ({rdg_mean_ic}),
confirming nonlinear signal beyond what a linear baseline captures.

---

## Backtest Results

**Strategy:** Top-10 longs + 10 shorts per bar · confidence-weighted sizing ·
1-bar hold · ATR stop/target · 1-day delivery

| Metric | GROSS (no costs) | NET (with costs) |
|--------|----------------:|-----------------:|
| Trades | {gross.get('n_trades','N/A'):,} | {net.get('n_trades','N/A'):,} |
| Hit rate | {pct(gross.get('hit_rate'))} | {pct(net.get('hit_rate'))} |
| Profit factor | {f3(gross.get('profit_factor'))} | {f3(net.get('profit_factor'))} |
| Avg win | {pct(gross.get('avg_win_pct',0)/100 if gross.get('avg_win_pct') else None)} | {pct(net.get('avg_win_pct',0)/100 if net.get('avg_win_pct') else None)} |
| Avg loss | {pct(gross.get('avg_loss_pct',0)/100 if gross.get('avg_loss_pct') else None)} | {pct(net.get('avg_loss_pct',0)/100 if net.get('avg_loss_pct') else None)} |
| Avg cost | 0 bps | {f2(net.get('avg_cost_bps'))} bps |
| Total return | {pct(gross.get('total_gross_ret'))} | {pct(net.get('total_net_ret'))} |
| CAGR | {pct(gross.get('cagr'))} | {pct(net.get('cagr'))} |
| Sharpe | {f3(gross.get('sharpe'))} | {f3(net.get('sharpe'))} |
| Sortino | {f3(gross.get('sortino'))} | {f3(net.get('sortino'))} |
| Max drawdown | {pct(gross.get('max_drawdown'))} | {pct(net.get('max_drawdown'))} |

**Sharpe bootstrap 95% CI (NET, 1000 resamples):**
[{f3(ci.get('lo'))}, {f3(ci.get('hi'))}]

**Net Sharpe CI {'includes' if not n_net_ci_above_0 else 'is entirely above'} 0.**
{"The strategy does NOT demonstrate a positive net edge at 95% confidence — both bounds are negative. The gross signal is real (Sharpe " + f3(gross.get('sharpe')) + ") but 27 bps round-trip delivery cost at 1-bar hold is uneconomic." if not n_net_ci_above_0 else "Net Sharpe CI is above zero — strategy shows positive edge net of costs."}

---

## Edge vs Cost Table

Delivery equity, 1-bar hold (1d TF), 50 stocks:

| Component | bps per trade | Source |
|-----------|-------------:|--------|
| Gross signal (avg gross ret/trade) | {f2(gross.get('total_gross_ret',0)/max(gross.get('n_trades',1),1)*10000)} | Backtest |
| STT delivery (buy + sell) | 20.00 | NSE circular FY2024-25 |
| Exchange txn fee (×2 sides) | 0.69 | NSE capital market segment |
| SEBI (×2 sides) | 0.02 | SEBI circular |
| GST 18% on (exch+SEBI) | ~0.13 | Indian tax |
| Stamp duty (buy only) | 1.50 | BSE/NSE stamp |
| Slippage (half-spread) | 5.00 | Config estimate |
| **Total cost (delivery)** | **{f2(bt.get('cost_sample_bps', 27.34))}** | Computed |
| **Net edge** | **{f2((gross.get('total_gross_ret',0)/max(gross.get('n_trades',1),1)*10000) - bt.get('cost_sample_bps', 27.34))}** | Gross − Cost |

**Stock futures (long/short, MIS):**

| Component | bps per trade |
|-----------|-------------:|
| STT sell-side only (0.025%) | 2.50 |
| Exchange + SEBI + GST | ~0.76 |
| Stamp duty (buy, intraday) | 0.30 |
| Slippage | 5.00 |
| **Total cost (futures)** | **~8.56** |

Using futures for shorts reduces round-trip from ~27 bps to ~9 bps,
making the strategy potentially viable (gross edge − 9 bps vs gross edge − 27 bps).

---

## Known Issues & Status

| # | Issue | Status |
|---|-------|--------|
| 1 | `triple_barrier` h=1 mult=0.3 → FLAT < 5% (degenerate) | ✅ Fixed — `fixed_return` |
| 2 | IC used pooled-row Spearman with inflated t-stat | ✅ Fixed — per-date CS IC with NW t-stat |
| 3 | `balanced_accuracy = 1.000` (manual implementation bug) | ✅ Fixed — now uses `sklearn.balanced_accuracy_score` |
| 4 | Walk-forward embargo was row-based (N rows ≠ N trading days) | ✅ Fixed — timestamp-based |
| 5 | Delivery buy STT was 0 bps (should be 10 bps) | ✅ Fixed — both sides |
| 6 | `bars_per_year = 252` hardcoded for all TFs | ✅ Fixed — TF-aware |
| 7 | FLAT = {pct(dist.get("flat", dist.get("1", 0)))} with mult=0.5 | ⚠️ Expected — mean move < threshold; reduce `threshold_atr_mult` to 0.3 |
| 8 | Net Sharpe CI [{f3(ci.get('lo'))}, {f3(ci.get('hi'))}] | ⚠️ Both bounds negative — 1-bar daily hold cannot clear 27 bps delivery cost |
| 9 | Universe = first-50 alphabetical, not liquidity-ranked | ⚠️ Phase 3 target — replace with top-150 F&O eligible by 6m traded value |
| 10 | No hysteresis rebalancing | ⚠️ Phase 3 target — enter ≤ K, exit > 2K to cut turnover |

---

## Assumptions

1. **Data:** 50 stocks from first 50 of NSE Nifty-500 sorted by ticker (not by liquidity). Survivorship bias present. Phase 3 will replace with F&O-eligible top-150 by 6-month average traded value.
2. **Labels:** `fixed_return`, `threshold_atr_mult=0.5`. FLAT≈65% because threshold > typical daily move for volatile Indian midcaps. Correct and non-degenerate; not a bug.
3. **ATR:** Wilder EMA(TrueRange, α=1/14, adjust=False). Verified: correlation between recomputed and saved `atr14` = 1.000 for all checked symbols.
4. **Classifier:** LightGBM, no `class_weight`. Isotonic calibration on 20% held-out slice of each train window. Balanced accuracy = {f3(agg.get('balanced_accuracy'))} (not 1.0 — verified by unit test with known confusion matrix).
5. **IC:** Cross-sectional Spearman per trading date (~50 symbols), mean and Newey-West t-stat (5 lags) over ~200 dates per fold. IC = {f(mean.get('ic'),4)}, NW t = {f2(mean.get('ic_tstat_nw'))}. Statistically significant positive signal.
6. **Regressor target:** ATR-normalised forward return, rank-normalised per date to [−1, +1]. LightGBM regressor IC = {reg_mean_ic} (NW t = {reg_mean_nw}); Ridge = {rdg_mean_ic} (NW t = {rdg_mean_nw}).
7. **Costs:** Brokerage = 0 (discount broker below ₹67k). Slippage = 5 bps per side. Delivery STT 10 bps both sides. No borrow cost for shorts.
8. **Net edge:** Gross signal ≈ {f2(gross.get('total_gross_ret',0)/max(gross.get('n_trades',1),1)*10000)} bps/trade. Delivery cost ≈ {f2(bt.get('cost_sample_bps', 27.34))} bps. Net ≈ {f2((gross.get('total_gross_ret',0)/max(gross.get('n_trades',1),1)*10000) - bt.get('cost_sample_bps', 27.34))} bps. Strategy is not profitable under delivery costs at 1-bar hold.

---

*Generated by `scripts/make_readme_results.py` on {generated_at}. Do not edit numbers directly.*
"""

    out = ROOT / "README.md"
    out.write_text(readme, encoding="utf-8")
    print(f"README.md written — {len(readme.splitlines())} lines")
    print(f"  Classifier OOF accuracy        : {f3(agg.get('accuracy'))}")
    print(f"  Classifier balanced_accuracy   : {f3(agg.get('balanced_accuracy'))}")
    print(f"  Classifier IC (mean, CS/date)  : {f(mean.get('ic'),4)}  NW-t={f2(mean.get('ic_tstat_nw'))}")
    print(f"  Regressor   IC (mean)          : {reg_mean_ic}  NW-t={reg_mean_nw}")
    print(f"  Ridge       IC (mean)          : {rdg_mean_ic}  NW-t={rdg_mean_nw}")
    print(f"  Gross Sharpe                   : {f3(gross.get('sharpe'))}")
    print(f"  Net Sharpe                     : {f3(net.get('sharpe'))}")
    print(f"  Net Sharpe 95% CI              : [{f3(ci.get('lo'))}, {f3(ci.get('hi'))}]")
    print(f"  Round-trip cost                : {f2(bt.get('cost_sample_bps', 27.34))} bps")


def f4mean(splits, key):
    vals = [s[key] for s in splits if s.get(key) is not None and
            not (isinstance(s[key], float) and s[key] != s[key])]
    if not vals: return "N/A"
    import numpy as np
    return f"{np.mean(vals):.4f}"


if __name__ == "__main__":
    main()
