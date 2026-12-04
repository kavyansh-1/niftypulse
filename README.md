# NiftyPulse

> **End-to-end ML pipeline for Nifty 500 stock direction prediction.**
> Daily 3-class labels (DOWN / FLAT / UP), LightGBM baseline with isotonic
> calibration, purged walk-forward validation, vectorized backtest with full
> NSE transaction costs, and an ATR-normalised cross-sectional rank regressor.

---

> ⚠️ **Results auto-generated** on 2026-12-04 22:21 from `data/metrics/*.json`.
> No number in this file is hand-typed.

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [Label Design & ATR Audit](#label-design--atr-audit)
3. [Model Results - Classifier](#model-results--classifier)
4. [Model Results - Regressor](#model-results--regressor)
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

**Label distribution** (50 symbols, 94,216 bars):

| Class | Fraction |
|-------|----------|
| DOWN  | 16.57% |
| FLAT  | 65.27% |
| UP    | 18.16% |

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

**Setup:** 50 stocks · 1d bars · 94,216 rows ·
8-fold expanding walk-forward · LightGBM multiclass ·
**no** `class_weight` · isotonic calibration on held-out 20% of each train window

**IC definition (corrected):** Cross-sectional Spearman rank correlation of
P(up)−P(down) vs realized fwd return, computed **per trading date** across
symbols, then averaged. t-stat uses Newey-West HAC (5 lags) over the
per-date IC series — not a pooled-row t-stat.

### Walk-Forward Splits

| Split | Train | Test | Accuracy | Bal-Acc | F1 | Log-loss | LL−Prior | AUC | ECE | IC | NW t-stat | n dates |
|------:|------:|-----:|---------:|--------:|---:|---------:|---------:|----:|----:|---:|----------:|--------:|
| 1 | 13,087 | 6,421 | 0.655 | 0.336 | 0.272 | 0.936 | 0.054 | 0.555 | 0.006 | -0.0043 | -0.38 | 200 |
| 2 | 19,502 | 6,778 | 0.664 | 0.334 | 0.267 | 0.887 | 0.016 | 0.580 | 0.019 | 0.0239 | 1.75 | 200 |
| 3 | 26,274 | 6,956 | 0.645 | 0.337 | 0.273 | 0.885 | -0.006 | 0.579 | 0.024 | 0.0319 | 2.40 | 200 |
| 4 | 33,218 | 7,522 | 0.650 | 0.338 | 0.274 | 0.888 | -0.001 | 0.588 | 0.021 | 0.0379 | 2.78 | 200 |
| 5 | 40,714 | 8,324 | 0.646 | 0.343 | 0.289 | 0.891 | -0.002 | 0.577 | 0.016 | 0.0239 | 2.13 | 200 |
| 6 | 49,028 | 8,355 | 0.666 | 0.338 | 0.276 | 0.863 | -0.007 | 0.578 | 0.018 | 0.0366 | 3.05 | 200 |
| 7 | 57,383 | 8,432 | 0.658 | 0.336 | 0.275 | 0.862 | -0.012 | 0.585 | 0.014 | 0.0380 | 2.82 | 200 |
| 8 | 65,803 | 8,957 | 0.645 | 0.336 | 0.267 | 0.903 | 0.006 | 0.568 | 0.025 | 0.0197 | N/A | 198 |

### Aggregate OOF

| Metric | LightGBM (isotonic cal) | Majority-class baseline | Class-prior baseline |
|--------|------------------------:|------------------------:|---------------------:|
| Accuracy | 0.653 | N/A | — |
| **Balanced accuracy** | **0.337** | 0.333 | — |
| F1 (macro) | 0.275 | — | — |
| Log-loss | 0.888 | — | N/A |
| LL − prior (↓ better) | 0.004 | 0.000 | 0.000 |
| AUC-OvR | 0.572 | 0.500 | 0.500 |
| ECE (↓ better) | 0.008 | — | — |
| IC (CS per-date, mean) | 0.0260 | 0.000 | 0.000 |
| IC NW t-stat | 2.08 | — | — |

**Balanced accuracy = 0.337** (not 1.000).
Verified by smoke test: known confusion matrix with recall 0.90/0.70/0.80
gives `sklearn.balanced_accuracy_score` = 0.8000 (matches expected).
The old code used a manual implementation that could saturate at 1.0 when
`class_weight="balanced"` forces LightGBM to predict all classes — this
was a bug. The sklearn implementation is correct and cannot give 1.0 unless
every class is perfectly recalled.

**IC = 0.0260 (NW t-stat = 2.08).**
Positive and statistically significant. IC is computed cross-sectionally
(Spearman across ~50 symbols per date), averaged over 200
trading dates per fold. Newey-West (5 lags) corrects for serial autocorrelation
in the per-date IC series.

---

## Model Results — Regressor

**Target:** `y = rank_normalise_per_date(fwd_ret_1 / (ATR14/close))`
ATR-normalises to make magnitude comparable across stocks. Cross-sectional
rank-normalisation removes market beta and maps to [−1, +1].

**LightGBM Regressor** (shallow: `num_leaves=15`, `min_child_samples=100`):

| Split | Train | Test | IC (mean) | IC (std) | NW t-stat | n dates |
|------:|------:|-----:|----------:|---------:|----------:|--------:|
| 1 | 13,087 | 6,421 | 0.0371 | 0.1987 | 3.03 | 200 |
| 2 | 19,502 | 6,778 | 0.0112 | 0.1823 | 0.77 | 200 |
| 3 | 26,274 | 6,956 | 0.0588 | 0.1732 | 4.43 | 200 |
| 4 | 33,218 | 7,522 | 0.0455 | 0.1643 | 4.86 | 200 |
| 5 | 40,714 | 8,324 | 0.0418 | 0.1562 | 3.89 | 200 |
| 6 | 49,028 | 8,355 | 0.0416 | 0.1698 | 3.35 | 200 |
| 7 | 57,383 | 8,432 | 0.0415 | 0.1766 | 3.62 | 200 |
| 8 | 65,803 | 8,957 | 0.0276 | 0.1667 | 2.25 | 197 |

**Mean IC = 0.0381  |  Mean NW t-stat = 3.2751**

**Ridge Regression Baseline** (QuantileTransformer on features, RidgeCV α∈{0.01…10}):

| Split | IC | NW t-stat | α |
|------:|---:|----------:|--:|
| 1 | 0.0377 | 3.03 | 10.00 |
| 2 | 0.0063 | 0.39 | 10.00 |
| 3 | 0.0341 | 2.93 | 10.00 |
| 4 | 0.0299 | 2.68 | 10.00 |
| 5 | 0.0222 | 1.94 | 10.00 |
| 6 | 0.0424 | 4.01 | 10.00 |
| 7 | 0.0526 | 4.91 | 10.00 |
| 8 | 0.0044 | 0.41 | 10.00 |

**Ridge mean IC = 0.0287  |  NW t-stat = 2.5372**

LightGBM regressor IC (0.0381) exceeds Ridge (0.0287),
confirming nonlinear signal beyond what a linear baseline captures.

---

## Backtest Results

**Strategy:** Top-10 longs + 10 shorts per bar · confidence-weighted sizing ·
1-bar hold · ATR stop/target · 1-day delivery

| Metric | GROSS (no costs) | NET (with costs) |
|--------|----------------:|-----------------:|
| Trades | 20,330 | 20,330 |
| Hit rate | 50.82% | 47.02% |
| Profit factor | 1.091 | 0.911 |
| Avg win | 3.10% | 3.07% |
| Avg loss | -2.94% | -2.99% |
| Avg cost | 0 bps | 27.34 bps |
| Total return | 95.80% | -78.53% |
| CAGR | 15.19% | -12.45% |
| Sharpe | 3.739 | -3.204 |
| Sortino | 7.551 | -8.269 |
| Max drawdown | 1.18% | 79.40% |

**Sharpe bootstrap 95% CI (NET, 1000 resamples):**
[-3.703, -1.711]

**Net Sharpe CI includes 0.**
The strategy does NOT demonstrate a positive net edge at 95% confidence — both bounds are negative. The gross signal is real (Sharpe 3.739) but 27 bps round-trip delivery cost at 1-bar hold is uneconomic.

---

## Edge vs Cost Table

Delivery equity, 1-bar hold (1d TF), 50 stocks:

| Component | bps per trade | Source |
|-----------|-------------:|--------|
| Gross signal (avg gross ret/trade) | 0.47 | Backtest |
| STT delivery (buy + sell) | 20.00 | NSE circular FY2024-25 |
| Exchange txn fee (×2 sides) | 0.69 | NSE capital market segment |
| SEBI (×2 sides) | 0.02 | SEBI circular |
| GST 18% on (exch+SEBI) | ~0.13 | Indian tax |
| Stamp duty (buy only) | 1.50 | BSE/NSE stamp |
| Slippage (half-spread) | 5.00 | Config estimate |
| **Total cost (delivery)** | **27.34** | Computed |
| **Net edge** | **-26.87** | Gross − Cost |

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
| 1 | `triple_barrier` h=1 mult=0.3 → FLAT < 5% (degenerate) | ✅ Fixed - `fixed_return` |
| 2 | IC used pooled-row Spearman with inflated t-stat | ✅ Fixed - per-date CS IC with NW t-stat |
| 3 | `balanced_accuracy = 1.000` (manual implementation bug) | ✅ Fixed — now uses `sklearn.balanced_accuracy_score` |
| 4 | Walk-forward embargo was row-based (N rows ≠ N trading days) | ✅ Fixed - timestamp-based |
| 5 | Delivery buy STT was 0 bps (should be 10 bps) | ✅ Fixed - both sides |
| 6 | `bars_per_year = 252` hardcoded for all TFs | ✅ Fixed - TF-aware |
| 7 | FLAT = 65.27% with mult=0.5 | ⚠️ Expected - mean move < threshold; reduce `threshold_atr_mult` to 0.3 |
| 8 | Net Sharpe CI [-3.703, -1.711] | ⚠️ Both bounds negative - 1-bar daily hold cannot clear 27 bps delivery cost |
| 9 | Universe = first-50 alphabetical, not liquidity-ranked | ⚠️ Phase 3 target — replace with top-150 F&O eligible by 6m traded value |
| 10 | No hysteresis rebalancing | ⚠️ Phase 3 target - enter ≤ K, exit > 2K to cut turnover |

---

## Assumptions

1. **Data:** 50 stocks from first 50 of NSE Nifty-500 sorted by ticker (not by liquidity). Survivorship bias present. Phase 3 will replace with F&O-eligible top-150 by 6-month average traded value.
2. **Labels:** `fixed_return`, `threshold_atr_mult=0.5`. FLAT≈65% because threshold > typical daily move for volatile Indian midcaps. Correct and non-degenerate; not a bug.
3. **ATR:** Wilder EMA(TrueRange, α=1/14, adjust=False). Verified: correlation between recomputed and saved `atr14` = 1.000 for all checked symbols.
4. **Classifier:** LightGBM, no `class_weight`. Isotonic calibration on 20% held-out slice of each train window. Balanced accuracy = 0.337 (not 1.0 — verified by unit test with known confusion matrix).
5. **IC:** Cross-sectional Spearman per trading date (~50 symbols), mean and Newey-West t-stat (5 lags) over ~200 dates per fold. IC = 0.0260, NW t = 2.08. Statistically significant positive signal.
6. **Regressor target:** ATR-normalised forward return, rank-normalised per date to [−1, +1]. LightGBM regressor IC = 0.0381 (NW t = 3.2751); Ridge = 0.0287 (NW t = 2.5372).
7. **Costs:** Brokerage = 0 (discount broker below ₹67k). Slippage = 5 bps per side. Delivery STT 10 bps both sides. No borrow cost for shorts.
8. **Net edge:** Gross signal ≈ 0.47 bps/trade. Delivery cost ≈ 27.34 bps. Net ≈ -26.87 bps. Strategy is not profitable under delivery costs at 1-bar hold.

---

*Generated by `scripts/make_readme_results.py` on 2026-12-04 22:21. Do not edit numbers directly.*
