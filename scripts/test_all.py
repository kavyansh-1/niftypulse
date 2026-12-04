"""End-to-end test of all dashboard modules."""
import sys
sys.path.insert(0, '.')

print("1. Testing universe load...")
from src.data.fundamentals import load_universe, get_all_tickers
uni = load_universe()
tickers = get_all_tickers()
print(f"   Universe: {len(uni)} stocks, {len(tickers)} tickers")
print(f"   Sample: {tickers[:3]}")

print("\n2. Testing technical signal (RELIANCE, 1d)...")
from src.signals.technical import fetch_and_signal
sig = fetch_and_signal('RELIANCE.NS', '1d')
print(f"   Signal: {sig['signal']}")
print(f"   Short trend: {sig['short_trend']}")
print(f"   Long trend:  {sig['long_trend']}")
print(f"   SMA5: {sig['sma5']:.1f}  SMA20: {sig['sma20']:.1f}")
print(f"   Volume confirmed: {sig['vol_confirm']}")

print("\n3. Testing fundamentals (TCS)...")
from src.data.fundamentals import fetch_fundamentals, fetch_5yr_trends
r = fetch_fundamentals('TCS.NS')
print(f"   Score: {r['score']}/14  Grade: {r['grade']}")
print(f"   ROE: {r['roe']*100:.1f}%  PE: {r['pe']:.1f}")
checks_passed = sum(1 for v in r['checks'].values() if v)
print(f"   Checks passed: {checks_passed}/14")

print("\n4. Testing 5-year trends (TCS)...")
t = fetch_5yr_trends('TCS.NS')
for key, s in t.items():
    if not s.empty:
        print(f"   {key}: {len(s)} years, latest={s.iloc[-1]:.0f}")
    else:
        print(f"   {key}: no data")

print("\n5. Testing scan of 5 stocks...")
from src.signals.technical import scan_universe
df = scan_universe(['RELIANCE.NS','HDFCBANK.NS','TCS.NS','INFY.NS','SBIN.NS'],
                   tf='1d', max_workers=5)
print(f"   Scanned: {len(df)} results")
if not df.empty:
    print(df[['ticker','signal','short_trend','vol_confirm','close']].to_string(index=False))

print("\nALL TESTS COMPLETE")
