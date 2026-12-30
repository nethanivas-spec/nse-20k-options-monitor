# 10+ Year NIFTY 50 Daily Signal Study — Results

- **Data:** `^NSEI` daily OHLC, `2010-01-04` → `2026-12-29` (`4172` clean bars, `0` dropped, `16.98` years; no options).
- **Dev (`<= 2022`):** `2010-10-19 .. 2022-12-26` (`2986` eligible bars after 200d SMA warm-up).
- **OOS (`2023+`, run once):** `2023-01-02 .. 2026-12-22` (`979` eligible bars).
- **Execution & Cost:** Enter `Open[t+1]`, exit `Close[t+4]` (4 sessions, non-overlapping per signal+side), **`0.10%` (10 bps) round-trip cost** deducted per trade.

## Results (Long & Short Reported Separately, After 0.10% Cost)

| Signal | Side | Split | Trades | Win % | Mean Net/Trade | Cum Net | PF | Worst Streak | Max DD | Same-Dir Rand Mean (Pctile) | Coin-Flip Rand Mean | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `20d_breakout` | **LONG** | <=2022 (Dev) | 170 | 49.4% | **-0.111%** | -18.97% | 0.83 | 9 losses | 35.42% | -0.047% (p33) | -0.067% | **FAIL** |
| `20d_breakout` | **LONG** | 2023+ (OOS) | 51 | 43.1% | **-0.122%** | -6.64% | 0.81 | 4 losses | 15.39% | -0.029% (p32) | -0.087% | **FAIL** |
| `20d_breakout` | **SHORT** | <=2022 (Dev) | 95 | 42.1% | **-0.418%** | -34.54% | 0.63 | 7 losses | 41.28% | -0.113% (p6) | -0.072% | **FAIL** |
| `20d_breakout` | **SHORT** | 2023+ (OOS) | 30 | 40.0% | **-0.275%** | -8.26% | 0.63 | 5 losses | 13.10% | -0.162% (p33) | -0.083% | **FAIL** |
| `pullback_trend` | **LONG** | <=2022 (Dev) | 222 | 51.8% | **-0.107%** | -24.47% | 0.87 | 7 losses | 38.00% | -0.046% (p31) | -0.076% | **FAIL** |
| `pullback_trend` | **LONG** | 2023+ (OOS) | 73 | 50.7% | **-0.057%** | -4.89% | 0.90 | 3 losses | 10.17% | -0.018% (p40) | -0.090% | **FAIL** |
| `pullback_trend` | **SHORT** | <=2022 (Dev) | 90 | 42.2% | **-0.166%** | -16.18% | 0.84 | 8 losses | 31.26% | -0.109% (p40) | -0.078% | **FAIL** |
| `pullback_trend` | **SHORT** | 2023+ (OOS) | 29 | 48.3% | **-0.467%** | -13.32% | 0.60 | 3 losses | 15.02% | -0.167% (p13) | -0.080% | **FAIL** |
