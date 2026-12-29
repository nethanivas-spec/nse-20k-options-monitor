# NIFTY 50 Frozen Strategy Raw-Data Backtest Report

**Branch:** `research-backtest` | **Runtime:** Google Colab Standard CPU (`12.67 GB` RAM, disconnected & deleted after completion)  
**Scope:** Frozen deterministic replay (`daily_prior = 0.50`, ₹20,000 capital, ₹1,150 risk cap, 1 trade/day, 15:15 IST square-off, exact `src/exit_logic.py` + `src/groww_broker.py` charge math, NO LLM / NO news calls). Zero parameters modified or tuned on Holdout.

## 1. Raw Data Audit (`pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26`)
| Metric | Value |
|---|---|
| Raw rows scanned (`final_merged_output.csv`, `6.82 GB`) | `35,991,045` |
| Valid rows (`ltp > 0`, valid timestamp/expiry/spot) | `35,989,912` |
| Near-ATM rows kept (`\|strike - spot\| <= 600`) | `10,852,838` |
| Date range | `2024-09-23` → `2026-03-24` |
| Trading days / Unique expiries | `374` days / `78` expiries |
| Avg / Min minutes per day | `373.3` / `60` (`375` expected) |
| Days with gaps > 30 min | `2` |
| ATM strike missing days | `0` |
| Bid/Ask or OHLC bars present? | **No** (`ltp` only — no open/high/low/bid/ask) |

*(Secondary dataset `senthilkumarvaithi/historical-nifty-options-2024-all-expiries` also downloaded cleanly: `1,415` CSV files with OHLC but no spot or expiry column.)*

## 2. Official NSE F&O Bhavcopy Cross-Check (3 Random Expiries)
| Expiry | Trade Date | Matched Contracts | Median Abs Diff (₹) | Median % Diff | Max % Diff | Status |
|---|---|---:|---:|---:|---:|---|
| `2025-01-16` | `2025-01-16` | 25 | `₹6.90` | `1.84%` | `15.94%` | `OK` |
| `2024-10-24` | `2024-10-24` | 25 | `₹1.95` | `0.55%` | `7.43%` | `OK` |
| `2025-06-12` | `2025-06-12` | 31 | `₹6.20` | `2.36%` | `36.21%` | `OK` |

## 3. Chronological Split Results
- **Dev:** `248` trading days (`2024-09-23` → `2025-09-22`)
- **Locked Holdout:** `125` trading days (`2025-09-23` → `2026-03-24`)

| Scenario | Trades | Win % | Gross P&L (₹) | Charges (₹) | Net P&L (₹) | Net ex Top 3 (₹) | Max DD (₹) | Blocked Days (₹1,150 cap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev__historical_rules__slip0.5pct` | 101 | 34.7% | +396.75 | 5,579.47 | **-5,182.72** | -9,168.08 | 5,182.72 | 111 |
| `dev__historical_rules__slip1.0pct` | 97 | 32.0% | -986.25 | 5,335.92 | **-6,322.17** | -10,185.31 | 6,322.17 | 115 |
| `dev__current_lot65_stt015__slip0.5pct` | 98 | 31.6% | +1,556.75 | 5,718.72 | **-4,161.97** | -10,124.42 | 6,634.20 | 114 |
| `dev__current_lot65_stt015__slip1.0pct` | 91 | 25.3% | -6,735.30 | 5,266.55 | **-12,001.85** | -16,060.47 | 12,616.16 | 121 |
| `holdout__historical_rules__slip0.5pct` | 56 | 35.7% | -3,558.70 | 3,140.48 | **-6,699.18** | -8,310.71 | 7,117.90 | 59 |
| `holdout__historical_rules__slip1.0pct` | 56 | 25.0% | -5,590.20 | 3,136.52 | **-8,726.72** | -10,194.13 | 8,973.08 | 59 |
| `holdout__current_lot65_stt015__slip0.5pct` | 67 | 28.4% | -5,486.00 | 3,895.70 | **-9,381.70** | -10,834.26 | 9,650.67 | 48 |
| `holdout__current_lot65_stt015__slip1.0pct` | 65 | 21.5% | -6,945.90 | 3,767.82 | **-10,713.72** | -12,034.08 | 10,893.71 | 50 |

## 4. Honest Verdict & Limitations
- **Verdict:** **Negative expectancy across all 8 scenarios** (`-₹4,162` to `-₹12,002` in Dev; `-₹6,699` to `-₹10,714` in Holdout). Even at 0.5% slippage, fees (`₹3,140`–`₹5,719`) plus sub-breakeven win rates (`21.5%`–`35.7%` vs. ~`38%` breakeven) steadily erode capital. **Do not deploy real money on this rule set.**
- **Affordability bottleneck:** The `₹1,150` SL risk cap blocked **~45%–52%** of all trading days (`111–121` in Dev, `48–59` in Holdout).
- **Data limitation:** Primary CSV contains `ltp` only (no bid/ask spread, no intra-minute OHLC wicks), so real fills with bid/ask spreads would likely perform **worse** than the `0.5%` slippage baseline. Same-bar SL+Target collisions could not trigger differently than LTP-only sequence here.
