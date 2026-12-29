# NIFTY 50 Frozen Strategy Raw-Data Backtest Report (Historical IST Clock)

**Branch:** `research-backtest` | **Runtime:** Google Colab Standard CPU (`12.67 GB` RAM, disconnected & deleted after completion)  
**Clock Isolation:** `research/sim_clock.py` (`frozen_historical_clock`) pins `src.theta_decay.datetime`, `src.groww_broker.datetime`, and `src.groww_broker.now_ist` to every historical 1-minute bar's IST timestamp (`[PREFLIGHT-PASS]` verified before simulation). Zero edits to `src/`, `main`, `.github/`, or the ledger.  
**Scope:** Frozen deterministic replay (`daily_prior = 0.50`, ₹20,000 capital, ₹1,150 risk cap, 1 trade/day, 15:15 IST square-off, exact `src/exit_logic.py` + `src/groww_broker.py` charge math, NO LLM / NO news calls). Zero parameters tuned on Dev or Holdout.

## 1. Raw Data Audit (`pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26`)
| Metric | Value |
|---|---|
| Raw rows scanned (`final_merged_output.csv`, `6.82 GB`) | `35,991,045` |
| Valid rows (`ltp > 0`, valid timestamp/expiry/spot) | `35,989,912` |
| Date range | `2024-09-23` → `2026-03-24` |
| Trading days / Unique expiries | `374` days / `78` expiries |
| Avg / Min minutes per day | `373.3` / `60` (`375` expected) |
| Days with gaps > 30 min | `2` |
| ATM strike missing days | `0` |
| Bid/Ask or OHLC bars present? | **No** (`ltp` only — no open/high/low/bid/ask) |

## 2. Official NSE F&O Bhavcopy Cross-Check (3 Random Expiries)
| Expiry | Trade Date | Matched Contracts | Median Abs Diff (₹) | Median % Diff | Max % Diff | Status |
|---|---|---:|---:|---:|---:|---|
| `2025-01-16` | `2025-01-16` | 25 | `₹6.90` | `1.84%` | `15.94%` | `OK` |
| `2024-10-24` | `2024-10-24` | 25 | `₹1.95` | `0.55%` | `7.43%` | `OK` |
| `2025-06-12` | `2025-06-12` | 31 | `₹6.20` | `2.36%` | `36.21%` | `OK` |

## 3. Clean Chronological Split Results (Historical Clock Fixed)
- **Dev:** `248` trading days (`2024-09-23` → `2025-09-22`)
- **Locked Holdout:** `125` trading days (`2025-09-23` → `2026-03-24`)

| Scenario | Trades | Win % (Net) | Med Hold (min) | Gross P&L (₹) | Charges (₹) | Net P&L (₹) | Net ex Top 3 (₹) | Max DD (₹) | Blocked Days (₹1,150 cap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev__historical_rules__slip0.5pct` | 98 | 42.9% | 12.5 | -3,706.25 | 5,414.81 | **-9,121.06** | -17,905.68 | 17,128.55 | 113 |
| `dev__historical_rules__slip1.0pct` | 95 | 42.1% | 12.0 | +1,060.50 | 5,241.32 | **-4,180.82** | -13,024.72 | 10,864.04 | 116 |
| `dev__current_lot65_stt015__slip0.5pct` | 88 | 42.0% | 9.0 | -4,884.75 | 5,091.54 | **-9,976.29** | -17,408.98 | 22,058.76 | 123 |
| `dev__current_lot65_stt015__slip1.0pct` | 90 | 40.0% | 10.0 | -3,998.15 | 5,211.82 | **-9,209.97** | -17,124.78 | 18,749.94 | 121 |
| `holdout__historical_rules__slip0.5pct` | 56 | 41.1% | 19.0 | -3,586.55 | 3,138.21 | **-6,724.76** | -13,260.14 | 11,528.71 | 61 |
| `holdout__historical_rules__slip1.0pct` | 54 | 31.5% | 21.0 | -13,260.65 | 2,996.13 | **-16,256.78** | -21,480.37 | 17,435.10 | 63 |
| `holdout__current_lot65_stt015__slip0.5pct` | 67 | 41.8% | 22.0 | -3,424.20 | 3,902.72 | **-7,326.92** | -13,981.19 | 11,945.42 | 50 |
| `holdout__current_lot65_stt015__slip1.0pct` | 65 | 41.5% | 22.0 | -7,155.20 | 3,771.71 | **-10,926.91** | -17,021.46 | 15,238.21 | 52 |

*(Note: Higher slippage changes which borderline premiums pass the `₹1,150` affordability cap on subsequent days because equity and slipped entry cost shift slightly.)*

## 4. Honest Verdict
- **All 8 scenarios remain net negative** (`-₹4,181` to `-₹9,976` in Dev; `-₹6,725` to `-₹16,257` in Locked Holdout), with realistic median hold durations (`9.0–22.0` minutes).
- Excluding the top 3 winning trades makes every scenario deeply negative (`-₹13,025` to `-₹21,480`).
- **Keep strictly paper-trading only — do not deploy real capital on this strategy.**
