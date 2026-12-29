# DEV-ONLY Diagnostic Report (`2024-09-23` → `2025-09-22`, `248` Trading Days)

**Branch:** `research-backtest` | **Holdout Discipline:** Locked Holdout (`2025-09-23` → `2026-03-24`) was strictly excluded from all 3 diagnostic tables below; zero parameter tuning performed.  
**Clock Isolation:** Historical IST bar clock pinned via `research/sim_clock.py` (`src.theta_decay.datetime`, `src.groww_broker.datetime`, `src.groww_broker.now_ist`).  
**Reference Scenario:** `dev__current_lot65_stt015__slip0.5pct` (`88` trades, lot size `65`, `0.15%` Sell STT, `0.5%` per-leg slippage).

## 1. Exit Reason Breakdown
| Exit Reason | Trades | Win % (Net) | Gross P&L (₹) | Net P&L (₹) |
|---|---:|---:|---:|---:|
| `STOP_LOSS_HIT` | 38 | 0.0% | -37,559.60 | **-39,680.77** |
| `TRAILING_STOP_HIT` | 19 | 84.2% | +4,288.70 | **+3,164.32** |
| `TARGET_HIT` | 20 | 100.0% | +33,462.00 | **+32,253.96** |
| `THETA_EXIT` | 11 | 9.1% | -5,075.85 | **-5,713.80** |
| `1515_SQUAREOFF` | 0 | 0.0% | 0.00 | **0.00** |
| **Total** | **88** | **42.0%** | **-4,884.75** | **-9,976.29** |

*(Note: Non-trailing positions held late in the session hit `OVERNIGHT_THETA_PROTECTION_EXIT` at `15:05 IST` / `EXPIRY_THETA_CLIFF_EXIT` at `14:15 IST` / `STAGNANT_THETA_BLEED_EXIT` after 40m before reaching `15:15 IST`.)*

## 2. DTE & Entry Premium Bucket Breakdown
*(Win % below is Gross win % before charges, as requested.)*

### By Days to Expiry (DTE)
| DTE Bucket | Trades | Win % (Gross) | Gross P&L (₹) | Net P&L (₹) |
|---|---:|---:|---:|---:|
| `DTE_0` (Expiry day) | 37 | 45.9% | **+5,625.10** | +3,535.66 |
| `DTE_1` | 29 | 34.5% | **-10,632.05** | -12,321.12 |
| `DTE_2` | 14 | 35.7% | **-1,357.85** | -2,192.73 |
| `DTE_3+` | 8 | 75.0% | **+1,480.05** | +1,001.90 |

### By Entry Premium Bucket
| Entry Premium | Trades | Win % (Gross) | Gross P&L (₹) | Net P&L (₹) |
|---|---:|---:|---:|---:|
| `< ₹50` (`₹45–₹49.99`) | 12 | 41.7% | **+654.55** | -0.77 |
| `₹50 – ₹80` | 52 | 48.1% | **+1,979.25** | -1,015.69 |
| `> ₹80` | 24 | 33.3% | **-7,518.55** | -8,959.83 |

## 3. Baseline Comparison (Gross P&L Before Charges, 0.5% Slip, Dev Only)
| Baseline | Trades | Win % (Gross) | Gross P&L (₹) | Net P&L (₹) / Notes |
|---|---:|---:|---:|---|
| Current rules (`VWAP + ORB + PCR`, `₹1,150` cap) | 88 | 43.2% | **-4,884.75** | Net `-₹9,976.29` |
| **(a)** Pure `VWAP + ORB` (no PCR filter, `₹1,150` cap) | 120 | 43.3% | **+3,833.05** | Net `-₹3,234.05` (still negative after charges) |
| **(b)** Random CE/PE coin-flip at same timestamps (50 seeds) | 88 | 39.3% | **-11,101.78** | `1σ = ±₹8,854.73` (current rules only `+0.70σ` above coin-flip) |
| **(c)** Current rules **uncapped** (1 lot ATM, no `₹1,150` cap) | 211 | 46.9% | **-26,695.50** | Net `-₹40,504.61` (removing cap worsens loss ~4x) |

## Key Diagnostic Takeaways (Dev Only)
1. **No statistically significant edge over random direction:** Current entry rules (`-₹4,884.75` Gross) sit within **`0.70σ`** of a random CE/PE coin flip (`-₹11,101.78 ± ₹8,854.73`).
2. **PCR filter hurt Gross P&L in Dev:** Pure `VWAP + ORB` was slightly Gross-positive (`+₹3,833.05`), though brokerage + statutory fees still turned it Net-negative (`-₹3,234.05`).
3. **The `₹1,150` risk cap was NOT hiding a profitable strategy:** Removing the cap (`211` trades) produced **`-₹26,695.50` Gross / `-₹40,504.61` Net**, confirming losses scale with higher-premium (`>₹80`) and `DTE_1` option exposure.
