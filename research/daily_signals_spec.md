# Pre-Registered Specification: 10+ Year NIFTY 50 Daily Signal Study

**Branch:** `research-daily-signals` (isolated under `research/`; zero changes to `src/` or `main`).  
**Pre-registration rule:** Written and committed **before** downloading data or running any backtest. Zero rule or threshold tuning allowed after seeing Dev or 2023+ results.

## 1. Data & Split
- **Series:** NIFTY 50 Spot Daily OHLC (`^NSEI` via Yahoo Finance), `2010-01-01` through `2026-12-29` (~17 years, >4,000 trading days; completed daily bars only, no options).
- **Cleaning:** Drop rows with missing/non-positive `Open`, `High`, `Low`, `Close`, or `High < Low`. Sort ascending by date.
- **Warm-up:** First 200 trading days used strictly to initialize `SMA(200)`.
- **Strict Non-Overlapping Split:**
  - **Development (`<= 2022`):** Eligible bars where both entry (`t+1`) and exit (`t+4`) are `<= 2022-12-31`.
  - **Out-of-Sample (`2023+`, run once):** Signals generated on `t >= 2023-01-01` (using prior history only for trailing 20d/200d windows) where exit `t+4` exists in completed data.

## 2. Signals Tested (Evaluated at Close `t`, Entered at Open `t+1`)
1. **`20d_breakout` (20-Day Channel Breakout)**
   - **Long:** `Close[t] > max(High[t-20 : t-1])` (strictly prior 20 trading days).
   - **Short:** `Close[t] < min(Low[t-20 : t-1])`.
2. **`pullback_trend` (Pullback in an Uptrend / Symmetric Downtrend Rally)**
   - **Long (Pullback in Uptrend):** `Close[t] > SMA200[t]` AND `Close[t] == min(Close[t-4 : t])` (lowest close of the last 5 trading days while index remains above its 200-day SMA).
   - **Short (Symmetric Rally in Downtrend):** `Close[t] < SMA200[t]` AND `Close[t] == max(Close[t-4 : t])` (highest close of the last 5 trading days while below its 200-day SMA).

## 3. Holding Time, Overlap & Costs
- **Holding Period:** **4 trading sessions** (midpoint of 3–5 days): enter at `Open[t+1]`, exit at `Close[t+4]`.
  - Long gross return: `Close[t+4] / Open[t+1] - 1`
  - Short gross return: `Open[t+1] / Close[t+4] - 1`
- **No Overlapping Trades:** Each `(Signal, Side)` holds at most 1 unit (1x unlevered notional) at a time; signals on days `t+1 .. t+3` are ignored while holding, and the next signal can trigger at `Close[t+4]` (entering `Open[t+5]`).
- **Assumed Cost:** **`0.10%` (`10 bps`) round-trip** subtracted per trade (`net_ret = gross_ret - 0.0010`), covering NSE index futures / ETF statutory taxes, exchange fees, brokerage, and ~5 bps bid-ask slippage.

## 4. Random-Entry Baseline
- For every `(Period, Signal, Side)` with `N` trades, run **2,000 Monte Carlo simulations** drawing `N` non-overlapping 4-session trades uniformly at random from the same period's eligible days, using the **same direction** (Long or Short) and **same `0.10%` round-trip cost** (isolating signal timing from secular market drift). Also report a 50/50 coin-flip random direction reference.

## 5. Pre-Registered Pass Mark
A `(Signal, Side)` passes **only if all 4 criteria hold with zero post-hoc tuning**:
1. **Trade Count:** `N >= 30` in `<= 2022` and `N >= 10` in `2023+` (if fewer, verdict is `INSUFFICIENT_SAMPLE / FAIL`).
2. **Net Profitability:** Mean net return/trade `> 0.00%` (after `0.10%` cost) AND Profit Factor `>= 1.15` in **both** `<= 2022` and `2023+`.
3. **Edge Over Random Timing:** Beats same-direction random mean net return/trade in **both** periods, with Monte Carlo percentile `>= 90%` (`p <= 0.10`) in `<= 2022` and `> 50%` in `2023+`.
4. **Worst Losing Run:** Compounded 1x max drawdown `<= 20.0%` in both `<= 2022` and `2023+` (report both max consecutive losing streak and max compounded drawdown `%`).
