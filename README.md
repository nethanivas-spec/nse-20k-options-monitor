# 🇮🇳 ₹20,000 NSE Options 5-Stage AI/ML Mock Trading Desk

**Principal: ₹20,000.00 • Focus: NSE (`NIFTY 50` Options) • Exact BUY & SELL Market Charges • Continuous Theta Decay Engine • `bshada/nse-bse-mcp`**

Nothing runs permanently on your local Windows PC, and **no demat account is connected**. This package runs an autonomous **1-week (5 NSE trading sessions) Options mock test** on **₹20,000 locked principal** and publishes an **AES-256-GCM passcode-encrypted, strictly read-only private monitoring webpage**.

---

## Strict 5-Stage Execution Pipeline

Every cycle executes and logs these exact 5 stages onto your private monitor webpage:

1. **Pull Data & Verify (`src/mcp_market_client.py`)**:
   - Connects to `bshada/nse-bse-mcp` (`http://127.0.0.1:3000/mcp`) to pull **Live NIFTY 50 Spot**, **Intraday VWAP**, **1-Year NIFTY Historical OHLCV**, **India VIX**, **NSE F&O Lot Sizes** (`nse_fno_lots`, NIFTY = `65` units/lot), and **Live NSE V3 Option Chain** (`nse_get_expiry_dates`, `nse_filtered_option_chain`, `nse_compile_option_chain`).
   - Verifies spot freshness, candle history depth, valid ATM±5 strikes, OI/IV fields, and smart expiry rollover (automatically avoids 0-DTE afternoon Theta cliffs).
2. **Research & Analyze (`src/ai_ml_brain.py`)**:
   - Trains `LightGBM` `CE` and `PE` breakout models on NIFTY 50 history.
   - Combines ML directional probability with **Option Chain PCR**, **Max Pain**, **Call OI Resistance Wall**, **Put OI Support Floor**, near-ATM OI buildup, and **NIFTY Top-10 Heavyweights breadth**.
3. **News Cross-Check (`ProsusAI/finbert`)**:
   - Pulls live **NSE Corporate Announcements** (`nse_corporate_announcements`) across NIFTY heavyweights and vetoes any trade where FinBERT sentiment conflicts with the option direction (`CE` vs `PE`).
4. **Evaluation (`src/theta_decay.py` + `src/groww_broker.py` + `Qwen2.5`)**:
   - **Market Charges After BUY & After SELL**:
     - Groww F&O Options Brokerage: **₹20.00 on BUY** + **₹20.00 on SELL**
     - STT: **0.15% on SELL** premium turnover
     - NSE Options Exchange Txn: **0.03503%** on BUY & SELL
     - Stamp Duty: **0.003% on BUY** | SEBI + IPFT: **0.0002%** | **18% GST** on Brokerage + Exchange + SEBI/IPFT.
   - **Black-Scholes Greeks & Theta Decay Check**:
     - Computes `Delta`, `Gamma`, `Vega`, **`Theta (₹/day & ₹/hour per lot)`**, `Intrinsic vs Extrinsic Time Value (%)`, and `Overnight Theta Burn (₹)`.
     - Rejects low-Delta (`|Delta| < 0.40`) or excessive time-decay traps.
   - **Local `Qwen2.5` Final Verdict**: Runs `Qwen2.5-7B-Instruct` (4-bit GPU on Colab Pro) or `Qwen2.5-1.5B-Instruct` (CPU on GitHub Actions).
5. **Action & Continuous Holding Decay Guard (`src/runner.py`)**:
   - Deducts exact **BUY Market Charges** immediately on BUY and exact **SELL Market Charges** immediately on SELL.
   - **While holding any option**, continuously recalculates **Live Theta Decay Value** every 20s and triggers `EXPIRY_THETA_CLIFF_EXIT`, `STAGNANT_THETA_BLEED_EXIT`, or `OVERNIGHT_THETA_PROTECTION_EXIT` before time decay erodes your ₹20,000 principal.

---

## Deployment Options

### Option A — 100% Hands-Free Cloud Cron (09:00 AM ON → 03:35 PM OFF IST)
1. Push `d:\Stocks` to a GitHub repository.
2. Add repository secret **`MONITOR_PASSCODE`** under **Settings → Secrets and variables → Actions**.
3. Enable **Settings → Pages** (`Deploy from a branch` → `main` → `/docs`).
4. Trigger **Actions → ₹20,000 NSE Options 5-Stage AI Mock Test → Run workflow (`single-scan`)** once to populate your encrypted webpage immediately.

### Option B — Google Colab Pro GPU (`Qwen2.5-7B` 4-Bit GPU)
1. Upload [`Colab_Pro_20K_NSE_Options.ipynb`](file:///d:/Stocks/Colab_Pro_20K_NSE_Options.ipynb) to Google Colab.
2. Add `MONITOR_PASSCODE` in **Colab Secrets (🔑)**, select **T4 / L4 GPU**, and click **Run All**.
3. Opens your private `https://*.trycloudflare.com` monitor webpage and automatically shuts down the Colab Pro VM at **3:35 PM IST** via `runtime.unassign()`.
