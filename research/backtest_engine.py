"""
Honest Raw-Data NIFTY 50 Options Backtest Engine (Runs inside Google Colab CPU).

Imports the EXACT frozen exit engine (`src/exit_logic.py`) and Groww charge math
(`src/groww_broker.py`) from the repository without modifying any live code or ledger.

Stages:
  1. Download datasets anonymously via `kagglehub` (no kaggle.json required).
  2. Full raw data audit (date range, trading days, missing minutes/gaps, missing ATM strikes, bid/ask).
  3. Cross-check 3 random expiries against official NSE F&O Bhavcopy closing prices.
  4. Replay frozen deterministic strategy (`daily_prior = 0.50`, ₹20,000 capital, ₹1,150 risk cap,
     1 trade/day, 15:15 IST square-off, NO LLM / NO news calls):
       - Date-accurate NIFTY lot sizes (25 / 75 / 65) & expiry weekdays (Thu pre-Sep 2025, Tue from Sep 2025)
       - Both historical charges (0.10% STT pre-Apr 2026) and current rules (lot 65, 0.15% STT)
       - Both 0.5% and 1.0% per-leg slippage
       - Conservative same-minute SL + Target touch -> LOSS
       - Chronological split: Dev (first 2/3) vs. Locked Holdout (last 1/3)
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.exit_logic import evaluate_position_exit
from src.groww_broker import calculate_nse_option_charges

INITIAL_CAPITAL_INR = 20000.0
DAILY_RISK_CAP_INR = 1150.0
MAX_CAPITAL_PER_TRADE_PCT = 0.78
SL_PCT = 0.18
TARGET_PCT = 0.32


def historical_nifty_lot_size(d: date) -> int:
    if d < date(2024, 11, 20):
        return 25
    if d < date(2026, 1, 1):
        return 75
    return 65


def historical_sell_stt_rate(d: date) -> float:
    return 0.0010 if d < date(2026, 4, 1) else 0.0015


def calc_option_charges(premium: float, qty: int, side: str, sell_stt_rate: Optional[float] = None) -> float:
    if sell_stt_rate is None:
        return calculate_nse_option_charges(premium, qty, side).total_charges
    turnover = round(premium * qty, 4)
    if turnover <= 0 or qty <= 0:
        return 0.0
    side_u = side.upper()
    brokerage = 20.00
    stt = (sell_stt_rate * turnover) if side_u == "SELL" else 0.0
    nse_txn = 0.0003503 * turnover
    sebi_ipft = 0.000002 * turnover
    stamp = (0.00003 * turnover) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + nse_txn + sebi_ipft)
    return round(brokerage + stt + nse_txn + sebi_ipft + stamp + gst, 2)


def roundtrip_fee_pts(entry_p: float, high_p: float, qty: int, sell_stt_rate: Optional[float] = None) -> Tuple[float, float]:
    b = calc_option_charges(entry_p, qty, "BUY", sell_stt_rate)
    s = calc_option_charges(high_p, qty, "SELL", sell_stt_rate)
    tot = round(b + s, 2)
    return round(tot / max(1, qty), 2), tot


def _download_datasets() -> Dict[str, Optional[Path]]:
    import kagglehub

    out: Dict[str, Optional[Path]] = {}
    for key, slug in (
        ("primary", "pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26"),
        ("secondary", "senthilkumarvaithi/historical-nifty-options-2024-all-expiries"),
    ):
        try:
            p = Path(kagglehub.dataset_download(slug))
            print(f"[DOWNLOAD] {key} ({slug}) -> {p}", flush=True)
            out[key] = p
        except Exception as exc:
            print(f"[DOWNLOAD-FAIL] {key} ({slug}): {type(exc).__name__}: {exc}", flush=True)
            out[key] = None
    return out


def _list_data_files(root: Optional[Path]) -> List[Path]:
    if not root or not root.exists():
        return []
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".csv", ".parquet", ".pq", ".feather")
    )
    return files


def _read_sample_df(p: Path) -> pd.DataFrame:
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, nrows=50)
    return pd.read_parquet(p).head(50)


def _load_full_df(p: Path) -> pd.DataFrame:
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, low_memory=False)
    return pd.read_parquet(p)


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _detect_schema(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols = {_normalize_col(c): c for c in df.columns}

    def pick(cands: List[str]) -> Optional[str]:
        for c in cands:
            if c in cols:
                return cols[c]
        for k, orig in cols.items():
            if any(c in k for c in cands):
                return orig
        return None

    return {
        "timestamp": pick(["timestamp", "datetime", "date_time", "ts", "time", "date"]),
        "expiry": pick(["expiry", "expiry_date", "exp_date", "exp"]),
        "strike": pick(["strike", "strike_price", "strk"]),
        "option_type": pick(["option_type", "opt_type", "type", "instrument_type", "cp", "right"]),
        "spot": pick(["spot", "underlying", "underlying_price", "nifty_spot", "spot_price", "index_close"]),
        "open": pick(["open", "open_price"]),
        "high": pick(["high", "high_price"]),
        "low": pick(["low", "low_price"]),
        "close": pick(["close", "ltp", "last_price", "price", "close_price"]),
        "volume": pick(["volume", "vol", "traded_volume"]),
        "oi": pick(["oi", "open_interest"]),
        "bid": pick(["bid", "bid_price", "best_bid"]),
        "ask": pick(["ask", "ask_price", "best_ask"]),
        "ce_ltp": pick(["ce_ltp", "call_ltp", "ce_close", "call_close"]),
        "pe_ltp": pick(["pe_ltp", "put_ltp", "pe_close", "put_close"]),
        "ce_oi": pick(["ce_oi", "call_oi"]),
        "pe_oi": pick(["pe_oi", "put_oi"]),
        "ce_bid": pick(["ce_bid", "call_bid"]),
        "ce_ask": pick(["ce_ask", "call_ask"]),
        "pe_bid": pick(["pe_bid", "put_bid"]),
        "pe_ask": pick(["pe_ask", "put_ask"]),
    }


def _to_long_format(df: pd.DataFrame, schema: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Normalizes either long-format or wide CE/PE option-chain rows into a standard long frame."""
    ts_col = schema["timestamp"]
    exp_col = schema["expiry"]
    strike_col = schema["strike"]
    spot_col = schema["spot"]
    if not ts_col or not strike_col:
        return pd.DataFrame()

    # Check if wide CE/PE format
    if schema["ce_ltp"] and schema["pe_ltp"] and not schema["option_type"]:
        base_cols = {
            "timestamp": pd.to_datetime(df[ts_col], errors="coerce"),
            "strike": pd.to_numeric(df[strike_col], errors="coerce"),
            "expiry": pd.to_datetime(df[exp_col], errors="coerce").dt.date if exp_col else pd.NaT,
            "spot": pd.to_numeric(df[spot_col], errors="coerce") if spot_col else np.nan,
        }
        ce = pd.DataFrame(base_cols)
        ce["option_type"] = "CE"
        ce["close"] = pd.to_numeric(df[schema["ce_ltp"]], errors="coerce")
        ce["open"] = ce["close"]
        ce["high"] = ce["close"]
        ce["low"] = ce["close"]
        ce["oi"] = pd.to_numeric(df[schema["ce_oi"]], errors="coerce") if schema["ce_oi"] else 0.0
        ce["has_bid_ask"] = bool(schema["ce_bid"] and schema["ce_ask"])

        pe = pd.DataFrame(base_cols)
        pe["option_type"] = "PE"
        pe["close"] = pd.to_numeric(df[schema["pe_ltp"]], errors="coerce")
        pe["open"] = pe["close"]
        pe["high"] = pe["close"]
        pe["low"] = pe["close"]
        pe["oi"] = pd.to_numeric(df[schema["pe_oi"]], errors="coerce") if schema["pe_oi"] else 0.0
        pe["has_bid_ask"] = bool(schema["pe_bid"] and schema["pe_ask"])
        out = pd.concat([ce, pe], ignore_index=True)
    else:
        if not schema["option_type"] or not schema["close"]:
            return pd.DataFrame()
        out = pd.DataFrame({
            "timestamp": pd.to_datetime(df[ts_col], errors="coerce"),
            "expiry": pd.to_datetime(df[exp_col], errors="coerce").dt.date if exp_col else pd.NaT,
            "strike": pd.to_numeric(df[strike_col], errors="coerce"),
            "option_type": df[schema["option_type"]].astype(str).str.upper().str.strip(),
            "spot": pd.to_numeric(df[spot_col], errors="coerce") if spot_col else np.nan,
            "close": pd.to_numeric(df[schema["close"]], errors="coerce"),
            "open": pd.to_numeric(df[schema["open"]], errors="coerce") if schema["open"] else pd.to_numeric(df[schema["close"]], errors="coerce"),
            "high": pd.to_numeric(df[schema["high"]], errors="coerce") if schema["high"] else pd.to_numeric(df[schema["close"]], errors="coerce"),
            "low": pd.to_numeric(df[schema["low"]], errors="coerce") if schema["low"] else pd.to_numeric(df[schema["close"]], errors="coerce"),
            "oi": pd.to_numeric(df[schema["oi"]], errors="coerce") if schema["oi"] else 0.0,
            "has_bid_ask": bool(schema["bid"] and schema["ask"]),
        })

    out = out[out["option_type"].isin(["CE", "PE"])].copy()
    out = out.dropna(subset=["timestamp", "strike", "close"])
    out = out[out["close"] > 0]
    out["trade_date"] = out["timestamp"].dt.date
    out["hhmm"] = out["timestamp"].dt.hour * 60 + out["timestamp"].dt.minute
    return out


def _fetch_nse_bhavcopy_for_date(d: date) -> Optional[pd.DataFrame]:
    """Fetches official NSE F&O UDiFF Bhavcopy ZIP for date `d` (read-only public archive)."""
    ymd = d.strftime("%Y%m%d")
    urls = [
        f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip",
        f"https://archives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip",
    ]
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200 and r.content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                    with zf.open(csv_name) as f:
                        return pd.read_csv(f, low_memory=False)
        except Exception:
            continue
    return None


def _bhavcopy_crosscheck(df: pd.DataFrame, seed: int = 42) -> List[Dict[str, Any]]:
    exps = sorted(e for e in df["expiry"].dropna().unique() if isinstance(e, date))
    if not exps:
        return [{"status": "NO_EXPIRY_COLUMN"}]
    rng = random.Random(seed)
    chosen = rng.sample(exps, k=min(3, len(exps)))
    results: List[Dict[str, Any]] = []

    for exp in chosen:
        sub_exp = df[df["expiry"] == exp]
        last_td = sorted(sub_exp["trade_date"].unique())[-1]
        bc = _fetch_nse_bhavcopy_for_date(last_td)
        if bc is None or bc.empty:
            results.append({"expiry": str(exp), "trade_date": str(last_td), "status": "BHAVCOPY_FETCH_UNAVAILABLE"})
            continue

        # Normalize UDiFF columns
        tkr_col = next((c for c in bc.columns if "TckrSymb" in c or "SYMBOL" in c.upper()), None)
        exp_col = next((c for c in bc.columns if "XpryDt" in c or "EXPIRY" in c.upper()), None)
        strk_col = next((c for c in bc.columns if "StrkPric" in c or "STRIKE" in c.upper()), None)
        opt_col = next((c for c in bc.columns if "OptnTp" in c or "OPTION_TYP" in c.upper()), None)
        cls_col = next((c for c in bc.columns if c in ("ClsPric", "CLOSE")), None)
        if not all([tkr_col, exp_col, strk_col, opt_col, cls_col]):
            results.append({"expiry": str(exp), "trade_date": str(last_td), "status": "BHAVCOPY_SCHEMA_UNKNOWN"})
            continue

        bc_n = bc[bc[tkr_col].astype(str).str.upper().str.strip() == "NIFTY"].copy()
        bc_n["exp_d"] = pd.to_datetime(bc_n[exp_col], errors="coerce").dt.date
        bc_n = bc_n[bc_n["exp_d"] == exp].copy()
        bc_n["strike"] = pd.to_numeric(bc_n[strk_col], errors="coerce")
        bc_n["opt"] = bc_n[opt_col].astype(str).str.upper().str.strip()
        bc_n["bc_close"] = pd.to_numeric(bc_n[cls_col], errors="coerce")

        day_last = (
            sub_exp[sub_exp["trade_date"] == last_td]
            .sort_values("timestamp")
            .groupby(["strike", "option_type"], as_index=False)["close"]
            .last()
        )
        merged = day_last.merge(
            bc_n[["strike", "opt", "bc_close"]],
            left_on=["strike", "option_type"],
            right_on=["strike", "opt"],
            how="inner",
        )
        merged = merged[merged["bc_close"] > 5]
        if merged.empty:
            results.append({"expiry": str(exp), "trade_date": str(last_td), "status": "NO_OVERLAP_ROWS"})
            continue
        merged["abs_diff"] = (merged["close"] - merged["bc_close"]).abs()
        merged["pct_diff"] = (merged["abs_diff"] / merged["bc_close"]) * 100.0
        results.append({
            "expiry": str(exp),
            "trade_date": str(last_td),
            "matched_contracts": int(len(merged)),
            "median_abs_diff_inr": round(float(merged["abs_diff"].median()), 2),
            "median_pct_diff": round(float(merged["pct_diff"].median()), 2),
            "max_pct_diff": round(float(merged["pct_diff"].max()), 2),
            "status": "OK" if float(merged["median_pct_diff"].median()) <= 5.0 else "DRIFT_WARN",
        })
    return results


def _audit_dataset(df: pd.DataFrame, files_count: int) -> Dict[str, Any]:
    dates = sorted(df["trade_date"].unique())
    per_day_mins = df.groupby("trade_date")["hhmm"].nunique()
    expected_mins = 375  # 09:15 to 15:29
    missing_mins_per_day = (expected_mins - per_day_mins).clip(lower=0)

    # Check ATM strike presence on each trading day
    atm_missing_days = 0
    for d, g in df.groupby("trade_date"):
        spot_vals = g["spot"].dropna()
        if spot_vals.empty:
            continue
        atm = round(float(spot_vals.median()) / 50.0) * 50.0
        strikes = set(g["strike"].round(0).unique())
        if atm not in strikes:
            atm_missing_days += 1

    return {
        "files_loaded": files_count,
        "total_rows": int(len(df)),
        "date_min": str(dates[0]) if dates else None,
        "date_max": str(dates[-1]) if dates else None,
        "trading_days": len(dates),
        "avg_minutes_per_day": round(float(per_day_mins.mean()), 1) if len(per_day_mins) else 0.0,
        "min_minutes_per_day": int(per_day_mins.min()) if len(per_day_mins) else 0,
        "days_with_gaps_gt_30m": int((missing_mins_per_day > 30).sum()),
        "atm_missing_days": int(atm_missing_days),
        "has_bid_ask": bool(df["has_bid_ask"].any()) if "has_bid_ask" in df.columns else False,
        "has_spot": bool(df["spot"].notna().any()),
        "has_expiry": bool(df["expiry"].notna().any()),
    }


def _replay_frozen_strategy(
    df: pd.DataFrame,
    *,
    slippage_pct: float,
    use_current_rules: bool,
) -> Dict[str, Any]:
    """
    Deterministic frozen strategy replay:
      - daily_prior = 0.50 (neutral prior)
      - Entry trigger: pure intraday VWAP + ORB + PCR proxy (no LLM, no news)
      - Capital ₹20,000, risk cap ₹1,150, max 1 trade/day, 15:15 IST square-off
      - Uses exact `src.exit_logic.evaluate_position_exit`
      - Conservative fill: if both SL and Target touch in same 1-min bar -> count as LOSS (SL)
    """
    dates = sorted(df["trade_date"].unique())
    equity = INITIAL_CAPITAL_INR
    peak_equity = INITIAL_CAPITAL_INR
    max_dd = 0.0
    trades: List[Dict[str, Any]] = []
    affordability_blocked_days = 0

    for d in dates:
        day_df = df[df["trade_date"] == d].copy()
        if day_df.empty:
            continue

        # Nearest expiry >= trade date
        valid_exps = sorted(e for e in day_df["expiry"].dropna().unique() if e >= d)
        if not valid_exps:
            continue
        expiry = valid_exps[0]
        exp_df = day_df[day_df["expiry"] == expiry].copy()
        lot_size = 65 if use_current_rules else historical_nifty_lot_size(d)
        stt_rate = 0.0015 if use_current_rules else historical_sell_stt_rate(d)

        # Compute intraday spot series & ORB (09:15-09:30)
        spot_by_min = exp_df.groupby("hhmm")["spot"].median().dropna()
        if len(spot_by_min) < 30:
            continue
        orb_slice = spot_by_min[(spot_by_min.index >= 9 * 60 + 15) & (spot_by_min.index < 9 * 60 + 30)]
        if orb_slice.empty:
            continue
        orb_high = float(orb_slice.max())
        orb_low = float(orb_slice.min())
        cum_vwap = spot_by_min.expanding().mean()

        # Scan 09:30 - 14:35 for first clean directional signal (1 trade/day max)
        entry_info = None
        blocked_today = False
        for m in sorted(spot_by_min.index):
            if m < (9 * 60 + 30) or m >= (14 * 60 + 35):
                continue
            spot = float(spot_by_min.loc[m])
            vwap = float(cum_vwap.loc[m])
            m_df = exp_df[exp_df["hhmm"] == m]
            ce_oi = float(m_df[m_df["option_type"] == "CE"]["oi"].sum())
            pe_oi = float(m_df[m_df["option_type"] == "PE"]["oi"].sum())
            pcr = (pe_oi / ce_oi) if ce_oi > 0 else 1.0

            side = None
            if spot > orb_high and spot >= vwap * 1.0010 and pcr >= 1.05:
                side = "CE"
            elif spot < orb_low and spot <= vwap * 0.9990 and pcr <= 0.95:
                side = "PE"
            if side is None:
                continue

            # Pick ATM strike
            atm = round(spot / 50.0) * 50.0
            cand = m_df[(m_df["option_type"] == side) & (m_df["strike"] == atm)]
            if cand.empty:
                continue
            raw_prem = float(cand["close"].iloc[0])
            if raw_prem < 45.0:
                continue

            # Risk cap ₹1,150 affordability check (exact slipped entry + SL sell + charges)
            slipped_buy = round(raw_prem * (1.0 + slippage_pct), 2)
            sl_raw = slipped_buy * (1.0 - SL_PCT)
            slipped_sl = round(sl_raw * (1.0 - slippage_pct), 2)
            bc = calc_option_charges(slipped_buy, lot_size, "BUY", stt_rate)
            sc = calc_option_charges(slipped_sl, lot_size, "SELL", stt_rate)
            max_loss = ((slipped_buy - slipped_sl) * lot_size) + bc + sc
            budget = min(equity - 120.0, equity * MAX_CAPITAL_PER_TRADE_PCT)
            if (slipped_buy * lot_size) > budget or max_loss > DAILY_RISK_CAP_INR:
                blocked_today = True
                continue

            entry_info = (m, side, atm, raw_prem, slipped_buy, spot, bc)
            break

        if entry_info is None:
            if blocked_today:
                affordability_blocked_days += 1
            continue

        entry_m, side, strike, raw_entry, slipped_entry, entry_spot, buy_charge = entry_info
        sl_px = round(slipped_entry * (1.0 - SL_PCT), 2)
        tg_px = round(slipped_entry * (1.0 + TARGET_PCT), 2)
        pos = {
            "contract_symbol": f"NIFTY {expiry} {int(strike)} {side}",
            "expiry": expiry.strftime("%d-%b-%Y"),
            "strike": float(strike),
            "option_type": side,
            "qty": lot_size,
            "entry_premium": slipped_entry,
            "entry_spot": entry_spot,
            "entry_time_ist": f"{d} {entry_m//60:02d}:{entry_m%60:02d}:00 IST",
            "stop_loss_premium": sl_px,
            "target_premium": tg_px,
            "highest_premium_seen": slipped_entry,
            "pending_peak_premium": slipped_entry,
            "last_premium": slipped_entry,
            "last_spot": entry_spot,
            "last_iv": 15.0,
            "trailing_activated": False,
        }

        track = exp_df[
            (exp_df["option_type"] == side)
            & (exp_df["strike"] == strike)
            & (exp_df["hhmm"] > entry_m)
        ].sort_values("hhmm")

        exit_reason = "MANDATORY_1515_NSE_FNO_SQUAREOFF"
        exit_raw = raw_entry
        for _, row in track.iterrows():
            m = int(row["hhmm"])
            ts_str = f"{d} {m//60:02d}:{m%60:02d}:00 IST"
            bar_low = float(row["low"]) if pd.notna(row["low"]) else float(row["close"])
            bar_high = float(row["high"]) if pd.notna(row["high"]) else float(row["close"])
            bar_close = float(row["close"])
            bar_spot = float(row["spot"]) if pd.notna(row["spot"]) else float(pos["last_spot"])

            # Conservative rule: if both SL and Target touch in the same 1-min bar -> LOSS (SL)
            if bar_low <= float(pos["stop_loss_premium"]) and bar_high >= float(pos["target_premium"]):
                exit_reason = "TRAILING_STOP_HIT" if pos.get("trailing_activated") else "STOP_LOSS_HIT"
                exit_raw = float(pos["stop_loss_premium"])
                break

            trig, _, _ = evaluate_position_exit(
                pos,
                live_premium=bar_close,
                live_spot=bar_spot,
                live_iv=None,
                allow_price_triggers=True,
                severe_news_halt=False,
                roundtrip_fee_pts_fn=lambda e, h, q: roundtrip_fee_pts(e, h, q, stt_rate),
                eval_time_ist_str=ts_str,
            )
            exit_raw = bar_close
            if trig:
                exit_reason = trig
                break

        slipped_exit = round(max(0.05, exit_raw * (1.0 - slippage_pct)), 2)
        sell_charge = calc_option_charges(slipped_exit, lot_size, "SELL", stt_rate)
        gross_pnl = round((slipped_exit - slipped_entry) * lot_size, 2)
        total_charges = round(buy_charge + sell_charge, 2)
        net_pnl = round(gross_pnl - total_charges, 2)
        equity = round(equity + net_pnl, 2)
        peak_equity = max(peak_equity, equity)
        max_dd = max(max_dd, round(peak_equity - equity, 2))
        trades.append({
            "date": str(d),
            "contract": pos["contract_symbol"],
            "lot_size": lot_size,
            "gross_pnl": gross_pnl,
            "charges": total_charges,
            "net_pnl": net_pnl,
            "exit_reason": exit_reason,
        })

    n = len(trades)
    wins = sum(1 for t in trades if t["net_pnl"] > 0)
    gross_tot = round(sum(t["gross_pnl"] for t in trades), 2)
    chg_tot = round(sum(t["charges"] for t in trades), 2)
    net_tot = round(sum(t["net_pnl"] for t in trades), 2)
    sorted_pnls = sorted((t["net_pnl"] for t in trades), reverse=True)
    net_ex_top3 = round(sum(sorted_pnls[3:]), 2) if n > 3 else 0.0

    return {
        "trades": n,
        "win_rate_pct": round((wins / n) * 100.0, 1) if n else 0.0,
        "gross_pnl": gross_tot,
        "total_charges": chg_tot,
        "net_pnl": net_tot,
        "net_pnl_ex_top3": net_ex_top3,
        "max_drawdown": round(max_dd, 2),
        "affordability_blocked_days": affordability_blocked_days,
    }


def main() -> None:
    paths = _download_datasets()
    summary: Dict[str, Any] = {"datasets": {}, "bhavcopy": [], "results": {}}

    primary_files = _list_data_files(paths.get("primary"))
    secondary_files = _list_data_files(paths.get("secondary"))
    print(f"[FILES] primary={len(primary_files)} | secondary={len(secondary_files)}", flush=True)

    for key, flist in (("primary", primary_files), ("secondary", secondary_files)):
        if flist:
            sample = _read_sample_df(flist[0])
            schema = _detect_schema(sample)
            print(f"[SCHEMA:{key}] file={flist[0].name} cols={list(sample.columns)[:20]} mapped={schema}", flush=True)
            summary["datasets"][key] = {"file_count": len(flist), "sample_file": flist[0].name, "columns": list(sample.columns), "schema": schema}

    if not primary_files:
        print("[ABORT] No data files found in primary dataset.", flush=True)
        print(json.dumps(summary, indent=2))
        return

    frames = []
    for p in primary_files:
        try:
            raw = _load_full_df(p)
            sch = _detect_schema(raw)
            norm = _to_long_format(raw, sch)
            if not norm.empty:
                frames.append(norm)
        except Exception as exc:
            print(f"[LOAD-WARN] {p.name}: {exc}", flush=True)

    if not frames:
        print("[ABORT] Could not normalize primary dataset into standard option-chain schema.", flush=True)
        print(json.dumps(summary, indent=2))
        return

    full_df = pd.concat(frames, ignore_index=True)
    audit = _audit_dataset(full_df, len(frames))
    summary["audit"] = audit
    print("\n=== RAW DATA AUDIT ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)

    bhav = _bhavcopy_crosscheck(full_df)
    summary["bhavcopy"] = bhav
    print("\n=== BHAVCOPY CROSS-CHECK (3 RANDOM EXPIRIES) ===", flush=True)
    print(json.dumps(bhav, indent=2), flush=True)

    # Chronological split: Dev (first 2/3) vs Locked Holdout (last 1/3)
    all_dates = sorted(full_df["trade_date"].unique())
    split_idx = int(len(all_dates) * (2.0 / 3.0))
    dev_dates = set(all_dates[:split_idx])
    hold_dates = set(all_dates[split_idx:])
    dev_df = full_df[full_df["trade_date"].isin(dev_dates)].copy()
    hold_df = full_df[full_df["trade_date"].isin(hold_dates)].copy()

    print(f"\n=== SPLIT === Dev: {len(dev_dates)} days | Holdout: {len(hold_dates)} days", flush=True)

    for split_name, sdf in (("dev", dev_df), ("holdout", hold_df)):
        for rule_name, use_curr in (("historical_rules", False), ("current_lot65_stt015", True)):
            for slip in (0.005, 0.010):
                key = f"{split_name}__{rule_name}__slip{slip*100:.1f}pct"
                res = _replay_frozen_strategy(sdf, slippage_pct=slip, use_current_rules=use_curr)
                summary["results"][key] = res
                print(f"[RESULT] {key}: {json.dumps(res)}", flush=True)

    out_path = REPO_ROOT / "research" / "backtest_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
