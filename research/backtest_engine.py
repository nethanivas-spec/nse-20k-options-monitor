"""
Honest Raw-Data NIFTY 50 Options Backtest Engine (Streaming / Low-RAM for Colab CPU).

Imports the EXACT frozen exit engine (`src/exit_logic.py`) and Groww charge math
(`src/groww_broker.py`) from the repository without modifying any live code or ledger.

Streams `final_merged_output.csv` in chunks (`usecols` + `float32`/`category`) so peak
RAM stays < 1.5 GB on standard 12 GB Colab CPU runtimes.
"""

from __future__ import annotations

import io
import json
import random
import re
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.sim_clock import frozen_historical_clock, make_ist_dt
from src.exit_logic import evaluate_position_exit
from src.groww_broker import calculate_nse_option_charges

INITIAL_CAPITAL_INR = 20000.0
DAILY_RISK_CAP_INR = 1150.0
MAX_CAPITAL_PER_TRADE_PCT = 0.78
SL_PCT = 0.18
TARGET_PCT = 0.32
PRIMARY_COLS = ["strike_price", "option_type", "expiry", "timestamp", "ltp", "oi", "underlying_spot_price"]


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


def _download_primary() -> Optional[Path]:
    import kagglehub

    slug = "pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26"
    p = Path(kagglehub.dataset_download(slug))
    print(f"[DOWNLOAD] primary ({slug}) -> {p}", flush=True)
    return p


def _fetch_nse_bhavcopy_for_date(d: date) -> Optional[pd.DataFrame]:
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


def _stream_load_and_audit(csv_path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    raw_rows = 0
    valid_rows = 0
    mins_by_day: Dict[date, set[int]] = {}
    all_dates: set[date] = set()
    all_exps: set[date] = set()
    chunks_kept: List[pd.DataFrame] = []

    use_dtypes = {
        "strike_price": "float32",
        "option_type": "category",
        "ltp": "float32",
        "oi": "float32",
        "underlying_spot_price": "float32",
    }

    for chunk_idx, chunk in enumerate(
        pd.read_csv(csv_path, usecols=PRIMARY_COLS, dtype=use_dtypes, chunksize=500_000, low_memory=False)
    ):
        raw_rows += len(chunk)
        ts = pd.to_datetime(chunk["timestamp"], errors="coerce")
        exp = pd.to_datetime(chunk["expiry"], errors="coerce").dt.date
        opt = chunk["option_type"].astype(str).str.upper().str.strip()
        ok = ts.notna() & exp.notna() & opt.isin(["CE", "PE"]) & (chunk["ltp"] > 0) & chunk["underlying_spot_price"].notna()
        c = chunk.loc[ok].copy()
        if c.empty:
            continue
        c["timestamp"] = ts.loc[ok]
        c["trade_date"] = c["timestamp"].dt.date
        c["hhmm"] = (c["timestamp"].dt.hour * 60 + c["timestamp"].dt.minute).astype("int16")
        c["expiry"] = exp.loc[ok]
        c["option_type"] = opt.loc[ok].astype("category")
        valid_rows += len(c)

        # Accumulate full-raw audit sets (before near-ATM filter)
        for d, grp in c.groupby("trade_date"):
            all_dates.add(d)
            mins_by_day.setdefault(d, set()).update(grp["hhmm"].unique().tolist())
        all_exps.update(c["expiry"].unique().tolist())

        # Keep ONLY near-ATM rows (|strike - spot| <= 600) in memory for backtest & Bhavcopy check
        near = c[(c["strike_price"] - c["underlying_spot_price"]).abs() <= 600.0].copy()
        near = near.drop(columns=["timestamp"])
        if not near.empty:
            chunks_kept.append(near)
        if chunk_idx % 4 == 0:
            print(f"[STREAM] chunk {chunk_idx+1}: raw={raw_rows:,} kept_near_atm={sum(len(x) for x in chunks_kept):,}", flush=True)

    df = pd.concat(chunks_kept, ignore_index=True) if chunks_kept else pd.DataFrame()
    sorted_dates = sorted(all_dates)
    min_counts = [len(mins_by_day[d]) for d in sorted_dates]
    gaps_gt_30m = sum(1 for mc in min_counts if (375 - mc) > 30)

    # ATM strike missing check
    atm_missing_days = 0
    if not df.empty:
        for d, g in df.groupby("trade_date"):
            atm = round(float(g["underlying_spot_price"].median()) / 50.0) * 50.0
            if atm not in set(g["strike_price"].round(0).unique()):
                atm_missing_days += 1

    audit = {
        "raw_rows_total": raw_rows,
        "valid_rows_total": valid_rows,
        "near_atm_rows_kept": int(len(df)),
        "date_min": str(sorted_dates[0]) if sorted_dates else None,
        "date_max": str(sorted_dates[-1]) if sorted_dates else None,
        "trading_days": len(sorted_dates),
        "unique_expiries": len(all_exps),
        "avg_minutes_per_day": round(float(np.mean(min_counts)), 1) if min_counts else 0.0,
        "min_minutes_per_day": int(min(min_counts)) if min_counts else 0,
        "days_with_gaps_gt_30m": gaps_gt_30m,
        "atm_missing_days": atm_missing_days,
        "has_bid_ask": False,
        "has_ohlc_bars": False,
        "price_field": "ltp only (no open/high/low/bid/ask in primary CSV)",
    }
    return df, audit


def _bhavcopy_crosscheck(df: pd.DataFrame, seed: int = 42) -> List[Dict[str, Any]]:
    exps = sorted(e for e in df["expiry"].dropna().unique() if isinstance(e, date))
    if not exps:
        return [{"status": "NO_EXPIRY"}]
    chosen = random.Random(seed).sample(exps, k=min(3, len(exps)))
    out: List[Dict[str, Any]] = []
    for exp in chosen:
        sub_exp = df[df["expiry"] == exp]
        last_td = sorted(sub_exp["trade_date"].unique())[-1]
        bc = _fetch_nse_bhavcopy_for_date(last_td)
        if bc is None or bc.empty:
            out.append({"expiry": str(exp), "trade_date": str(last_td), "status": "BHAVCOPY_UNAVAILABLE"})
            continue
        tkr = next((c for c in bc.columns if "TckrSymb" in c or "SYMBOL" in c.upper()), None)
        ec = next((c for c in bc.columns if "XpryDt" in c or "EXPIRY" in c.upper()), None)
        sc = next((c for c in bc.columns if "StrkPric" in c or "STRIKE" in c.upper()), None)
        oc = next((c for c in bc.columns if "OptnTp" in c or "OPTION_TYP" in c.upper()), None)
        cc = next((c for c in bc.columns if c in ("ClsPric", "CLOSE")), None)
        if not all([tkr, ec, sc, oc, cc]):
            out.append({"expiry": str(exp), "trade_date": str(last_td), "status": "SCHEMA_UNKNOWN"})
            continue
        bc_n = bc[bc[tkr].astype(str).str.upper().str.strip() == "NIFTY"].copy()
        bc_n["exp_d"] = pd.to_datetime(bc_n[ec], errors="coerce").dt.date
        bc_n = bc_n[bc_n["exp_d"] == exp].copy()
        bc_n["strike"] = pd.to_numeric(bc_n[sc], errors="coerce")
        bc_n["opt"] = bc_n[oc].astype(str).str.upper().str.strip()
        bc_n["bc_close"] = pd.to_numeric(bc_n[cc], errors="coerce")

        day_last = (
            sub_exp[sub_exp["trade_date"] == last_td]
            .sort_values("hhmm")
            .groupby(["strike_price", "option_type"], as_index=False, observed=True)["ltp"]
            .last()
        )
        day_last["strike"] = day_last["strike_price"].astype(float)
        day_last["opt"] = day_last["option_type"].astype(str)
        merged = day_last.merge(bc_n[["strike", "opt", "bc_close"]], on=["strike", "opt"], how="inner")
        merged = merged[merged["bc_close"] > 5]
        if merged.empty:
            out.append({"expiry": str(exp), "trade_date": str(last_td), "status": "NO_OVERLAP"})
            continue
        merged["abs_diff"] = (merged["ltp"].astype(float) - merged["bc_close"]).abs()
        merged["pct_diff"] = (merged["abs_diff"] / merged["bc_close"]) * 100.0
        med_pct = float(merged["pct_diff"].median())
        out.append({
            "expiry": str(exp),
            "trade_date": str(last_td),
            "matched_contracts": int(len(merged)),
            "median_abs_diff_inr": round(float(merged["abs_diff"].median()), 2),
            "median_pct_diff": round(med_pct, 2),
            "max_pct_diff": round(float(merged["pct_diff"].max()), 2),
            "status": "OK" if med_pct <= 5.0 else "DRIFT_WARN",
        })
    return out


def _replay_frozen_strategy(
    df: pd.DataFrame,
    *,
    slippage_pct: float,
    use_current_rules: bool,
) -> Dict[str, Any]:
    dates = sorted(df["trade_date"].unique())
    equity = INITIAL_CAPITAL_INR
    peak_equity = INITIAL_CAPITAL_INR
    max_dd = 0.0
    trades: List[Dict[str, Any]] = []
    affordability_blocked_days = 0

    for d in dates:
        day_df = df[df["trade_date"] == d]
        if day_df.empty:
            continue
        valid_exps = sorted(e for e in day_df["expiry"].unique() if e >= d)
        if not valid_exps:
            continue
        expiry = valid_exps[0]
        exp_df = day_df[day_df["expiry"] == expiry]
        lot_size = 65 if use_current_rules else historical_nifty_lot_size(d)
        stt_rate = 0.0015 if use_current_rules else historical_sell_stt_rate(d)

        spot_by_min = exp_df.groupby("hhmm")["underlying_spot_price"].median().dropna()
        if len(spot_by_min) < 30:
            continue
        orb_slice = spot_by_min[(spot_by_min.index >= 9 * 60 + 15) & (spot_by_min.index < 9 * 60 + 30)]
        if orb_slice.empty:
            continue
        orb_high = float(orb_slice.max())
        orb_low = float(orb_slice.min())
        cum_vwap = spot_by_min.expanding().mean()

        # Precompute per-minute CE/PE OI sums for speed
        oi_pivot = exp_df.groupby(["hhmm", "option_type"], observed=True)["oi"].sum().unstack(fill_value=0.0)

        entry_info = None
        blocked_today = False
        for m in sorted(spot_by_min.index):
            if m < (9 * 60 + 30) or m >= (14 * 60 + 35):
                continue
            spot = float(spot_by_min.loc[m])
            vwap = float(cum_vwap.loc[m])
            ce_oi = float(oi_pivot.loc[m, "CE"]) if (m in oi_pivot.index and "CE" in oi_pivot.columns) else 0.0
            pe_oi = float(oi_pivot.loc[m, "PE"]) if (m in oi_pivot.index and "PE" in oi_pivot.columns) else 0.0
            pcr = (pe_oi / ce_oi) if ce_oi > 0 else 1.0

            side = None
            if spot > orb_high and spot >= vwap * 1.0010 and pcr >= 1.05:
                side = "CE"
            elif spot < orb_low and spot <= vwap * 0.9990 and pcr <= 0.95:
                side = "PE"
            if side is None:
                continue

            atm = round(spot / 50.0) * 50.0
            cand = exp_df[(exp_df["hhmm"] == m) & (exp_df["option_type"] == side) & (exp_df["strike_price"] == atm)]
            if cand.empty:
                continue
            raw_prem = float(cand["ltp"].iloc[0])
            if raw_prem < 45.0:
                continue

            slipped_buy = round(raw_prem * (1.0 + slippage_pct), 2)
            slipped_sl = round(slipped_buy * (1.0 - SL_PCT) * (1.0 - slippage_pct), 2)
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
        pos = {
            "contract_symbol": f"NIFTY {expiry} {int(strike)} {side}",
            "expiry": expiry.strftime("%d-%b-%Y"),
            "strike": float(strike),
            "option_type": side,
            "qty": lot_size,
            "entry_premium": slipped_entry,
            "entry_spot": entry_spot,
            "entry_time_ist": f"{d} {entry_m//60:02d}:{entry_m%60:02d}:00 IST",
            "stop_loss_premium": round(slipped_entry * (1.0 - SL_PCT), 2),
            "target_premium": round(slipped_entry * (1.0 + TARGET_PCT), 2),
            "highest_premium_seen": slipped_entry,
            "pending_peak_premium": slipped_entry,
            "last_premium": slipped_entry,
            "last_spot": entry_spot,
            "last_iv": 15.0,
            "trailing_activated": False,
        }

        track = exp_df[
            (exp_df["option_type"] == side) & (exp_df["strike_price"] == strike) & (exp_df["hhmm"] > entry_m)
        ].sort_values("hhmm")

        exit_reason = "MANDATORY_1515_NSE_FNO_SQUAREOFF"
        exit_raw = raw_entry
        for m, bar_close, bar_spot in zip(
            track["hhmm"].tolist(),
            track["ltp"].astype(float).tolist(),
            track["underlying_spot_price"].astype(float).tolist(),
        ):
            bar_dt = make_ist_dt(d, int(m))
            ts_str = bar_dt.strftime("%Y-%m-%d %H:%M:%S IST")
            with frozen_historical_clock(bar_dt):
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
            "gross_pnl": gross_pnl,
            "charges": total_charges,
            "net_pnl": net_pnl,
            "exit_reason": exit_reason,
        })

    n = len(trades)
    wins = sum(1 for t in trades if t["net_pnl"] > 0)
    sorted_pnls = sorted((t["net_pnl"] for t in trades), reverse=True)
    return {
        "trades": n,
        "win_rate_pct": round((wins / n) * 100.0, 1) if n else 0.0,
        "gross_pnl": round(sum(t["gross_pnl"] for t in trades), 2),
        "total_charges": round(sum(t["charges"] for t in trades), 2),
        "net_pnl": round(sum(t["net_pnl"] for t in trades), 2),
        "net_pnl_ex_top3": round(sum(sorted_pnls[3:]), 2) if n > 3 else 0.0,
        "max_drawdown": round(max_dd, 2),
        "affordability_blocked_days": affordability_blocked_days,
    }


def main() -> None:
    prim_dir = _download_primary()
    csv_files = sorted(prim_dir.rglob("*.csv")) if prim_dir else []
    if not csv_files:
        print("[ABORT] Primary CSV not found.", flush=True)
        return
    csv_path = csv_files[0]
    print(f"[STREAM-START] {csv_path.name} ({csv_path.stat().st_size / 1e9:.2f} GB)", flush=True)

    full_df, audit = _stream_load_and_audit(csv_path)
    print("\n=== RAW DATA AUDIT ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)

    bhav = _bhavcopy_crosscheck(full_df)
    print("\n=== BHAVCOPY CROSS-CHECK (3 RANDOM EXPIRIES) ===", flush=True)
    print(json.dumps(bhav, indent=2), flush=True)

    all_dates = sorted(full_df["trade_date"].unique())
    split_idx = int(len(all_dates) * (2.0 / 3.0))
    dev_dates = set(all_dates[:split_idx])
    hold_dates = set(all_dates[split_idx:])
    dev_df = full_df[full_df["trade_date"].isin(dev_dates)]
    hold_df = full_df[full_df["trade_date"].isin(hold_dates)]

    print(f"\n=== SPLIT === Dev: {len(dev_dates)} days ({min(dev_dates)}..{max(dev_dates)}) | Holdout: {len(hold_dates)} days ({min(hold_dates)}..{max(hold_dates)})", flush=True)

    results = {}
    for split_name, sdf in (("dev", dev_df), ("holdout", hold_df)):
        for rule_name, use_curr in (("historical_rules", False), ("current_lot65_stt015", True)):
            for slip in (0.005, 0.010):
                key = f"{split_name}__{rule_name}__slip{slip*100:.1f}pct"
                res = _replay_frozen_strategy(sdf, slippage_pct=slip, use_current_rules=use_curr)
                results[key] = res
                print(f"[RESULT] {key}: {json.dumps(res)}", flush=True)

    out_path = REPO_ROOT / "research" / "backtest_results.json"
    out_path.write_text(json.dumps({"audit": audit, "bhavcopy": bhav, "results": results}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
