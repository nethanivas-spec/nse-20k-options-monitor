"""
Clean Historical-Clock Backtest + DEV-ONLY Diagnostic (Single CSV Stream on Colab CPU).

Uses `research.sim_clock.frozen_historical_clock` so EVERY imported `src/` clock helper
returns the historical bar IST timestamp (ZERO wall-clock leak, ZERO edits to `src/`).
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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
DEV_END_DATE = date(2025, 9, 22)
PRIMARY_COLS = ["strike_price", "option_type", "expiry", "timestamp", "ltp", "oi", "underlying_spot_price"]


def historical_nifty_lot_size(d: date) -> int:
    if d < date(2024, 11, 20):
        return 25
    if d < date(2026, 1, 1):
        return 75
    return 65


def historical_sell_stt_rate(d: date) -> float:
    return 0.0010 if d < date(2026, 4, 1) else 0.0015


def calc_charges(premium: float, qty: int, side: str, sell_stt_rate: float) -> float:
    turnover = round(premium * qty, 4)
    if turnover <= 0 or qty <= 0:
        return 0.0
    side_u = side.upper()
    brokerage = 20.0
    stt = (sell_stt_rate * turnover) if side_u == "SELL" else 0.0
    nse_txn = 0.0003503 * turnover
    sebi_ipft = 0.000002 * turnover
    stamp = (0.00003 * turnover) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + nse_txn + sebi_ipft)
    return round(brokerage + stt + nse_txn + sebi_ipft + stamp + gst, 2)


def rt_fee_pts(entry_p: float, high_p: float, qty: int, sell_stt_rate: float) -> Tuple[float, float]:
    tot = round(calc_charges(entry_p, qty, "BUY", sell_stt_rate) + calc_charges(high_p, qty, "SELL", sell_stt_rate), 2)
    return round(tot / max(1, qty), 2), tot


def _download_primary() -> Path:
    import kagglehub
    p = Path(kagglehub.dataset_download("pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26"))
    return sorted(p.rglob("*.csv"))[0]


def _stream_load(csv_path: Path) -> pd.DataFrame:
    chunks: List[pd.DataFrame] = []
    use_dtypes = {
        "strike_price": "float32",
        "option_type": "category",
        "ltp": "float32",
        "oi": "float32",
        "underlying_spot_price": "float32",
    }
    raw = 0
    for i, chunk in enumerate(
        pd.read_csv(csv_path, usecols=PRIMARY_COLS, dtype=use_dtypes, chunksize=500_000, low_memory=False)
    ):
        raw += len(chunk)
        near = chunk[(chunk["ltp"] > 0) & chunk["underlying_spot_price"].notna() & ((chunk["strike_price"] - chunk["underlying_spot_price"]).abs() <= 400.0)].copy()
        if near.empty:
            continue
        ts = pd.to_datetime(near["timestamp"], errors="coerce")
        exp = pd.to_datetime(near["expiry"], errors="coerce").dt.date
        opt = near["option_type"].astype(str).str.upper().str.strip()
        ok = ts.notna() & exp.notna() & opt.isin(["CE", "PE"])
        c = near.loc[ok].copy()
        c["trade_date"] = ts.loc[ok].dt.date
        c["hhmm"] = (ts.loc[ok].dt.hour * 60 + ts.loc[ok].dt.minute).astype("int16")
        c["expiry"] = exp.loc[ok]
        c["option_type"] = opt.loc[ok].astype("category")
        c = c.drop(columns=["timestamp"])
        chunks.append(c)
        if i % 10 == 0:
            print(f"[STREAM] chunk {i+1}: raw={raw:,} kept={sum(len(x) for x in chunks):,}", flush=True)
    return pd.concat(chunks, ignore_index=True)


def _bucket_exit(reason: str) -> str:
    r = str(reason).upper()
    if "TRAILING_STOP" in r:
        return "TRAILING_STOP_HIT"
    if "STOP_LOSS" in r:
        return "STOP_LOSS_HIT"
    if "TARGET" in r:
        return "TARGET_HIT"
    if "THETA" in r or "STAGNANT" in r or "EXPIRY" in r or "OVERNIGHT" in r:
        return "THETA_EXIT"
    if "1515" in r or "SQUAREOFF" in r:
        return "1515_SQUAREOFF"
    return r


def _simulate_trade(
    exp_df: pd.DataFrame,
    d: date,
    expiry: date,
    entry_m: int,
    side: str,
    strike: float,
    raw_entry: float,
    entry_spot: float,
    lot_size: int,
    stt_rate: float,
    slip_pct: float,
) -> Dict[str, Any]:
    slipped_entry = round(raw_entry * (1.0 + slip_pct), 2)
    buy_chg = calc_charges(slipped_entry, lot_size, "BUY", stt_rate)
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
    exit_m = entry_m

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
                roundtrip_fee_pts_fn=lambda e, h, q: rt_fee_pts(e, h, q, stt_rate),
                eval_time_ist_str=ts_str,
            )
        exit_raw = bar_close
        exit_m = int(m)
        if trig:
            exit_reason = trig
            break

    slipped_exit = round(max(0.05, exit_raw * (1.0 - slip_pct)), 2)
    sell_chg = calc_charges(slipped_exit, lot_size, "SELL", stt_rate)
    gross = round((slipped_exit - slipped_entry) * lot_size, 2)
    charges = round(buy_chg + sell_chg, 2)
    net = round(gross - charges, 2)
    return {
        "date": str(d),
        "entry_m": entry_m,
        "exit_m": exit_m,
        "hold_min": max(0, exit_m - entry_m),
        "dte": max(0, (expiry - d).days),
        "raw_entry": raw_entry,
        "exit_bucket": _bucket_exit(exit_reason),
        "exit_reason": exit_reason,
        "gross_pnl": gross,
        "charges": charges,
        "net_pnl": net,
    }


def _replay(
    df: pd.DataFrame,
    *,
    slip_pct: float,
    use_current_rules: bool,
    use_pcr: bool = True,
    use_risk_cap: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[date, date, int, float]]]:
    equity = INITIAL_CAPITAL_INR
    peak = INITIAL_CAPITAL_INR
    max_dd = 0.0
    trades: List[Dict[str, Any]] = []
    entry_slots: List[Tuple[date, date, int, float]] = []
    blocked_days = 0

    for d in sorted(df["trade_date"].unique()):
        day_df = df[df["trade_date"] == d]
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
        orb_high, orb_low = float(orb_slice.max()), float(orb_slice.min())
        cum_vwap = spot_by_min.expanding().mean()
        oi_pivot = exp_df.groupby(["hhmm", "option_type"], observed=True)["oi"].sum().unstack(fill_value=0.0) if use_pcr else None

        found = None
        blocked_today = False
        for m in sorted(spot_by_min.index):
            if m < (9 * 60 + 30) or m >= (14 * 60 + 35):
                continue
            spot = float(spot_by_min.loc[m])
            vwap = float(cum_vwap.loc[m])
            if use_pcr and oi_pivot is not None:
                ce_oi = float(oi_pivot.loc[m, "CE"]) if (m in oi_pivot.index and "CE" in oi_pivot.columns) else 0.0
                pe_oi = float(oi_pivot.loc[m, "PE"]) if (m in oi_pivot.index and "PE" in oi_pivot.columns) else 0.0
                pcr = (pe_oi / ce_oi) if ce_oi > 0 else 1.0
                side = "CE" if (spot > orb_high and spot >= vwap * 1.0010 and pcr >= 1.05) else (
                    "PE" if (spot < orb_low and spot <= vwap * 0.9990 and pcr <= 0.95) else None
                )
            else:
                side = "CE" if (spot > orb_high and spot >= vwap * 1.0010) else (
                    "PE" if (spot < orb_low and spot <= vwap * 0.9990) else None
                )
            if side is None:
                continue

            atm = round(spot / 50.0) * 50.0
            cand = exp_df[(exp_df["hhmm"] == m) & (exp_df["option_type"] == side) & (exp_df["strike_price"] == atm)]
            if cand.empty:
                continue
            raw_prem = float(cand["ltp"].iloc[0])
            if raw_prem < 45.0:
                continue

            if use_risk_cap:
                slipped_buy = round(raw_prem * (1.0 + slip_pct), 2)
                slipped_sl = round(slipped_buy * (1.0 - SL_PCT) * (1.0 - slip_pct), 2)
                max_loss = ((slipped_buy - slipped_sl) * lot_size) + calc_charges(slipped_buy, lot_size, "BUY", stt_rate) + calc_charges(slipped_sl, lot_size, "SELL", stt_rate)
                budget = min(equity - 120.0, equity * MAX_CAPITAL_PER_TRADE_PCT)
                if (slipped_buy * lot_size) > budget or max_loss > DAILY_RISK_CAP_INR:
                    blocked_today = True
                    continue

            found = (m, side, atm, raw_prem, spot)
            break

        if found is None:
            if blocked_today:
                blocked_days += 1
            continue

        entry_m, side, atm, raw_prem, spot = found
        t = _simulate_trade(exp_df, d, expiry, entry_m, side, atm, raw_prem, spot, lot_size, stt_rate, slip_pct)
        trades.append(t)
        entry_slots.append((d, expiry, entry_m, atm))
        equity = round(equity + t["net_pnl"], 2)
        peak = max(peak, equity)
        max_dd = max(max_dd, round(peak - equity, 2))

    n = len(trades)
    wins = sum(1 for t in trades if t["net_pnl"] > 0)
    sorted_pnls = sorted((t["net_pnl"] for t in trades), reverse=True)
    summary = {
        "trades": n,
        "win_rate_pct": round((wins / n) * 100.0, 1) if n else 0.0,
        "median_hold_min": round(float(np.median([t["hold_min"] for t in trades])), 1) if n else 0.0,
        "gross_pnl": round(sum(t["gross_pnl"] for t in trades), 2),
        "total_charges": round(sum(t["charges"] for t in trades), 2),
        "net_pnl": round(sum(t["net_pnl"] for t in trades), 2),
        "net_pnl_ex_top3": round(sum(sorted_pnls[3:]), 2) if n > 3 else 0.0,
        "max_drawdown": round(max_dd, 2),
        "affordability_blocked_days": blocked_days,
    }
    return summary, trades, entry_slots


def _grp(rows: List[Dict[str, Any]], key: str = "net_pnl") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"trades": 0, "win_rate_pct": 0.0, "gross_pnl": 0.0, "net_pnl": 0.0}
    return {
        "trades": n,
        "win_rate_pct": round((sum(1 for r in rows if r[key] > 0) / n) * 100.0, 1),
        "gross_pnl": round(sum(r["gross_pnl"] for r in rows), 2),
        "net_pnl": round(sum(r["net_pnl"] for r in rows), 2),
    }


def main() -> None:
    csv_path = _download_primary()
    full_df = _stream_load(csv_path)
    all_dates = sorted(full_df["trade_date"].unique())
    split_idx = int(len(all_dates) * (2.0 / 3.0))
    dev_df = full_df[full_df["trade_date"] <= DEV_END_DATE]
    hold_df = full_df[full_df["trade_date"] > DEV_END_DATE]
    print(f"[READY] Dev days={dev_df['trade_date'].nunique()} ({dev_df['trade_date'].min()}..{dev_df['trade_date'].max()}) | Holdout days={hold_df['trade_date'].nunique()} ({hold_df['trade_date'].min()}..{hold_df['trade_date'].max()})", flush=True)

    # PART A: Clean 8-scenario Dev vs Holdout Backtest
    print("\n=== CLEAN 8-SCENARIO BACKTEST (HISTORICAL CLOCK) ===", flush=True)
    bt_results: Dict[str, Any] = {}
    base_dev_trades: List[Dict[str, Any]] = []
    base_dev_slots: List[Tuple[date, date, int, float]] = []
    for sname, sdf in (("dev", dev_df), ("holdout", hold_df)):
        for rname, use_curr in (("historical_rules", False), ("current_lot65_stt015", True)):
            for slip in (0.005, 0.010):
                k = f"{sname}__{rname}__slip{slip*100:.1f}pct"
                res, tr, sl = _replay(sdf, slip_pct=slip, use_current_rules=use_curr)
                bt_results[k] = res
                print(f"[RESULT] {k}: {json.dumps(res)}", flush=True)
                if k == "dev__current_lot65_stt015__slip0.5pct":
                    base_dev_trades = tr
                    base_dev_slots = sl

    # PART B: DEV-ONLY Diagnostic (3 Tables)
    exit_bd = {b: _grp([t for t in base_dev_trades if t["exit_bucket"] == b], "net_pnl") for b in ("STOP_LOSS_HIT", "TRAILING_STOP_HIT", "TARGET_HIT", "THETA_EXIT", "1515_SQUAREOFF")}
    print("\n=== DEV TABLE 1: EXIT BREAKDOWN ===", flush=True)
    print(json.dumps(exit_bd, indent=2), flush=True)

    dte_bd = {
        "DTE_0": _grp([t for t in base_dev_trades if t["dte"] == 0], "gross_pnl"),
        "DTE_1": _grp([t for t in base_dev_trades if t["dte"] == 1], "gross_pnl"),
        "DTE_2": _grp([t for t in base_dev_trades if t["dte"] == 2], "gross_pnl"),
        "DTE_3+": _grp([t for t in base_dev_trades if t["dte"] >= 3], "gross_pnl"),
    }
    prem_bd = {
        "<50": _grp([t for t in base_dev_trades if t["raw_entry"] < 50], "gross_pnl"),
        "50-80": _grp([t for t in base_dev_trades if 50 <= t["raw_entry"] <= 80], "gross_pnl"),
        ">80": _grp([t for t in base_dev_trades if t["raw_entry"] > 80], "gross_pnl"),
    }
    print("\n=== DEV TABLE 2: DTE & PREMIUM BIAS ===", flush=True)
    print(json.dumps({"dte": dte_bd, "premium": prem_bd}, indent=2), flush=True)

    _, orb_trades, _ = _replay(dev_df, slip_pct=0.005, use_current_rules=True, use_pcr=False, use_risk_cap=True)
    _, uncapped_trades, _ = _replay(dev_df, slip_pct=0.005, use_current_rules=True, use_pcr=True, use_risk_cap=False)

    slot_pairs = []
    for d, expiry, m, atm in base_dev_slots:
        exp_df = dev_df[(dev_df["trade_date"] == d) & (dev_df["expiry"] == expiry)]
        spot_med = float(exp_df[exp_df["hhmm"] == m]["underlying_spot_price"].median())
        ce_c = exp_df[(exp_df["hhmm"] == m) & (exp_df["option_type"] == "CE") & (exp_df["strike_price"] == atm)]
        pe_c = exp_df[(exp_df["hhmm"] == m) & (exp_df["option_type"] == "PE") & (exp_df["strike_price"] == atm)]
        ce_t = _simulate_trade(exp_df, d, expiry, m, "CE", atm, float(ce_c["ltp"].iloc[0]), spot_med, 65, 0.0015, 0.005) if not ce_c.empty and float(ce_c["ltp"].iloc[0]) > 0 else None
        pe_t = _simulate_trade(exp_df, d, expiry, m, "PE", atm, float(pe_c["ltp"].iloc[0]), spot_med, 65, 0.0015, 0.005) if not pe_c.empty and float(pe_c["ltp"].iloc[0]) > 0 else None
        slot_pairs.append((ce_t, pe_t))

    sg, sw = [], []
    for seed in range(50):
        rng = random.Random(seed)
        picks = [p for pair in slot_pairs if (p := (pair[0] if rng.random() < 0.5 else pair[1])) is not None]
        if picks:
            sg.append(sum(p["gross_pnl"] for p in picks))
            sw.append((sum(1 for p in picks if p["gross_pnl"] > 0) / len(picks)) * 100.0)

    baselines = {
        "current_vwap_orb_pcr_capped": _grp(base_dev_trades, "gross_pnl"),
        "a_pure_vwap_orb_capped": _grp(orb_trades, "gross_pnl"),
        "b_coin_flip_50_seeds_avg": {
            "trades": len(base_dev_slots),
            "win_rate_pct": round(float(np.mean(sw)), 1) if sw else 0.0,
            "gross_pnl": round(float(np.mean(sg)), 2) if sg else 0.0,
            "gross_pnl_std": round(float(np.std(sg)), 2) if sg else 0.0,
        },
        "c_current_rules_uncapped_1lot": _grp(uncapped_trades, "gross_pnl"),
    }
    print("\n=== DEV TABLE 3: BASELINE COMPARISON (GROSS P&L) ===", flush=True)
    print(json.dumps(baselines, indent=2), flush=True)
    print("\n[DONE] Clean backtest + DEV diagnostic complete.", flush=True)


if __name__ == "__main__":
    main()
