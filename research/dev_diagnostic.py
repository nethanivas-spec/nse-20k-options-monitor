"""
DEV-ONLY Diagnostic (2024-09-23 .. 2025-09-22) — Locked Holdout NEVER loaded or inspected.

Answers 3 diagnostic questions with ZERO parameter tuning:
  1. Exit breakdown (dev__curr_lot65_stt015__0.5%)
  2. DTE (0, 1, 2, 3+) & entry premium bucket (<50, 50-80, >80) bias
  3. Baseline comparison (Gross P&L before charges, 0.5% slip, Dev only):
       - Current rules (VWAP + ORB + PCR, ₹1,150 cap)
       - (a) Pure VWAP + ORB (no PCR filter, ₹1,150 cap)
       - (b) Random CE/PE coin-flip at exact same timestamps (avg of 50 seeds)
       - (c) Current rules WITHOUT ₹1,150 affordability cap (1 lot ATM any price)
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

DEV_END_DATE = date(2025, 9, 22)
INITIAL_CAPITAL_INR = 20000.0
DAILY_RISK_CAP_INR = 1150.0
MAX_CAPITAL_PER_TRADE_PCT = 0.78
SL_PCT = 0.18
TARGET_PCT = 0.32
SLIP = 0.005
LOT_SIZE = 65
STT_RATE = 0.0015
PRIMARY_COLS = ["strike_price", "option_type", "expiry", "timestamp", "ltp", "oi", "underlying_spot_price"]


def calc_charges(premium: float, qty: int, side: str) -> float:
    turnover = round(premium * qty, 4)
    if turnover <= 0 or qty <= 0:
        return 0.0
    side_u = side.upper()
    brokerage = 20.0
    stt = (STT_RATE * turnover) if side_u == "SELL" else 0.0
    nse_txn = 0.0003503 * turnover
    sebi_ipft = 0.000002 * turnover
    stamp = (0.00003 * turnover) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + nse_txn + sebi_ipft)
    return round(brokerage + stt + nse_txn + sebi_ipft + stamp + gst, 2)


def rt_fee_pts(entry_p: float, high_p: float, qty: int) -> Tuple[float, float]:
    tot = round(calc_charges(entry_p, qty, "BUY") + calc_charges(high_p, qty, "SELL"), 2)
    return round(tot / max(1, qty), 2), tot


def _download_primary() -> Path:
    import kagglehub
    slug = "pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26"
    p = Path(kagglehub.dataset_download(slug))
    return sorted(p.rglob("*.csv"))[0]


def _load_dev_only(csv_path: Path) -> pd.DataFrame:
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
        ts = pd.to_datetime(chunk["timestamp"], errors="coerce")
        td = ts.dt.date
        # Strictly DEV ONLY — Locked Holdout rows (> 2025-09-22) are dropped immediately
        mask_dev = ts.notna() & (td <= DEV_END_DATE) & (chunk["ltp"] > 0) & chunk["underlying_spot_price"].notna()
        c = chunk.loc[mask_dev].copy()
        if c.empty:
            continue
        c = c[(c["strike_price"] - c["underlying_spot_price"]).abs() <= 400.0].copy()
        if c.empty:
            continue
        exp = pd.to_datetime(c["expiry"], errors="coerce").dt.date
        opt = c["option_type"].astype(str).str.upper().str.strip()
        ok = exp.notna() & opt.isin(["CE", "PE"])
        c = c.loc[ok].copy()
        c["trade_date"] = td.loc[c.index]
        c["hhmm"] = (ts.loc[c.index].dt.hour * 60 + ts.loc[c.index].dt.minute).astype("int16")
        c["expiry"] = exp.loc[ok]
        c["option_type"] = opt.loc[ok].astype("category")
        c = c.drop(columns=["timestamp"])
        chunks.append(c)
        if i % 8 == 0:
            print(f"[STREAM-DEV] chunk {i+1}: raw={raw:,} kept_dev_near_atm={sum(len(x) for x in chunks):,}", flush=True)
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


def _simulate_single_trade(
    exp_df: pd.DataFrame,
    d: date,
    expiry: date,
    entry_m: int,
    side: str,
    strike: float,
    raw_entry: float,
    entry_spot: float,
) -> Dict[str, Any]:
    slipped_entry = round(raw_entry * (1.0 + SLIP), 2)
    buy_chg = calc_charges(slipped_entry, LOT_SIZE, "BUY")
    pos = {
        "contract_symbol": f"NIFTY {expiry} {int(strike)} {side}",
        "expiry": expiry.strftime("%d-%b-%Y"),
        "strike": float(strike),
        "option_type": side,
        "qty": LOT_SIZE,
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
                roundtrip_fee_pts_fn=rt_fee_pts,
                eval_time_ist_str=ts_str,
            )
        exit_raw = bar_close
        if trig:
            exit_reason = trig
            break
    slipped_exit = round(max(0.05, exit_raw * (1.0 - SLIP)), 2)
    sell_chg = calc_charges(slipped_exit, LOT_SIZE, "SELL")
    gross = round((slipped_exit - slipped_entry) * LOT_SIZE, 2)
    charges = round(buy_chg + sell_chg, 2)
    net = round(gross - charges, 2)
    dte = max(0, (expiry - d).days)
    return {
        "date": str(d),
        "entry_m": entry_m,
        "side": side,
        "strike": float(strike),
        "dte": dte,
        "raw_entry": raw_entry,
        "exit_bucket": _bucket_exit(exit_reason),
        "gross_pnl": gross,
        "charges": charges,
        "net_pnl": net,
    }


def _run_rule_set(
    df: pd.DataFrame,
    *,
    use_pcr: bool,
    use_risk_cap: bool,
) -> Tuple[List[Dict[str, Any]], List[Tuple[date, date, int, float]]]:
    trades: List[Dict[str, Any]] = []
    entry_slots: List[Tuple[date, date, int, float]] = []
    equity = INITIAL_CAPITAL_INR

    for d in sorted(df["trade_date"].unique()):
        day_df = df[df["trade_date"] == d]
        valid_exps = sorted(e for e in day_df["expiry"].unique() if e >= d)
        if not valid_exps:
            continue
        expiry = valid_exps[0]
        exp_df = day_df[day_df["expiry"] == expiry]
        spot_by_min = exp_df.groupby("hhmm")["underlying_spot_price"].median().dropna()
        if len(spot_by_min) < 30:
            continue
        orb_slice = spot_by_min[(spot_by_min.index >= 9 * 60 + 15) & (spot_by_min.index < 9 * 60 + 30)]
        if orb_slice.empty:
            continue
        orb_high, orb_low = float(orb_slice.max()), float(orb_slice.min())
        cum_vwap = spot_by_min.expanding().mean()
        oi_pivot = exp_df.groupby(["hhmm", "option_type"], observed=True)["oi"].sum().unstack(fill_value=0.0) if use_pcr else None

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
                slipped_buy = round(raw_prem * (1.0 + SLIP), 2)
                slipped_sl = round(slipped_buy * (1.0 - SL_PCT) * (1.0 - SLIP), 2)
                max_loss = ((slipped_buy - slipped_sl) * LOT_SIZE) + calc_charges(slipped_buy, LOT_SIZE, "BUY") + calc_charges(slipped_sl, LOT_SIZE, "SELL")
                budget = min(equity - 120.0, equity * MAX_CAPITAL_PER_TRADE_PCT)
                if (slipped_buy * LOT_SIZE) > budget or max_loss > DAILY_RISK_CAP_INR:
                    continue

            t = _simulate_single_trade(exp_df, d, expiry, m, side, atm, raw_prem, spot)
            trades.append(t)
            entry_slots.append((d, expiry, m, atm))
            equity = round(equity + t["net_pnl"], 2)
            break

    return trades, entry_slots


def _summarize_group(rows: List[Dict[str, Any]], pnl_key: str = "net_pnl") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"trades": 0, "win_rate_pct": 0.0, "gross_pnl": 0.0, "net_pnl": 0.0}
    wins = sum(1 for r in rows if r[pnl_key] > 0)
    return {
        "trades": n,
        "win_rate_pct": round((wins / n) * 100.0, 1),
        "gross_pnl": round(sum(r["gross_pnl"] for r in rows), 2),
        "net_pnl": round(sum(r["net_pnl"] for r in rows), 2),
    }


def main() -> None:
    csv_path = _download_primary()
    df = _load_dev_only(csv_path)
    print(f"[DEV-READY] rows={len(df):,} | days={df['trade_date'].nunique()} | max_date={df['trade_date'].max()}", flush=True)

    # 1. Current rules (dev__curr_lot65_stt015__0.5%)
    base_trades, entry_slots = _run_rule_set(df, use_pcr=True, use_risk_cap=True)

    exit_breakdown: Dict[str, Any] = {}
    for b in ("STOP_LOSS_HIT", "TRAILING_STOP_HIT", "TARGET_HIT", "THETA_EXIT", "1515_SQUAREOFF"):
        exit_breakdown[b] = _summarize_group([t for t in base_trades if t["exit_bucket"] == b], pnl_key="net_pnl")
    print("\n=== TABLE 1: EXIT BREAKDOWN ===", flush=True)
    print(json.dumps(exit_breakdown, indent=2), flush=True)

    # 2. DTE & Premium Bucket Bias (Gross P&L)
    dte_breakdown = {
        "DTE_0": _summarize_group([t for t in base_trades if t["dte"] == 0], pnl_key="gross_pnl"),
        "DTE_1": _summarize_group([t for t in base_trades if t["dte"] == 1], pnl_key="gross_pnl"),
        "DTE_2": _summarize_group([t for t in base_trades if t["dte"] == 2], pnl_key="gross_pnl"),
        "DTE_3+": _summarize_group([t for t in base_trades if t["dte"] >= 3], pnl_key="gross_pnl"),
    }
    prem_breakdown = {
        "<50": _summarize_group([t for t in base_trades if t["raw_entry"] < 50], pnl_key="gross_pnl"),
        "50-80": _summarize_group([t for t in base_trades if 50 <= t["raw_entry"] <= 80], pnl_key="gross_pnl"),
        ">80": _summarize_group([t for t in base_trades if t["raw_entry"] > 80], pnl_key="gross_pnl"),
    }
    print("\n=== TABLE 2: DTE & PREMIUM BIAS ===", flush=True)
    print(json.dumps({"dte": dte_breakdown, "premium": prem_breakdown}, indent=2), flush=True)

    # 3. Baseline comparison (Gross P&L before charges)
    pure_orb_trades, _ = _run_rule_set(df, use_pcr=False, use_risk_cap=True)
    uncapped_trades, _ = _run_rule_set(df, use_pcr=True, use_risk_cap=False)

    # (b) Random CE/PE coin-flip at exact same timestamps (50 seeds)
    # Precompute CE & PE outcomes for every slot in entry_slots
    slot_outcomes: List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = []
    for d, expiry, m, atm in entry_slots:
        exp_df = df[(df["trade_date"] == d) & (df["expiry"] == expiry)]
        spot_med = float(exp_df[exp_df["hhmm"] == m]["underlying_spot_price"].median())
        ce_c = exp_df[(exp_df["hhmm"] == m) & (exp_df["option_type"] == "CE") & (exp_df["strike_price"] == atm)]
        pe_c = exp_df[(exp_df["hhmm"] == m) & (exp_df["option_type"] == "PE") & (exp_df["strike_price"] == atm)]
        ce_t = _simulate_single_trade(exp_df, d, expiry, m, "CE", atm, float(ce_c["ltp"].iloc[0]), spot_med) if not ce_c.empty and float(ce_c["ltp"].iloc[0]) > 0 else None
        pe_t = _simulate_single_trade(exp_df, d, expiry, m, "PE", atm, float(pe_c["ltp"].iloc[0]), spot_med) if not pe_c.empty and float(pe_c["ltp"].iloc[0]) > 0 else None
        slot_outcomes.append((ce_t, pe_t))

    seed_gross = []
    seed_wr = []
    for seed in range(50):
        rng = random.Random(seed)
        picks = []
        for ce_t, pe_t in slot_outcomes:
            pick = ce_t if (rng.random() < 0.5) else pe_t
            if pick is not None:
                picks.append(pick)
        if picks:
            seed_gross.append(sum(p["gross_pnl"] for p in picks))
            seed_wr.append((sum(1 for p in picks if p["gross_pnl"] > 0) / len(picks)) * 100.0)

    baseline = {
        "current_vwap_orb_pcr_capped": _summarize_group(base_trades, pnl_key="gross_pnl"),
        "a_pure_vwap_orb_capped": _summarize_group(pure_orb_trades, pnl_key="gross_pnl"),
        "b_coin_flip_50_seeds_avg": {
            "trades": len(entry_slots),
            "win_rate_pct": round(float(np.mean(seed_wr)), 1) if seed_wr else 0.0,
            "gross_pnl": round(float(np.mean(seed_gross)), 2) if seed_gross else 0.0,
            "gross_pnl_std": round(float(np.std(seed_gross)), 2) if seed_gross else 0.0,
        },
        "c_current_rules_uncapped_1lot": _summarize_group(uncapped_trades, pnl_key="gross_pnl"),
    }
    print("\n=== TABLE 3: BASELINE COMPARISON (GROSS P&L) ===", flush=True)
    print(json.dumps(baseline, indent=2), flush=True)
    print("\n[DONE] DEV diagnostic complete.", flush=True)


if __name__ == "__main__":
    main()
