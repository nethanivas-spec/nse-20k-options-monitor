"""
Encrypted Signal Log & Hypothetical Outcome Tracker (Read-Only / Zero Trading Side Effects).

Records directional signals into `data/signals/YYYY-MM-DD.enc` using AES-256-GCM
encryption, calling the EXACT SAME shared exit function (`evaluate_position_exit` in
`src/exit_logic.py`) as live paper trades.

Deduplication & Superseding Rules:
  1. Only ONE `OPEN` rejected signal (`taken=False`) per `contract`, regardless of
     rejection reason. Any reason/gate changes on later scans are appended to
     `reason_history` inside that same record (preserving original entry price/time).
  2. Once a rejected signal closes (or if synthetic), a new rejected signal for the
     same `contract` may start only after a 15-minute cooldown (`SETUP_COOLDOWN_MINUTES`).
  3. An actual paper BUY (`taken=True`) ALWAYS gets its own record at its real entry
     price/time. If an `OPEN` rejected signal exists for the same `contract`, it is
     marked `SUPERSEDED_BY_BUY` (`excluded_from_results=True`) so both are NEVER
     counted as separate results.
  4. Synthetic data signals are clearly marked (`is_synthetic=True`,
     `excluded_from_results=True`) and strictly excluded from outcome statistics.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .crypto_publisher import load_encrypted_json, save_encrypted_json
from .exit_logic import evaluate_position_exit, parse_ist_hhmm_minutes, SQUAREOFF_HHMM_MINUTES
from .groww_broker import (
    calculate_nse_option_charges,
    estimate_option_roundtrip_charges,
    now_ist_str,
    today_ist_str,
)

SL_PCT = 0.18
TARGET_PCT = 0.32
SLIPPAGE_PCT = 0.005  # 0.5% per leg
SETUP_COOLDOWN_MINUTES = 15


def _parse_ist_dt(ts_str: str) -> Optional[datetime]:
    s = (ts_str or "").replace(" IST", "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _compute_1lot_result(
    slipped_entry: float,
    raw_exit: float,
    lot_size: int,
) -> Dict[str, float]:
    slipped_exit = round(max(0.05, raw_exit * (1.0 - SLIPPAGE_PCT)), 2)
    qty = max(1, int(lot_size))
    buy_fee = calculate_nse_option_charges(slipped_entry, qty, "BUY").total_charges
    sell_fee = calculate_nse_option_charges(slipped_exit, qty, "SELL").total_charges
    gross_pnl = round((slipped_exit - slipped_entry) * qty, 2)
    total_charges = round(buy_fee + sell_fee, 2)
    net_pnl = round(gross_pnl - total_charges, 2)
    raw_entry_est = round(slipped_entry / (1.0 + SLIPPAGE_PCT), 2)
    slippage_inr = round((max(0.0, slipped_entry - raw_entry_est) + max(0.0, raw_exit - slipped_exit)) * qty, 2)
    return {
        "exit_slipped_price": slipped_exit,
        "gross_pnl_1lot": gross_pnl,
        "charges_1lot": total_charges,
        "net_pnl_1lot": net_pnl,
        "slippage_1lot": slippage_inr,
    }


def _find_matching_ltp(
    chain_strikes: List[Dict[str, Any]],
    strike: float,
    option_type: str,
) -> Optional[float]:
    opt_u = str(option_type).upper()
    prefix = "ce" if opt_u == "CE" else "pe"
    for row in chain_strikes:
        try:
            row_strike = float(row.get("strike"))
        except (TypeError, ValueError):
            continue
        if abs(row_strike - float(strike)) < 0.01:
            ltp = row.get(f"{prefix}_ltp")
            if ltp is not None:
                try:
                    val = float(ltp)
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    return None
    return None


def _rt_fee_pts(entry_p: float, high_p: float, qty: int) -> Tuple[float, float]:
    rt_info = estimate_option_roundtrip_charges(entry_p, high_p, qty)
    return rt_info["breakeven_points_per_unit"], rt_info["total_roundtrip_charges"]


class SignalTracker:
    """Append-only encrypted per-day signal log sharing the exact paper-trade exit engine."""

    def __init__(self, state_dir: str | Path, passcode: Optional[str]) -> None:
        self.state_dir = Path(state_dir)
        self.passcode = passcode

    def _signal_path(self, date_str: str) -> Path:
        return self.state_dir / "signals" / f"{date_str}.enc"

    def load_day(self, date_str: Optional[str] = None) -> Dict[str, Any]:
        d = date_str or today_ist_str()
        path = self._signal_path(d)
        if not self.passcode or not path.exists():
            return {"date": d, "signals": []}
        loaded = load_encrypted_json(path, self.passcode)
        if isinstance(loaded, dict) and isinstance(loaded.get("signals"), list):
            return loaded
        return {"date": d, "signals": []}

    def save_day(self, data: Dict[str, Any], date_str: Optional[str] = None) -> None:
        if not self.passcode:
            return
        d = date_str or str(data.get("date") or today_ist_str())
        path = self._signal_path(d)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_encrypted_json(data, self.passcode, path)

    def has_open_signals(self, date_str: Optional[str] = None, exclude_contract: Optional[str] = None) -> bool:
        if not self.passcode:
            return False
        day_data = self.load_day(date_str)
        for sig in day_data.get("signals", []):
            if sig.get("status") == "OPEN" and not sig.get("excluded_from_results"):
                if exclude_contract and str(sig.get("contract")) == str(exclude_contract):
                    continue
                return True
        return False

    def record_signal(
        self,
        *,
        contract: str,
        expiry: str,
        strike: float,
        option_type: str,
        lot_size: int,
        price: float,
        scores: Dict[str, Any],
        taken: bool,
        gate: str,
        rejection_reason: Optional[str],
        data_source: str,
        quote_time: str,
        is_synthetic: bool,
        spot: float = 0.0,
        iv_pct: float = 15.0,
        already_slipped_entry: bool = False,
        stop_loss_price: Optional[float] = None,
        target_price: Optional[float] = None,
        time_ist: Optional[str] = None,
        date_str: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Records a signal:
        - If `taken=False`: strictly ONE `OPEN` rejected signal per `contract` regardless of reason.
          If an `OPEN` rejected signal already exists for `contract`, appends any changed
          `(gate, reason)` to `reason_history` on that record and returns `None`.
        - If `taken=True`: always creates a new record at the actual paper BUY entry and
          marks any `OPEN` rejected signal for the same `contract` as `SUPERSEDED_BY_BUY`
          (`excluded_from_results=True`) so both are never counted separately.
        """
        if not self.passcode:
            return None
        d = date_str or today_ist_str()
        ts = time_ist or now_ist_str()
        day_data = self.load_day(d)
        signals: List[Dict[str, Any]] = day_data.setdefault("signals", [])

        if not taken:
            # Rule 1: Only ONE open rejected signal per contract, whatever the reason.
            for sig in reversed(signals):
                if str(sig.get("contract")) != str(contract) or sig.get("taken"):
                    continue
                if sig.get("status") == "OPEN" and not sig.get("excluded_from_results"):
                    hist: List[Dict[str, str]] = sig.setdefault("reason_history", [])
                    new_reason = str(rejection_reason or gate)
                    if not hist or hist[-1].get("gate") != str(gate) or hist[-1].get("reason") != new_reason:
                        hist.append({"time_ist": ts, "gate": str(gate), "reason": new_reason})
                        sig["last_seen_ist"] = ts
                        self.save_day(day_data, d)
                    return None
                # Prior rejected signal is closed/excluded -> enforce 15-min cooldown
                curr_dt = _parse_ist_dt(ts)
                prev_dt = _parse_ist_dt(str(sig.get("time_ist") or ""))
                if curr_dt is not None and prev_dt is not None:
                    if (curr_dt - prev_dt).total_seconds() / 60.0 < SETUP_COOLDOWN_MINUTES:
                        return None
                break

        raw_price = round(float(price), 2)
        slipped_entry = raw_price if already_slipped_entry else round(raw_price * (1.0 + SLIPPAGE_PCT), 2)
        sl_price = round(float(stop_loss_price), 2) if stop_loss_price is not None else round(slipped_entry * (1.0 - SL_PCT), 2)
        tg_price = round(float(target_price), 2) if target_price is not None else round(slipped_entry * (1.0 + TARGET_PCT), 2)
        synth = bool(is_synthetic)
        sig_id = f"SIG-{uuid.uuid4().hex[:8].upper()}"

        if taken:
            # Never count both an open rejected signal and the real paper BUY for the same contract
            for sig in signals:
                if (
                    str(sig.get("contract")) == str(contract)
                    and not sig.get("taken")
                    and sig.get("status") == "OPEN"
                ):
                    sig["status"] = "SUPERSEDED"
                    sig["outcome"] = "SUPERSEDED_BY_BUY"
                    sig["excluded_from_results"] = True
                    sig["superseded_by_trade_id"] = sig_id
                    sig["exit_time_ist"] = ts

        reason_hist = [] if taken else [{"time_ist": ts, "gate": str(gate), "reason": str(rejection_reason or gate)}]
        rec: Dict[str, Any] = {
            "id": sig_id,
            "time_ist": ts,
            "entry_time_ist": ts,
            "contract": str(contract),
            "contract_symbol": str(contract),
            "expiry": str(expiry),
            "strike": float(strike),
            "option_type": str(option_type).upper(),
            "lot_size": int(lot_size),
            "qty": int(lot_size),
            "price": raw_price,
            "entry_premium": slipped_entry,
            "slipped_entry_price": slipped_entry,
            "entry_spot": round(float(spot), 2),
            "last_spot": round(float(spot), 2),
            "entry_iv": round(float(iv_pct), 2),
            "last_iv": round(float(iv_pct), 2),
            "initial_stop_loss_price": sl_price,
            "stop_loss_price": sl_price,
            "stop_loss_premium": sl_price,
            "target_price": tg_price,
            "target_premium": tg_price,
            "highest_price_seen": slipped_entry,
            "highest_premium_seen": slipped_entry,
            "pending_peak_price": slipped_entry,
            "pending_peak_premium": slipped_entry,
            "last_premium": slipped_entry,
            "trailing_activated": False,
            "decay_status": {},
            "scores": dict(scores or {}),
            "taken": bool(taken),
            "gate": str(gate),
            "rejection_reason": None if taken else str(rejection_reason or gate),
            "reason_history": reason_hist,
            "data_source": str(data_source),
            "quote_time": str(quote_time or ""),
            "is_synthetic": synth,
            "excluded_from_results": synth,
            "superseded_by_trade_id": None,
            "status": "EXCLUDED_SYNTHETIC" if synth else "OPEN",
            "outcome": "EXCLUDED_SYNTHETIC" if synth else "OPEN",
            "last_price": raw_price,
            "last_seen_ist": ts,
            "exit_time_ist": None,
            "exit_raw_price": None,
            "exit_slipped_price": None,
            "gross_pnl_1lot": None,
            "charges_1lot": None,
            "net_pnl_1lot": None,
            "slippage_1lot": None,
        }

        signals.append(rec)
        self.save_day(day_data, d)
        return rec

    def update_open_signals(
        self,
        chain_strikes: List[Dict[str, Any]],
        *,
        is_synthetic: bool,
        live_spot: Optional[float] = None,
        live_iv: Optional[float] = None,
        severe_news_halt: bool = False,
        time_ist: Optional[str] = None,
        is_eod: bool = False,
        date_str: Optional[str] = None,
    ) -> int:
        """
        Updates open tracked signals using the EXACT SAME shared `evaluate_position_exit`
        function as paper trades (spike filter, trailing SL, theta decay exit, news halt exit,
        and mandatory 15:15 IST square-off).
        """
        ts = time_ist or now_ist_str()
        ist_min = parse_ist_hhmm_minutes(ts)
        force_squareoff = bool(is_eod) or (ist_min is not None and ist_min >= SQUAREOFF_HHMM_MINUTES)
        if not self.passcode or (is_synthetic and not force_squareoff and not severe_news_halt):
            return 0
        d = date_str or today_ist_str()
        day_data = self.load_day(d)
        signals = day_data.get("signals", [])
        if not signals:
            return 0

        updated = 0
        for sig in signals:
            if sig.get("status") != "OPEN" or sig.get("excluded_from_results"):
                continue

            live_ltp = None
            if not is_synthetic and chain_strikes:
                live_ltp = _find_matching_ltp(
                    chain_strikes=chain_strikes,
                    strike=float(sig["strike"]),
                    option_type=str(sig["option_type"]),
                )

            spot_for_eval = float(live_spot if live_spot is not None else (sig.get("last_spot") or sig.get("entry_spot") or 0.0))
            if live_ltp is not None:
                sig["last_price"] = round(live_ltp, 2)
                sig["last_seen_ist"] = ts
                # Keep mirrored paper-trade keys in sync before calling shared exit engine
                sig["entry_premium"] = float(sig["slipped_entry_price"])
                sig["stop_loss_premium"] = float(sig["stop_loss_price"])
                sig["target_premium"] = float(sig["target_price"])
                sig["highest_premium_seen"] = float(sig.get("highest_price_seen") or sig["slipped_entry_price"])
                sig["pending_peak_premium"] = float(sig.get("pending_peak_price") or sig["slipped_entry_price"])

                trigger, _, _ = evaluate_position_exit(
                    sig,
                    live_premium=live_ltp,
                    live_spot=spot_for_eval,
                    live_iv=live_iv,
                    allow_price_triggers=not is_synthetic,
                    severe_news_halt=severe_news_halt,
                    roundtrip_fee_pts_fn=_rt_fee_pts,
                    eval_time_ist_str=ts,
                )

                # Mirror updated exit state back to signal field names
                sig["stop_loss_price"] = float(sig["stop_loss_premium"])
                sig["highest_price_seen"] = float(sig["highest_premium_seen"])
                sig["pending_peak_price"] = float(sig["pending_peak_premium"])
                updated += 1

                if trigger:
                    calc = _compute_1lot_result(
                        slipped_entry=float(sig["slipped_entry_price"]),
                        raw_exit=live_ltp,
                        lot_size=int(sig["lot_size"]),
                    )
                    sig.update(
                        {
                            "status": "CLOSED",
                            "outcome": trigger,
                            "exit_time_ist": ts,
                            "exit_raw_price": round(live_ltp, 2),
                            **calc,
                        }
                    )
                    continue
            elif severe_news_halt:
                settle_px = float(sig.get("last_price") or sig["price"])
                calc = _compute_1lot_result(
                    slipped_entry=float(sig["slipped_entry_price"]),
                    raw_exit=settle_px,
                    lot_size=int(sig["lot_size"]),
                )
                sig.update(
                    {
                        "status": "CLOSED",
                        "outcome": "NEWS_RISK_EMERGENCY_EXIT",
                        "exit_time_ist": ts,
                        "exit_raw_price": round(settle_px, 2),
                        **calc,
                    }
                )
                updated += 1
                continue

            if force_squareoff and sig.get("status") == "OPEN":
                settle_px = float(sig.get("last_price") or sig["price"])
                calc = _compute_1lot_result(
                    slipped_entry=float(sig["slipped_entry_price"]),
                    raw_exit=settle_px,
                    lot_size=int(sig["lot_size"]),
                )
                sig.update(
                    {
                        "status": "CLOSED",
                        "outcome": "MANDATORY_1515_NSE_FNO_SQUAREOFF",
                        "exit_time_ist": ts,
                        "exit_raw_price": round(settle_px, 2),
                        **calc,
                    }
                )
                updated += 1

        if updated > 0:
            self.save_day(day_data, d)
        return updated


def summarize_signals(signals: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates signal log outcomes while strictly excluding synthetic and superseded signals."""
    total = len(signals)
    synthetic_excluded = sum(1 for s in signals if s.get("is_synthetic"))
    superseded_excluded = sum(
        1 for s in signals if s.get("superseded_by_trade_id") or s.get("status") == "SUPERSEDED"
    )
    clean = [
        s for s in signals
        if not (s.get("is_synthetic") or s.get("excluded_from_results") or s.get("superseded_by_trade_id") or s.get("status") == "SUPERSEDED")
    ]

    outcomes: Dict[str, int] = {}
    clean_net_pnl = 0.0
    wins = 0
    losses = 0
    taken_count = 0
    rejected_count = 0
    rejection_reasons: Dict[str, int] = {}

    for s in clean:
        if s.get("taken"):
            taken_count += 1
        else:
            rejected_count += 1
            reason_key = str(s.get("gate") or s.get("rejection_reason") or "UNKNOWN")
            rejection_reasons[reason_key] = rejection_reasons.get(reason_key, 0) + 1

        out = str(s.get("outcome") or "OPEN")
        outcomes[out] = outcomes.get(out, 0) + 1
        pnl = s.get("net_pnl_1lot")
        if pnl is not None:
            pnl_f = float(pnl)
            clean_net_pnl += pnl_f
            if pnl_f > 0:
                wins += 1
            else:
                losses += 1

    return {
        "total_signals": total,
        "taken_count": taken_count,
        "rejected_count": rejected_count,
        "synthetic_excluded_count": synthetic_excluded,
        "superseded_excluded_count": superseded_excluded,
        "clean_signal_count": len(clean),
        "clean_outcomes": outcomes,
        "clean_wins": wins,
        "clean_losses": losses,
        "clean_net_pnl_1lot": round(clean_net_pnl, 2),
        "rejection_reasons": rejection_reasons,
    }
