"""
Encrypted Signal Log & Hypothetical Outcome Tracker (Read-Only / Zero Trading Side Effects).

Records directional signals (taken OR rejected) into `data/signals/YYYY-MM-DD.enc`
using AES-256-GCM encryption, then tracks each contract's live price until close
using the EXACT same paper-trade exit rules:
  - Initial SL: 18% below slipped entry (`raw * 1.005 * 0.82`)
  - Target: 32% above slipped entry (`raw * 1.005 * 1.32`)
  - Trailing SL (with 2-tick freak-spike guard when jump > 6%):
      * +14% confirmed peak -> locks `entry + roundtrip_fee_pts + 4%`
      * +24% confirmed peak -> trails at `88%` of confirmed peak
  - Mandatory square-off at 15:15 IST (`MANDATORY_1515_NSE_FNO_SQUAREOFF`)
  - Slippage: 0.5% per leg + exact Groww NSE F&O charges (1 lot)

Deduplication rule ("one record per contract per setup"):
  - While a signal for `contract` is still `OPEN`, no duplicate record is created.
  - Once closed (or if synthetic), a new signal for the same `(contract, gate)` may
    start only after a 15-minute cooldown (`SETUP_COOLDOWN_MINUTES = 15`) from the
    prior signal's `time_ist`, OR immediately if the `gate` changed (a new setup).

Synthetic data signals are clearly marked (`is_synthetic=True`, `excluded_from_results=True`)
and strictly excluded from outcome statistics.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .crypto_publisher import load_encrypted_json, save_encrypted_json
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
SQUAREOFF_HHMM_MINUTES = 15 * 60 + 15  # 15:15 IST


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


def _is_at_or_after_1515(ts_str: str) -> bool:
    dt = _parse_ist_dt(ts_str)
    if dt is None:
        return False
    return (dt.hour * 60 + dt.minute) >= SQUAREOFF_HHMM_MINUTES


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


class SignalTracker:
    """Append-only encrypted per-day signal log with paper-identical exit tracking."""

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

    def _should_skip_duplicate(
        self,
        existing_signals: List[Dict[str, Any]],
        contract: str,
        gate: str,
        ts_str: str,
    ) -> bool:
        """
        One record per contract per setup:
        - Skip if an OPEN signal already exists for `contract` (with the same `gate`, or unless
          the new signal is an `EXECUTED_BUY` upgrade? Keeping it strict: skip duplicate if same
          `contract` is already OPEN with same `gate`, or if same `(contract, gate)` started < 15m ago).
        - A new signal for the same `(contract, gate)` may start once the prior signal is closed
          AND at least `SETUP_COOLDOWN_MINUTES` (15m) have passed.
        """
        curr_dt = _parse_ist_dt(ts_str)
        for sig in reversed(existing_signals):
            if str(sig.get("contract")) != str(contract):
                continue
            if str(sig.get("gate")) != str(gate):
                continue
            if sig.get("status") == "OPEN":
                return True
            prev_dt = _parse_ist_dt(str(sig.get("time_ist") or ""))
            if curr_dt is not None and prev_dt is not None:
                elapsed_min = (curr_dt - prev_dt).total_seconds() / 60.0
                if elapsed_min < SETUP_COOLDOWN_MINUTES:
                    return True
            return False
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
        time_ist: Optional[str] = None,
        date_str: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Records one signal per contract per setup into encrypted `data/signals/YYYY-MM-DD.enc`."""
        if not self.passcode:
            return None
        d = date_str or today_ist_str()
        ts = time_ist or now_ist_str()

        day_data = self.load_day(d)
        if self._should_skip_duplicate(day_data.get("signals", []), contract, gate, ts):
            return None

        raw_price = round(float(price), 2)
        slipped_entry = round(raw_price * (1.0 + SLIPPAGE_PCT), 2)
        sl_price = round(slipped_entry * (1.0 - SL_PCT), 2)
        tg_price = round(slipped_entry * (1.0 + TARGET_PCT), 2)
        synth = bool(is_synthetic)

        rec: Dict[str, Any] = {
            "id": f"SIG-{uuid.uuid4().hex[:8].upper()}",
            "time_ist": ts,
            "contract": str(contract),
            "expiry": str(expiry),
            "strike": float(strike),
            "option_type": str(option_type).upper(),
            "lot_size": int(lot_size),
            "price": raw_price,
            "slipped_entry_price": slipped_entry,
            "initial_stop_loss_price": sl_price,
            "stop_loss_price": sl_price,
            "target_price": tg_price,
            "highest_price_seen": slipped_entry,
            "pending_peak_price": slipped_entry,
            "trailing_activated": False,
            "scores": dict(scores or {}),
            "taken": bool(taken),
            "gate": str(gate),
            "rejection_reason": None if taken else str(rejection_reason or gate),
            "data_source": str(data_source),
            "quote_time": str(quote_time or ""),
            "is_synthetic": synth,
            "excluded_from_results": synth,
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

        day_data["signals"].append(rec)
        self.save_day(day_data, d)
        return rec

    def _update_trailing_sl(self, sig: Dict[str, Any], live_ltp: float) -> None:
        """Applies the same 2-tick freak-spike filter & +14%/+24% trailing SL as paper trades."""
        prev_high = float(sig.get("highest_price_seen") or sig["slipped_entry_price"])
        pending_high = float(sig.get("pending_peak_price") or prev_high)

        if live_ltp > prev_high:
            jump_pct = (live_ltp - prev_high) / max(1.0, prev_high)
            two_tick_confirmed = pending_high > prev_high
            if jump_pct <= 0.06 or two_tick_confirmed:
                new_high = min(live_ltp, pending_high) if (two_tick_confirmed and jump_pct > 0.06) else live_ltp
                sig["highest_price_seen"] = round(new_high, 2)
                sig["pending_peak_price"] = round(live_ltp, 2)
            else:
                sig["pending_peak_price"] = round(live_ltp, 2)
        else:
            sig["pending_peak_price"] = round(live_ltp, 2)

        entry_p = float(sig["slipped_entry_price"])
        qty = int(sig["lot_size"])
        confirmed_high = float(sig["highest_price_seen"])
        confirmed_gain_pct = ((confirmed_high - entry_p) / max(0.05, entry_p)) * 100.0
        rt_info = estimate_option_roundtrip_charges(entry_p, confirmed_high, qty)
        fee_pts = rt_info["breakeven_points_per_unit"]

        if confirmed_gain_pct >= 14.0:
            locked_sl = round(max(float(sig["stop_loss_price"]), entry_p + fee_pts + (0.04 * entry_p)), 2)
            if locked_sl > float(sig["stop_loss_price"]):
                sig["stop_loss_price"] = locked_sl
                sig["trailing_activated"] = True
        if confirmed_gain_pct >= 24.0:
            tight_sl = round(max(float(sig["stop_loss_price"]), confirmed_high * 0.88), 2)
            sig["stop_loss_price"] = tight_sl

    def update_open_signals(
        self,
        chain_strikes: List[Dict[str, Any]],
        *,
        is_synthetic: bool,
        time_ist: Optional[str] = None,
        is_eod: bool = False,
        date_str: Optional[str] = None,
    ) -> int:
        """
        Updates open tracked signals using live option-chain quotes and paper-trade exit rules:
          1. Hard / Trailing Stop-Loss (`TRAILING_STOP_HIT` / `STOP_LOSS_HIT`)
          2. Profit Target (`TARGET_HIT`)
          3. Mandatory 15:15 IST square-off (`MANDATORY_1515_NSE_FNO_SQUAREOFF`)
        Synthetic chains are ignored so clean signal results are never polluted.
        """
        ts = time_ist or now_ist_str()
        force_squareoff = bool(is_eod) or _is_at_or_after_1515(ts)
        if not self.passcode or (is_synthetic and not force_squareoff):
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

            if live_ltp is not None:
                sig["last_price"] = round(live_ltp, 2)
                sig["last_seen_ist"] = ts
                self._update_trailing_sl(sig, live_ltp)
                updated += 1

                # Priority 1: Hard / Trailing Stop-Loss
                if live_ltp <= float(sig["stop_loss_price"]):
                    calc = _compute_1lot_result(
                        slipped_entry=float(sig["slipped_entry_price"]),
                        raw_exit=live_ltp,
                        lot_size=int(sig["lot_size"]),
                    )
                    sig.update(
                        {
                            "status": "CLOSED",
                            "outcome": "TRAILING_STOP_HIT" if sig.get("trailing_activated") else "STOP_LOSS_HIT",
                            "exit_time_ist": ts,
                            "exit_raw_price": round(live_ltp, 2),
                            **calc,
                        }
                    )
                    continue

                # Priority 2: Profit Target
                if live_ltp >= float(sig["target_price"]):
                    calc = _compute_1lot_result(
                        slipped_entry=float(sig["slipped_entry_price"]),
                        raw_exit=live_ltp,
                        lot_size=int(sig["lot_size"]),
                    )
                    sig.update(
                        {
                            "status": "CLOSED",
                            "outcome": "TARGET_HIT",
                            "exit_time_ist": ts,
                            "exit_raw_price": round(live_ltp, 2),
                            **calc,
                        }
                    )
                    continue

            # Priority 3: Mandatory 15:15 IST square-off (same as paper trades)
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
    """Aggregates signal log outcomes while strictly excluding synthetic signals."""
    total = len(signals)
    synthetic_excluded = sum(1 for s in signals if s.get("is_synthetic") or s.get("excluded_from_results"))
    clean = [s for s in signals if not (s.get("is_synthetic") or s.get("excluded_from_results"))]

    outcomes: Dict[str, int] = {}
    clean_net_pnl = 0.0
    wins = 0
    losses = 0
    taken_count = 0
    rejected_count = 0
    rejection_reasons: Dict[str, int] = {}

    for s in signals:
        if s.get("taken"):
            taken_count += 1
        else:
            rejected_count += 1
            reason_key = str(s.get("gate") or s.get("rejection_reason") or "UNKNOWN")
            rejection_reasons[reason_key] = rejection_reasons.get(reason_key, 0) + 1

    for s in clean:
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
        "clean_signal_count": len(clean),
        "clean_outcomes": outcomes,
        "clean_wins": wins,
        "clean_losses": losses,
        "clean_net_pnl_1lot": round(clean_net_pnl, 2),
        "rejection_reasons": rejection_reasons,
    }
