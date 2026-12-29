"""
Encrypted Signal Log & Hypothetical Outcome Tracker (Read-Only / Zero Trading Side Effects).

Records EVERY directional signal (taken OR rejected) into `data/signals/YYYY-MM-DD.enc`
using AES-256-GCM encryption, then tracks each contract's live price until market close
using the EXACT same Stop-Loss (18%), Target (32%), Slippage (0.5%/leg), and Groww F&O
charges as the paper broker.

Synthetic data signals are clearly marked (`is_synthetic=True`, `excluded_from_results=True`)
and strictly excluded from outcome statistics.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .crypto_publisher import load_encrypted_json, save_encrypted_json
from .groww_broker import calculate_nse_option_charges, now_ist_str, today_ist_str

SL_PCT = 0.18
TARGET_PCT = 0.32
SLIPPAGE_PCT = 0.005  # 0.5% per leg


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
    """Append-only encrypted per-day signal log with live hypothetical SL/Target tracking."""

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
        """Records a single taken or rejected signal into encrypted `data/signals/YYYY-MM-DD.enc`."""
        if not self.passcode:
            return None
        d = date_str or today_ist_str()
        ts = time_ist or now_ist_str()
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
            "stop_loss_price": sl_price,
            "target_price": tg_price,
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

        day_data = self.load_day(d)
        day_data["signals"].append(rec)
        self.save_day(day_data, d)
        return rec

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
        Updates open tracked signals using live option-chain quotes.
        Synthetic chains are ignored so clean signal results are never polluted.
        Returns the number of signals updated.
        """
        if not self.passcode or (is_synthetic and not is_eod):
            return 0
        d = date_str or today_ist_str()
        day_data = self.load_day(d)
        signals = day_data.get("signals", [])
        if not signals:
            return 0

        ts = time_ist or now_ist_str()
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
                updated += 1

                if live_ltp <= float(sig["stop_loss_price"]):
                    calc = _compute_1lot_result(
                        slipped_entry=float(sig["slipped_entry_price"]),
                        raw_exit=live_ltp,
                        lot_size=int(sig["lot_size"]),
                    )
                    sig.update(
                        {
                            "status": "CLOSED",
                            "outcome": "STOP_LOSS_HIT",
                            "exit_time_ist": ts,
                            "exit_raw_price": round(live_ltp, 2),
                            **calc,
                        }
                    )
                    continue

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

            if is_eod and sig.get("status") == "OPEN":
                settle_px = float(sig.get("last_price") or sig["price"])
                calc = _compute_1lot_result(
                    slipped_entry=float(sig["slipped_entry_price"]),
                    raw_exit=settle_px,
                    lot_size=int(sig["lot_size"]),
                )
                sig.update(
                    {
                        "status": "CLOSED",
                        "outcome": "EOD_CLOSE",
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
