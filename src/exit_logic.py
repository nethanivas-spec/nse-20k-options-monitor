"""
Shared Option Exit Engine for BOTH Paper Trades and Tracked Signals.

Single source of truth for:
  1. 2-tick / spot-corroborated freak-tick spike filter (>6% jump)
  2. Trailing Stop-Loss (+14% locks entry + roundtrip fees + 4%; +24% trails at 88% of peak)
  3. Live Black-Scholes Theta Decay evaluation & guardrail exits
  4. Severe News Halt emergency exit (`NEWS_RISK_EMERGENCY_EXIT`)
  5. Mandatory 15:15 IST square-off (`MANDATORY_1515_NSE_FNO_SQUAREOFF`)

Zero side effects on global state — mutates only the passed `pos` dict and returns
`(trigger_or_None, trail_log_message_or_None, decay_log_message_or_None)`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, Optional, Tuple

from .theta_decay import analyze_option_decay, evaluate_holding_decay_action

SQUAREOFF_HHMM_MINUTES = 15 * 60 + 15  # 15:15 IST


def parse_ist_hhmm_minutes(ts_str: str) -> Optional[int]:
    s = (ts_str or "").replace(" IST", "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.hour * 60 + dt.minute
        except ValueError:
            continue
    return None


def evaluate_position_exit(
    pos: Dict[str, Any],
    *,
    live_premium: float,
    live_spot: float,
    live_iv: Optional[float] = None,
    allow_price_triggers: bool = True,
    severe_news_halt: bool = False,
    roundtrip_fee_pts_fn: Callable[[float, float, int], Tuple[float, float]],
    eval_time_ist_str: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Evaluates exit conditions identically for paper trades and tracked signals.

    `roundtrip_fee_pts_fn(entry_p, confirmed_high, qty)` returns
    `(breakeven_points_per_unit, total_roundtrip_charges)`.

    Returns `(trigger, trail_activated_msg, decay_exit_msg)`.
    """
    if not pos or live_premium <= 0:
        return ("NEWS_RISK_EMERGENCY_EXIT" if (pos and severe_news_halt) else None), None, None

    if not allow_price_triggers:
        pos["last_spot"] = round(live_spot, 2)
        return ("NEWS_RISK_EMERGENCY_EXIT" if severe_news_halt else None), None, None

    prev_spot = float(pos.get("last_spot") or live_spot)
    prev_high = float(pos["highest_premium_seen"])
    pos["last_premium"] = round(live_premium, 2)
    pos["last_spot"] = round(live_spot, 2)

    # Freak-tick filter on `highest_premium_seen`: jumps >6% in a single poll require either
    # 2 consecutive ticks above `prev_high` OR corroborating Spot move (>=0.08% in option's favor)
    if live_premium > prev_high:
        jump_pct = (live_premium - prev_high) / max(1.0, prev_high)
        spot_move_pct = ((live_spot - prev_spot) / max(1.0, prev_spot)) * 100.0
        opt_side = str(pos.get("option_type", "CE")).upper()
        spot_corroborated = (opt_side == "CE" and spot_move_pct >= 0.08) or (
            opt_side == "PE" and spot_move_pct <= -0.08
        )
        two_tick_confirmed = float(pos.get("pending_peak_premium") or 0.0) > prev_high
        if jump_pct <= 0.06 or spot_corroborated or two_tick_confirmed:
            pos["highest_premium_seen"] = round(
                min(live_premium, float(pos.get("pending_peak_premium") or live_premium))
                if two_tick_confirmed and jump_pct > 0.06 and not spot_corroborated
                else live_premium,
                2,
            )
            pos["pending_peak_premium"] = round(live_premium, 2)
        else:
            pos["pending_peak_premium"] = round(live_premium, 2)
    else:
        pos["pending_peak_premium"] = round(live_premium, 2)

    entry_p = float(pos["entry_premium"])
    qty = int(pos["qty"])
    confirmed_high = float(pos["highest_premium_seen"])
    confirmed_gain_pct = ((confirmed_high - entry_p) / max(0.05, entry_p)) * 100.0
    fee_pts, total_rt_charges = roundtrip_fee_pts_fn(entry_p, confirmed_high, qty)

    trail_msg: Optional[str] = None
    # Drive Trailing SL activation strictly from spike-confirmed `highest_premium_seen`
    if confirmed_gain_pct >= 14.0:
        locked_sl = round(max(float(pos["stop_loss_premium"]), entry_p + fee_pts + (0.04 * entry_p)), 2)
        if locked_sl > float(pos["stop_loss_premium"]):
            pos["stop_loss_premium"] = locked_sl
            if not pos.get("trailing_activated"):
                pos["trailing_activated"] = True
                trail_msg = (
                    f"{pos.get('contract_symbol', pos.get('contract', ''))} confirmed peak +{confirmed_gain_pct:.1f}% "
                    f"-> Trailing SL raised to ₹{locked_sl:.2f} "
                    f"(locks BUY+SELL charges ₹{total_rt_charges:.2f} + gain)."
                )
    if confirmed_gain_pct >= 24.0:
        tight_sl = round(max(float(pos["stop_loss_premium"]), confirmed_high * 0.88), 2)
        pos["stop_loss_premium"] = tight_sl

    if live_spot > 0:
        decay_prof = analyze_option_decay(
            spot=live_spot,
            strike=float(pos["strike"]),
            premium=live_premium,
            qty=qty,
            expiry_str=str(pos["expiry"]),
            opt_type=str(pos["option_type"]),
            iv_pct=live_iv or float(pos.get("last_iv") or 15.0),
        )
        pos["last_iv"] = decay_prof.iv_pct

        decay_eval = evaluate_holding_decay_action(
            entry_time_ist_str=str(pos["entry_time_ist"]),
            entry_premium=entry_p,
            current_premium=live_premium,
            entry_spot=float(pos.get("entry_spot") or live_spot),
            current_spot=live_spot,
            decay_profile=decay_prof,
            trailing_activated=bool(pos.get("trailing_activated", False)),
        )
        pos["decay_status"] = decay_eval
    else:
        decay_eval = {"should_exit_for_decay": False, "decay_exit_reason": ""}

    # Priority 1: Hard / Trailing Stop-Loss
    if live_premium <= float(pos["stop_loss_premium"]):
        return ("TRAILING_STOP_HIT" if pos.get("trailing_activated") else "STOP_LOSS_HIT"), trail_msg, None
    # Priority 2: Profit Target
    if live_premium >= float(pos["target_premium"]):
        return "TARGET_HIT", trail_msg, None
    # Priority 3: Severe Market/Circuit-Breaker Emergency News Exit (checked right after SL/Target)
    if severe_news_halt:
        return "NEWS_RISK_EMERGENCY_EXIT", trail_msg, None
    # Priority 4: Holding Theta Decay Guardrail (respects trailing_activated)
    if decay_eval["should_exit_for_decay"]:
        reason_str = str(decay_eval["decay_exit_reason"])
        return reason_str.split(":")[0], trail_msg, reason_str
    # Priority 5: Mandatory 15:15 IST square-off
    if eval_time_ist_str:
        ist_min = parse_ist_hhmm_minutes(eval_time_ist_str)
        if ist_min is not None and ist_min >= SQUAREOFF_HHMM_MINUTES:
            return "MANDATORY_1515_NSE_FNO_SQUAREOFF", trail_msg, None

    return None, trail_msg, None
