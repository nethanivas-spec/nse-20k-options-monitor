"""Fast local pre-flight test verifying historical clock isolation in research/."""

from __future__ import annotations

from datetime import date
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.groww_broker as gb
import src.theta_decay as td
from src.exit_logic import evaluate_position_exit
from research.sim_clock import IST, frozen_historical_clock, make_ist_dt


def _rt_fee(entry_p: float, high_p: float, qty: int):
    return 0.90, 58.50


def _make_pos(d: date, exp_str: str, entry_m: int, entry_p: float = 100.0):
    return {
        "contract_symbol": f"NIFTY {exp_str} 24500 CE",
        "expiry": exp_str,
        "strike": 24500.0,
        "option_type": "CE",
        "qty": 65,
        "entry_premium": entry_p,
        "entry_spot": 24500.0,
        "entry_time_ist": f"{d} {entry_m//60:02d}:{entry_m%60:02d}:00 IST",
        "stop_loss_premium": round(entry_p * 0.82, 2),
        "target_premium": round(entry_p * 1.32, 2),
        "highest_premium_seen": entry_p,
        "pending_peak_premium": entry_p,
        "last_premium": entry_p,
        "last_spot": 24500.0,
        "last_iv": 15.0,
        "trailing_activated": False,
    }


def main() -> None:
    d = date(2024, 10, 24)
    dt_1015 = make_ist_dt(d, 10 * 60 + 15)
    dt_1016 = make_ist_dt(d, 10 * 60 + 16)
    dt_1420 = make_ist_dt(d, 14 * 60 + 20)
    dt_1515 = make_ist_dt(d, 15 * 60 + 15)

    # (a) Every imported clock helper returns bar_dt_ist, NOT 2026-12-29
    with frozen_historical_clock(dt_1016):
        assert td.datetime.now(IST) == dt_1016
        assert gb.datetime.now(IST) == dt_1016
        assert gb.now_ist() == dt_1016

    # (b) Trade entered at 10:15 IST is NOT force-closed at 10:16 IST
    pos = _make_pos(d, "24-Oct-2024", 10 * 60 + 15, entry_p=100.0)
    with frozen_historical_clock(dt_1016):
        trig, _, _ = evaluate_position_exit(
            pos,
            live_premium=100.0,
            live_spot=24500.0,
            roundtrip_fee_pts_fn=_rt_fee,
            eval_time_ist_str="2024-10-24 10:16:00 IST",
        )
    assert trig is None, f"Unexpected early exit at 10:16 IST: {trig}"

    # (c1) Real SL fires cleanly
    pos_sl = _make_pos(d, "24-Oct-2024", 10 * 60 + 15, entry_p=100.0)
    with frozen_historical_clock(dt_1016):
        trig, _, _ = evaluate_position_exit(
            pos_sl, live_premium=80.0, live_spot=24450.0, roundtrip_fee_pts_fn=_rt_fee,
            eval_time_ist_str="2024-10-24 10:16:00 IST",
        )
    assert trig == "STOP_LOSS_HIT", trig

    # (c2) Real Target fires cleanly
    pos_tg = _make_pos(d, "24-Oct-2024", 10 * 60 + 15, entry_p=100.0)
    with frozen_historical_clock(dt_1016):
        trig, _, _ = evaluate_position_exit(
            pos_tg, live_premium=135.0, live_spot=24600.0, roundtrip_fee_pts_fn=_rt_fee,
            eval_time_ist_str="2024-10-24 10:16:00 IST",
        )
    assert trig == "TARGET_HIT", trig

    # (c3) 0-DTE Theta cliff fires ONLY after 14:15 IST when gain < +12%
    pos_th = _make_pos(d, "24-Oct-2024", 10 * 60 + 15, entry_p=100.0)
    with frozen_historical_clock(dt_1420):
        trig, _, _ = evaluate_position_exit(
            pos_th, live_premium=102.0, live_spot=24510.0, roundtrip_fee_pts_fn=_rt_fee,
            eval_time_ist_str="2024-10-24 14:20:00 IST",
        )
    assert trig == "EXPIRY_THETA_CLIFF_EXIT", trig

    # (c4) 15:15 mandatory square-off fires at 15:15 IST (multi-day expiry)
    pos_sq = _make_pos(d, "31-Oct-2024", 10 * 60 + 15, entry_p=100.0)
    with frozen_historical_clock(dt_1515):
        trig, _, _ = evaluate_position_exit(
            pos_sq, live_premium=105.0, live_spot=24520.0, roundtrip_fee_pts_fn=_rt_fee,
            eval_time_ist_str="2024-10-24 15:15:00 IST",
        )
    assert trig in ("OVERNIGHT_THETA_PROTECTION_EXIT", "MANDATORY_1515_NSE_FNO_SQUAREOFF"), trig

    print("[PREFLIGHT-PASS] All historical clock assertions passed!")


if __name__ == "__main__":
    main()
