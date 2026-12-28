"""
Groww 2025/2026 NSE F&O Options Paper Broker & ₹20,000 Principal Ledger.

Enforces:
- Principal: Strictly ₹20,000.00 (`INITIAL_CAPITAL_INR = 20000.00`), locked for the 1-week test.
- Focus: NSE Options (`NIFTY` Index Options & liquid NSE F&O Equity Options).
- Exact Market Charges deducted immediately after BUY and immediately after SELL:
  * Groww F&O Options Brokerage: Flat ₹20.00 per executed BUY order + ₹20.00 per SELL order
  * STT (Options): 0.15% on SELL premium turnover (₹0 on BUY)
  * NSE Options Exchange Transaction Charge: 0.03503% on premium turnover (BUY & SELL)
  * NSE IPFT Charge: 0.0001% on premium turnover (BUY & SELL)
  * SEBI Turnover Charge: 0.0001% on premium turnover (BUY & SELL)
  * Stamp Duty (Options): 0.003% on BUY premium turnover (₹0 on SELL)
  * GST: 18% on (Brokerage + NSE Exchange Txn + SEBI + IPFT)
- Continuous Theta / Time-Decay tracking on every held option position (`theta_decay.py`).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytz

from .crypto_publisher import load_encrypted_json, save_encrypted_json
from .theta_decay import analyze_option_decay, evaluate_holding_decay_action, parse_nse_expiry_ist

IST = pytz.timezone("Asia/Kolkata")
INITIAL_CAPITAL_INR = 20000.00
MAX_CAPITAL_PER_TRADE_PCT = 0.78  # Max ~₹15,600 deployed in a single option trade (keeps reserve buffer)
MAX_TRADING_SESSIONS = 5


def now_ist() -> datetime:
    return datetime.now(IST)


def now_ist_str() -> str:
    return now_ist().strftime("%Y-%m-%d %H:%M:%S IST")


def today_ist_str() -> str:
    return now_ist().strftime("%Y-%m-%d")


@dataclass
class NseOptionsFeeBreakdown:
    side: str
    premium_turnover: float
    brokerage: float
    stt: float
    nse_exchange_txn: float
    sebi_and_ipft: float
    stamp_duty: float
    gst: float
    total_charges: float


def calculate_nse_option_charges(premium: float, qty: int, side: str) -> NseOptionsFeeBreakdown:
    """
    Computes exact Groww + NSE statutory charges for an NSE Option BUY or SELL leg.
    `qty` = total option units (e.g., 1 lot of NIFTY = 65 units).
    """
    turnover = round(premium * qty, 4)
    side_u = side.upper()
    if turnover <= 0 or qty <= 0:
        return NseOptionsFeeBreakdown(side_u, 0, 0, 0, 0, 0, 0, 0, 0)

    # 1. Groww flat F&O Options brokerage: ₹20 per executed order
    brokerage = 20.00

    # 2. STT: 0.15% on SELL side of option premium
    stt = (0.0015 * turnover) if side_u == "SELL" else 0.0

    # 3. NSE Equity Options Transaction Charge: 0.03503% of premium
    nse_txn = 0.0003503 * turnover

    # 4. SEBI Turnover (0.0001%) + NSE IPFT (0.0001%) = 0.0002%
    sebi_ipft = 0.000002 * turnover

    # 5. Stamp Duty: 0.003% on BUY side only
    stamp_duty = (0.00003 * turnover) if side_u == "BUY" else 0.0

    # 6. GST: 18% on (Brokerage + NSE Exchange Txn + SEBI + IPFT)
    gst = 0.18 * (brokerage + nse_txn + sebi_ipft)

    total = round(brokerage + stt + nse_txn + sebi_ipft + stamp_duty + gst, 2)
    return NseOptionsFeeBreakdown(
        side=side_u,
        premium_turnover=round(turnover, 2),
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        nse_exchange_txn=round(nse_txn, 2),
        sebi_and_ipft=round(sebi_ipft, 4),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        total_charges=total,
    )


def estimate_option_roundtrip_charges(buy_premium: float, sell_premium: float, qty: int) -> Dict[str, float]:
    b = calculate_nse_option_charges(buy_premium, qty, "BUY")
    s = calculate_nse_option_charges(sell_premium, qty, "SELL")
    return {
        "buy_charges": b.total_charges,
        "sell_charges": s.total_charges,
        "total_roundtrip_charges": round(b.total_charges + s.total_charges, 2),
        "breakeven_points_per_unit": round((b.total_charges + s.total_charges) / max(1, qty), 2),
    }


@dataclass
class OpenOptionPosition:
    trade_id: str
    contract_symbol: str  # e.g. "NIFTY 31-Dec-2026 24500 CE"
    underlying: str  # e.g. "NIFTY" or "RELIANCE"
    expiry: str  # "DD-Mon-YYYY"
    strike: float
    option_type: str  # "CE" | "PE"
    lot_size: int
    lots: int
    qty: int  # lots * lot_size
    entry_premium: float
    entry_spot: float
    entry_iv: float
    entry_time_ist: str
    entry_date: str
    buy_market_charges: float
    buy_fee_detail: Dict[str, Any]
    stop_loss_premium: float
    initial_stop_loss_premium: float
    target_premium: float
    highest_premium_seen: float
    last_premium: float
    last_spot: float
    last_iv: float
    trailing_activated: bool
    ml_confidence: float
    finbert_sentiment: str
    finbert_score: float
    ai_thesis: str
    decay_status: Dict[str, Any]


class GrowwOptionsLedger:
    """Persistent ₹20,000 NSE Options Mock Ledger with explicit BUY/SELL charges & Theta decay tracking."""

    def __init__(self, state_dir: str | Path = "data", passcode: Optional[str] = None) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.passcode = passcode
        self.enc_path = self.state_dir / "ledger.enc"
        self.plain_path = self.state_dir / "ledger.local.json"

        self.state: Dict[str, Any] = self._default_state()
        self.load()
        # Upgrade legacy ₹1K schema cleanly if an older state file existed
        if float(self.state.get("initial_capital", 0)) != INITIAL_CAPITAL_INR and not self.state.get("closed_trades"):
            self.state = self._default_state()

    def _default_state(self) -> Dict[str, Any]:
        ts = now_ist_str()
        return {
            "setup_mode": "NSE_OPTIONS_TRADING",
            "challenge_name": "₹20,000 NSE Options 1-Week Strategy Test (5-Stage Pipeline + Theta Decay)",
            "started_at_ist": ts,
            "initial_capital": INITIAL_CAPITAL_INR,
            "cash_balance": INITIAL_CAPITAL_INR,
            "locked_capital_rule": "Principal strictly ₹20,000.00 on NSE Options — exact BUY & SELL market charges + live Theta decay check.",
            "max_sessions": MAX_TRADING_SESSIONS,
            "sessions_participated": [],
            "challenge_completed": False,
            "bot_status": "INITIALIZING",
            "ai_stack_active": "LightGBM + FinBERT + Qwen2.5 + Black-Scholes Theta Engine",
            "pipeline_stages": {
                "last_run_ist": ts,
                "stage_1_pull_verify": {"status": "PENDING", "summary": "Waiting for first NSE pull..."},
                "stage_2_research_analyze": {"status": "PENDING", "summary": "Waiting for NIFTY 50 & Option Chain analysis..."},
                "stage_3_news_crosscheck": {"status": "PENDING", "summary": "Waiting for NSE news FinBERT cross-check..."},
                "stage_4_evaluation": {"status": "PENDING", "summary": "Waiting for Groww Charges & Theta Decay evaluation..."},
                "stage_5_action": {"status": "PENDING", "summary": "No action executed yet."},
            },
            "market_snapshot": {
                "nifty50": None,
                "nifty_change_pct": None,
                "nifty_vwap": None,
                "india_vix": None,
                "nearest_expiry": None,
                "nifty_lot_size": 65,
                "atm_strike": None,
                "nifty_pcr": None,
                "max_pain": None,
                "call_oi_wall": None,
                "put_oi_floor": None,
                "market_open": False,
                "regime": "UNKNOWN",
                "data_source": "nse-bse-mcp",
            },
            "option_chain_window": [],
            "open_position": None,
            "closed_trades": [],
            "total_gross_pnl": 0.0,
            "total_buy_charges_paid": 0.0,
            "total_sell_charges_paid": 0.0,
            "total_charges_paid": 0.0,
            "total_net_pnl": 0.0,
            "daily_scorecard": {},
            "equity_curve": [
                {
                    "time_ist": ts,
                    "net_equity": INITIAL_CAPITAL_INR,
                    "gross_equity": INITIAL_CAPITAL_INR,
                    "cumulative_fees": 0.0,
                    "event": "PRINCIPAL_20K_START",
                }
            ],
            "latest_candidates": [],
            "rejected_setups": [],
            "thought_stream": [
                {
                    "time_ist": ts,
                    "level": "INFO",
                    "tag": "BOOT",
                    "message": "Initialized ₹20,000 NSE Options Desk (5-Stage Pipeline: Pull & Verify -> Research & Analyze -> News Cross-Check -> Fees & Theta Decay Evaluation -> Action).",
                }
            ],
            "last_updated_ist": ts,
        }

    def load(self) -> None:
        loaded = None
        if self.passcode and self.enc_path.exists():
            try:
                loaded = load_encrypted_json(self.enc_path, self.passcode)
            except Exception as exc:
                raise RuntimeError(
                    f"FATAL: Failed to decrypt/parse existing {self.enc_path}; aborting so ledger is never overwritten: {exc}"
                ) from exc
        if loaded is None and self.plain_path.exists():
            try:
                loaded = json.loads(self.plain_path.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
        if loaded is not None:
            self.state.update(loaded)

    def save(self, keep_local_plain: bool = False) -> None:
        self.state["last_updated_ist"] = now_ist_str()
        if self.passcode:
            save_encrypted_json(self.state, self.passcode, self.enc_path)
        if keep_local_plain or not self.passcode:
            self.plain_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    def log_thought(self, level: str, tag: str, message: str) -> None:
        entry = {
            "time_ist": now_ist_str(),
            "level": level.upper(),
            "tag": tag.upper(),
            "message": message,
        }
        stream: List[Dict[str, Any]] = self.state.setdefault("thought_stream", [])
        stream.insert(0, entry)
        del stream[140:]

    def update_pipeline_stage(self, stage_key: str, status: str, summary: str) -> None:
        ps = self.state.setdefault("pipeline_stages", {})
        ps["last_run_ist"] = now_ist_str()
        ps[stage_key] = {"status": status.upper(), "summary": summary}

    def log_rejected_setup(
        self,
        contract: str,
        bias: str,
        premium: float,
        spot: float,
        win_prob: float,
        gate: str,
        reason: str,
    ) -> None:
        """Records counterfactual skipped directional setups (deduplicated per 15m IST window)."""
        dt = now_ist()
        bucket = f"{dt.strftime('%Y-%m-%d_%H')}:{(dt.minute // 15) * 15:02d}|{contract}|{gate}"
        rejected: List[Dict[str, Any]] = self.state.setdefault("rejected_setups", [])
        if any(r.get("dedup_bucket") == bucket for r in rejected[:15]):
            return
        rejected.insert(
            0,
            {
                "time_ist": now_ist_str(),
                "dedup_bucket": bucket,
                "contract": contract,
                "bias": bias,
                "spot_at_reject": round(spot, 2),
                "raw_premium_at_reject": round(premium, 2),
                "ml_win_prob": round(win_prob, 4),
                "gate": gate,
                "reason": reason,
            },
        )
        del rejected[60:]

    def append_cycle_log(self, record: Dict[str, Any], date_str: Optional[str] = None) -> None:
        """Appends one flat-market cycle record to encrypted `data/cycles/YYYY-MM-DD.enc` without truncation."""
        if not self.passcode:
            return
        d = date_str or today_ist_str()
        cycle_path = self.state_dir / "cycles" / f"{d}.enc"
        cycle_path.parent.mkdir(parents=True, exist_ok=True)
        existing: Dict[str, Any] = {"date": d, "cycles": []}
        if cycle_path.exists():
            loaded = load_encrypted_json(cycle_path, self.passcode)
            if isinstance(loaded, dict) and isinstance(loaded.get("cycles"), list):
                existing = loaded
        existing["cycles"].append(record)
        save_encrypted_json(existing, self.passcode, cycle_path)

    def register_trading_session(self, date_str: Optional[str] = None) -> bool:
        d = date_str or today_ist_str()
        sessions: List[str] = self.state.setdefault("sessions_participated", [])
        if d not in sessions:
            if len(sessions) >= self.state.get("max_sessions", MAX_TRADING_SESSIONS):
                self.state["challenge_completed"] = True
                return False
            sessions.append(d)
            self.state["daily_scorecard"].setdefault(
                d,
                {
                    "session_number": len(sessions),
                    "date": d,
                    "start_equity": self.current_net_equity(),
                    "end_equity": self.current_net_equity(),
                    "trades_count": 0,
                    "wins": 0,
                    "losses": 0,
                    "gross_pnl": 0.0,
                    "buy_charges": 0.0,
                    "sell_charges": 0.0,
                    "charges": 0.0,
                    "net_pnl": 0.0,
                },
            )
            self.log_thought(
                "INFO",
                "SESSION",
                f"NSE Options Session Day {len(sessions)}/{MAX_TRADING_SESSIONS} ({d}) started with ₹{self.current_net_equity():,.2f}.",
            )
        return not self.state.get("challenge_completed", False)

    def trades_today_count(self, date_str: Optional[str] = None) -> int:
        d = date_str or today_ist_str()
        closed_today = sum(1 for t in self.state["closed_trades"] if t.get("entry_date") == d)
        open_today = 1 if (self.state["open_position"] and self.state["open_position"].get("entry_date") == d) else 0
        return closed_today + open_today

    def realized_net_pnl_today(self, date_str: Optional[str] = None) -> float:
        d = date_str or today_ist_str()
        return round(
            sum(float(t.get("net_pnl", 0.0)) for t in self.state["closed_trades"] if t.get("exit_date") == d),
            2,
        )

    def current_net_equity(self) -> float:
        cash = float(self.state["cash_balance"])
        pos = self.state.get("open_position")
        if not pos:
            return round(cash, 2)
        qty = int(pos["qty"])
        ltp = float(pos["last_premium"])
        est_sell_fee = calculate_nse_option_charges(ltp, qty, "SELL").total_charges
        liquidation_val = max(0.0, (ltp * qty) - est_sell_fee)
        return round(cash + liquidation_val, 2)

    def current_gross_equity(self) -> float:
        return round(self.current_net_equity() + float(self.state.get("total_charges_paid", 0.0)), 2)

    def max_affordable_lots(self, premium: float, lot_size: int, sl_pct: float = 0.18) -> int:
        """
        Determines safe lot count within ₹20,000 principal:
        1. Caps single-trade outlay at 78% of cash (~₹15,600)
        2. Uses slipped BUY (`*1.005`) and slipped SL SELL (`*0.995`) against
           `remaining_daily_loss_budget = max(0, 1150 + min(0, realized_net_pnl_today()))`
           so even 2 losing trades in a day cannot breach the -₹1,200 daily loss cap.
        """
        if premium <= 0 or lot_size <= 0:
            return 0
        cash = float(self.state["cash_balance"])
        budget = min(cash - 120.0, cash * MAX_CAPITAL_PER_TRADE_PCT)
        slipped_buy = round(premium * 1.005, 2)
        cost_per_lot = slipped_buy * lot_size
        if cost_per_lot <= 0 or cost_per_lot > budget:
            return 0

        realized_today = min(0.0, self.realized_net_pnl_today())
        remaining_risk_budget = max(0.0, 1150.0 + realized_today)
        if remaining_risk_budget < 200.0:
            return 0

        lots = min(2, int(budget // cost_per_lot))
        while lots > 0:
            qty = lots * lot_size
            slipped_sl_sell = round(slipped_buy * (1.0 - sl_pct) * 0.995, 2)
            buy_c = calculate_nse_option_charges(slipped_buy, qty, "BUY").total_charges
            sell_c = calculate_nse_option_charges(slipped_sl_sell, qty, "SELL").total_charges
            max_sl_loss = ((slipped_buy - slipped_sl_sell) * qty) + buy_c + sell_c
            if (slipped_buy * qty) + buy_c + sell_c <= cash and max_sl_loss <= remaining_risk_budget:
                return lots
            lots -= 1
        return 0

    def open_option_buy(
        self,
        underlying: str,
        expiry: str,
        strike: float,
        option_type: str,
        lot_size: int,
        lots: int,
        premium: float,
        spot: float,
        iv_pct: float,
        stop_loss_premium: float,
        target_premium: float,
        ml_confidence: float,
        finbert_sentiment: str,
        finbert_score: float,
        ai_thesis: str,
        llm_model_used: str = "quant_rule",
        fallback_reason: str = "none",
    ) -> Optional[Dict[str, Any]]:
        if self.state.get("open_position") is not None:
            return None
        qty = int(lots * lot_size)
        if qty <= 0 or premium <= 0:
            return None

        # Realistic 0.5% bid-ask slippage on market BUY fill
        raw_entry_premium = round(premium, 2)
        premium = round(raw_entry_premium * 1.005, 2)
        # Hard-clamp SL so risk never exceeds 18% below slipped entry fill
        stop_loss_premium = round(max(stop_loss_premium, premium * 0.82), 2)

        # Exact Market Charges deducted immediately after BUY
        buy_fee = calculate_nse_option_charges(premium, qty, "BUY")
        total_buy_debit = round((premium * qty) + buy_fee.total_charges, 2)
        if total_buy_debit > float(self.state["cash_balance"]):
            self.log_thought("WARN", "ORDER", f"Insufficient ₹20K cash for {underlying} {strike} {option_type}.")
            return None

        self.state["cash_balance"] = round(float(self.state["cash_balance"]) - total_buy_debit, 2)
        self.state["total_buy_charges_paid"] = round(
            float(self.state.get("total_buy_charges_paid", 0.0)) + buy_fee.total_charges, 2
        )
        self.state["total_charges_paid"] = round(
            float(self.state.get("total_charges_paid", 0.0)) + buy_fee.total_charges, 2
        )

        contract_sym = f"{underlying.upper()} {expiry} {int(strike) if float(strike).is_integer() else strike} {option_type.upper()}"
        entry_ts = now_ist_str()

        decay_prof = analyze_option_decay(
            spot=spot,
            strike=strike,
            premium=premium,
            qty=qty,
            expiry_str=expiry,
            opt_type=option_type,
            iv_pct=iv_pct,
        )
        decay_eval = evaluate_holding_decay_action(
            entry_time_ist_str=entry_ts,
            entry_premium=premium,
            current_premium=premium,
            entry_spot=spot,
            current_spot=spot,
            decay_profile=decay_prof,
        )

        pos = OpenOptionPosition(
            trade_id=f"OPT-{uuid.uuid4().hex[:8].upper()}",
            contract_symbol=contract_sym,
            underlying=underlying.upper(),
            expiry=expiry,
            strike=float(strike),
            option_type=option_type.upper(),
            lot_size=int(lot_size),
            lots=int(lots),
            qty=qty,
            entry_premium=round(premium, 2),
            entry_spot=round(spot, 2),
            entry_iv=round(decay_prof.iv_pct, 2),
            entry_time_ist=entry_ts,
            entry_date=today_ist_str(),
            buy_market_charges=buy_fee.total_charges,
            buy_fee_detail=asdict(buy_fee),
            stop_loss_premium=round(stop_loss_premium, 2),
            initial_stop_loss_premium=round(stop_loss_premium, 2),
            target_premium=round(target_premium, 2),
            highest_premium_seen=round(premium, 2),
            last_premium=round(premium, 2),
            last_spot=round(spot, 2),
            last_iv=round(decay_prof.iv_pct, 2),
            trailing_activated=False,
            ml_confidence=round(ml_confidence, 4),
            finbert_sentiment=finbert_sentiment,
            finbert_score=round(finbert_score, 4),
            ai_thesis=ai_thesis,
            decay_status=decay_eval,
        )
        pos_dict = asdict(pos)
        pos_dict["raw_entry_premium"] = raw_entry_premium
        pos_dict["pending_peak_premium"] = round(premium, 2)
        pos_dict["llm_model_used"] = llm_model_used
        pos_dict["fallback_reason"] = fallback_reason
        pos_dict["synthetic_fallback_used"] = False
        pos_dict["synthetic_quote_polls"] = 0
        pos_dict["consecutive_quote_failures"] = 0
        self.state["open_position"] = pos_dict
        self._append_equity_point(f"BUY {contract_sym} ({lots}L={qty}u @ ₹{premium:.2f})")
        self.log_thought(
            "TRADE",
            "OPTION-BUY",
            f"BOUGHT {contract_sym} | {lots} Lot ({qty} qty) @ ₹{premium:.2f} = ₹{premium*qty:,.2f} + "
            f"BUY Market Charge ₹{buy_fee.total_charges:.2f} | SL ₹{stop_loss_premium:.2f} | Target ₹{target_premium:.2f} | "
            f"Theta ₹{decay_prof.theta_per_lot_day:.0f}/day (₹{decay_prof.theta_per_lot_hour:.1f}/hr) | {ai_thesis}",
        )
        return self.state["open_position"]

    def reconcile_orphaned_position(self, ref_now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        """
        P0 Startup Recovery: If an intraday position was orphaned in `ledger.enc` by a prior-day runner crash
        or has already expired (`expiry < today_ist`), immediately settle it at prior-day last-known Spot/intrinsic
        and tag `ORPHANED_PRIOR_DAY_RECOVERY` instead of pricing an expired contract against today's Spot.
        """
        pos = self.state.get("open_position")
        if not pos:
            return None

        curr_dt = ref_now or now_ist()
        today_s = curr_dt.strftime("%Y-%m-%d")
        entry_d = str(pos.get("entry_date") or "")
        is_expired = False
        try:
            exp_dt = parse_nse_expiry_ist(str(pos["expiry"]))
            is_expired = exp_dt.date() < curr_dt.date()
        except Exception:
            pass

        if entry_d and entry_d >= today_s and not is_expired:
            return None

        last_spot = float(pos.get("last_spot") or pos.get("entry_spot") or 0.0)
        strike = float(pos.get("strike") or 0.0)
        opt_side = str(pos.get("option_type") or "CE").upper()
        if is_expired:
            intrinsic = max(0.0, last_spot - strike) if opt_side == "CE" else max(0.0, strike - last_spot)
            settle_prem = max(0.05, round(intrinsic, 2))
        else:
            settle_prem = max(0.05, float(pos.get("last_premium") or pos.get("entry_premium") or 0.05))

        self.log_thought(
            "WARN",
            "ORPHAN-RECOVERY",
            f"Recovered orphaned prior-day position {pos.get('contract_symbol')} (entry {entry_d}, expired={is_expired}) "
            f"at ₹{settle_prem:.2f} (last Spot {last_spot:,.2f}).",
        )
        return self.close_option_sell(settle_prem, last_spot, "ORPHANED_PRIOR_DAY_RECOVERY")

    def refresh_holding_and_check_decay(
        self,
        live_premium: float,
        live_spot: float,
        live_iv: Optional[float] = None,
        allow_price_triggers: bool = True,
        severe_news_halt: bool = False,
    ) -> Optional[str]:
        """
        Updates open option LTP/Spot/IV, ALWAYS recomputes live Theta Decay Value,
        drives Trailing SL strictly from spike-confirmed `highest_premium_seen`, and returns
        exit reason if SL, Target, Emergency News Halt, or Theta Decay protection triggers!
        """
        pos = self.state.get("open_position")
        if not pos or live_premium <= 0:
            return "NEWS_RISK_EMERGENCY_EXIT" if (pos and severe_news_halt) else None

        if not allow_price_triggers:
            # Transient 403 skip window: preserve last verified market premium & skip SL/Target/Decay exits
            pos["last_spot"] = round(live_spot, 2)
            return "NEWS_RISK_EMERGENCY_EXIT" if severe_news_halt else None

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
        confirmed_gain_pct = ((confirmed_high - entry_p) / entry_p) * 100.0
        rt_info = estimate_option_roundtrip_charges(entry_p, confirmed_high, qty)
        fee_pts = rt_info["breakeven_points_per_unit"]

        # Drive Trailing SL activation strictly from spike-confirmed `highest_premium_seen` (never unconfirmed 1-tick spikes)
        if confirmed_gain_pct >= 14.0:
            locked_sl = round(max(float(pos["stop_loss_premium"]), entry_p + fee_pts + (0.04 * entry_p)), 2)
            if locked_sl > float(pos["stop_loss_premium"]):
                pos["stop_loss_premium"] = locked_sl
                if not pos.get("trailing_activated"):
                    pos["trailing_activated"] = True
                    self.log_thought(
                        "INFO",
                        "TRAIL-SL",
                        f"{pos['contract_symbol']} confirmed peak +{confirmed_gain_pct:.1f}% -> Trailing SL raised to ₹{locked_sl:.2f} "
                        f"(locks BUY+SELL charges ₹{rt_info['total_roundtrip_charges']:.2f} + gain).",
                    )
        if confirmed_gain_pct >= 24.0:
            tight_sl = round(max(float(pos["stop_loss_premium"]), confirmed_high * 0.88), 2)
            pos["stop_loss_premium"] = tight_sl

        decay_prof = analyze_option_decay(
            spot=live_spot,
            strike=float(pos["strike"]),
            premium=live_premium,
            qty=qty,
            expiry_str=pos["expiry"],
            opt_type=pos["option_type"],
            iv_pct=live_iv or float(pos.get("last_iv") or 15.0),
        )
        pos["last_iv"] = decay_prof.iv_pct

        decay_eval = evaluate_holding_decay_action(
            entry_time_ist_str=pos["entry_time_ist"],
            entry_premium=entry_p,
            current_premium=live_premium,
            entry_spot=float(pos["entry_spot"]),
            current_spot=live_spot,
            decay_profile=decay_prof,
            trailing_activated=bool(pos.get("trailing_activated", False)),
        )
        pos["decay_status"] = decay_eval

        # Priority 1: Hard / Trailing Stop-Loss
        if live_premium <= float(pos["stop_loss_premium"]):
            return "TRAILING_STOP_HIT" if pos.get("trailing_activated") else "STOP_LOSS_HIT"
        # Priority 2: Profit Target
        if live_premium >= float(pos["target_premium"]):
            return "TARGET_HIT"
        # Priority 3: Severe Market/Circuit-Breaker Emergency News Exit (checked right after SL/Target)
        if severe_news_halt:
            return "NEWS_RISK_EMERGENCY_EXIT"
        # Priority 4: Holding Theta Decay Guardrail (respects trailing_activated)
        if decay_eval["should_exit_for_decay"]:
            self.log_thought("WARN", "THETA-GUARD", decay_eval["decay_exit_reason"])
            return decay_eval["decay_exit_reason"].split(":")[0]

        return None

    def close_option_sell(self, exit_premium: float, exit_spot: float, reason: str) -> Optional[Dict[str, Any]]:
        pos = self.state.get("open_position")
        if not pos:
            return None

        qty = int(pos["qty"])
        entry_p = float(pos["entry_premium"])
        buy_charges = float(pos["buy_market_charges"])

        # Realistic 0.5% bid-ask slippage on market SELL fill
        raw_exit_premium = round(exit_premium, 2)
        exit_premium = round(max(0.05, raw_exit_premium * 0.995), 2)

        # Exact Market Charges deducted immediately after SELL
        sell_fee = calculate_nse_option_charges(exit_premium, qty, "SELL")
        net_sell_credit = round((exit_premium * qty) - sell_fee.total_charges, 2)

        self.state["cash_balance"] = round(float(self.state["cash_balance"]) + net_sell_credit, 2)
        self.state["total_sell_charges_paid"] = round(
            float(self.state.get("total_sell_charges_paid", 0.0)) + sell_fee.total_charges, 2
        )
        self.state["total_charges_paid"] = round(
            float(self.state.get("total_charges_paid", 0.0)) + sell_fee.total_charges, 2
        )

        gross_pnl = round((exit_premium - entry_p) * qty, 2)
        raw_entry_p = float(pos.get("raw_entry_premium") or round(entry_p / 1.005, 2))
        est_slippage_inr = round((max(0.0, entry_p - raw_entry_p) + max(0.0, raw_exit_premium - exit_premium)) * qty, 2)
        total_trade_charges = round(buy_charges + sell_fee.total_charges, 2)
        net_pnl = round(gross_pnl - total_trade_charges, 2)
        net_return_pct = round((net_pnl / max(1.0, entry_p * qty)) * 100.0, 2)
        theta_bled = float((pos.get("decay_status") or {}).get("estimated_theta_bled_inr", 0.0))

        self.state["total_gross_pnl"] = round(float(self.state["total_gross_pnl"]) + gross_pnl, 2)
        self.state["total_net_pnl"] = round(float(self.state["total_net_pnl"]) + net_pnl, 2)

        closed_record = {
            **pos,
            "raw_exit_premium": raw_exit_premium,
            "exit_premium": round(exit_premium, 2),
            "exit_spot": round(exit_spot, 2),
            "exit_time_ist": now_ist_str(),
            "exit_date": today_ist_str(),
            "exit_reason": reason,
            "sell_market_charges": sell_fee.total_charges,
            "sell_fee_detail": asdict(sell_fee),
            "total_charges": total_trade_charges,
            "slippage_inr": est_slippage_inr,
            "theta_bled_inr": theta_bled,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "net_return_pct": net_return_pct,
            "balance_after_trade": self.state["cash_balance"],
        }
        self.state["closed_trades"].insert(0, closed_record)
        self.state["open_position"] = None

        d = closed_record["exit_date"]
        card = self.state["daily_scorecard"].setdefault(
            d,
            {
                "session_number": len(self.state.get("sessions_participated", [])) or 1,
                "date": d,
                "start_equity": INITIAL_CAPITAL_INR,
                "end_equity": self.state["cash_balance"],
                "trades_count": 0,
                "wins": 0,
                "losses": 0,
                "gross_pnl": 0.0,
                "buy_charges": 0.0,
                "sell_charges": 0.0,
                "charges": 0.0,
                "net_pnl": 0.0,
            },
        )
        card["trades_count"] += 1
        if net_pnl > 0:
            card["wins"] += 1
        else:
            card["losses"] += 1
        card["gross_pnl"] = round(card["gross_pnl"] + gross_pnl, 2)
        card["buy_charges"] = round(card.get("buy_charges", 0.0) + buy_charges, 2)
        card["sell_charges"] = round(card.get("sell_charges", 0.0) + sell_fee.total_charges, 2)
        card["charges"] = round(card["charges"] + total_trade_charges, 2)
        card["net_pnl"] = round(card["net_pnl"] + net_pnl, 2)
        card["end_equity"] = self.current_net_equity()

        self._append_equity_point(f"SELL {pos['contract_symbol']} ({reason}) Net {'+' if net_pnl>=0 else ''}₹{net_pnl:.2f}")
        self.log_thought(
            "TRADE",
            "OPTION-SELL",
            f"SOLD {pos['contract_symbol']} @ ₹{exit_premium:.2f} [{reason}] | Gross ₹{gross_pnl:+.2f} | "
            f"BUY Charge ₹{buy_charges:.2f} + SELL Charge ₹{sell_fee.total_charges:.2f} = ₹{total_trade_charges:.2f} | "
            f"Theta Bled ~₹{theta_bled:.0f} | NET P&L ₹{net_pnl:+.2f} ({net_return_pct:+.2f}%) | Wallet ₹{self.state['cash_balance']:,.2f}",
        )
        return closed_record

    def _append_equity_point(self, event_label: str) -> None:
        curve: List[Dict[str, Any]] = self.state.setdefault("equity_curve", [])
        curve.append(
            {
                "time_ist": now_ist_str(),
                "net_equity": self.current_net_equity(),
                "gross_equity": self.current_gross_equity(),
                "cumulative_fees": round(float(self.state.get("total_charges_paid", 0.0)), 2),
                "event": event_label,
            }
        )
        if len(curve) > 350:
            self.state["equity_curve"] = [curve[0]] + curve[-349:]

    def export_dashboard_payload(self) -> Dict[str, Any]:
        net_eq = self.current_net_equity()
        gross_eq = self.current_gross_equity()
        init_cap = float(self.state["initial_capital"])
        closed = self.state.get("closed_trades", [])
        wins = sum(1 for t in closed if float(t.get("net_pnl", 0.0)) > 0)
        win_rate = round((wins / len(closed)) * 100.0, 1) if closed else 0.0

        open_pos = self.state.get("open_position")
        enriched_open = None
        if open_pos:
            qty = int(open_pos["qty"])
            ltp = float(open_pos["last_premium"])
            entry = float(open_pos["entry_premium"])
            buy_c = float(open_pos["buy_market_charges"])
            est_sell_fee = calculate_nse_option_charges(ltp, qty, "SELL")
            unreal_gross = round((ltp - entry) * qty, 2)
            est_total_fee = round(buy_c + est_sell_fee.total_charges, 2)
            unreal_net = round(unreal_gross - est_total_fee, 2)
            enriched_open = {
                **open_pos,
                "invested_premium_value": round(entry * qty, 2),
                "current_premium_value": round(ltp * qty, 2),
                "projected_sell_charges": est_sell_fee.total_charges,
                "projected_sell_fee_detail": asdict(est_sell_fee),
                "estimated_total_charges": est_total_fee,
                "unrealized_gross_pnl": unreal_gross,
                "unrealized_net_pnl": unreal_net,
                "unrealized_net_pct": round((unreal_net / max(1.0, entry * qty)) * 100.0, 2),
            }

        return {
            **self.state,
            "open_position": enriched_open,
            "computed": {
                "current_net_equity": net_eq,
                "current_gross_equity": gross_eq,
                "net_return_inr": round(net_eq - init_cap, 2),
                "net_return_pct": round(((net_eq - init_cap) / init_cap) * 100.0, 2),
                "gross_return_inr": round(gross_eq - init_cap, 2),
                "total_trades": len(closed),
                "wins": wins,
                "losses": len(closed) - wins,
                "win_rate_pct": win_rate,
                "session_day": len(self.state.get("sessions_participated", [])),
                "max_sessions": self.state.get("max_sessions", MAX_TRADING_SESSIONS),
                "strategy_verdict": self._compute_verdict(net_eq, init_cap, len(closed)),
            },
            "last_updated_ist": now_ist_str(),
        }

    @staticmethod
    def _compute_verdict(net_eq: float, init_cap: float, total_trades: int) -> str:
        if total_trades == 0:
            return "OBSERVING — Running 5-stage NSE Options pipeline; waiting for high-Delta / low-Theta breakout"
        diff_pct = ((net_eq - init_cap) / init_cap) * 100.0
        if diff_pct >= 2.0:
            return f"PROFITABLE NET OF NSE CHARGES & THETA (+{diff_pct:.2f}%)"
        if diff_pct > 0:
            return f"POSITIVE NET OF BUY/SELL CHARGES (+{diff_pct:.2f}%)"
        if diff_pct >= -2.0:
            return f"NEAR BREAKEVEN ({diff_pct:.2f}%) — Theta & fee guardrails active"
        return f"DRAWDOWN ({diff_pct:.2f}%) — Strict lot & SL risk cap active"


# Backward-compatible alias
GrowwMockLedger = GrowwOptionsLedger
