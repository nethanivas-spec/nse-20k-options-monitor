"""
Black-Scholes-Merton Option Greeks & Live Theta Time-Decay Engine for NSE Options.

Always evaluates Decay Value before entry AND continuously while holding any NSE Option:
- Intrinsic Value vs Extrinsic (Decaying Time) Value in ₹/unit and ₹/lot
- Exact Daily Theta (₹/day per unit & per lot) and Market-Hours Hourly Theta (₹/hour per lot)
- Projected Overnight / Weekend Theta Burn (₹/lot lost if carried to next 09:15 IST open)
- Accumulated Theta Decay Suffered since entry timestamp
- Newton-Raphson Implied Volatility (IV) solver when exchange IV is 0/missing
- Decay Health Verdict (`LOW_DECAY`, `MODERATE_DECAY`, `HIGH_THETA_BLEED`, `CRITICAL_EXPIRY_DECAY`)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import pytz

IST = pytz.timezone("Asia/Kolkata")
INDIA_RISK_FREE_RATE = 0.0675  # ~6.75% RBI / 91-day T-Bill benchmark
NSE_TRADING_HOURS_PER_DAY = 6.25  # 09:15 to 15:30 IST


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def parse_nse_expiry_ist(expiry_str: str) -> datetime:
    """
    Parses NSE expiry date string (e.g. '31-Dec-2026' or '2026-12-31') into
    15:30:00 IST expiry close timestamp.
    """
    s = expiry_str.strip()
    dt_naive = None
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%B-%Y", "%d/%m/%Y"):
        try:
            dt_naive = datetime.strptime(s, fmt)
            break
        except ValueError:
            continue
    if dt_naive is None:
        raise ValueError(f"Unrecognized NSE expiry date format: {expiry_str}")
    dt_close = dt_naive.replace(hour=15, minute=30, second=0, microsecond=0)
    return IST.localize(dt_close)


def bs_option_price(spot: float, strike: float, t_years: float, r: float, sigma: float, opt_type: str) -> float:
    opt = opt_type.upper()
    if t_years <= 1e-8 or sigma <= 1e-6:
        return max(0.0, spot - strike) if opt == "CE" else max(0.0, strike - spot)
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt == "CE":
        return spot * _norm_cdf(d1) - strike * math.exp(-r * t_years) * _norm_cdf(d2)
    return strike * math.exp(-r * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def solve_implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    opt_type: str,
    r: float = INDIA_RISK_FREE_RATE,
    fallback_iv_pct: float = 15.0,
) -> float:
    """Solves annualized Implied Volatility (in %, e.g. 14.5) from market option premium."""
    if market_price <= 0 or spot <= 0 or strike <= 0 or t_years <= 1e-6:
        return fallback_iv_pct

    intrinsic = max(0.0, spot - strike) if opt_type.upper() == "CE" else max(0.0, strike - spot)
    if market_price <= intrinsic + 0.05:
        return fallback_iv_pct

    sigma = max(0.05, min(1.5, fallback_iv_pct / 100.0))
    sqrt_t = math.sqrt(t_years)
    for _ in range(25):
        price = bs_option_price(spot, strike, t_years, r, sigma, opt_type)
        diff = price - market_price
        if abs(diff) < 1e-3:
            break
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
        vega = spot * _norm_pdf(d1) * sqrt_t
        if vega < 1e-6:
            break
        sigma = max(0.03, min(2.5, sigma - diff / vega))
    return round(sigma * 100.0, 2)


@dataclass
class OptionDecayProfile:
    opt_type: str  # "CE" | "PE"
    spot: float
    strike: float
    premium: float
    qty: int  # total units (lots * lot_size)
    expiry: str
    dte_days: float  # exact calendar days remaining to 15:30 IST expiry
    iv_pct: float
    delta: float
    gamma: float
    vega_per_1pct: float
    theta_per_unit_day: float  # negative ₹/unit/day
    theta_per_lot_day: float  # negative ₹/position/day
    theta_per_lot_hour: float  # negative ₹/position/trading-hour
    overnight_decay_est_inr: float  # ₹ expected loss if carried overnight to next open
    intrinsic_value: float
    extrinsic_time_value: float
    extrinsic_lot_inr: float  # total decaying time-value in ₹ across held qty
    extrinsic_pct_of_premium: float  # % of option price that is pure decaying time value
    daily_decay_pct_of_premium: float  # % of option premium lost per day to Theta
    decay_severity: str  # "LOW_DECAY" | "MODERATE_DECAY" | "HIGH_THETA_BLEED" | "CRITICAL_EXPIRY_DECAY"
    decay_advisory: str


def analyze_option_decay(
    spot: float,
    strike: float,
    premium: float,
    qty: int,
    expiry_str: str,
    opt_type: str,
    iv_pct: Optional[float] = None,
    ref_time_ist: Optional[datetime] = None,
    r: float = INDIA_RISK_FREE_RATE,
) -> OptionDecayProfile:
    """Computes full Greeks & Time-Decay profile for an NSE Option contract."""
    now = ref_time_ist or datetime.now(IST)
    if now.tzinfo is None:
        now = IST.localize(now)

    exp_dt = parse_nse_expiry_ist(expiry_str)
    rem_seconds = max(300.0, (exp_dt - now).total_seconds())  # floor at 5 mins on expiry afternoon
    dte_days = rem_seconds / 86400.0
    t_years = rem_seconds / (365.0 * 86400.0)

    opt = opt_type.upper()
    intrinsic = max(0.0, spot - strike) if opt == "CE" else max(0.0, strike - spot)
    extrinsic = max(0.0, premium - intrinsic)
    extrinsic_pct = (extrinsic / premium * 100.0) if premium > 0 else 100.0

    use_iv_pct = float(iv_pct) if (iv_pct and float(iv_pct) > 1.0) else solve_implied_volatility(
        premium, spot, strike, t_years, opt, r=r, fallback_iv_pct=14.5
    )
    sigma = max(0.04, use_iv_pct / 100.0)
    sqrt_t = math.sqrt(t_years)

    d1 = (math.log(max(1e-6, spot / strike)) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = _norm_pdf(d1)

    if opt == "CE":
        delta = _norm_cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * strike * math.exp(-r * t_years) * _norm_cdf(d2)
        )
    else:
        delta = _norm_cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * strike * math.exp(-r * t_years) * _norm_cdf(-d2)
        )

    gamma = pdf_d1 / max(1e-6, spot * sigma * sqrt_t)
    vega_1pct = (spot * pdf_d1 * sqrt_t) / 100.0

    # Daily & Hourly Theta (capped by remaining extrinsic value so 0-DTE never exceeds actual time value)
    theta_unit_day = max(-max(0.05, extrinsic), theta_annual / 365.0)
    theta_lot_day = theta_unit_day * qty
    theta_lot_hour = theta_lot_day / NSE_TRADING_HOURS_PER_DAY

    # Overnight carry decay (1 day Mon-Thu; 3 days on Friday -> Monday!)
    overnight_days = 3.0 if now.weekday() == 4 else 1.0
    if dte_days <= 0.45:
        # Expires today at 15:30 IST -> all remaining extrinsic decays to ₹0 today!
        overnight_loss = round(extrinsic * qty, 2)
    else:
        future_t = max(1e-6, t_years - (overnight_days / 365.0))
        theo_now = bs_option_price(spot, strike, t_years, r, sigma, opt)
        theo_next_open = bs_option_price(spot, strike, future_t, r, sigma, opt)
        overnight_loss = round(max(0.0, (theo_now - theo_next_open) * qty), 2)

    daily_decay_pct = (abs(theta_unit_day) / premium * 100.0) if premium > 0 else 0.0

    if dte_days <= 1.0 or daily_decay_pct >= 24.0:
        severity = "CRITICAL_EXPIRY_DECAY"
        advisory = (
            f"Expiry Gamma/Theta zone ({dte_days:.2f}d left): losing ₹{abs(theta_lot_hour):.1f}/hr "
            f"({daily_decay_pct:.1f}%/day). Strictly intraday scalp only — exit immediately if momentum stalls."
        )
    elif dte_days <= 2.5 or daily_decay_pct >= 14.0:
        severity = "HIGH_THETA_BLEED"
        advisory = (
            f"High Theta bleed: ₹{abs(theta_lot_day):.0f}/day (₹{abs(theta_lot_hour):.1f}/hr). "
            f"Overnight carry would burn ~₹{overnight_loss:.0f} — square off intraday unless deep ITM."
        )
    elif daily_decay_pct >= 7.5:
        severity = "MODERATE_DECAY"
        advisory = (
            f"Moderate decay: ₹{abs(theta_lot_day):.0f}/day ({daily_decay_pct:.1f}%/day). "
            f"Time value is {extrinsic_pct:.0f}% of premium (₹{extrinsic*qty:.0f} exposed to decay)."
        )
    else:
        severity = "LOW_DECAY"
        advisory = (
            f"Controlled Theta: ₹{abs(theta_lot_day):.0f}/day ({daily_decay_pct:.1f}%/day), "
            f"|Delta|={abs(delta):.2f} gives strong spot participation vs decay."
        )

    return OptionDecayProfile(
        opt_type=opt,
        spot=round(spot, 2),
        strike=round(strike, 2),
        premium=round(premium, 2),
        qty=int(qty),
        expiry=expiry_str,
        dte_days=round(dte_days, 2),
        iv_pct=round(use_iv_pct, 2),
        delta=round(delta, 4),
        gamma=round(gamma, 6),
        vega_per_1pct=round(vega_1pct, 2),
        theta_per_unit_day=round(theta_unit_day, 2),
        theta_per_lot_day=round(theta_lot_day, 2),
        theta_per_lot_hour=round(theta_lot_hour, 2),
        overnight_decay_est_inr=overnight_loss,
        intrinsic_value=round(intrinsic, 2),
        extrinsic_time_value=round(extrinsic, 2),
        extrinsic_lot_inr=round(extrinsic * qty, 2),
        extrinsic_pct_of_premium=round(extrinsic_pct, 1),
        daily_decay_pct_of_premium=round(daily_decay_pct, 1),
        decay_severity=severity,
        decay_advisory=advisory,
    )


def evaluate_holding_decay_action(
    entry_time_ist_str: str,
    entry_premium: float,
    current_premium: float,
    entry_spot: float,
    current_spot: float,
    decay_profile: OptionDecayProfile,
    now: Optional[datetime] = None,
    trailing_activated: bool = False,
) -> Dict[str, Any]:
    """
    Continuously audits an open/held option position for Theta Decay erosion.
    Returns exact cumulative decay suffered (₹) and whether a `THETA_DECAY_EXIT` is required.
    """
    curr_dt = now or datetime.now(IST)
    if curr_dt.tzinfo is None:
        curr_dt = IST.localize(curr_dt)

    held_hours = 0.0
    try:
        clean_ts = entry_time_ist_str.replace(" IST", "").strip()
        ent_dt = IST.localize(datetime.strptime(clean_ts, "%Y-%m-%d %H:%M:%S"))
        held_hours = max(0.0, (curr_dt - ent_dt).total_seconds() / 3600.0)
    except Exception:
        held_hours = 0.25

    # Estimate cumulative decay bled during active market holding hours
    est_decay_bled_inr = round(abs(decay_profile.theta_per_lot_hour) * min(held_hours, 6.25), 2)
    pnl_pct = ((current_premium - entry_premium) / max(0.05, entry_premium)) * 100.0

    should_exit_for_decay = False
    exit_reason = ""

    # Rule 1: Expiry Day afternoon Gamma/Theta cliff (>= 14:15 IST on 0-DTE when not locked in trailing profit)
    ist_minutes = curr_dt.hour * 60 + curr_dt.minute
    if (
        decay_profile.dte_days <= 0.35
        and ist_minutes >= (14 * 60 + 15)
        and pnl_pct < 12.0
        and not trailing_activated
    ):
        should_exit_for_decay = True
        exit_reason = (
            f"EXPIRY_THETA_CLIFF_EXIT: 0-DTE post-14:15 IST losing ₹{abs(decay_profile.theta_per_lot_hour):.1f}/hr "
            f"with ₹{decay_profile.extrinsic_lot_inr:.0f} extrinsic time value collapsing toward zero."
        )

    # Rule 2: Stagnant underlying for >= 40 mins while High/Critical Theta bleeds premium negative
    elif (
        held_hours >= 0.67
        and decay_profile.decay_severity in ("HIGH_THETA_BLEED", "CRITICAL_EXPIRY_DECAY")
        and -14.0 < pnl_pct <= -4.5
        and abs(current_spot - entry_spot) / max(1.0, entry_spot) * 100.0 < 0.18
    ):
        should_exit_for_decay = True
        exit_reason = (
            f"STAGNANT_THETA_BLEED_EXIT: Held {held_hours*60:.0f}m with stagnant spot while Theta bled "
            f"~₹{est_decay_bled_inr:.0f} ({decay_profile.decay_severity})."
        )

    # Rule 3: Pre-close Overnight Theta Protection (>= 15:05 IST when not locked in trailing profit;
    # trailing-locked trades ride until trailing SL hits or 15:15 mandatory square-off)
    elif (
        ist_minutes >= (15 * 60 + 5)
        and pnl_pct < 10.0
        and not trailing_activated
        and (decay_profile.overnight_decay_est_inr >= 260.0 or decay_profile.dte_days <= 2.5)
    ):
        should_exit_for_decay = True
        exit_reason = (
            f"OVERNIGHT_THETA_PROTECTION_EXIT: Avoiding ₹{decay_profile.overnight_decay_est_inr:.0f} overnight/weekend "
            f"Theta decay burn before 15:30 close."
        )

    return {
        "held_minutes": round(held_hours * 60.0, 1),
        "estimated_theta_bled_inr": est_decay_bled_inr,
        "should_exit_for_decay": should_exit_for_decay,
        "decay_exit_reason": exit_reason,
        "profile": asdict(decay_profile),
    }
