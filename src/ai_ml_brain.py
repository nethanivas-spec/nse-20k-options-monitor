"""
5-Stage NSE Options Intelligence Brain (`Research & Analyze -> News Cross-Check -> Evaluation`):

- Stage 2 (`Research & Analyze`):
  * Trains `LightGBM` multi-horizon directional & volatility expansion model on NIFTY 50 history
  * Analyzes NSE Option Chain structure: PCR, Max Pain, Call OI Resistance Wall, Put OI Support Floor,
    ATM OI Buildup (`changeinOpenInterest`), NIFTY VWAP alignment, and Top-10 Heavyweight breadth
  * Scores affordable `CE` and `PE` strikes (ATM / 1-ITM / 1-OTM) within ₹20,000 principal

- Stage 3 (`News Cross-Check`):
  * Cross-checks directional bias (`CE` vs `PE`) against live NSE corporate announcements via `ProsusAI/finbert`

- Stage 4 (`Evaluation` — Market Charges + Theta Decay + Local `Qwen2.5` Final Verdict):
  * Evaluates exact BUY Market Charge + Projected SELL Market Charge
  * Evaluates exact Black-Scholes Theta Decay (`₹/day`, `₹/hr`, `Extrinsic %`, `Overnight Decay ₹`)
  * Runs `Qwen2.5` (GPU 7B-4bit on Colab Pro / CPU 1.5B on GitHub Actions) for final approval or veto.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

from .groww_broker import calculate_nse_option_charges, estimate_option_roundtrip_charges
from .theta_decay import analyze_option_decay

FEATURE_COLS = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "rsi_14",
    "macd_norm",
    "atr_pct_14",
    "ema9_21_spread",
    "dist_sma20_pct",
    "dist_sma50_pct",
    "bb_pos",
    "close_in_range",
]

SEVERE_RISK_KEYWORDS = (
    "circuit breaker", "trading halt", "war", "default", "emergency rate hike",
    "fraud", "sebi ban", "insolvency",
)


def build_nifty_features(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 60:
        return pd.DataFrame()
    out = df.copy()
    c = out["Close"]
    h = out["High"]
    l = out["Low"]
    o = out["Open"]

    out["ret_1d"] = c.pct_change(1) * 100.0
    out["ret_3d"] = c.pct_change(3) * 100.0
    out["ret_5d"] = c.pct_change(5) * 100.0

    delta = c.diff()
    up = delta.clip(lower=0.0).rolling(14).mean()
    down = (-delta.clip(upper=0.0)).rolling(14).mean().replace(0, 1e-9)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + (up / down)))

    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    out["ema9_21_spread"] = ((ema9 - ema21) / c) * 100.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_norm"] = ((macd - sig) / c) * 100.0

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_pct_14"] = (tr.rolling(14).mean() / c) * 100.0

    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    out["dist_sma20_pct"] = ((c - sma20) / sma20) * 100.0
    out["dist_sma50_pct"] = ((c - sma50) / sma50) * 100.0

    std20 = c.rolling(20).std().replace(0, 1e-6)
    out["bb_pos"] = ((c - (sma20 - 2 * std20)) / (4 * std20)).clip(-0.5, 1.5)
    out["close_in_range"] = ((c - l) / (h - l).replace(0, 1e-6)).clip(0.0, 1.0)

    # Targets for next session index expansion (>= +0.55% for CE expansion, <= -0.55% for PE expansion)
    next_open = o.shift(-1)
    up_move = ((h.shift(-1) - next_open) / next_open) * 100.0
    dn_move = ((next_open - l.shift(-1)) / next_open) * 100.0
    out["target_ce"] = ((up_move >= 0.55) & (up_move > dn_move)).astype(int)
    out["target_pe"] = ((dn_move >= 0.55) & (dn_move > up_move)).astype(int)
    return out


class NseOptionsBrain:
    """Executes Stage 2 (Research & Analyze), Stage 3 (News Cross-Check), and Stage 4 (Evaluation)."""

    def __init__(self, llm_mode: str = "auto") -> None:
        self.llm_mode = llm_mode
        self.ce_model: Optional[lgb.LGBMClassifier] = None
        self.pe_model: Optional[lgb.LGBMClassifier] = None
        self.latest_tech: Dict[str, float] = {}
        self._finbert_pipe = None
        self._qwen_tokenizer = None
        self._qwen_model = None
        self.active_stack_label = "LightGBM + FinBERT + Qwen2.5 + BSM Theta Engine"

    # ------------------------------------------------------------------
    # Stage 2: Research & Analyze (LightGBM + Option Chain OI + Heavyweights)
    # ------------------------------------------------------------------

    def train_nifty_models(self, hist_df: pd.DataFrame) -> str:
        feat = build_nifty_features(hist_df)
        if feat.empty:
            return "LightGBM training skipped (insufficient NIFTY history)"

        last_row = feat[FEATURE_COLS].iloc[-1]
        self.latest_tech = {k: round(float(last_row[k]), 3) for k in FEATURE_COLS if pd.notna(last_row[k])}

        train_df = feat.iloc[:-1].dropna(subset=FEATURE_COLS + ["target_ce", "target_pe"])
        if len(train_df) < 80:
            return f"LightGBM warmup ({len(train_df)} rows)"

        X = train_df[FEATURE_COLS]
        self.ce_model = lgb.LGBMClassifier(
            n_estimators=80, max_depth=3, num_leaves=7, min_child_samples=30,
            reg_alpha=1.0, reg_lambda=2.0, learning_rate=0.04, random_state=42, verbose=-1
        )
        self.pe_model = lgb.LGBMClassifier(
            n_estimators=80, max_depth=3, num_leaves=7, min_child_samples=30,
            reg_alpha=1.0, reg_lambda=2.0, learning_rate=0.04, random_state=42, verbose=-1
        )
        if train_df["target_ce"].nunique() == 2:
            self.ce_model.fit(X, train_df["target_ce"])
        else:
            self.ce_model = None
        if train_df["target_pe"].nunique() == 2:
            self.pe_model.fit(X, train_df["target_pe"])
        else:
            self.pe_model = None

        return f"LightGBM CE/PE models trained on {len(train_df)} NIFTY 50 sessions"

    def research_and_rank_strikes(
        self,
        spot_info: Dict[str, Any],
        chain_bundle: Dict[str, Any],
        ledger_max_lots_fn: Any,
    ) -> Dict[str, Any]:
        """
        Stage 2: Combines NIFTY 50 LightGBM probabilities, Spot vs VWAP, PCR, Max Pain,
        Call/Put OI walls, and Heavyweight Breadth to determine directional bias & rank strikes.
        """
        spot = float(spot_info["nifty50"])
        vwap = float(spot_info.get("nifty_vwap") or spot)
        chg_pct = float(spot_info.get("nifty_change_pct") or 0.0)
        vix = float(spot_info.get("india_vix") or 14.5)
        pcr = float(chain_bundle.get("pcr") or 1.0)
        atm = float(chain_bundle["atm_strike"])
        expiry = chain_bundle["expiry"]
        lot_size = int(chain_bundle["lot_size"])

        # Base ML probabilities
        p_ce = 0.48
        p_pe = 0.48
        if self.latest_tech and len(self.latest_tech) == len(FEATURE_COLS):
            x_now = pd.DataFrame([self.latest_tech])[FEATURE_COLS]
            if self.ce_model is not None:
                p_ce = 0.25 + 0.55 * float(self.ce_model.predict_proba(x_now)[0][1])
            if self.pe_model is not None:
                p_pe = 0.25 + 0.55 * float(self.pe_model.predict_proba(x_now)[0][1])

        # Intraday Spot vs VWAP + Option Chain PCR + OI Buildup confluence
        vwap_diff_pct = ((spot - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        hw_tot = max(1, int(spot_info.get("heavyweights_total") or 10))
        hw_green_ratio = float(spot_info.get("heavyweights_green") or 5) / hw_tot

        # Sum near-ATM OI change (Put writing vs Call writing)
        near_strikes = [s for s in chain_bundle["strikes"] if abs(s["strike"] - atm) <= 150]
        pe_oi_add = sum(int(s.get("pe_oi_chg") or 0) for s in near_strikes)
        ce_oi_add = sum(int(s.get("ce_oi_chg") or 0) for s in near_strikes)

        bull_boost = 0.0
        bear_boost = 0.0

        if vwap_diff_pct >= 0.10:
            bull_boost += 0.07
        elif vwap_diff_pct <= -0.10:
            bear_boost += 0.07

        if pcr >= 1.08:
            bull_boost += 0.06
        elif pcr <= 0.88:
            bear_boost += 0.06

        if pe_oi_add > ce_oi_add * 1.15 and pe_oi_add > 0:
            bull_boost += 0.05
        elif ce_oi_add > pe_oi_add * 1.15 and ce_oi_add > 0:
            bear_boost += 0.05

        if hw_green_ratio >= 0.65 and chg_pct >= 0.20:
            bull_boost += 0.05
        elif hw_green_ratio <= 0.35 and chg_pct <= -0.20:
            bear_boost += 0.05

        ce_score = float(np.clip(p_ce + bull_boost - (0.4 * bear_boost), 0.10, 0.92))
        pe_score = float(np.clip(p_pe + bear_boost - (0.4 * bull_boost), 0.10, 0.92))

        if max(ce_score, pe_score) < 0.54 or abs(ce_score - pe_score) < 0.04:
            bias = "NEUTRAL_RANGE"
        elif ce_score > pe_score:
            bias = "BULLISH_CE"
        else:
            bias = "BEARISH_PE"

        # Rank candidate CE & PE strikes around ATM (ATM, 1-ITM, 1-OTM) with full Fees + Theta Decay
        candidates: List[Dict[str, Any]] = []
        for s in chain_bundle["strikes"]:
            k = float(s["strike"])
            if abs(k - atm) > 150:
                continue
            for opt_type, dir_conf in (("CE", ce_score), ("PE", pe_score)):
                prem = float(s["ce_ltp"] if opt_type == "CE" else s["pe_ltp"])
                iv_val = float(s["ce_iv"] if opt_type == "CE" else s["pe_iv"]) or vix
                oi_val = int(s["ce_oi"] if opt_type == "CE" else s["pe_oi"])
                if prem < 45.0:  # Skip low-premium options where fixed ₹47.20 brokerage+GST eats >1.5%
                    continue

                lots = ledger_max_lots_fn(prem, lot_size)
                if lots <= 0:
                    continue
                qty = lots * lot_size

                decay = analyze_option_decay(
                    spot=spot,
                    strike=k,
                    premium=prem,
                    qty=qty,
                    expiry_str=expiry,
                    opt_type=opt_type,
                    iv_pct=iv_val,
                )
                # Efficiency score favors sweet-spot |Delta| in [0.45, 0.65] and lower daily decay %
                abs_delta = abs(decay.delta)
                delta_bonus = 0.06 if (0.45 <= abs_delta <= 0.66) else (-0.06 if abs_delta < 0.36 else 0.01)
                theta_penalty = min(0.14, max(0.0, (decay.daily_decay_pct_of_premium - 10.0) * 0.006))

                composite_score = round(float(np.clip(dir_conf + delta_bonus - theta_penalty, 0.05, 0.94)), 4)
                est_target_prem = round(prem * 1.30, 2)
                fees = estimate_option_roundtrip_charges(prem, est_target_prem, qty)

                candidates.append(
                    {
                        "contract": f"NIFTY {expiry} {int(k)} {opt_type}",
                        "underlying": "NIFTY",
                        "expiry": expiry,
                        "strike": k,
                        "option_type": opt_type,
                        "ltp": round(prem, 2),
                        "lot_size": lot_size,
                        "lots": lots,
                        "qty": qty,
                        "capital_required": round(prem * qty, 2),
                        "buy_charges": fees["buy_charges"],
                        "est_sell_charges": fees["sell_charges"],
                        "roundtrip_charges": fees["total_roundtrip_charges"],
                        "oi": oi_val,
                        "iv_pct": decay.iv_pct,
                        "delta": decay.delta,
                        "theta_lot_day": decay.theta_per_lot_day,
                        "theta_lot_hour": decay.theta_per_lot_hour,
                        "extrinsic_pct": decay.extrinsic_pct_of_premium,
                        "daily_decay_pct": decay.daily_decay_pct_of_premium,
                        "decay_severity": decay.decay_severity,
                        "decay_profile": asdict(decay),
                        "ml_win_prob": composite_score,
                    }
                )

        candidates.sort(key=lambda x: x["ml_win_prob"], reverse=True)
        summary = (
            f"Bias={bias} (CE={ce_score*100:.1f}%, PE={pe_score*100:.1f}%) | Spot vs VWAP={vwap_diff_pct:+.2f}% | "
            f"PCR={pcr:.2f} | Heavyweights Green={spot_info.get('heavyweights_green')}/{spot_info.get('heavyweights_total')} | "
            f"{len(candidates)} strikes affordable within ₹20,000."
        )
        return {
            "bias": bias,
            "ce_score": round(ce_score, 4),
            "pe_score": round(pe_score, 4),
            "vwap_diff_pct": round(vwap_diff_pct, 2),
            "candidates": candidates,
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Stage 3: News Cross-Check (`ProsusAI/finbert`)
    # ------------------------------------------------------------------

    def _ensure_finbert(self) -> Any:
        if self._finbert_pipe is not None:
            return self._finbert_pipe
        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            self._finbert_pipe = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                device=device,
                truncation=True,
                max_length=256,
            )
        except Exception:
            self._finbert_pipe = False
        return self._finbert_pipe

    def crosscheck_news(self, headlines: List[str], intended_option_type: str) -> Dict[str, Any]:
        """Cross-checks pulled NSE filings against intended option side (`CE` or `PE`)."""
        if not headlines:
            return {
                "sentiment": "neutral",
                "score": 0.0,
                "conflict": False,
                "severe_halt": False,
                "summary": "No adverse NSE corporate filings found; neutral news backdrop.",
            }

        joined = " ".join(headlines).lower()
        severe_halt = any(k in joined for k in SEVERE_RISK_KEYWORDS)

        pipe = self._ensure_finbert()
        avg_score = 0.0
        if pipe:
            try:
                preds = pipe(headlines[:6])
                vals = []
                for p in preds:
                    lbl = str(p.get("label", "neutral")).lower()
                    sc = float(p.get("score", 0.5))
                    vals.append(sc if lbl == "positive" else (-sc if lbl == "negative" else 0.0))
                avg_score = round(float(np.mean(vals)), 3) if vals else 0.0
            except Exception:
                avg_score = 0.0

        sentiment = "positive" if avg_score >= 0.22 else ("negative" if avg_score <= -0.22 else "neutral")
        opt = intended_option_type.upper()

        # Conflict check: Buying CALL into strongly negative news, or Buying PUT into strongly positive catalyst
        conflict = (opt == "CE" and avg_score <= -0.35) or (opt == "PE" and avg_score >= 0.35)
        summary = (
            f"FinBERT cross-checked {len(headlines)} NSE filings -> {sentiment.upper()} ({avg_score:+.2f}) | "
            f"Conflict with {opt}: {'YES (VETO)' if conflict else 'NO'}"
        )
        return {
            "sentiment": sentiment,
            "score": avg_score,
            "conflict": conflict,
            "severe_halt": severe_halt,
            "headlines": headlines[:4],
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Stage 4: Evaluation (Market Charges + Theta Decay + Qwen2.5 Verdict)
    # ------------------------------------------------------------------

    def _ensure_qwen(self) -> bool:
        if self.llm_mode == "finbert_only":
            self.active_stack_label = "LightGBM + FinBERT + BSM Theta Engine"
            return False
        if self._qwen_model is not None:
            return self._qwen_model is not False

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if torch.cuda.is_available():
                model_id = os.environ.get("QWEN_GPU_MODEL", "Qwen/Qwen2.5-7B-Instruct")
                kwargs: Dict[str, Any] = {"device_map": "auto"}
                try:
                    from transformers import BitsAndBytesConfig
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_quant_type="nf4",
                    )
                    tag = "Qwen2.5-7B-4bit-GPU"
                except Exception:
                    kwargs["torch_dtype"] = torch.float16
                    tag = "Qwen2.5-7B-FP16-GPU"
            else:
                model_id = os.environ.get("QWEN_CPU_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
                kwargs = {"torch_dtype": torch.float32, "low_cpu_mem_usage": True}
                tag = "Qwen2.5-1.5B-CPU"

            self._qwen_tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._qwen_model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
            self.active_stack_label = f"LightGBM + FinBERT + {tag} + BSM Theta"
            return True
        except Exception as exc:
            self._qwen_model = False
            self.active_stack_label = f"LightGBM + FinBERT + BSM Theta ({type(exc).__name__})"
            return False

    def evaluate_option_trade(
        self,
        research: Dict[str, Any],
        news_check: Dict[str, Any],
        cash_balance: float,
    ) -> Dict[str, Any]:
        """
        Stage 4: Final Risk, Market-Charge (BUY+SELL), and Theta-Decay Evaluation.
        """
        cands = research.get("candidates") or []
        if not cands:
            return {"action": "WAIT", "reason": "No NSE option contract met ₹20,000 lot & liquidity rules."}

        top = cands[0]
        contract = top["contract"]
        prem = float(top["ltp"])
        qty = int(top["qty"])
        win_prob = float(top["ml_win_prob"])

        sl_pct = 18.0
        tg_pct = 32.0
        sl_prem = round(prem * (1.0 - sl_pct / 100.0), 2)
        tg_prem = round(prem * (1.0 + tg_pct / 100.0), 2)

        buy_c = calculate_nse_option_charges(prem, qty, "BUY").total_charges
        sell_c_tg = calculate_nse_option_charges(tg_prem, qty, "SELL").total_charges
        sell_c_sl = calculate_nse_option_charges(sl_prem, qty, "SELL").total_charges

        net_reward = round(((tg_prem - prem) * qty) - (buy_c + sell_c_tg), 2)
        net_risk = round(((prem - sl_prem) * qty) + (buy_c + sell_c_sl), 2)
        rr_ratio = round(net_reward / max(1.0, net_risk), 2)

        # Hard Quantitative & Theta Guardrails
        if research.get("bias") == "NEUTRAL_RANGE":
            return {
                "action": "WAIT",
                "candidate": top,
                "reason": f"EVALUATION HOLD: NIFTY 50 is in NEUTRAL_RANGE — avoiding option buying so Theta (₹{abs(top['theta_lot_day']):.0f}/day) doesn't bleed ₹20K principal.",
            }

        if news_check.get("severe_halt") or news_check.get("conflict"):
            return {
                "action": "WAIT",
                "candidate": top,
                "reason": f"EVALUATION VETO: News cross-check conflicted with {contract} ({news_check.get('summary')}).",
            }

        if abs(float(top["delta"])) < 0.40:
            return {
                "action": "WAIT",
                "candidate": top,
                "reason": f"EVALUATION VETO: {contract} |Delta|={abs(top['delta']):.2f} (< 0.40) has poor spot participation vs Theta decay.",
            }

        if float(top["daily_decay_pct"]) > 26.0 and win_prob < 0.68:
            return {
                "action": "WAIT",
                "candidate": top,
                "reason": f"THETA VETO: {contract} decays {top['daily_decay_pct']:.1f}%/day (₹{abs(top['theta_lot_hour']):.1f}/hr) — too steep for {win_prob*100:.1f}% win prob.",
            }

        if win_prob < 0.58 or net_reward <= 250.0 or rr_ratio < 1.35:
            return {
                "action": "WAIT",
                "candidate": top,
                "reason": (
                    f"EVALUATION WAIT: {contract} WinProb={win_prob*100:.1f}% (need ≥58%), "
                    f"Net Reward ₹{net_reward:.0f} vs Net Risk ₹{net_risk:.0f} (R:R {rr_ratio}x after ₹{buy_c+sell_c_tg:.2f} BUY+SELL charges)."
                ),
            }

        # Stage 4 LLM Review (Gemini API if GEMINI_API_KEY is set -> else local Qwen2.5)
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        prompt = (
            "You are an NSE F&O Options Risk Evaluator managing ₹20,000 principal (Long Options only).\n"
            f"Contract: {contract} | Lot: {top['lots']}x{top['lot_size']}={qty} qty | Premium: ₹{prem:.2f} (Outlay ₹{top['capital_required']:,.2f} / Cash ₹{cash_balance:,.2f})\n"
            f"Stage 2 Research: {research['summary']} | Composite WinProb: {win_prob*100:.1f}%\n"
            f"Stage 3 News Cross-Check (FinBERT): {news_check['summary']}\n"
            f"Market Charges: BUY=₹{buy_c:.2f}, SELL=₹{sell_c_tg:.2f}, Total=₹{buy_c+sell_c_tg:.2f}\n"
            f"Greeks & Decay: Delta={top['delta']:.2f}, IV={top['iv_pct']}%, Theta=₹{top['theta_lot_day']:.0f}/day (₹{top['theta_lot_hour']:.1f}/hr), "
            f"Extrinsic={top['extrinsic_pct']}%, DecaySeverity={top['decay_severity']}\n"
            f"Net Reward @ +{tg_pct:.0f}%: +₹{net_reward:.0f} | Net Risk @ -{sl_pct:.0f}%: -₹{net_risk:.0f} (R:R {rr_ratio}x)\n\n"
            'Reply ONLY with JSON: {"action":"BUY" or "WAIT","sl_pct":18,"target_pct":32,"reason":"1 concise sentence"}'
        )

        if gemini_key:
            for gemini_model in (os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"), "gemini-3.5-flash-lite"):
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_key}"
                    resp = requests.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 140},
                        },
                        timeout=12,
                    )
                    resp.raise_for_status()
                    reply = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    m = re.search(r"\{[\s\S]*\}", reply)
                    if m:
                        obj = json.loads(m.group(0))
                        act = str(obj.get("action", "WAIT")).upper()
                        sl_p = float(np.clip(float(obj.get("sl_pct", sl_pct)), 12.0, 18.0))
                        tg_p = float(np.clip(float(obj.get("target_pct", tg_pct)), 24.0, 48.0))
                        self.active_stack_label = f"LightGBM + FinBERT + {gemini_model} + BSM Theta"
                        return {
                            "action": "BUY" if act == "BUY" else "WAIT",
                            "candidate": top,
                            "sl_premium": round(prem * (1.0 - sl_p / 100.0), 2),
                            "target_premium": round(prem * (1.0 + tg_p / 100.0), 2),
                            "reason": f"[{self.active_stack_label}] {obj.get('reason', 'Approved option setup.')}",
                        }
                except Exception:
                    continue
            # Fail-closed on CPU if Gemini API is configured but unreachable (avoid OOM loading local Qwen on CI)
            return {
                "action": "WAIT",
                "candidate": top,
                "reason": "EVALUATION HOLD (Fail-Closed): Gemini API unreachable; skipping trade rather than loading heavy local LLM on CPU.",
            }

        if self._ensure_qwen():
            try:
                import torch

                messages = [
                    {"role": "system", "content": "Output valid compact JSON only. Account for NSE option charges and Theta decay."},
                    {"role": "user", "content": prompt},
                ]
                txt = self._qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inp = self._qwen_tokenizer([txt], return_tensors="pt").to(self._qwen_model.device)
                with torch.no_grad():
                    gen = self._qwen_model.generate(**inp, max_new_tokens=110, temperature=0.1, do_sample=False)
                reply = self._qwen_tokenizer.decode(gen[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
                m = re.search(r"\{[\s\S]*\}", reply)
                if m:
                    obj = json.loads(m.group(0))
                    act = str(obj.get("action", "WAIT")).upper()
                    sl_p = float(np.clip(float(obj.get("sl_pct", sl_pct)), 12.0, 22.0))
                    tg_p = float(np.clip(float(obj.get("target_pct", tg_pct)), 24.0, 48.0))
                    return {
                        "action": "BUY" if act == "BUY" else "WAIT",
                        "candidate": top,
                        "sl_premium": round(prem * (1.0 - sl_p / 100.0), 2),
                        "target_premium": round(prem * (1.0 + tg_p / 100.0), 2),
                        "reason": f"[{self.active_stack_label}] {obj.get('reason', 'Approved option setup.')}",
                    }
            except Exception:
                pass

        return {
            "action": "BUY",
            "candidate": top,
            "sl_premium": sl_prem,
            "target_premium": tg_prem,
            "reason": (
                f"[{self.active_stack_label}] Approved {contract}: WinProb {win_prob*100:.1f}%, "
                f"Delta {top['delta']:.2f}, Theta ₹{top['theta_lot_hour']:.1f}/hr ({top['decay_severity']}), "
                f"Net R:R {rr_ratio}x after ₹{buy_c+sell_c_tg:.2f} BUY+SELL charges."
            ),
        }
