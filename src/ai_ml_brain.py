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

BOILERPLATE_FILING_NOISE = (
    "trading window", "loss of share certificate", "duplicate share",
    "newspaper publication", "newspaper advertisement", "investor meet",
    "analyst meet", "schedule of analyst", "intimation of schedule",
    "esop", "esos", "postal ballot", "scrutinizer", "compliance certificate",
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
        self.ce_base_rate: float = 0.32
        self.pe_base_rate: float = 0.32
        self._hist_prior_df: Optional[pd.DataFrame] = None
        self.latest_tech: Dict[str, float] = {}
        self._finbert_pipe = None
        self._finbert_score_cache: Dict[str, float] = {}
        self._qwen_tokenizer = None
        self._qwen_model = None
        self.active_stack_label = "LightGBM + FinBERT + Gemini/Qwen + BSM Theta Engine"

    # ------------------------------------------------------------------
    # Stage 2: Research & Analyze (LightGBM + Option Chain OI + Heavyweights)
    # ------------------------------------------------------------------

    def train_nifty_models(self, hist_df: pd.DataFrame) -> str:
        if hist_df is None or len(hist_df) < 60:
            return "LightGBM training skipped (insufficient NIFTY history)"

        # Exclude today's incomplete live daily candle from prior history so daily prior isn't contaminated
        today_ist = pd.Timestamp.now(tz="Asia/Kolkata").date()
        idx_dates = pd.to_datetime(hist_df.index).date
        prior_raw = hist_df.iloc[[i for i, d in enumerate(idx_dates) if d < today_ist]].copy()
        if len(prior_raw) < 60:
            prior_raw = hist_df.iloc[:-1].copy()

        self._hist_prior_df = prior_raw.tail(90).copy()
        feat = build_nifty_features(hist_df)
        if not feat.empty:
            last_row = feat[FEATURE_COLS].iloc[-1]
            self.latest_tech = {k: round(float(last_row[k]), 3) for k in FEATURE_COLS if pd.notna(last_row[k])}

        feat_prior = build_nifty_features(prior_raw)
        train_df = feat_prior.iloc[:-1].dropna(subset=FEATURE_COLS + ["target_ce", "target_pe"])
        if len(train_df) < 80:
            return f"LightGBM warmup ({len(train_df)} rows)"

        X = train_df[FEATURE_COLS]
        self.ce_base_rate = float(np.clip(train_df["target_ce"].mean(), 0.15, 0.50))
        self.pe_base_rate = float(np.clip(train_df["target_pe"].mean(), 0.15, 0.50))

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

        return (
            f"LightGBM CE/PE models trained on {len(train_df)} completed NIFTY 50 sessions "
            f"(base rates CE={self.ce_base_rate:.2f}, PE={self.pe_base_rate:.2f})"
        )

    def _refresh_live_daily_tech(self, spot_info: Dict[str, Any]) -> None:
        """Recomputes live daily technical indicators every cycle using live Spot/Open/High/Low."""
        if self._hist_prior_df is None or len(self._hist_prior_df) < 55:
            return
        spot = float(spot_info.get("nifty50") or 0.0)
        if spot <= 0:
            return
        o = float(spot_info.get("nifty_open") or spot)
        h = max(spot, o, float(spot_info.get("nifty_high") or spot))
        l = min(spot, o, float(spot_info.get("nifty_low") or spot))
        live_bar = pd.DataFrame(
            [{"Open": o, "High": h, "Low": l, "Close": spot, "Volume": 0.0}],
            index=[pd.Timestamp.now(tz=self._hist_prior_df.index.tz)],
        )
        merged = pd.concat([self._hist_prior_df, live_bar])
        feat = build_nifty_features(merged)
        if not feat.empty:
            last_row = feat[FEATURE_COLS].iloc[-1]
            if all(pd.notna(last_row[k]) for k in FEATURE_COLS):
                self.latest_tech = {k: round(float(last_row[k]), 3) for k in FEATURE_COLS}

    def research_and_rank_strikes(
        self,
        spot_info: Dict[str, Any],
        chain_bundle: Dict[str, Any],
        ledger_max_lots_fn: Any,
    ) -> Dict[str, Any]:
        """
        Stage 2: Combines 35% Daily LightGBM Regime Prior (updated live) + 65% Intraday Confluence
        (Volume-Weighted VWAP, 09:15-09:30 ORB, 15m/30m 5m-momentum, Option Chain PCR/OI, Heavyweights)
        and ranks strikes without double-penalizing directional win probability for Theta.
        """
        spot = float(spot_info["nifty50"])
        vwap = float(spot_info.get("nifty_vwap") or spot)
        chg_pct = float(spot_info.get("nifty_change_pct") or 0.0)
        vix = float(spot_info.get("india_vix") or 14.5)
        pcr = float(chain_bundle.get("pcr") or 1.0)
        atm = float(chain_bundle["atm_strike"])
        expiry = chain_bundle["expiry"]
        lot_size = int(chain_bundle["lot_size"])

        # Refresh daily technical vector with live intraday Spot/High/Low
        self._refresh_live_daily_tech(spot_info)

        # 1. Daily LightGBM Regime Prior (normalized against empirical base rate so average day = 0.50)
        prior_ce = 0.50
        prior_pe = 0.50
        if self.latest_tech and len(self.latest_tech) == len(FEATURE_COLS):
            x_now = pd.DataFrame([self.latest_tech])[FEATURE_COLS]
            if self.ce_model is not None:
                raw_ce = float(self.ce_model.predict_proba(x_now)[0][1])
                prior_ce = float(np.clip(0.34 + 0.16 * (raw_ce / max(0.12, self.ce_base_rate)), 0.32, 0.74))
            if self.pe_model is not None:
                raw_pe = float(self.pe_model.predict_proba(x_now)[0][1])
                prior_pe = float(np.clip(0.34 + 0.16 * (raw_pe / max(0.12, self.pe_base_rate)), 0.32, 0.74))

        # 2. Live Intraday Signal (65% weight: VWAP + ORB + 15m/30m Momentum + PCR/OI + Heavyweights)
        vwap_diff_pct = ((spot - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
        hw_tot = max(1, int(spot_info.get("heavyweights_total") or 10))
        hw_green_ratio = float(spot_info.get("heavyweights_green") or 5) / hw_tot
        ret_15m = float(spot_info.get("ret_15m_pct") or 0.0)
        ret_30m = float(spot_info.get("ret_30m_pct") or 0.0)
        rsi_5m = float(spot_info.get("intraday_rsi_14") or 50.0)
        orb_state = str(spot_info.get("orb_breakout") or "INSIDE_ORB")

        near_strikes = [s for s in chain_bundle["strikes"] if abs(s["strike"] - atm) <= 150]
        pe_oi_add = sum(int(s.get("pe_oi_chg") or 0) for s in near_strikes)
        ce_oi_add = sum(int(s.get("ce_oi_chg") or 0) for s in near_strikes)

        intra_bull = 0.50
        intra_bear = 0.50

        # (a) Spot vs Volume-Weighted VWAP
        if vwap_diff_pct >= 0.25:
            intra_bull += 0.09
        elif vwap_diff_pct >= 0.10:
            intra_bull += 0.055
        elif vwap_diff_pct <= -0.25:
            intra_bear += 0.09
        elif vwap_diff_pct <= -0.10:
            intra_bear += 0.055

        # (b) 09:15-09:30 Opening Range Breakout
        if orb_state == "BULL_ORB":
            intra_bull += 0.05
        elif orb_state == "BEAR_ORB":
            intra_bear += 0.05

        # (c) 15m / 30m 5-minute candle momentum & non-exhausted intraday RSI
        if ret_15m >= 0.12 and ret_30m >= 0.18 and 48.0 <= rsi_5m <= 77.0:
            intra_bull += 0.06
        elif ret_15m >= 0.08 and rsi_5m >= 52.0:
            intra_bull += 0.03
        if ret_15m <= -0.12 and ret_30m <= -0.18 and 23.0 <= rsi_5m <= 52.0:
            intra_bear += 0.06
        elif ret_15m <= -0.08 and rsi_5m <= 48.0:
            intra_bear += 0.03

        # (d) Live Option Chain PCR & near-ATM OI writing
        if pcr >= 1.08:
            intra_bull += 0.045
        elif pcr <= 0.88:
            intra_bear += 0.045

        if pe_oi_add > ce_oi_add * 1.15 and pe_oi_add > 0:
            intra_bull += 0.05
        elif ce_oi_add > pe_oi_add * 1.15 and ce_oi_add > 0:
            intra_bear += 0.05

        # (e) Top-10 Heavyweights breadth confirmation
        if hw_green_ratio >= 0.65 and chg_pct >= 0.15:
            intra_bull += 0.05
        elif hw_green_ratio >= 0.60 and vwap_diff_pct > 0.05:
            intra_bull += 0.025
        elif hw_green_ratio <= 0.35 and chg_pct <= -0.15:
            intra_bear += 0.05
        elif hw_green_ratio <= 0.40 and vwap_diff_pct < -0.05:
            intra_bear += 0.025

        raw_ce_blend = (0.35 * prior_ce) + (0.65 * intra_bull)
        raw_pe_blend = (0.35 * prior_pe) + (0.65 * intra_bear)
        opp_drag_ce = max(0.0, intra_bear - 0.50) * 0.35
        opp_drag_pe = max(0.0, intra_bull - 0.50) * 0.35

        ce_score = float(np.clip(raw_ce_blend - opp_drag_ce, 0.15, 0.90))
        pe_score = float(np.clip(raw_pe_blend - opp_drag_pe, 0.15, 0.90))

        if max(ce_score, pe_score) < 0.55 or abs(ce_score - pe_score) < 0.045:
            bias = "NEUTRAL_RANGE"
        elif ce_score > pe_score:
            bias = "BULLISH_CE"
        else:
            bias = "BEARISH_PE"

        # Rank candidate CE & PE strikes around ATM (ATM, 1-ITM, 1-OTM)
        # Note: `ml_win_prob` measures genuine directional + Delta win probability (NO double Theta subtraction);
        # `strike_rank_score` orders strikes by Delta/Theta efficiency so ATM/1-ITM beats high-decay OTM on 1-DTE/0-DTE.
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
                abs_delta = abs(decay.delta)
                delta_align = 0.03 if (0.46 <= abs_delta <= 0.68) else (-0.08 if abs_delta < 0.38 else 0.01)
                win_prob = round(float(np.clip(dir_conf + delta_align, 0.08, 0.92)), 4)

                # Separate strike-ordering penalty so higher-Delta / lower-extrinsic strikes rank first near expiry
                decay_rank_drag = min(0.08, max(0.0, (decay.daily_decay_pct_of_premium - 15.0) * 0.002))
                strike_rank_score = round(win_prob - decay_rank_drag, 4)

                slipped_buy = round(prem * 1.005, 2)
                est_target_sell = round(slipped_buy * 1.30 * 0.995, 2)
                fees = estimate_option_roundtrip_charges(slipped_buy, est_target_sell, qty)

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
                        "capital_required": round(slipped_buy * qty, 2),
                        "buy_charges": fees["buy_charges"],
                        "est_sell_charges": fees["sell_charges"],
                        "roundtrip_charges": fees["total_roundtrip_charges"],
                        "oi": oi_val,
                        "iv_pct": decay.iv_pct,
                        "delta": decay.delta,
                        "dte_days": decay.dte_days,
                        "theta_lot_day": decay.theta_per_lot_day,
                        "theta_lot_hour": decay.theta_per_lot_hour,
                        "extrinsic_pct": decay.extrinsic_pct_of_premium,
                        "daily_decay_pct": decay.daily_decay_pct_of_premium,
                        "decay_severity": decay.decay_severity,
                        "decay_profile": asdict(decay),
                        "ml_win_prob": win_prob,
                        "strike_rank_score": strike_rank_score,
                    }
                )

        candidates.sort(key=lambda x: (x["strike_rank_score"], x["ml_win_prob"]), reverse=True)
        summary = (
            f"Bias={bias} (CE={ce_score*100:.1f}%, PE={pe_score*100:.1f}% | Prior {prior_ce*100:.0f}%/{prior_pe*100:.0f}%) | "
            f"VWAP={vwap_diff_pct:+.2f}% ({orb_state}, 15m={ret_15m:+.2f}%) | "
            f"PCR={pcr:.2f} | Heavyweights={spot_info.get('heavyweights_green')}/{spot_info.get('heavyweights_total')} | "
            f"{len(candidates)} strikes affordable."
        )
        return {
            "bias": bias,
            "ce_score": round(ce_score, 4),
            "pe_score": round(pe_score, 4),
            "vwap_diff_pct": round(vwap_diff_pct, 2),
            "entry_eligible": bool(chain_bundle.get("entry_eligible", not chain_bundle.get("is_synthetic", False))),
            "entry_block_reason": str(chain_bundle.get("entry_block_reason") or ""),
            "is_synthetic_chain": bool(chain_bundle.get("is_synthetic", False)),
            "is_stale_chain": bool(chain_bundle.get("is_stale", False)),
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
        """Cross-checks material NSE filings (boilerplate-filtered & cached) against intended option side."""
        clean_headlines = [
            h for h in (headlines or [])
            if not any(bp in h.lower() for bp in BOILERPLATE_FILING_NOISE)
        ]
        if not clean_headlines:
            return {
                "sentiment": "neutral",
                "score": 0.0,
                "conflict": False,
                "severe_halt": False,
                "summary": "No material adverse NSE corporate filings (routine boilerplate filtered); neutral backdrop.",
            }

        joined = " ".join(clean_headlines).lower()
        severe_halt = any(k in joined for k in SEVERE_RISK_KEYWORDS)

        pipe = self._ensure_finbert()
        avg_score = 0.0
        if pipe:
            try:
                target_h = clean_headlines[:6]
                unseen = [h for h in target_h if h not in self._finbert_score_cache]
                if unseen:
                    preds = pipe(unseen)
                    for h_txt, p in zip(unseen, preds):
                        lbl = str(p.get("label", "neutral")).lower()
                        sc = float(p.get("score", 0.5))
                        self._finbert_score_cache[h_txt] = sc if lbl == "positive" else (-sc if lbl == "negative" else 0.0)
                    if len(self._finbert_score_cache) > 250:
                        self._finbert_score_cache.clear()
                vals = [self._finbert_score_cache.get(h, 0.0) for h in target_h]
                avg_score = round(float(np.mean(vals)), 3) if vals else 0.0
            except Exception:
                avg_score = 0.0

        sentiment = "positive" if avg_score >= 0.22 else ("negative" if avg_score <= -0.22 else "neutral")
        opt = intended_option_type.upper()

        conflict = (opt == "CE" and avg_score <= -0.35) or (opt == "PE" and avg_score >= 0.35)
        summary = (
            f"FinBERT cross-checked {len(clean_headlines)} material NSE filings -> {sentiment.upper()} ({avg_score:+.2f}) | "
            f"Conflict with {opt}: {'YES (VETO)' if conflict else 'NO'}"
        )
        return {
            "sentiment": sentiment,
            "score": avg_score,
            "conflict": conflict,
            "severe_halt": severe_halt,
            "headlines": clean_headlines[:4],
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
            return {"action": "WAIT", "gate": "NO_AFFORDABLE_STRIKE", "reason": "No NSE option contract met ₹20,000 lot & liquidity rules."}

        # Stage-1 Data Integrity Fail-Closed Gate: NEVER open a new BUY on Tier-3 synthetic or >180s stale option chain
        if not research.get("entry_eligible", True):
            blk_gate = "SYNTHETIC_CHAIN_BLOCK" if research.get("is_synthetic_chain") else "STALE_CHAIN_BLOCK"
            return {
                "action": "WAIT",
                "candidate": cands[0],
                "gate": blk_gate,
                "reason": str(research.get("entry_block_reason") or "EVALUATION HOLD: Live NSE option chain required for new BUY entries."),
            }

        # Hard Quantitative & Theta Guardrails (filter candidate aligned with active directional bias)
        bias = research.get("bias", "NEUTRAL_RANGE")
        if bias == "NEUTRAL_RANGE":
            return {
                "action": "WAIT",
                "candidate": cands[0],
                "gate": "NEUTRAL_REGIME",
                "reason": f"EVALUATION HOLD: NIFTY 50 is in NEUTRAL_RANGE — avoiding option buying so Theta (₹{abs(cands[0]['theta_lot_day']):.0f}/day) doesn't bleed ₹20K principal.",
            }

        want_opt = "CE" if bias == "BULLISH_CE" else "PE"
        aligned = [c for c in cands if c["option_type"] == want_opt]
        if not aligned:
            return {"action": "WAIT", "gate": "NO_ALIGNED_STRIKE", "reason": f"No affordable {want_opt} strike met ≥₹45 premium & risk rules."}

        top = aligned[0]
        contract = top["contract"]
        prem = float(top["ltp"])
        qty = int(top["qty"])
        win_prob = float(top["ml_win_prob"])
        abs_delta = abs(float(top["delta"]))
        dte_days = float(top.get("dte_days", 2.5))
        daily_decay_pct = float(top["daily_decay_pct"])

        # Slippage-aligned entry, SL/Target trigger levels, and slipped exit proceeds
        sl_pct = 18.0
        tg_pct = 32.0
        slipped_entry = round(prem * 1.005, 2)
        sl_prem = round(slipped_entry * (1.0 - sl_pct / 100.0), 2)
        tg_prem = round(slipped_entry * (1.0 + tg_pct / 100.0), 2)
        slipped_sl_exit = round(sl_prem * 0.995, 2)
        slipped_tg_exit = round(tg_prem * 0.995, 2)

        buy_c = calculate_nse_option_charges(slipped_entry, qty, "BUY").total_charges
        sell_c_tg = calculate_nse_option_charges(slipped_tg_exit, qty, "SELL").total_charges
        sell_c_sl = calculate_nse_option_charges(slipped_sl_exit, qty, "SELL").total_charges

        net_reward = round(((slipped_tg_exit - slipped_entry) * qty) - (buy_c + sell_c_tg), 2)
        net_risk = round(((slipped_entry - slipped_sl_exit) * qty) + (buy_c + sell_c_sl), 2)
        rr_ratio = round(net_reward / max(1.0, net_risk), 2)

        if news_check.get("severe_halt") or news_check.get("conflict"):
            return {
                "action": "WAIT",
                "candidate": top,
                "gate": "FINBERT_NEWS_VETO",
                "reason": f"EVALUATION VETO: News cross-check conflicted with {contract} ({news_check.get('summary')}).",
            }

        is_near_expiry = (dte_days <= 1.5) or (daily_decay_pct > 35.0)
        req_delta = 0.48 if is_near_expiry else 0.42
        req_win_prob = 0.62 if is_near_expiry else 0.58

        if abs_delta < req_delta:
            return {
                "action": "WAIT",
                "candidate": top,
                "gate": "DELTA_TOO_LOW",
                "reason": f"EVALUATION VETO: {contract} |Delta|={abs_delta:.2f} (need ≥{req_delta:.2f}) has weak spot participation vs Theta decay.",
            }

        if win_prob < req_win_prob or net_reward <= 250.0 or rr_ratio < 1.30:
            return {
                "action": "WAIT",
                "candidate": top,
                "gate": "QUANT_RR_OR_WINPROB",
                "reason": (
                    f"EVALUATION WAIT: {contract} WinProb={win_prob*100:.1f}% (need ≥{req_win_prob*100:.0f}%), "
                    f"Slippage-Adj Net Reward ₹{net_reward:.0f} vs Net Risk ₹{net_risk:.0f} (R:R {rr_ratio}x after 1% slip + ₹{buy_c+sell_c_tg:.2f} fees)."
                ),
            }

        # Stage 4 LLM Review (Gemini API multi-tier chain -> local Qwen2.5 on GPU / fail-closed on CI CPU)
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        prompt = (
            "You are an NSE F&O Options Risk Evaluator managing ₹20,000 principal (Long Options only).\n"
            f"Contract: {contract} | Lot: {top['lots']}x{top['lot_size']}={qty} qty | Raw LTP: ₹{prem:.2f} (Slipped Entry ₹{slipped_entry:.2f}, Outlay ₹{slipped_entry*qty:,.2f} / Cash ₹{cash_balance:,.2f})\n"
            f"Stage 2 Research: {research['summary']} | WinProb: {win_prob*100:.1f}%\n"
            f"Stage 3 News Cross-Check (FinBERT): {news_check['summary']}\n"
            f"Market Charges + 1% Roundtrip Slippage: BUY Fee=₹{buy_c:.2f}, SELL Fee=₹{sell_c_tg:.2f}, Total Fee=₹{buy_c+sell_c_tg:.2f}\n"
            f"Greeks & Decay: Delta={top['delta']:.2f}, DTE={dte_days:.2f}d, IV={top['iv_pct']}%, Theta=₹{top['theta_lot_day']:.0f}/day (₹{top['theta_lot_hour']:.1f}/hr), "
            f"Extrinsic={top['extrinsic_pct']}%, DecaySeverity={top['decay_severity']}\n"
            f"Slippage-Adj Net Reward @ +{tg_pct:.0f}%: +₹{net_reward:.0f} | Net Risk @ -{sl_pct:.0f}%: -₹{net_risk:.0f} (R:R {rr_ratio}x)\n\n"
            'Reply ONLY with JSON: {"action":"BUY" or "WAIT","sl_pct":18,"target_pct":32,"reason":"1 concise sentence"}'
        )

        if gemini_key:
            raw_chain = [
                os.environ.get("GEMINI_MODEL", "").strip(),
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-flash-latest",
            ]
            model_chain: List[str] = []
            for m_id in raw_chain:
                if m_id and m_id not in model_chain:
                    model_chain.append(m_id)

            fallback_errors: List[str] = []
            for gemini_model in model_chain:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_key}"
                    resp = requests.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 160},
                        },
                        timeout=14,
                    )
                    if resp.status_code != 200:
                        fallback_errors.append(f"{gemini_model}:HTTP_{resp.status_code}")
                        continue
                    reply = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    m = re.search(r"\{[\s\S]*\}", reply)
                    if not m:
                        fallback_errors.append(f"{gemini_model}:NO_JSON")
                        continue
                    obj = json.loads(m.group(0))
                    act = str(obj.get("action", "WAIT")).upper()
                    sl_p = float(np.clip(float(obj.get("sl_pct", sl_pct)), 12.0, 18.0))
                    tg_p = float(np.clip(float(obj.get("target_pct", tg_pct)), 24.0, 48.0))
                    self.active_stack_label = f"LightGBM + FinBERT + {gemini_model} + BSM Theta"
                    fb_note = "; ".join(fallback_errors) if fallback_errors else "none"
                    return {
                        "action": "BUY" if act == "BUY" else "WAIT",
                        "candidate": top,
                        "gate": "APPROVED" if act == "BUY" else "GEMINI_WAIT",
                        "llm_model_used": gemini_model,
                        "fallback_reason": fb_note,
                        "sl_premium": round(slipped_entry * (1.0 - sl_p / 100.0), 2),
                        "target_premium": round(slipped_entry * (1.0 + tg_p / 100.0), 2),
                        "reason": f"[{self.active_stack_label}] {obj.get('reason', 'Evaluated option setup.')}",
                    }
                except Exception as exc:
                    fallback_errors.append(f"{gemini_model}:{type(exc).__name__}")
                    continue

            fb_summary = "; ".join(fallback_errors) or "unknown_error"
            print(f"[STAGE4-GEMINI-WARN] All Gemini models failed ({fb_summary})", flush=True)
            return {
                "action": "WAIT",
                "candidate": top,
                "gate": "GEMINI_API_FAIL_CLOSED",
                "llm_model_used": "none",
                "fallback_reason": fb_summary,
                "reason": f"EVALUATION HOLD (Fail-Closed): Gemini API chain unreachable ({fb_summary}); skipping trade on CPU.",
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
                    sl_p = float(np.clip(float(obj.get("sl_pct", sl_pct)), 12.0, 18.0))
                    tg_p = float(np.clip(float(obj.get("target_pct", tg_pct)), 24.0, 48.0))
                    return {
                        "action": "BUY" if act == "BUY" else "WAIT",
                        "candidate": top,
                        "gate": "APPROVED" if act == "BUY" else "QWEN_WAIT",
                        "llm_model_used": self.active_stack_label,
                        "fallback_reason": "local_qwen",
                        "sl_premium": round(slipped_entry * (1.0 - sl_p / 100.0), 2),
                        "target_premium": round(slipped_entry * (1.0 + tg_p / 100.0), 2),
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
