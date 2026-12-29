"""
Autonomous 5-Stage NSE Options Orchestrator (Principal: ₹20,000 | Focus: NSE).

Executes the exact 5-step workflow every cycle:
  1. Pull Data & Verify (Live NIFTY 50, History, NSE V3 Option Chain, Lot Size)
  2. Research & Analyze (LightGBM + Option Chain PCR/MaxPain/OI Walls + Heavyweights)
  3. News Cross-Check (NSE Corporate Filings via ProsusAI/finbert)
  4. Evaluation (BUY + SELL Market Charges + Black-Scholes Theta Decay + Qwen2.5)
  5. Action (Execute BUY / Theta-Decay EXIT / SL-Target EXIT / HOLD & Encrypt Snapshot)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from .ai_ml_brain import NseOptionsBrain
from .crypto_publisher import save_encrypted_json
from .daily_report import format_public_markdown_summary, generate_report_for_date
from .groww_broker import GrowwOptionsLedger, now_ist, today_ist_str
from .mcp_market_client import NseBseMcpClient
from .signal_tracker import SignalTracker

MAX_TRADES_PER_DAY = 2
DAILY_MAX_LOSS_INR = -1200.0  # Max -6% of ₹20,000 principal in any single session
HOLD_NEWS_TIMEOUT_SEC = 5.0   # Tight timeout so a hung news call cannot stall the 20s SL poll


def parse_hhmm_to_minutes(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def current_ist_minutes() -> int:
    dt = now_ist()
    return dt.hour * 60 + dt.minute


def git_sync_encrypted_state(
    repo_root: Path,
    commit_msg: str,
    max_retries: int = 1,
    include_cycles: bool = False,
) -> bool:
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            enc_web = repo_root / "docs" / "encrypted_state.json"
            enc_led = repo_root / "data" / "ledger.enc"
            web_bytes = enc_web.read_bytes() if enc_web.exists() else None
            led_bytes = enc_led.read_bytes() if enc_led.exists() else None

            cycles_dir = repo_root / "data" / "cycles"
            signals_dir = repo_root / "data" / "signals"
            reports_dir = repo_root / "data" / "reports"
            extra_backups: dict[Path, bytes] = {}
            if include_cycles:
                for extra_dir in (cycles_dir, signals_dir, reports_dir):
                    if extra_dir.exists():
                        for ef in extra_dir.glob("*.enc"):
                            extra_backups[ef] = ef.read_bytes()

            # Abort any interrupted rebase and sync cleanly with origin/main so state pushes never conflict
            subprocess.run(["git", "rebase", "--abort"], cwd=repo_root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            fetch = subprocess.run(["git", "fetch", "origin", "main"], cwd=repo_root, capture_output=True, text=True)
            if fetch.returncode != 0:
                raise RuntimeError(f"git fetch origin main failed (rc={fetch.returncode})")
            subprocess.run(["git", "reset", "--mixed", "origin/main"], cwd=repo_root, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if web_bytes is not None:
                enc_web.parent.mkdir(parents=True, exist_ok=True)
                enc_web.write_bytes(web_bytes)
            if led_bytes is not None:
                enc_led.parent.mkdir(parents=True, exist_ok=True)
                enc_led.write_bytes(led_bytes)
            if include_cycles:
                for ef, ebytes in extra_backups.items():
                    ef.parent.mkdir(parents=True, exist_ok=True)
                    ef.write_bytes(ebytes)

            subprocess.run(["git", "add", "docs/encrypted_state.json", "data/ledger.enc"], cwd=repo_root, check=True)
            if include_cycles:
                for extra_dir_name, extra_dir in (("data/cycles", cycles_dir), ("data/signals", signals_dir), ("data/reports", reports_dir)):
                    if extra_dir.exists():
                        subprocess.run(["git", "add", extra_dir_name], cwd=repo_root, check=False)
            diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root)
            if diff.returncode == 0:
                return True
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=repo_root, check=True)
            subprocess.run(["git", "push", "origin", "HEAD:main"], cwd=repo_root, check=True)
            print(f"[GIT-SYNC] {commit_msg}", flush=True)
            return True
        except Exception as exc:
            print(f"[GIT-SYNC-ERR] attempt {attempt + 1}/{attempts}: {exc}", flush=True)
            if attempt + 1 < attempts:
                time.sleep(2.0 * (2 ** attempt))
    return False


class NseOptionsOrchestrator:
    def __init__(
        self,
        repo_root: Path,
        passcode: str,
        state_dir: Optional[Path] = None,
        llm_mode: str = "auto",
        git_auto_push: bool = False,
        allow_new_entries: bool = True,
    ) -> None:
        self.repo_root = repo_root
        self.passcode = passcode
        self.state_dir = state_dir or (repo_root / "data")
        self.encrypted_web_path = repo_root / "docs" / "encrypted_state.json"
        self.git_auto_push = git_auto_push
        self.allow_new_entries = allow_new_entries

        self.ledger = GrowwOptionsLedger(state_dir=self.state_dir, passcode=passcode)
        self.signal_tracker = SignalTracker(state_dir=self.state_dir, passcode=passcode)
        self.mcp = NseBseMcpClient(local_repo_dir=repo_root / "nse-bse-mcp", auto_start=True)
        self.brain = NseOptionsBrain(llm_mode=llm_mode)
        self._trained_today: Optional[str] = None
        self._last_git_push_ts: float = 0.0
        self._last_signal_chain_poll_ts: float = 0.0
        self._news_thread: Optional[threading.Thread] = None
        self._news_result_box: Optional[dict] = None
        self._news_error_box: Optional[Exception] = None
        self._news_trade_id: Optional[str] = None

    def publish_state(self, force_git_push: bool = False, require_push_success: bool = False) -> bool:
        self.ledger.state["ai_stack_active"] = self.brain.active_stack_label
        self.ledger.save(keep_local_plain=False)
        payload = self.ledger.export_dashboard_payload()
        save_encrypted_json(payload, self.passcode, self.encrypted_web_path)

        if self.git_auto_push:
            now_ts = time.time()
            if force_git_push or (now_ts - self._last_git_push_ts >= 90.0):
                pushed = git_sync_encrypted_state(
                    self.repo_root,
                    f"chore(options-monitor): update encrypted ₹20K NSE state [{now_ist().strftime('%H:%M:%S IST')}]",
                    max_retries=3 if force_git_push else 1,
                    include_cycles=force_git_push,
                )
                self._last_git_push_ts = now_ts
                if require_push_success and not pushed:
                    raise RuntimeError("FATAL: Final handoff/EOD git push failed after retries.")
                return pushed
        return True

    def _recover_orphan_if_any(self) -> None:
        recovered = self.ledger.reconcile_orphaned_position()
        if recovered:
            print(
                f"[{now_ist().strftime('%H:%M:%S IST')}] [ORPHAN-RECOVERY] Settled prior-day orphaned trade "
                f"{recovered['contract_symbol']} @ ₹{recovered['exit_premium']:.2f} (Net ₹{recovered['net_pnl']:+.2f})",
                flush=True,
            )
            self.publish_state(force_git_push=True)

    def _safe_run_cycle(self, allow_new_entries: bool = True) -> None:
        """P0 Exception Guard: Ensures a transient network/API hiccup never crashes the session loop."""
        try:
            self.run_five_stage_cycle(allow_new_entries=allow_new_entries)
        except Exception as exc:
            err_msg = f"Cycle error caught Safely ({type(exc).__name__}): {exc}"
            print(f"[{now_ist().strftime('%H:%M:%S IST')}] [LOOP-ERR] {err_msg}", flush=True)
            self.ledger.log_thought("WARN", "LOOP-ERR", err_msg)

    def run_five_stage_cycle(self, allow_new_entries: bool = True) -> None:
        """
        Executes the strict 5-stage pipeline:
        - Fast-path (P0 #5): When an open position is held, monitors SL/Target/Theta/15:15 square-off
          directly from live Spot + Contract Quote (decoupled from 1y yfinance `hist_df`!).
        - Flat scan: 1. Pull & Verify -> 2. Research & Analyze -> 3. News Cross-Check -> 4. Evaluation -> 5. Action
        """
        # Startup / Midnight safety: never carry an orphaned prior-day or expired option
        self._recover_orphan_if_any()

        # ==============================================================
        # FAST-PATH: OPEN POSITION MONITORING (DECOUPLED FROM `hist_df`)
        # ==============================================================
        open_pos = self.ledger.state.get("open_position")
        if open_pos:
            spot_info = self.mcp.get_nifty_spot_and_breadth()
            live_spot = float(spot_info.get("nifty50") or open_pos.get("last_spot") or open_pos.get("entry_spot") or 24000.0)
            if spot_info.get("nifty50"):
                self.ledger.state.setdefault("market_snapshot", {})["nifty50"] = spot_info["nifty50"]
                self.ledger.state["market_snapshot"]["nifty_change_pct"] = spot_info.get("nifty_change_pct")
                self.ledger.state["market_snapshot"]["nifty_vwap"] = spot_info.get("nifty_vwap")
                self.ledger.state["market_snapshot"]["india_vix"] = spot_info.get("india_vix")

            self.ledger.state["bot_status"] = f"HOLDING ({open_pos['contract_symbol']})"
            contract_iv = float(open_pos.get("last_iv") or open_pos.get("entry_iv") or 15.0)
            live_prem, live_iv, used_synth_mtm = self.mcp.lookup_specific_option_quote(
                expiry=open_pos["expiry"],
                strike=float(open_pos["strike"]),
                option_type=open_pos["option_type"],
                spot_hint=live_spot,
                contract_iv_hint=contract_iv,
            )
            ist_min = current_ist_minutes()

            # P0 #3: Never trigger SL/Target from a synthetic quote on the first 4 consecutive 403/failed polls
            allow_price_triggers = True
            mtm_tag = ""
            if used_synth_mtm:
                fails = int(open_pos.get("consecutive_quote_failures") or 0) + 1
                open_pos["consecutive_quote_failures"] = fails
                if fails <= 4 and ist_min < parse_hhmm_to_minutes("15:15"):
                    allow_price_triggers = False
                    eval_prem = float(open_pos.get("last_premium") or open_pos["entry_premium"])
                    mtm_tag = f" [TRANSIENT 403 SKIP {fails}/4 — Holding last verified LTP ₹{eval_prem:.2f}]"
                    self.ledger.log_thought(
                        "WARN",
                        "QUOTE-403-SKIP",
                        f"{open_pos['contract_symbol']} live quote unavailable (poll {fails}/4) — skipping SL/Target to prevent phantom synthetic exit.",
                    )
                else:
                    eval_prem = live_prem
                    open_pos["synthetic_fallback_used"] = True
                    open_pos["synthetic_quote_polls"] = int(open_pos.get("synthetic_quote_polls") or 0) + 1
                    mtm_tag = f" [SYNTHETIC MTM @ contract IV {contract_iv:.1f}% (outage poll #{fails})]"
            else:
                open_pos["consecutive_quote_failures"] = 0
                eval_prem = live_prem

            self.ledger.update_pipeline_stage(
                "stage_1_pull_verify",
                "PASS" if not used_synth_mtm else "DEGRADED_HOLD_MTM",
                f"Open-Position Fast Poll: NIFTY @ {live_spot:,.2f} | {open_pos['contract_symbol']} LTP ₹{eval_prem:.2f}{mtm_tag}",
            )
            self.ledger.update_pipeline_stage(
                "stage_2_research_analyze",
                "ACTIVE_HOLD",
                f"Monitoring held {open_pos['contract_symbol']} @ ₹{eval_prem:.2f}{mtm_tag} (Spot {live_spot:,.2f}, IV {live_iv}%).",
            )

            # Priority 1: Run hard price/time exit check (SL, trailing SL, Target, Theta, 15:15 square-off)
            # BEFORE any news call so a slow/hung news endpoint can NEVER delay or block an exit.
            trigger = self.ledger.refresh_holding_and_check_decay(
                live_premium=eval_prem,
                live_spot=live_spot,
                live_iv=live_iv,
                allow_price_triggers=allow_price_triggers,
                severe_news_halt=False,
            )
            if ist_min >= parse_hhmm_to_minutes("15:15") and not trigger:
                trigger = "MANDATORY_1515_NSE_FNO_SQUAREOFF"

            news = {"conflict": False, "severe_halt": False, "summary": "Skipped (price/time exit triggered first)."}
            if not trigger:
                news = self._check_holding_news_with_timeout(open_pos["option_type"], timeout_sec=HOLD_NEWS_TIMEOUT_SEC)
                if news.get("severe_halt"):
                    trigger = "NEWS_RISK_EMERGENCY_EXIT"
            self.ledger.update_pipeline_stage(
                "stage_3_news_crosscheck",
                "SKIP" if (trigger and trigger != "NEWS_RISK_EMERGENCY_EXIT") else ("WARN" if news.get("conflict") else "PASS"),
                str(news.get("summary") or ""),
            )

            ds = (self.ledger.state["open_position"] or {}).get("decay_status", {})
            dp = ds.get("profile", {})
            eval_msg = (
                f"Decay Check: Theta=₹{dp.get('theta_per_lot_day', 0):.0f}/day (₹{dp.get('theta_per_lot_hour', 0):.1f}/hr), "
                f"Bled so far ~₹{ds.get('estimated_theta_bled_inr', 0):.0f}, Extrinsic={dp.get('extrinsic_pct_of_premium', 0)}% "
                f"[{dp.get('decay_severity', 'OK')}]."
            )
            self.ledger.update_pipeline_stage("stage_4_evaluation", "EXIT_SIGNAL" if trigger else "HOLD_OK", eval_msg)

            if trigger:
                exit_px = live_prem if (not used_synth_mtm or allow_price_triggers or ist_min >= parse_hhmm_to_minutes("15:15")) else eval_prem
                closed = self.ledger.close_option_sell(exit_px, live_spot, trigger)
                print(
                    f"[{now_ist().strftime('%H:%M:%S IST')}] [STAGE 5] EXECUTED_SELL: {open_pos['contract_symbol']} @ ₹{closed['exit_premium']:.2f} ({trigger}) | Net ₹{closed['net_pnl']:+.2f}",
                    flush=True,
                )
                self.ledger.update_pipeline_stage(
                    "stage_5_action",
                    "EXECUTED_SELL",
                    f"SOLD {open_pos['contract_symbol']} @ ₹{closed['exit_premium']:.2f} ({trigger}) | Net P&L ₹{closed['net_pnl']:+.2f} after BUY+SELL charges.",
                )
                self._update_signals_while_holding(
                    open_pos, live_spot, live_prem, live_iv, used_synth_mtm, bool(news.get("severe_halt", False))
                )
                self._clear_buffered_news()
                self.publish_state(force_git_push=True)
            else:
                self.ledger.update_pipeline_stage(
                    "stage_5_action",
                    "HOLDING",
                    f"Holding {open_pos['contract_symbol']} (SL ₹{self.ledger.state['open_position']['stop_loss_premium']:.2f} / Target ₹{open_pos['target_premium']:.2f}).",
                )
                self._update_signals_while_holding(
                    open_pos, live_spot, live_prem, live_iv, used_synth_mtm, bool(news.get("severe_halt", False))
                )
                self.publish_state()
            return

        # ==============================================================
        # STAGE 1: PULL THE DATA AND VERIFY (FLAT — SCANNING FOR ENTRY)
        # ==============================================================
        spot_info = self.mcp.get_nifty_spot_and_breadth()
        hist_df = self.mcp.get_nifty_historical_ohlcv()
        chain = self.mcp.get_nifty_option_chain_bundle(
            spot_hint=spot_info.get("nifty50"),
            vix_hint=spot_info.get("india_vix"),
        )
        ok, verify_msg = self.mcp.verify_pulled_bundle(spot_info, hist_df, chain)
        s1_status = ("PASS" if chain.get("entry_eligible", True) else "DEGRADED_NO_BUY") if ok else "FAIL"
        print(f"[{now_ist().strftime('%H:%M:%S IST')}] [STAGE 1] {s1_status}: {verify_msg}", flush=True)
        self.ledger.update_pipeline_stage("stage_1_pull_verify", s1_status, verify_msg)

        if not ok:
            self.ledger.log_thought("WARN", "STAGE1-VERIFY", verify_msg)
            self.publish_state()
            return

        # Train daily LightGBM models once per trading day on verified NIFTY 50 history
        today = today_ist_str()
        if self._trained_today != today:
            train_msg = self.brain.train_nifty_models(hist_df)
            self.ledger.log_thought("INFO", "STAGE2-ML", train_msg)
            self._trained_today = today

        # Save live NSE market & Option Chain snapshot for Private Webpage
        self.ledger.state["market_snapshot"] = {
            "nifty50": spot_info["nifty50"],
            "nifty_change_pct": spot_info["nifty_change_pct"],
            "nifty_vwap": spot_info["nifty_vwap"],
            "india_vix": spot_info["india_vix"],
            "nearest_expiry": chain["expiry"],
            "nifty_lot_size": chain["lot_size"],
            "atm_strike": chain["atm_strike"],
            "nifty_pcr": chain["pcr"],
            "max_pain": chain["max_pain"],
            "call_oi_wall": chain["call_oi_wall"],
            "put_oi_floor": chain["put_oi_floor"],
            "advances": spot_info["advances"],
            "declines": spot_info["declines"],
            "heavyweights_green": spot_info["heavyweights_green"],
            "heavyweights_total": spot_info["heavyweights_total"],
            "orb_breakout": spot_info.get("orb_breakout", "INSIDE_ORB"),
            "ret_15m_pct": spot_info.get("ret_15m_pct", 0.0),
            "vwap_source": spot_info.get("vwap_source", "TypicalPrice"),
            "chain_timestamp": chain.get("chain_timestamp", ""),
            "chain_age_sec": chain.get("chain_age_sec"),
            "is_synthetic_chain": bool(chain.get("is_synthetic", False)),
            "entry_eligible": bool(chain.get("entry_eligible", True)),
            "market_open": spot_info["market_open"],
            "regime": "UNKNOWN",
            "data_source": chain["source"],
        }
        self.ledger.state["option_chain_window"] = chain["strikes"]

        # ==============================================================
        # STAGE 2: RESEARCH & ANALYZE (FLAT — SCANNING FOR OPTION ENTRY)
        # ==============================================================
        research = self.brain.research_and_rank_strikes(
            spot_info=spot_info,
            chain_bundle=chain,
            ledger_max_lots_fn=self.ledger.max_affordable_lots,
        )
        self.ledger.state["market_snapshot"]["regime"] = research["bias"]
        self.ledger.state["latest_candidates"] = research["candidates"][:8]
        print(f"[{now_ist().strftime('%H:%M:%S IST')}] [STAGE 2] PASS: {research['summary']}", flush=True)
        self.ledger.update_pipeline_stage("stage_2_research_analyze", "PASS", research["summary"])

        # ==============================================================
        # STAGE 3: NEWS CROSS-CHECK
        # ==============================================================
        if research["bias"] == "BULLISH_CE":
            top_opt_type = "CE"
        elif research["bias"] == "BEARISH_PE":
            top_opt_type = "PE"
        else:
            top_opt_type = research["candidates"][0]["option_type"] if research["candidates"] else "CE"
        headlines = self.mcp.get_nse_market_news_headlines(days_back=1)
        news_check = self.brain.crosscheck_news(headlines, top_opt_type)
        s3_status = "VETO" if (news_check["conflict"] or news_check["severe_halt"]) else "PASS"
        print(f"[{now_ist().strftime('%H:%M:%S IST')}] [STAGE 3] {s3_status}: {news_check['summary']}", flush=True)
        self.ledger.update_pipeline_stage(
            "stage_3_news_crosscheck",
            s3_status,
            news_check["summary"],
        )

        # ==============================================================
        # STAGE 4: EVALUATION (MARKET CHARGES + THETA DECAY + GEMINI / FALLBACK)
        # ==============================================================
        evaluation = self.brain.evaluate_option_trade(
            research=research,
            news_check=news_check,
            cash_balance=float(self.ledger.state["cash_balance"]),
        )
        s4_status = "APPROVED" if evaluation["action"] == "BUY" else "WAIT"
        print(f"[{now_ist().strftime('%H:%M:%S IST')}] [STAGE 4] {s4_status} ({self.brain.active_stack_label}): {evaluation['reason']}", flush=True)
        self.ledger.update_pipeline_stage(
            "stage_4_evaluation",
            s4_status,
            evaluation["reason"],
        )

        # ==============================================================
        # STAGE 5: ACTION
        # ==============================================================
        final_gate = str(evaluation.get("gate") or s4_status)
        final_reason = str(evaluation["reason"])
        force_push_now = False

        if not allow_new_entries:
            final_gate = "OBSERVE_ONLY"
            final_reason = "Observation window / entries disabled — no live entry placed."
            self.ledger.update_pipeline_stage("stage_5_action", "OBSERVE_ONLY", final_reason)
        elif self.ledger.realized_net_pnl_today() <= DAILY_MAX_LOSS_INR:
            self.ledger.state["bot_status"] = "DAILY_RISK_CAP_REACHED"
            final_gate = "RISK_LOCK"
            final_reason = "Daily -6% loss cap hit — protecting ₹20,000 principal."
            self.ledger.update_pipeline_stage("stage_5_action", "RISK_LOCK", final_reason)
        elif self.ledger.trades_today_count() >= MAX_TRADES_PER_DAY:
            self.ledger.state["bot_status"] = "MAX_DAILY_TRADES_COMPLETED"
            final_gate = "DONE_TODAY"
            final_reason = "Max 2 high-conviction option trades completed today."
            self.ledger.update_pipeline_stage("stage_5_action", "DONE_TODAY", final_reason)
        elif evaluation["action"] == "BUY" and evaluation.get("candidate") and chain.get("entry_eligible", True) and not chain.get("is_synthetic", False):
            c = evaluation["candidate"]
            orig_prem = float(c["ltp"])
            fresh_prem, fresh_iv, used_synth_requote = self.mcp.lookup_specific_option_quote(
                expiry=c["expiry"],
                strike=float(c["strike"]),
                option_type=c["option_type"],
                spot_hint=float(spot_info["nifty50"]),
                contract_iv_hint=float(c["iv_pct"]),
            )
            drift_pct = abs(fresh_prem - orig_prem) / max(0.05, orig_prem)
            if used_synth_requote:
                final_gate = "REQUOTE_SYNTHETIC_REJECTED"
                final_reason = f"REQUOTE ABORT: {c['contract']} returned Black-Scholes fallback on pre-buy re-quote."
                self.ledger.state["bot_status"] = "SCANNING_SELECTIVE"
                self.ledger.update_pipeline_stage("stage_5_action", "WAIT_CASH_SAFE", final_reason)
                self.ledger.log_thought("WARN", "REQUOTE", final_reason)
            elif drift_pct > 0.015:
                final_gate = "REQUOTE_DRIFT_ABORT"
                final_reason = (
                    f"REQUOTE ABORT: {c['contract']} drifted {drift_pct*100:.2f}% (>1.5% limit: "
                    f"₹{orig_prem:.2f} -> ₹{fresh_prem:.2f})."
                )
                self.ledger.state["bot_status"] = "SCANNING_SELECTIVE"
                self.ledger.update_pipeline_stage("stage_5_action", "WAIT_CASH_SAFE", final_reason)
                self.ledger.log_thought("WARN", "REQUOTE", final_reason)
            else:
                new_lots = self.ledger.max_affordable_lots(fresh_prem, int(c["lot_size"]))
                if new_lots <= 0:
                    final_gate = "REQUOTE_RISK_BUDGET_ABORT"
                    final_reason = f"REQUOTE ABORT: {c['contract']} @ ₹{fresh_prem:.2f} exceeds ₹1,150 risk budget."
                    self.ledger.state["bot_status"] = "SCANNING_SELECTIVE"
                    self.ledger.update_pipeline_stage("stage_5_action", "WAIT_CASH_SAFE", final_reason)
                    self.ledger.log_thought("WARN", "REQUOTE", final_reason)
                else:
                    slipped_entry = round(fresh_prem * 1.005, 2)
                    new_sl = round(slipped_entry * 0.82, 2)
                    new_tg = round(slipped_entry * 1.32, 2)
                    pos = self.ledger.open_option_buy(
                        underlying=c["underlying"],
                        expiry=c["expiry"],
                        strike=float(c["strike"]),
                        option_type=c["option_type"],
                        lot_size=int(c["lot_size"]),
                        lots=int(new_lots),
                        premium=float(fresh_prem),
                        spot=float(spot_info["nifty50"]),
                        iv_pct=float(fresh_iv),
                        stop_loss_premium=float(new_sl),
                        target_premium=float(new_tg),
                        ml_confidence=float(c["ml_win_prob"]),
                        finbert_sentiment=news_check["sentiment"],
                        finbert_score=float(news_check["score"]),
                        ai_thesis=evaluation["reason"],
                        llm_model_used=str(evaluation.get("llm_model_used") or "quant_rule"),
                        fallback_reason=str(evaluation.get("fallback_reason") or "none"),
                    )
                    if pos:
                        self._clear_buffered_news()
                        self.ledger.state["bot_status"] = f"HOLDING ({pos['contract_symbol']})"
                        final_gate = "EXECUTED_BUY"
                        final_reason = f"BOUGHT {pos['contract_symbol']} ({pos['qty']} qty @ ₹{pos['entry_premium']:.2f}, BUY Charge ₹{pos['buy_market_charges']:.2f})."
                        self.ledger.update_pipeline_stage("stage_5_action", "EXECUTED_BUY", final_reason)
                        force_push_now = True
                    else:
                        self.ledger.state["bot_status"] = "SCANNING_SELECTIVE"
                        self.ledger.update_pipeline_stage("stage_5_action", "WAIT_CASH_SAFE", final_reason)
                        self.ledger.log_thought("INFO", "EVAL", final_reason)
        else:
            self.ledger.state["bot_status"] = "SCANNING_SELECTIVE"
            self.ledger.update_pipeline_stage("stage_5_action", "WAIT_CASH_SAFE", final_reason)
            self.ledger.log_thought("INFO", "EVAL", final_reason)
            if research.get("bias") != "NEUTRAL_RANGE" and evaluation.get("candidate"):
                rc = evaluation["candidate"]
                self.ledger.log_rejected_setup(
                    contract=str(rc["contract"]),
                    bias=str(research["bias"]),
                    premium=float(rc["ltp"]),
                    spot=float(spot_info["nifty50"]),
                    win_prob=float(rc["ml_win_prob"]),
                    gate=final_gate,
                    reason=final_reason,
                )

        try:
            self.signal_tracker.update_open_signals(
                chain.get("strikes") or [],
                is_synthetic=bool(chain.get("is_synthetic", False)),
                live_spot=float(spot_info.get("nifty50") or 0.0),
                severe_news_halt=bool(news_check.get("severe_halt", False)),
                time_ist=now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                is_eod=False,
            )
            sig_cand = evaluation.get("candidate")
            if sig_cand:
                is_taken = final_gate == "EXECUTED_BUY"
                pos_now = self.ledger.state.get("open_position") if is_taken else None
                self.signal_tracker.record_signal(
                    contract=str((pos_now or {}).get("contract_symbol") or sig_cand["contract"]),
                    expiry=str(sig_cand.get("expiry") or chain.get("expiry") or ""),
                    strike=float(sig_cand["strike"]),
                    option_type=str(sig_cand["option_type"]),
                    lot_size=int(sig_cand.get("lot_size") or chain.get("lot_size") or 65),
                    price=float(pos_now["entry_premium"]) if pos_now else float(sig_cand["ltp"]),
                    already_slipped_entry=bool(pos_now),
                    stop_loss_price=float(pos_now["stop_loss_premium"]) if pos_now else None,
                    target_price=float(pos_now["target_premium"]) if pos_now else None,
                    spot=float(pos_now["entry_spot"]) if pos_now else float(spot_info.get("nifty50") or 0.0),
                    iv_pct=float(pos_now["entry_iv"]) if pos_now else float(sig_cand.get("iv_pct") or 15.0),
                    scores={
                        "ce_score": research.get("ce_score"),
                        "pe_score": research.get("pe_score"),
                        "ml_win_prob": sig_cand.get("ml_win_prob"),
                        "lgbm_prior_ce": research.get("lgbm_prior_ce"),
                        "lgbm_prior_pe": research.get("lgbm_prior_pe"),
                    },
                    taken=is_taken,
                    gate=final_gate,
                    rejection_reason=None if is_taken else final_reason,
                    data_source=str(chain.get("source") or ""),
                    quote_time=str(chain.get("chain_timestamp") or ""),
                    is_synthetic=bool(chain.get("is_synthetic", False)),
                    time_ist=now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                )
        except Exception as exc:
            print(f"[SIGNAL-LOG-WARN] {exc}", flush=True)

        try:
            aq = research.get("atm_quote") or {}
            self.ledger.append_cycle_log(
                {
                    "time_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                    "ce_score": research.get("ce_score"),
                    "pe_score": research.get("pe_score"),
                    "lgbm_prior_ce": research.get("lgbm_prior_ce"),
                    "lgbm_prior_pe": research.get("lgbm_prior_pe"),
                    "bias": research.get("bias"),
                    "gate": final_gate,
                    "reason": final_reason,
                    "expiry": chain.get("expiry"),
                    "dte_days": aq.get("dte_days"),
                    "atm_ce_premium": aq.get("atm_ce_premium"),
                    "atm_pe_premium": aq.get("atm_pe_premium"),
                    "atm_ce_delta": aq.get("atm_ce_delta"),
                    "atm_pe_delta": aq.get("atm_pe_delta"),
                    "atm_ce_bid": aq.get("atm_ce_bid"),
                    "atm_ce_ask": aq.get("atm_ce_ask"),
                    "atm_pe_bid": aq.get("atm_pe_bid"),
                    "atm_pe_ask": aq.get("atm_pe_ask"),
                    "strike_rejections": research.get("strike_rejections") or [],
                }
            )
        except Exception as exc:
            print(f"[CYCLE-LOG-WARN] {exc}", flush=True)

        self.publish_state(force_git_push=force_push_now)

    def _clear_buffered_news(self) -> None:
        """Clears buffered holding-news state on position open/close so stale halts never carry over."""
        self._news_result_box = None
        self._news_error_box = None
        self._news_trade_id = None
        if self._news_thread is not None and not self._news_thread.is_alive():
            self._news_thread = None

    def _check_holding_news_with_timeout(self, option_type: str, timeout_sec: float = HOLD_NEWS_TIMEOUT_SEC) -> dict:
        """
        Runs holding news cross-check in a daemon=True thread with a strict timeout (<= 5s),
        an in-flight guard (never stacks threads), and a trade-scoped result buffer so a late
        `severe_halt=True` finishing after 5s is consumed on the next poll of the SAME trade
        (and never leaks across closed/reopened trades).
        """
        current_trade_id = (self.ledger.state.get("open_position") or {}).get("trade_id")

        # 1. Drain any result that finished in the background after a previous 5s timeout
        if self._news_thread is not None and not self._news_thread.is_alive():
            buffered = self._news_result_box
            buffered_err = self._news_error_box
            buffered_tid = self._news_trade_id
            self._news_thread = None
            self._news_result_box = None
            self._news_error_box = None
            self._news_trade_id = None
            if buffered_tid == current_trade_id:
                if buffered is not None:
                    return buffered
                if buffered_err is not None:
                    msg = f"Holding news check failed ({type(buffered_err).__name__}): {buffered_err}"
                    self.ledger.log_thought("WARN", "NEWS-ERR", msg)
                    return {"conflict": False, "severe_halt": False, "summary": msg}

        if self._news_thread is not None and self._news_thread.is_alive():
            msg = "Previous holding news check still running — skipping to avoid stacking threads."
            self.ledger.log_thought("WARN", "NEWS-SKIP-INFLIGHT", msg)
            return {"conflict": False, "severe_halt": False, "summary": msg}

        def _fetch_and_score() -> None:
            try:
                headlines = self.mcp.get_nse_market_news_headlines(days_back=1)
                res = self.brain.crosscheck_news(headlines, option_type)
                # Only store result if this trade is still the active owner of the slot
                if self._news_trade_id == current_trade_id:
                    self._news_result_box = (
                        res if isinstance(res, dict) else {"conflict": False, "severe_halt": False, "summary": "Invalid news payload"}
                    )
            except Exception as exc:
                if self._news_trade_id == current_trade_id:
                    self._news_error_box = exc

        self._news_result_box = None
        self._news_error_box = None
        self._news_trade_id = current_trade_id
        t = threading.Thread(target=_fetch_and_score, name="holding-news-check", daemon=True)
        self._news_thread = t
        t.start()
        t.join(timeout=timeout_sec)

        if t.is_alive():
            msg = f"Holding news check timed out after {timeout_sec:.1f}s — continuing without blocking SL poll."
            self.ledger.log_thought("WARN", "NEWS-TIMEOUT", msg)
            return {"conflict": False, "severe_halt": False, "summary": msg}

        res = self._news_result_box
        err = self._news_error_box
        self._news_thread = None
        self._news_result_box = None
        self._news_error_box = None
        self._news_trade_id = None
        if err is not None:
            msg = f"Holding news check failed ({type(err).__name__}): {err}"
            self.ledger.log_thought("WARN", "NEWS-ERR", msg)
            return {"conflict": False, "severe_halt": False, "summary": msg}
        return res or {"conflict": False, "severe_halt": False, "summary": "No news result"}

    def _update_signals_while_holding(
        self,
        open_pos: dict,
        live_spot: float,
        live_prem: float,
        live_iv: Optional[float],
        used_synth_mtm: bool,
        severe_news_halt: bool = False,
    ) -> None:
        """Keeps tracking open signals (held contract + other open signals) while a paper trade is open."""
        try:
            ts_str = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
            prefix = "ce" if str(open_pos.get("option_type", "CE")).upper() == "CE" else "pe"
            held_strike_row = {
                "strike": float(open_pos["strike"]),
                f"{prefix}_ltp": float(live_prem),
            }
            self.signal_tracker.update_open_signals(
                [held_strike_row],
                is_synthetic=bool(used_synth_mtm),
                live_spot=live_spot,
                live_iv=live_iv,
                severe_news_halt=severe_news_halt,
                time_ist=ts_str,
                is_eod=False,
            )

            now_ts = time.time()
            if (
                self.signal_tracker.has_open_signals(exclude_contract=str(open_pos.get("contract_symbol") or ""))
                and (now_ts - self._last_signal_chain_poll_ts) >= 60.0
            ):
                self._last_signal_chain_poll_ts = now_ts
                chain = self.mcp.get_nifty_option_chain_bundle(spot_hint=live_spot)
                self.signal_tracker.update_open_signals(
                    chain.get("strikes") or [],
                    is_synthetic=bool(chain.get("is_synthetic", False)),
                    live_spot=live_spot,
                    severe_news_halt=severe_news_halt,
                    time_ist=ts_str,
                    is_eod=False,
                )
        except Exception as exc:
            print(f"[SIGNAL-HOLD-WARN] {exc}", flush=True)

    def run_market_session_loop(self, until_ist_hhmm: str = "15:33") -> None:
        dt = now_ist()
        today = dt.strftime("%Y-%m-%d")

        if dt.weekday() >= 5:
            self.ledger.state["bot_status"] = "SLEEPING_WEEKEND"
            self.ledger.log_thought("INFO", "SCHEDULE", f"{today} is a weekend. NSE F&O closed — ₹20,000 principal safe (₹0 weekend Theta exposure).")
            self.publish_state(force_git_push=True)
            return

        if self.mcp.is_nse_holiday(today):
            self.ledger.state["bot_status"] = "SLEEPING_NSE_HOLIDAY"
            self.ledger.log_thought("INFO", "SCHEDULE", f"{today} is an official NSE trading holiday — skipping session.")
            self.publish_state(force_git_push=True)
            return

        scorecard_today = (self.ledger.state.get("daily_scorecard") or {}).get(today) or {}
        if scorecard_today.get("session_completed"):
            self.ledger.state["bot_status"] = "SESSION_ALREADY_COMPLETED_SKIP"
            self.ledger.log_thought(
                "INFO",
                "SCHEDULE",
                f"Duplicate trigger ignored: session {today} is already marked completed.",
            )
            self.publish_state(force_git_push=False)
            return

        if not self.ledger.register_trading_session(today):
            self.ledger.state["bot_status"] = "CHALLENGE_COMPLETED_5_SESSIONS"
            self.publish_state(force_git_push=True)
            return

        self._recover_orphan_if_any()
        cutoff_min = parse_hhmm_to_minutes(until_ist_hhmm)

        while current_ist_minutes() < cutoff_min:
            now_m = current_ist_minutes()

            if now_m < parse_hhmm_to_minutes("09:15"):
                self.ledger.state["bot_status"] = "PRE_MARKET_STANDBY (Opens 09:15 IST)"
                self.publish_state()
                time.sleep(30)
                continue

            if now_m < parse_hhmm_to_minutes("09:30"):
                self.ledger.state["bot_status"] = "OPENING_IV_SETTLE_WINDOW (09:15-09:30 IST)"
                self._safe_run_cycle(allow_new_entries=False)
                time.sleep(30)
                continue

            if now_m < parse_hhmm_to_minutes("14:35"):
                # Pre-handoff entry blackout (12:15 - 12:25 IST before morning_session exits for afternoon_session):
                # keeps monitoring open positions every 20s, but refuses brand-new BUY entries right before handoff.
                in_handoff_blackout = (cutoff_min <= parse_hhmm_to_minutes("12:30")) and (
                    now_m >= parse_hhmm_to_minutes("12:15")
                )
                if in_handoff_blackout:
                    self._safe_run_cycle(allow_new_entries=False)
                    if not self.ledger.state.get("open_position"):
                        self.ledger.state["bot_status"] = "PRE_HANDOFF_BLACKOUT (12:15-12:25 IST)"
                        self.ledger.update_pipeline_stage(
                            "stage_5_action",
                            "HANDOFF_BLACKOUT",
                            "12:15-12:25 IST pre-handoff window: new BUY entries paused before afternoon runner takeover.",
                        )
                        self.publish_state()
                else:
                    self._safe_run_cycle(allow_new_entries=self.allow_new_entries)
                sleep_s = 20 if self.ledger.state.get("open_position") else 45
                time.sleep(sleep_s)
                continue

            if now_m < parse_hhmm_to_minutes("15:15"):
                # Post-14:35: monitor held option & Theta decay only; no late-day entries
                self._safe_run_cycle(allow_new_entries=False)
                time.sleep(20)
                continue

            if now_m < parse_hhmm_to_minutes("15:31"):
                if self.ledger.state.get("open_position"):
                    self._safe_run_cycle(allow_new_entries=False)
                self.ledger.state["bot_status"] = "EOD_SQUARED_OFF_ZERO_OVERNIGHT_THETA"
                self.publish_state(force_git_push=True)
                time.sleep(30)
                continue

            break

        if cutoff_min >= parse_hhmm_to_minutes("15:30"):
            self.ledger.state["bot_status"] = "MARKET_CLOSED_AUTO_SHUTDOWN"
            self.ledger._append_equity_point(f"EOD Close ({today})")
            self.ledger.state.setdefault("daily_scorecard", {}).setdefault(today, {})["session_completed"] = True
            self.ledger.log_thought(
                "INFO",
                "EOD",
                f"NSE Options Session {today} complete. Net Equity: ₹{self.ledger.current_net_equity():,.2f} "
                f"(BUY Charges ₹{self.ledger.state['total_buy_charges_paid']:.2f} + SELL Charges ₹{self.ledger.state['total_sell_charges_paid']:.2f}).",
            )
            try:
                self.signal_tracker.update_open_signals(
                    [],
                    is_synthetic=False,
                    time_ist=now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                    is_eod=True,
                    date_str=today,
                )
            except Exception as exc:
                print(f"[SIGNAL-EOD-WARN] {exc}", flush=True)
            try:
                self.ledger.save(keep_local_plain=False)
                report = generate_report_for_date(
                    state_dir=self.state_dir,
                    passcode=self.passcode,
                    date_str=today,
                )
                md = format_public_markdown_summary(report)
                print(md, flush=True)
                summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
                if summary_file:
                    with open(summary_file, "a", encoding="utf-8") as f:
                        f.write("\n" + md + "\n")
            except Exception as exc:
                print(f"[DAILY-REPORT-WARN] {exc}", flush=True)
        else:
            self.ledger.state["bot_status"] = "MIDDAY_SESSION_HANDOFF"
        self.publish_state(force_git_push=True, require_push_success=True)

    def shutdown(self) -> None:
        self.mcp.close()


def start_colab_fastapi_server(repo_root: Path, port: int = 8080) -> None:
    import threading
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI(title="₹20,000 NSE Options Private Monitor (Read-Only)")
    docs_dir = repo_root / "docs"

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(docs_dir / "index.html")

    @app.get("/encrypted_state.json")
    def encrypted_state() -> JSONResponse:
        enc_file = docs_dir / "encrypted_state.json"
        if not enc_file.exists():
            return JSONResponse({"error": "State initializing"}, status_code=503)
        import json as _json
        return JSONResponse(
            _json.loads(enc_file.read_text(encoding="utf-8")),
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    thread = threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning"),
        daemon=True,
    )
    thread.start()


def main() -> None:
    parser = argparse.ArgumentParser(description="₹20,000 NSE Options 5-Stage Strategy Runner")
    parser.add_argument("--mode", choices=["session", "single-scan"], default="session")
    parser.add_argument("--until-ist", default="15:33", help="Stop time in HH:MM IST")
    parser.add_argument("--llm-mode", choices=["auto", "finbert_only"], default="auto")
    parser.add_argument("--state-dir", default=None, help="Directory for persistent ledger.enc")
    parser.add_argument("--git-push", action="store_true", help="Auto-commit & push encrypted state")
    parser.add_argument("--serve-port", type=int, default=0, help="Serve private monitor webpage on port")
    parser.add_argument("--allow-entry-in-scan", action="store_true", help="Allow paper entry during single-scan")
    parser.add_argument("--no-new-entries", action="store_true", help="Disable new BUY entries (manage/close open position only)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    passcode = os.environ.get("MONITOR_PASSCODE", "").strip()
    if not passcode:
        raise SystemExit("ERROR: Environment variable MONITOR_PASSCODE is required (minimum 4 chars).")

    if args.serve_port > 0:
        start_colab_fastapi_server(repo_root, port=args.serve_port)

    orch = NseOptionsOrchestrator(
        repo_root=repo_root,
        passcode=passcode,
        state_dir=Path(args.state_dir) if args.state_dir else None,
        llm_mode=args.llm_mode,
        git_auto_push=args.git_push,
        allow_new_entries=not args.no_new_entries,
    )
    try:
        if args.mode == "single-scan":
            orch.ledger.state["bot_status"] = "MONITOR_5_STAGE_SCAN"
            orch.run_five_stage_cycle(allow_new_entries=args.allow_entry_in_scan)
            orch.ledger.state["bot_status"] = (
                f"HOLDING ({orch.ledger.state['open_position']['contract_symbol']})"
                if orch.ledger.state.get("open_position")
                else "READY_WAITING_NEXT_NSE_OPEN (09:00 IST)"
            )
            orch.publish_state(force_git_push=args.git_push)
        else:
            orch.run_market_session_loop(until_ist_hhmm=args.until_ist)
    finally:
        orch.shutdown()


if __name__ == "__main__":
    main()
