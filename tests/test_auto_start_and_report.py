from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytz
import yaml

from src.crypto_publisher import load_encrypted_json
from src.daily_report import build_daily_report, format_public_markdown_summary, generate_report_for_date
from src.groww_broker import GrowwOptionsLedger, calculate_nse_option_charges
from src.mcp_market_client import NseBseMcpClient
from src.nse_holidays import is_static_nse_holiday
from src.runner import NseOptionsOrchestrator
from src.signal_tracker import SignalTracker, summarize_signals

IST = pytz.timezone("Asia/Kolkata")
PASS = "test-passcode-1234"


def test_signal_log_encrypted_tracking_and_synthetic_exclusion(tmp_path: Path) -> None:
    tracker = SignalTracker(state_dir=tmp_path, passcode=PASS)
    date_str = "2026-12-29"

    # 1. Record a clean rejected signal (will hit TARGET)
    sig_tg = tracker.record_signal(
        contract="NIFTY 05-Jan-2027 25300 CE",
        expiry="05-Jan-2027",
        strike=25300,
        option_type="CE",
        lot_size=65,
        price=100.0,
        scores={"ce_score": 0.62, "pe_score": 0.35, "ml_win_prob": 0.60, "lgbm_prior_ce": 0.52, "lgbm_prior_pe": 0.48},
        taken=False,
        gate="DECISION_THETA_RISK",
        rejection_reason="P(ThetaOK) below threshold",
        data_source="nse-bse-mcp (NSE V3 Live Option Chain)",
        quote_time="29-Dec-2026 10:00:00",
        is_synthetic=False,
        time_ist="2026-12-29 10:00:15 IST",
        date_str=date_str,
    )
    assert sig_tg is not None
    assert sig_tg["slipped_entry_price"] == 100.5
    assert sig_tg["stop_loss_price"] == round(100.5 * 0.82, 2)
    assert sig_tg["target_price"] == round(100.5 * 1.32, 2)
    assert sig_tg["is_synthetic"] is False
    assert sig_tg["excluded_from_results"] is False

    # 2. Record a clean taken signal (will hit STOP_LOSS)
    sig_sl = tracker.record_signal(
        contract="NIFTY 05-Jan-2027 25200 PE",
        expiry="05-Jan-2027",
        strike=25200,
        option_type="PE",
        lot_size=65,
        price=80.0,
        scores={"ce_score": 0.31, "pe_score": 0.64, "ml_win_prob": 0.61, "lgbm_prior_ce": 0.49, "lgbm_prior_pe": 0.51},
        taken=True,
        gate="EXECUTED_BUY",
        rejection_reason=None,
        data_source="nse-bse-mcp (NSE V3 Live Option Chain)",
        quote_time="29-Dec-2026 10:15:00",
        is_synthetic=False,
        time_ist="2026-12-29 10:15:10 IST",
        date_str=date_str,
    )
    assert sig_sl is not None

    # 3. Record an EOD-open clean signal
    tracker.record_signal(
        contract="NIFTY 05-Jan-2027 25400 CE",
        expiry="05-Jan-2027",
        strike=25400,
        option_type="CE",
        lot_size=65,
        price=60.0,
        scores={"ce_score": 0.59, "pe_score": 0.40, "ml_win_prob": 0.57, "lgbm_prior_ce": 0.50, "lgbm_prior_pe": 0.50},
        taken=False,
        gate="QUANT_RR_OR_SCORE",
        rejection_reason="Score below 0.58",
        data_source="nse-bse-mcp (NSE V3 Live Option Chain)",
        quote_time="29-Dec-2026 11:00:00",
        is_synthetic=False,
        time_ist="2026-12-29 11:00:05 IST",
        date_str=date_str,
    )

    # 4. Record a SYNTHETIC signal -> MUST be marked & excluded
    sig_syn = tracker.record_signal(
        contract="NIFTY 05-Jan-2027 25350 PE",
        expiry="05-Jan-2027",
        strike=25350,
        option_type="PE",
        lot_size=65,
        price=90.0,
        scores={"ce_score": 0.30, "pe_score": 0.65, "ml_win_prob": 0.62, "lgbm_prior_ce": 0.50, "lgbm_prior_pe": 0.50},
        taken=False,
        gate="SYNTHETIC_CHAIN_BLOCK",
        rejection_reason="Synthetic fallback active",
        data_source="Spot+VIX Calibrated Option Chain (Cloud-IP Fallback)",
        quote_time="",
        is_synthetic=True,
        time_ist="2026-12-29 12:30:00 IST",
        date_str=date_str,
    )
    assert sig_syn is not None
    assert sig_syn["is_synthetic"] is True
    assert sig_syn["excluded_from_results"] is True
    assert sig_syn["outcome"] == "EXCLUDED_SYNTHETIC"

    # File on disk must be encrypted (no plaintext contract names)
    raw_bytes = (tmp_path / "signals" / f"{date_str}.enc").read_text(encoding="utf-8")
    assert "25300 CE" not in raw_bytes
    assert "DECISION_THETA_RISK" not in raw_bytes

    # Synthetic poll must NOT update open signals
    synth_updated = tracker.update_open_signals(
        [{"strike": 25300, "ce_ltp": 200.0}],
        is_synthetic=True,
        time_ist="2026-12-29 12:35:00 IST",
        is_eod=False,
        date_str=date_str,
    )
    assert synth_updated == 0

    # Live poll triggers TARGET on 25300 CE and STOP_LOSS on 25200 PE
    updated = tracker.update_open_signals(
        [
            {"strike": 25300, "ce_ltp": 135.0},
            {"strike": 25200, "pe_ltp": 64.0},
            {"strike": 25400, "ce_ltp": 66.0},
        ],
        is_synthetic=False,
        time_ist="2026-12-29 13:00:00 IST",
        is_eod=False,
        date_str=date_str,
    )
    assert updated == 3

    # EOD settles remaining OPEN 25400 CE using 15:15 mandatory square-off rule
    eod_updated = tracker.update_open_signals(
        [],
        is_synthetic=False,
        time_ist="2026-12-29 15:30:00 IST",
        is_eod=True,
        date_str=date_str,
    )
    assert eod_updated == 1

    loaded = load_encrypted_json(tmp_path / "signals" / f"{date_str}.enc", PASS)
    assert loaded is not None
    by_contract = {s["contract"]: s for s in loaded["signals"]}

    ce = by_contract["NIFTY 05-Jan-2027 25300 CE"]
    assert ce["outcome"] == "TARGET_HIT"
    exp_exit = round(135.0 * 0.995, 2)
    exp_charges = round(
        calculate_nse_option_charges(100.5, 65, "BUY").total_charges
        + calculate_nse_option_charges(exp_exit, 65, "SELL").total_charges,
        2,
    )
    assert ce["exit_slipped_price"] == exp_exit
    assert ce["charges_1lot"] == exp_charges
    assert ce["net_pnl_1lot"] == round((exp_exit - 100.5) * 65 - exp_charges, 2)

    pe = by_contract["NIFTY 05-Jan-2027 25200 PE"]
    assert pe["outcome"] == "STOP_LOSS_HIT"
    assert pe["net_pnl_1lot"] < 0

    eod_ce = by_contract["NIFTY 05-Jan-2027 25400 CE"]
    assert eod_ce["outcome"] == "MANDATORY_1515_NSE_FNO_SQUAREOFF"

    syn = by_contract["NIFTY 05-Jan-2027 25350 PE"]
    assert syn["outcome"] == "EXCLUDED_SYNTHETIC"
    assert syn["net_pnl_1lot"] is None

    summary = summarize_signals(loaded["signals"])
    assert summary["total_signals"] == 4
    assert summary["synthetic_excluded_count"] == 1
    assert summary["clean_signal_count"] == 3
    assert summary["clean_outcomes"] == {
        "TARGET_HIT": 1,
        "STOP_LOSS_HIT": 1,
        "MANDATORY_1515_NSE_FNO_SQUAREOFF": 1,
    }


def test_nse_holiday_static_fallback_when_mcp_403() -> None:
    import importlib
    import src.mcp_market_client as mmc
    assert is_static_nse_holiday("2026-12-25") is True
    assert is_static_nse_holiday("2027-01-26") is True
    assert is_static_nse_holiday("2026-12-29") is False

    cls = importlib.reload(mmc).NseBseMcpClient
    client = cls(auto_start=False)
    with patch.object(client, "call_tool", side_effect=RuntimeError("403 Forbidden")):
        assert client.is_nse_holiday("2026-12-25") is True
        assert client.is_nse_holiday("2026-12-29") is False


def test_double_trigger_blocked_by_session_completed_and_workflow(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    wf = yaml.safe_load((repo_root / ".github" / "workflows" / "indian_1k_mock_test.yml").read_text(encoding="utf-8"))
    assert wf["concurrency"]["cancel-in-progress"] is False
    on_block = wf.get("on") or wf.get(True)
    assert on_block["schedule"][0]["cron"] == "15 3 * * 1-5"

    with patch("src.runner.NseBseMcpClient"), patch("src.runner.NseOptionsBrain"):
        orch = NseOptionsOrchestrator(
            repo_root=tmp_path,
            passcode=PASS,
            state_dir=tmp_path / "data",
            llm_mode="finbert_only",
            git_auto_push=False,
        )
    orch.mcp.is_nse_holiday = MagicMock(return_value=False)
    orch.brain.active_stack_label = "test-stack"
    orch.ledger.register_trading_session("2026-12-29")
    orch.ledger.state["daily_scorecard"]["2026-12-29"]["session_completed"] = True

    fake_now = IST.localize(datetime(2026, 12, 29, 9, 45, 0))
    with patch("src.runner.now_ist", return_value=fake_now), patch.object(orch, "run_five_stage_cycle") as mock_cycle:
        orch.run_market_session_loop(until_ist_hhmm="15:34")
        mock_cycle.assert_not_called()

    assert orch.ledger.state["bot_status"] == "SESSION_ALREADY_COMPLETED_SKIP"
    assert orch.ledger.state["sessions_participated"].count("2026-12-29") == 1


def test_holiday_run_skips_session_without_trading(tmp_path: Path) -> None:
    with patch("src.runner.NseBseMcpClient"), patch("src.runner.NseOptionsBrain"):
        orch = NseOptionsOrchestrator(
            repo_root=tmp_path,
            passcode=PASS,
            state_dir=tmp_path / "data",
            llm_mode="finbert_only",
            git_auto_push=False,
        )
    orch.mcp.is_nse_holiday = MagicMock(return_value=True)
    orch.brain.active_stack_label = "test-stack"

    holiday_now = IST.localize(datetime(2026, 12, 25, 9, 45, 0))
    with patch("src.runner.now_ist", return_value=holiday_now), patch.object(orch, "run_five_stage_cycle") as mock_cycle:
        orch.run_market_session_loop(until_ist_hhmm="15:34")
        mock_cycle.assert_not_called()

    assert orch.ledger.state["bot_status"] == "SLEEPING_NSE_HOLIDAY"


def test_daily_report_metrics_encryption_and_safe_summary(tmp_path: Path) -> None:
    date_str = "2026-12-29"
    cycles = [
        {"time_ist": "2026-12-29 09:30:00 IST", "gate": "NEUTRAL_REGIME", "reason": "Flat"},
        {"time_ist": "2026-12-29 09:35:00 IST", "gate": "SYNTHETIC_CHAIN_BLOCK", "reason": "Synthetic fallback"},
        {"time_ist": "2026-12-29 09:36:00 IST", "gate": "EXECUTED_BUY", "reason": "BOUGHT"},
    ]
    ledger = GrowwOptionsLedger(state_dir=tmp_path, passcode=PASS)
    ledger.state["thought_stream"].append(
        {"time_ist": "2026-12-29 10:00:00 IST", "level": "WARN", "tag": "LOOP-ERR", "message": "Timeout"}
    )
    ledger.state["closed_trades"].append(
        {"entry_date": date_str, "exit_date": date_str, "net_pnl": 1730.98, "exit_reason": "TARGET_HIT"}
    )
    ledger.save()

    report = build_daily_report(
        date_str=date_str,
        cycles=cycles,
        signals=[],
        ledger_state=ledger.state,
    )
    assert report["start_time_ist"] == "2026-12-29 09:30:00 IST"
    assert report["end_time_ist"] == "2026-12-29 09:36:00 IST"
    assert report["data_gaps_count"] == 1
    assert report["data_gaps"][0]["gap_seconds"] == 300
    assert report["synthetic_polls"] == 1
    assert report["errors_count"] == 1
    assert report["trades"]["count"] == 1
    assert report["trades"]["wins"] == 1
    assert report["rejection_reasons"] == {"NEUTRAL_REGIME": 1, "SYNTHETIC_CHAIN_BLOCK": 1}

    # Verify save_report + generate_report_for_date writes encrypted file
    saved = generate_report_for_date(state_dir=tmp_path, passcode=PASS, date_str=date_str)
    rep_path = tmp_path / "reports" / f"{date_str}.enc"
    assert rep_path.exists()
    assert "1730.98" not in rep_path.read_text(encoding="utf-8")
    assert saved["date"] == date_str

    md = format_public_markdown_summary(saved)
    assert "Daily Engine Report — 2026-12-29" in md
    assert "1730.98" not in md
    assert PASS not in md


def test_signal_dedup_one_open_rejected_per_contract_and_buy_supersedes(tmp_path: Path) -> None:
    tracker = SignalTracker(state_dir=tmp_path, passcode=PASS)
    date_str = "2026-12-29"
    base_kwargs = dict(
        contract="NIFTY 29-Dec-2026 25300 CE",
        expiry="29-Dec-2026",
        strike=25300,
        option_type="CE",
        lot_size=65,
        price=100.0,
        spot=25300.0,
        iv_pct=14.0,
        scores={"ce_score": 0.62},
        taken=False,
        data_source="nse-bse-mcp",
        quote_time="29-Dec-2026 10:00:00",
        is_synthetic=False,
        date_str=date_str,
    )

    first = tracker.record_signal(
        **base_kwargs,
        gate="DECISION_THETA_RISK",
        rejection_reason="Theta risk",
        time_ist="2026-12-29 10:00:00 IST",
    )
    assert first is not None

    # Reasons changing every scan while OPEN -> MUST keep ONE open rejected record & log reason_history
    dup1 = tracker.record_signal(
        **base_kwargs,
        gate="QUANT_RR_OR_SCORE",
        rejection_reason="Score 0.54 < 0.58",
        time_ist="2026-12-29 10:01:00 IST",
    )
    dup2 = tracker.record_signal(
        **base_kwargs,
        gate="FINBERT_NEWS_VETO",
        rejection_reason="Negative filing",
        time_ist="2026-12-29 10:02:00 IST",
    )
    assert dup1 is None
    assert dup2 is None

    loaded = tracker.load_day(date_str)
    assert len(loaded["signals"]) == 1
    assert len(loaded["signals"][0]["reason_history"]) == 3
    summary_rej = summarize_signals(loaded["signals"])
    assert summary_rej["clean_signal_count"] == 1
    assert summary_rej["rejected_count"] == 1

    # An actual paper BUY gets its own record at its real entry and supersedes the open rejected signal
    buy_rec = tracker.record_signal(
        **{**base_kwargs, "price": 103.50, "taken": True, "already_slipped_entry": True},
        gate="EXECUTED_BUY",
        rejection_reason=None,
        time_ist="2026-12-29 10:03:00 IST",
    )
    assert buy_rec is not None
    assert buy_rec["entry_premium"] == 103.50

    loaded_after = tracker.load_day(date_str)
    assert len(loaded_after["signals"]) == 2
    assert loaded_after["signals"][0]["status"] == "SUPERSEDED"
    assert loaded_after["signals"][0]["outcome"] == "SUPERSEDED_BY_BUY"
    assert loaded_after["signals"][0]["superseded_by_trade_id"] == buy_rec["id"]

    # Never count both as separate results -> still strictly 1 clean result (the BUY)
    summary_after = summarize_signals(loaded_after["signals"])
    assert summary_after["clean_signal_count"] == 1
    assert summary_after["taken_count"] == 1
    assert summary_after["rejected_count"] == 0
    assert summary_after["superseded_excluded_count"] == 1


def test_shared_exit_engine_parity_paper_trade_vs_signal(tmp_path: Path) -> None:
    """Same price series must give the exact same exit reason & SL state for both."""
    date_str = "2026-12-29"
    expiry = "05-Jan-2027"
    strike = 25300.0
    raw_entry = 100.0
    slipped_entry = round(raw_entry * 1.005, 2)
    sl_px = round(slipped_entry * 0.82, 2)
    tg_px = round(slipped_entry * 1.32, 2)

    # 1. Paper trade setup
    ledger = GrowwOptionsLedger(state_dir=tmp_path / "paper", passcode=PASS)
    ledger.open_option_buy(
        underlying="NIFTY",
        expiry=expiry,
        strike=strike,
        option_type="CE",
        lot_size=65,
        lots=1,
        premium=raw_entry,
        spot=25300.0,
        iv_pct=14.0,
        stop_loss_premium=sl_px,
        target_premium=tg_px,
        ml_confidence=0.60,
        finbert_sentiment="neutral",
        finbert_score=0.0,
        ai_thesis="parity test",
    )

    # 2. Tracked signal setup (identical entry, SL, target, spot, IV)
    tracker = SignalTracker(state_dir=tmp_path / "sig", passcode=PASS)
    tracker.record_signal(
        contract=f"NIFTY {expiry} {int(strike)} CE",
        expiry=expiry,
        strike=strike,
        option_type="CE",
        lot_size=65,
        price=raw_entry,
        spot=25300.0,
        iv_pct=14.0,
        scores={},
        taken=False,
        gate="QUANT_RR_OR_SCORE",
        rejection_reason="parity test",
        data_source="nse-bse-mcp",
        quote_time="29-Dec-2026 10:00:00",
        is_synthetic=False,
        time_ist=ledger.state["open_position"]["entry_time_ist"],
        date_str=date_str,
    )

    # Feed identical price series: freak spike -> confirmation -> pullback below trailed SL
    series = [
        (116.5, 25305.0, 14.0, False, "2026-12-29 10:01:00 IST"),  # single freak +16% jump (spot < 0.08%)
        (116.0, 25305.0, 14.0, False, "2026-12-29 10:02:00 IST"),  # 2-tick confirms -> trail activates
        (104.0, 25290.0, 14.0, False, "2026-12-29 10:03:00 IST"),  # pullback below trailed SL
    ]
    paper_exit = None
    sig_exit = None
    for prem, spot, iv, halt, ts_str in series:
        if paper_exit is None:
            paper_exit = ledger.refresh_holding_and_check_decay(
                live_premium=prem,
                live_spot=spot,
                live_iv=iv,
                allow_price_triggers=True,
                severe_news_halt=halt,
            )
        if sig_exit is None:
            tracker.update_open_signals(
                [{"strike": strike, "ce_ltp": prem}],
                is_synthetic=False,
                live_spot=spot,
                live_iv=iv,
                severe_news_halt=halt,
                time_ist=ts_str,
                date_str=date_str,
            )
            s = tracker.load_day(date_str)["signals"][0]
            if s["status"] == "CLOSED":
                sig_exit = s["outcome"]

    s_final = tracker.load_day(date_str)["signals"][0]
    p_final = ledger.state["open_position"]
    assert paper_exit == "TRAILING_STOP_HIT"
    assert sig_exit == paper_exit
    assert s_final["trailing_activated"] is p_final["trailing_activated"]
    assert s_final["stop_loss_price"] == p_final["stop_loss_premium"]

    # Also confirm severe news halt parity
    paper_halt = ledger.refresh_holding_and_check_decay(
        live_premium=108.0, live_spot=25300.0, live_iv=14.0, severe_news_halt=True
    )
    assert paper_halt == "NEWS_RISK_EMERGENCY_EXIT"

    tracker.record_signal(
        contract=f"NIFTY {expiry} 25400 PE",
        expiry=expiry,
        strike=25400.0,
        option_type="PE",
        lot_size=65,
        price=95.0,
        spot=25300.0,
        iv_pct=14.0,
        scores={},
        taken=False,
        gate="QUANT_RR_OR_SCORE",
        rejection_reason="halt test",
        data_source="nse-bse-mcp",
        quote_time="29-Dec-2026 10:00:00",
        is_synthetic=False,
        time_ist="2026-12-29 10:00:00 IST",
        date_str=date_str,
    )
    tracker.update_open_signals(
        [{"strike": 25400.0, "pe_ltp": 96.0}],
        is_synthetic=False,
        live_spot=25300.0,
        live_iv=14.0,
        severe_news_halt=True,
        time_ist="2026-12-29 10:05:00 IST",
        date_str=date_str,
    )
    assert tracker.load_day(date_str)["signals"][1]["outcome"] == paper_halt


def test_signal_trailing_sl_spike_guard_and_1515_squareoff(tmp_path: Path) -> None:
    tracker = SignalTracker(state_dir=tmp_path, passcode=PASS)
    date_str = "2026-12-29"

    # 1. Trailing SL with 2-tick freak spike guard
    sig = tracker.record_signal(
        contract="NIFTY 29-Dec-2026 25300 CE",
        expiry="29-Dec-2026",
        strike=25300,
        option_type="CE",
        lot_size=65,
        price=100.0,
        scores={},
        taken=False,
        gate="QUANT_RR_OR_SCORE",
        rejection_reason="test",
        data_source="nse-bse-mcp",
        quote_time="29-Dec-2026 10:00:00",
        is_synthetic=False,
        time_ist="2026-12-29 10:00:00 IST",
        date_str=date_str,
    )
    assert sig is not None

    # Single freak +16% tick -> pending only, trailing NOT activated yet
    tracker.update_open_signals(
        [{"strike": 25300, "ce_ltp": 116.5}],
        is_synthetic=False,
        time_ist="2026-12-29 10:01:00 IST",
        date_str=date_str,
    )
    s = tracker.load_day(date_str)["signals"][0]
    assert s["trailing_activated"] is False

    # Second tick confirms above prev_high -> trailing activates (+14% rule)
    tracker.update_open_signals(
        [{"strike": 25300, "ce_ltp": 116.0}],
        is_synthetic=False,
        time_ist="2026-12-29 10:02:00 IST",
        date_str=date_str,
    )
    s = tracker.load_day(date_str)["signals"][0]
    assert s["trailing_activated"] is True
    assert s["stop_loss_price"] > s["slipped_entry_price"]

    # Price pulls back below trailed SL -> TRAILING_STOP_HIT
    tracker.update_open_signals(
        [{"strike": 25300, "ce_ltp": float(s["stop_loss_price"]) - 0.5}],
        is_synthetic=False,
        time_ist="2026-12-29 10:05:00 IST",
        date_str=date_str,
    )
    s = tracker.load_day(date_str)["signals"][0]
    assert s["outcome"] == "TRAILING_STOP_HIT"

    # 2. 15:15 IST mandatory square-off closes any OPEN signal automatically
    tracker.record_signal(
        contract="NIFTY 05-Jan-2027 25400 PE",
        expiry="05-Jan-2027",
        strike=25400,
        option_type="PE",
        lot_size=65,
        price=90.0,
        scores={},
        taken=False,
        gate="QUANT_RR_OR_SCORE",
        rejection_reason="test",
        data_source="nse-bse-mcp",
        quote_time="29-Dec-2026 14:00:00",
        is_synthetic=False,
        time_ist="2026-12-29 14:00:00 IST",
        date_str=date_str,
    )
    tracker.update_open_signals(
        [{"strike": 25400, "pe_ltp": 95.0}],
        is_synthetic=False,
        time_ist="2026-12-29 15:15:05 IST",
        is_eod=False,
        date_str=date_str,
    )
    s2 = tracker.load_day(date_str)["signals"][1]
    assert s2["outcome"] == "MANDATORY_1515_NSE_FNO_SQUAREOFF"
    assert s2["exit_raw_price"] == 95.0


def test_open_signals_tracked_while_paper_trade_is_open(tmp_path: Path) -> None:
    with patch("src.runner.NseBseMcpClient"), patch("src.runner.NseOptionsBrain"):
        orch = NseOptionsOrchestrator(
            repo_root=tmp_path,
            passcode=PASS,
            state_dir=tmp_path / "data",
            llm_mode="finbert_only",
            git_auto_push=False,
        )
    date_str = "2026-12-29"
    # Open signal for a DIFFERENT contract than the held paper trade
    orch.signal_tracker.record_signal(
        contract="NIFTY 29-Dec-2026 25400 CE",
        expiry="29-Dec-2026",
        strike=25400,
        option_type="CE",
        lot_size=65,
        price=100.0,
        scores={},
        taken=False,
        gate="DECISION_THETA_RISK",
        rejection_reason="Theta risk",
        data_source="nse-bse-mcp",
        quote_time="29-Dec-2026 10:00:00",
        is_synthetic=False,
        time_ist="2026-12-29 10:00:00 IST",
        date_str=date_str,
    )
    orch.mcp.get_nifty_option_chain_bundle = MagicMock(
        return_value={
            "is_synthetic": False,
            "strikes": [{"strike": 25400, "ce_ltp": 140.0}],
        }
    )
    open_pos = {
        "contract_symbol": "NIFTY 29-Dec-2026 25300 PE",
        "strike": 25300,
        "option_type": "PE",
    }
    fake_now = IST.localize(datetime(2026, 12, 29, 10, 30, 0))
    with patch("src.runner.now_ist", return_value=fake_now), patch("src.signal_tracker.today_ist_str", return_value=date_str):
        orch._update_signals_while_holding(open_pos, live_spot=25320.0, live_prem=92.0, live_iv=14.0, used_synth_mtm=False)

    orch.mcp.get_nifty_option_chain_bundle.assert_called_once()
    tracked = orch.signal_tracker.load_day(date_str)["signals"][0]
    assert tracked["outcome"] == "TARGET_HIT"


def test_apps_script_alert_waiting_backup_does_not_hide_active_run() -> None:
    import json
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    gs_path = repo_root / "scripts" / "apps_script_alert.gs"
    gs_text = gs_path.read_text(encoding="utf-8")
    assert "checkWorkflowStatus_" in gs_text
    assert "checkDataFreshness_" in gs_text
    assert "updated_hint" in gs_text
    assert "NSE_HOLIDAYS" in gs_text
    assert "MailApp.sendEmail" in gs_text
    assert "testSendAlertEmail" in gs_text
    assert "ghp_" not in gs_text
    assert "github_pat_" not in gs_text

    node = shutil.which("node")
    if not node:
        return

    harness = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8');

function runCase(runs, token) {
  const logs = [];
  const calls = [];
  const ctx = {
    console,
    Date,
    JSON,
    Logger: { log: (m) => logs.push(String(m)) },
    PropertiesService: {
      getScriptProperties: () => ({
        getProperty: (k) => (k === 'GH_ACTIONS_TOKEN' ? (token || null) : null)
      })
    },
    Utilities: {
      formatDate: (d) => d.toISOString().slice(0, 10)
    },
    UrlFetchApp: {
      fetch: (url, opts) => {
        calls.push({ url, hasAuth: Boolean(opts && opts.headers && opts.headers.Authorization) });
        return {
          getResponseCode: () => 200,
          getContentText: () => JSON.stringify({ workflow_runs: runs })
        };
      }
    }
  };
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  const res = ctx.checkWorkflowStatus_("2026-12-29");
  const tokenLeaked = token ? logs.some((l) => l.includes(token)) : false;
  return { res, calls, tokenLeaked };
}

const out = {
  waiting_then_active: runCase([
    { status: "waiting", conclusion: null, created_at: "2026-12-29T03:15:00Z", html_url: "u2" },
    { status: "in_progress", conclusion: null, created_at: "2026-12-29T03:05:00Z", html_url: "u1" }
  ], "FAKE_ALERT_TOK_999"),
  failed_backup_then_active: runCase([
    { status: "completed", conclusion: "cancelled", created_at: "2026-12-29T03:15:00Z", html_url: "u2" },
    { status: "in_progress", conclusion: null, created_at: "2026-12-29T03:05:00Z", html_url: "u1" }
  ], "FAKE_ALERT_TOK_999"),
  all_failed: runCase([
    { status: "completed", conclusion: "failure", created_at: "2026-12-29T03:15:00Z", html_url: "u2" },
    { status: "completed", conclusion: "cancelled", created_at: "2026-12-29T03:05:00Z", html_url: "u1" }
  ], "FAKE_ALERT_TOK_999")
};
console.log(JSON.stringify(out));
"""
    proc = subprocess.run([node, "-e", harness, str(gs_path)], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())
    assert res["waiting_then_active"]["res"]["ok"] is True
    assert res["waiting_then_active"]["res"]["status"] == "in_progress"
    assert res["waiting_then_active"]["calls"][0]["hasAuth"] is True
    assert res["waiting_then_active"]["tokenLeaked"] is False
    assert res["failed_backup_then_active"]["res"]["ok"] is True
    assert res["failed_backup_then_active"]["res"]["status"] == "in_progress"
    assert res["failed_backup_then_active"]["calls"][0]["hasAuth"] is True
    assert res["all_failed"]["res"]["ok"] is False
    assert res["all_failed"]["calls"][0]["hasAuth"] is True


def test_apps_script_trigger_morning_session_node_vm() -> None:
    import json
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    gs_path = repo_root / "scripts" / "apps_script_alert.gs"
    node = shutil.which("node")
    if not node:
        return

    harness = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8');

function runCase({ dateStr, dow, runs, token }) {
  const calls = [];
  const logs = [];
  const ctx = {
    console,
    Date,
    JSON,
    Logger: { log: (m) => logs.push(String(m)) },
    PropertiesService: {
      getScriptProperties: () => ({
        getProperty: (k) => (k === 'GH_ACTIONS_TOKEN' ? token : null)
      })
    },
    Utilities: {
      formatDate: (d, _tz, fmt) => {
        if (fmt === 'u') return String(dow);
        if (d instanceof Date && !isNaN(d.getTime())) {
          // Return dateStr for "today" calls, ISO date for run.created_at
          if (Math.abs(Date.now() - d.getTime()) < 5000) return dateStr;
          return d.toISOString().slice(0, 10);
        }
        return dateStr;
      }
    },
    UrlFetchApp: {
      fetch: (url, opts) => {
        calls.push({ url, method: (opts && opts.method) || 'get', payload: opts && opts.payload, hasAuth: Boolean(opts && opts.headers && opts.headers.Authorization) });
        if (url.includes('/dispatches')) {
          return { getResponseCode: () => 204, getContentText: () => '' };
        }
        return { getResponseCode: () => 200, getContentText: () => JSON.stringify({ workflow_runs: runs }) };
      }
    }
  };
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  const result = ctx.triggerMorningSession_();
  const tokenLeaked = token ? logs.some((l) => l.includes(token)) : false;
  return { result, calls, tokenLeaked };
}

const out = {
  holiday: runCase({ dateStr: '2026-12-25', dow: 5, runs: [], token: 'FAKE_TEST_TOK_123' }),
  already_running: runCase({
    dateStr: '2026-12-29',
    dow: 2,
    runs: [{ status: 'in_progress', created_at: '2026-12-29T03:05:00Z' }],
    token: 'FAKE_TEST_TOK_123'
  }),
  normal_dispatch: runCase({
    dateStr: '2026-12-29',
    dow: 2,
    runs: [{ status: 'completed', conclusion: 'success', created_at: '2026-12-28T03:05:00Z' }],
    token: 'FAKE_TEST_TOK_123'
  })
};
console.log(JSON.stringify(out));
"""
    proc = subprocess.run([node, "-e", harness, str(gs_path)], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())

    # 1. Holiday skip -> zero HTTP calls
    assert res["holiday"]["result"]["dispatched"] is False
    assert res["holiday"]["result"]["reason"] == "holiday_or_weekend"
    assert len(res["holiday"]["calls"]) == 0
    assert res["holiday"]["tokenLeaked"] is False

    # 2. Already running skip -> checked runs WITH auth header, NO dispatch call
    assert res["already_running"]["result"]["dispatched"] is False
    assert res["already_running"]["result"]["reason"] == "already_active_or_queued"
    assert len(res["already_running"]["calls"]) == 1
    assert res["already_running"]["calls"][0]["hasAuth"] is True
    assert res["already_running"]["tokenLeaked"] is False

    # 3. Normal dispatch -> POST with exact mode="session" payload, auth header present on BOTH GET & POST, token never logged
    nd = res["normal_dispatch"]
    assert nd["result"]["dispatched"] is True
    assert nd["result"]["statusCode"] == 204
    assert nd["tokenLeaked"] is False
    assert len(nd["calls"]) == 2
    assert nd["calls"][0]["hasAuth"] is True
    post = nd["calls"][1]
    assert post["method"] == "post"
    assert post["url"].endswith("/actions/workflows/indian_1k_mock_test.yml/dispatches")
    assert post["hasAuth"] is True
    assert json.loads(post["payload"]) == {"ref": "main", "inputs": {"mode": "session"}}


def test_apps_script_alert_template_has_data_freshness_and_holiday_checks() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    gs_text = (repo_root / "scripts" / "apps_script_alert.gs").read_text(encoding="utf-8")
    assert "checkWorkflowStatus_" in gs_text
    assert "checkDataFreshness_" in gs_text
    assert "updated_hint" in gs_text
    assert "NSE_HOLIDAYS" in gs_text
    assert "MailApp.sendEmail" in gs_text
    assert "testSendAlertEmail" in gs_text
    assert "ghp_" not in gs_text
    assert "github_pat_" not in gs_text
