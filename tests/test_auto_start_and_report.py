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
        contract="NIFTY 29-Dec-2026 25300 CE",
        expiry="29-Dec-2026",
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
        contract="NIFTY 29-Dec-2026 25200 PE",
        expiry="29-Dec-2026",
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
        contract="NIFTY 29-Dec-2026 25400 CE",
        expiry="29-Dec-2026",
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
        contract="NIFTY 29-Dec-2026 25350 PE",
        expiry="29-Dec-2026",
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

    # EOD settles remaining OPEN 25400 CE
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

    ce = by_contract["NIFTY 29-Dec-2026 25300 CE"]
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

    pe = by_contract["NIFTY 29-Dec-2026 25200 PE"]
    assert pe["outcome"] == "STOP_LOSS_HIT"
    assert pe["net_pnl_1lot"] < 0

    eod_ce = by_contract["NIFTY 29-Dec-2026 25400 CE"]
    assert eod_ce["outcome"] == "EOD_CLOSE"

    syn = by_contract["NIFTY 29-Dec-2026 25350 PE"]
    assert syn["outcome"] == "EXCLUDED_SYNTHETIC"
    assert syn["net_pnl_1lot"] is None

    summary = summarize_signals(loaded["signals"])
    assert summary["total_signals"] == 4
    assert summary["synthetic_excluded_count"] == 1
    assert summary["clean_signal_count"] == 3
    assert summary["clean_outcomes"] == {"TARGET_HIT": 1, "STOP_LOSS_HIT": 1, "EOD_CLOSE": 1}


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
