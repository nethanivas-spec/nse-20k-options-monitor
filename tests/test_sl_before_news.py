from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytz

from src.runner import HOLD_NEWS_TIMEOUT_SEC, NseOptionsOrchestrator

IST = pytz.timezone("Asia/Kolkata")
PASS = "test-passcode-1234"


def _make_orch_with_open_pos(tmp_path: Path) -> NseOptionsOrchestrator:
    with patch("src.runner.NseBseMcpClient"), patch("src.runner.NseOptionsBrain"):
        orch = NseOptionsOrchestrator(
            repo_root=tmp_path,
            passcode=PASS,
            state_dir=tmp_path / "data",
            llm_mode="finbert_only",
            git_auto_push=False,
        )
    orch.brain.active_stack_label = "test-stack"
    orch.ledger.open_option_buy(
        underlying="NIFTY",
        expiry="05-Jan-2027",
        strike=25300.0,
        option_type="PE",
        lot_size=65,
        lots=1,
        premium=100.0,
        spot=25300.0,
        iv_pct=14.0,
        stop_loss_premium=82.41,
        target_premium=132.66,
        ml_confidence=0.60,
        finbert_sentiment="neutral",
        finbert_score=0.0,
        ai_thesis="sl before news test",
    )
    orch.mcp.get_nifty_spot_and_breadth = MagicMock(return_value={"nifty50": 25400.0, "nifty_change_pct": 0.4, "nifty_vwap": 25320.0, "india_vix": 13.0})
    return orch


def test_stop_loss_exits_without_calling_slow_news(tmp_path: Path) -> None:
    assert HOLD_NEWS_TIMEOUT_SEC <= 5.0
    orch = _make_orch_with_open_pos(tmp_path)

    # Price drops below SL (82.41) -> MUST close immediately without calling news
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(78.0, 14.0, False))
    news_called = {"count": 0}

    def slow_news(*_a, **_kw):
        news_called["count"] += 1
        time.sleep(10.0)
        return []

    orch.mcp.get_nse_market_news_headlines = slow_news
    orch.brain.crosscheck_news = MagicMock(return_value={"conflict": False, "severe_halt": False, "summary": "ok"})

    fake_now = IST.localize(datetime(2026, 12, 29, 11, 0, 0))
    t0 = time.perf_counter()
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)
    elapsed = time.perf_counter() - t0

    assert news_called["count"] == 0
    orch.brain.crosscheck_news.assert_not_called()
    assert orch.ledger.state["open_position"] is None
    assert orch.ledger.state["closed_trades"][0]["exit_reason"] == "STOP_LOSS_HIT"
    assert elapsed < 3.0


def test_hung_news_times_out_within_5s_without_blocking_holding(tmp_path: Path) -> None:
    orch = _make_orch_with_open_pos(tmp_path)

    # Price is flat inside SL/Target -> still open, so news runs with <=5s timeout
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(100.0, 14.0, False))

    def hung_news(*_a, **_kw):
        time.sleep(10.0)
        return ["late headline"]

    orch.mcp.get_nse_market_news_headlines = hung_news
    orch.brain.crosscheck_news = MagicMock(return_value={"conflict": False, "severe_halt": False, "summary": "ok"})

    fake_now = IST.localize(datetime(2026, 12, 29, 11, 0, 0))
    t0 = time.perf_counter()
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.exit_logic.evaluate_holding_decay_action", return_value={"should_exit_for_decay": False, "decay_exit_reason": ""}),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)
    elapsed = time.perf_counter() - t0

    assert orch.ledger.state["open_position"] is not None
    assert elapsed < 7.0
    assert "timed out" in orch.ledger.state["pipeline_stages"]["stage_3_news_crosscheck"]["summary"].lower()
    first_thread = orch._news_thread
    assert first_thread is not None and first_thread.daemon is True and first_thread.is_alive()

    # Second poll while hung daemon thread is still alive must NOT stack a new thread
    t1 = time.perf_counter()
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.exit_logic.evaluate_holding_decay_action", return_value={"should_exit_for_decay": False, "decay_exit_reason": ""}),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)
    assert (time.perf_counter() - t1) < 2.0
    assert orch._news_thread is first_thread
    assert "still running" in orch.ledger.state["pipeline_stages"]["stage_3_news_crosscheck"]["summary"].lower()


def test_severe_news_halt_still_exits_when_position_open(tmp_path: Path) -> None:
    orch = _make_orch_with_open_pos(tmp_path)
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(100.0, 14.0, False))
    orch.mcp.get_nse_market_news_headlines = MagicMock(return_value=["Trading halt announced"])
    orch.brain.crosscheck_news = MagicMock(return_value={"conflict": True, "severe_halt": True, "summary": "Severe halt"})

    fake_now = IST.localize(datetime(2026, 12, 29, 11, 0, 0))
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.exit_logic.evaluate_holding_decay_action", return_value={"should_exit_for_decay": False, "decay_exit_reason": ""}),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)

    assert orch.ledger.state["open_position"] is None
    assert orch.ledger.state["closed_trades"][0]["exit_reason"] == "NEWS_RISK_EMERGENCY_EXIT"


def test_late_severe_halt_buffered_and_exits_on_next_poll(tmp_path: Path) -> None:
    orch = _make_orch_with_open_pos(tmp_path)
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(100.0, 14.0, False))

    def delayed_halt(*_a, **_kw):
        time.sleep(0.35)
        return ["Circuit breaker hit"]

    orch.mcp.get_nse_market_news_headlines = delayed_halt
    orch.brain.crosscheck_news = MagicMock(
        return_value={"conflict": True, "severe_halt": True, "summary": "Delayed severe halt"}
    )

    # First call times out at 0.1s without dropping the background thread
    res1 = orch._check_holding_news_with_timeout("PE", timeout_sec=0.1)
    assert res1["severe_halt"] is False
    assert orch._news_thread is not None and orch._news_thread.is_alive()

    # Wait for background daemon thread to finish, then poll again -> buffered halt MUST fire
    orch._news_thread.join(timeout=2.0)
    fake_now = IST.localize(datetime(2026, 12, 29, 11, 0, 0))
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.exit_logic.evaluate_holding_decay_action", return_value={"should_exit_for_decay": False, "decay_exit_reason": ""}),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)

    assert orch.ledger.state["open_position"] is None
    assert orch.ledger.state["closed_trades"][0]["exit_reason"] == "NEWS_RISK_EMERGENCY_EXIT"


def test_news_headlines_total_wall_clock_budget_under_5s() -> None:
    import importlib
    import src.mcp_market_client as mmc

    cls = importlib.reload(mmc).NseBseMcpClient
    client = cls(auto_start=False)
    calls = {"n": 0}

    def slow_symbol_call(*_a, timeout=22, **_kw):
        calls["n"] += 1
        time.sleep(min(float(timeout), 1.5))
        return []

    t0 = time.perf_counter()
    with patch.object(client, "call_tool", side_effect=slow_symbol_call):
        client.get_nse_market_news_headlines(days_back=1, timeout=5)
    elapsed = time.perf_counter() - t0

    assert calls["n"] < 6
    assert elapsed <= 5.5


def test_stale_buffered_halt_cleared_on_close_and_open(tmp_path: Path) -> None:
    orch = _make_orch_with_open_pos(tmp_path)

    # Simulate a stale buffered severe_halt left over from Trade 1
    orch._news_result_box = {"conflict": True, "severe_halt": True, "summary": "Stale halt"}
    orch._news_trade_id = orch.ledger.state["open_position"]["trade_id"]

    # Closing Trade 1 via SL must clear the buffered halt
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(78.0, 14.0, False))
    fake_now = IST.localize(datetime(2026, 12, 29, 11, 0, 0))
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)

    assert orch.ledger.state["open_position"] is None
    assert orch._news_result_box is None
    assert orch._news_error_box is None
    assert orch._news_trade_id is None

    # Open Trade 2 and confirm a clean news check does NOT inherit any stale halt
    orch.ledger.open_option_buy(
        underlying="NIFTY",
        expiry="05-Jan-2027",
        strike=25300.0,
        option_type="CE",
        lot_size=65,
        lots=1,
        premium=100.0,
        spot=25300.0,
        iv_pct=14.0,
        stop_loss_premium=82.41,
        target_premium=132.66,
        ml_confidence=0.60,
        finbert_sentiment="neutral",
        finbert_score=0.0,
        ai_thesis="trade 2",
    )
    orch._clear_buffered_news()
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(100.0, 14.0, False))
    orch.mcp.get_nse_market_news_headlines = MagicMock(return_value=["Normal news"])
    orch.brain.crosscheck_news = MagicMock(return_value={"conflict": False, "severe_halt": False, "summary": "ok"})
    with (
        patch("src.runner.now_ist", return_value=fake_now),
        patch("src.exit_logic.evaluate_holding_decay_action", return_value={"should_exit_for_decay": False, "decay_exit_reason": ""}),
        patch("src.groww_broker.now_ist", return_value=fake_now),
        patch("src.runner.current_ist_minutes", return_value=11 * 60),
    ):
        orch.run_five_stage_cycle(allow_new_entries=False)

    assert orch.ledger.state["open_position"] is not None


