import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

# Stub heavy ML/pandas dependencies so runner imports cleanly without network/pandas ABI issues
for _mod, _attr in (("src.ai_ml_brain", "NseOptionsBrain"), ("src.mcp_market_client", "NseBseMcpClient")):
    if _mod not in sys.modules:
        _stub = ModuleType(_mod)
        setattr(_stub, _attr, MagicMock)
        sys.modules[_mod] = _stub

from src.crypto_publisher import load_encrypted_json  # noqa: E402
from src.groww_broker import GrowwOptionsLedger, today_ist_str  # noqa: E402
from src.runner import NseOptionsOrchestrator, git_sync_encrypted_state  # noqa: E402


def _make_orch(tmp_path: Path) -> NseOptionsOrchestrator:
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    orch = NseOptionsOrchestrator(
        repo_root=tmp_path,
        passcode="testpass",
        state_dir=tmp_path / "data",
        llm_mode="auto",
        git_auto_push=False,
    )
    orch.mcp.get_nifty_spot_and_breadth = MagicMock(return_value={
        "nifty50": 25300.0, "nifty_change_pct": 0.1, "nifty_vwap": 25290.0,
        "india_vix": 13.0, "advances": 25, "declines": 25,
        "heavyweights_green": 5, "heavyweights_total": 10, "market_open": True,
    })
    orch.mcp.get_nifty_historical_ohlcv = MagicMock(return_value=[1] * 100)
    orch.mcp.get_nifty_option_chain_bundle = MagicMock(return_value={
        "expiry": "29-Dec-2026", "lot_size": 65, "atm_strike": 25300.0,
        "pcr": 1.0, "max_pain": 25300.0, "call_oi_wall": 25400.0, "put_oi_floor": 25200.0,
        "strikes": [{"strike": 25300.0, "ce_ltp": 85.0, "pe_ltp": 70.0}],
        "source": "mock", "entry_eligible": True, "is_synthetic": False,
    })
    orch.mcp.verify_pulled_bundle = MagicMock(return_value=(True, "OK"))
    orch.mcp.get_nse_market_news_headlines = MagicMock(return_value=[])
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(85.0, 13.5, False))
    orch.brain.train_nifty_models = MagicMock(return_value="trained")
    orch.brain.crosscheck_news = MagicMock(return_value={"sentiment": "neutral", "score": 0.0, "conflict": False, "severe_halt": False, "summary": "ok"})
    orch.brain.active_stack_label = "mock"
    orch._trained_today = today_ist_str()
    return orch


def test_cycle_log_records_neutral_no_affordable_and_no_aligned_and_survives_restart(tmp_path: Path):
    orch = _make_orch(tmp_path)
    scenarios = [
        ("NEUTRAL_RANGE", "NEUTRAL_REGIME", "Neutral market"),
        ("BULLISH_CE", "NO_AFFORDABLE_STRIKE", "No affordable strike"),
        ("BEARISH_PE", "NO_ALIGNED_STRIKE", "No aligned strike"),
    ]
    for bias, gate, reason in scenarios:
        orch.brain.research_and_rank_strikes = MagicMock(return_value={
            "bias": bias, "ce_score": 0.48, "pe_score": 0.45, "candidates": [],
            "strike_rejections": [{"strike": 25300.0, "option_type": "CE", "reason": "risk_budget"}],
            "atm_quote": {"dte_days": 1.2, "atm_ce_premium": 85.0, "atm_pe_premium": 70.0,
                          "atm_ce_delta": 0.54, "atm_pe_delta": -0.46,
                          "atm_ce_bid": None, "atm_ce_ask": None, "atm_pe_bid": None, "atm_pe_ask": None},
            "summary": reason,
        })
        orch.brain.evaluate_option_trade = MagicMock(return_value={"action": "WAIT", "gate": gate, "reason": reason})
        orch.run_five_stage_cycle(allow_new_entries=True)

    # Simulate 12:25 handoff / restart: new ledger instance appends 1 more record
    led2 = GrowwOptionsLedger(state_dir=tmp_path / "data", passcode="testpass")
    led2.append_cycle_log({"time_ist": "2026-12-28 12:26:00 IST", "bias": "NEUTRAL_RANGE", "gate": "NEUTRAL_REGIME"})

    cycle_file = tmp_path / "data" / "cycles" / f"{today_ist_str()}.enc"
    assert cycle_file.exists()
    raw_text = cycle_file.read_text(encoding="utf-8")
    assert "AES-256-GCM" in raw_text and "NO_AFFORDABLE_STRIKE" not in raw_text  # encrypted

    dec = load_encrypted_json(cycle_file, "testpass")
    assert len(dec["cycles"]) == 4
    assert [c["gate"] for c in dec["cycles"][:3]] == ["NEUTRAL_REGIME", "NO_AFFORDABLE_STRIKE", "NO_ALIGNED_STRIKE"]


def test_cycle_log_included_in_local_git_sync_and_error_does_not_stop_trading(tmp_path: Path):
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, stdout=subprocess.DEVNULL)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (repo / "README.md").write_text("init", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    (repo / "docs").mkdir(exist_ok=True)
    (repo / "data" / "cycles").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "encrypted_state.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "ledger.enc").write_text("{}", encoding="utf-8")
    (repo / "data" / "cycles" / "2026-12-28.enc").write_text("{}", encoding="utf-8")

    assert git_sync_encrypted_state(repo, "sync with cycles", include_cycles=True) is True
    ls_out = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "origin/main"], cwd=repo, text=True)
    assert "data/cycles/2026-12-28.enc" in ls_out

    # Logging error must not stop trading
    orch = _make_orch(tmp_path / "trade_test")
    orch.brain.research_and_rank_strikes = MagicMock(return_value={
        "bias": "BULLISH_CE", "ce_score": 0.70, "pe_score": 0.30,
        "candidates": [{"underlying": "NIFTY", "expiry": "29-Dec-2026", "strike": 25300.0,
                        "option_type": "CE", "lot_size": 65, "lots": 1, "ltp": 85.0,
                        "iv_pct": 13.5, "ml_win_prob": 0.70}],
        "strike_rejections": [], "atm_quote": {}, "summary": "bull",
    })
    orch.brain.evaluate_option_trade = MagicMock(return_value={
        "action": "BUY", "candidate": orch.brain.research_and_rank_strikes.return_value["candidates"][0],
        "sl_premium": 70.0, "target_premium": 112.0, "reason": "go",
    })
    with patch.object(orch.ledger, "append_cycle_log", side_effect=OSError("disk full")):
        orch.run_five_stage_cycle(allow_new_entries=True)
    assert orch.ledger.state["open_position"] is not None
