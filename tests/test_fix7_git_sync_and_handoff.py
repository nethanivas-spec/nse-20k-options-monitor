import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch
import pytest

# Stub heavy ML/pandas dependencies so runner imports cleanly without network/pandas ABI issues
for _mod, _attr in (("src.ai_ml_brain", "NseOptionsBrain"), ("src.mcp_market_client", "NseBseMcpClient")):
    if _mod not in sys.modules:
        _stub = ModuleType(_mod)
        setattr(_stub, _attr, MagicMock)
        sys.modules[_mod] = _stub

from src.runner import NseOptionsOrchestrator, git_sync_encrypted_state  # noqa: E402


def _init_local_repo_with_bare_remote(tmp_path: Path):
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
    return bare, repo


def test_forced_git_push_fails_then_succeeds_with_backoff(tmp_path: Path):
    _, repo = _init_local_repo_with_bare_remote(tmp_path)
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "data").mkdir(exist_ok=True)
    (repo / "docs" / "encrypted_state.json").write_text('{"a":1}', encoding="utf-8")
    (repo / "data" / "ledger.enc").write_text('{"b":1}', encoding="utf-8")

    real_run = subprocess.run
    push_attempts = 0

    def flaky_push(cmd, **kwargs):
        nonlocal push_attempts
        if cmd[:2] == ["git", "push"]:
            push_attempts += 1
            if push_attempts == 1:
                raise subprocess.CalledProcessError(1, cmd)
        return real_run(cmd, **kwargs)

    with patch("src.runner.subprocess.run", side_effect=flaky_push), patch("src.runner.time.sleep") as mock_sleep:
        ok = git_sync_encrypted_state(repo, "retry test", max_retries=3)

    assert ok is True
    assert push_attempts == 2
    assert mock_sleep.call_count == 1


def test_final_handoff_or_eod_push_failure_raises_nonzero(tmp_path: Path):
    _, repo = _init_local_repo_with_bare_remote(tmp_path)
    orch = NseOptionsOrchestrator(repo_root=repo, passcode="testpass", state_dir=repo / "data", git_auto_push=True)
    orch.brain.active_stack_label = "mock"
    with patch("src.runner.git_sync_encrypted_state", return_value=False):
        with pytest.raises(RuntimeError, match="FATAL"):
            orch.publish_state(force_git_push=True, require_push_success=True)


def test_git_sync_succeeds_when_origin_main_moved_during_session(tmp_path: Path):
    bare, repo = _init_local_repo_with_bare_remote(tmp_path)
    # Another clone advances origin/main while session is running
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-b", "main", str(bare), str(other)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.name", "other"], cwd=other, check=True)
    subprocess.run(["git", "config", "user.email", "other@example.com"], cwd=other, check=True)
    (other / "upstream.txt").write_text("moved", encoding="utf-8")
    subprocess.run(["git", "add", "upstream.txt"], cwd=other, check=True)
    subprocess.run(["git", "commit", "-m", "upstream move"], cwd=other, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "push", "origin", "main"], cwd=other, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    (repo / "docs").mkdir(exist_ok=True)
    (repo / "data").mkdir(exist_ok=True)
    (repo / "docs" / "encrypted_state.json").write_text('{"state":"new"}', encoding="utf-8")
    (repo / "data" / "ledger.enc").write_text('{"ledger":"new"}', encoding="utf-8")

    assert git_sync_encrypted_state(repo, "sync after main moved", max_retries=3) is True
    assert (repo / "docs" / "encrypted_state.json").read_text(encoding="utf-8") == '{"state":"new"}'


def test_afternoon_no_new_entries_blocks_buy_but_still_closes_open_position(tmp_path: Path):
    orch = NseOptionsOrchestrator(repo_root=tmp_path, passcode="testpass", state_dir=tmp_path / "data", git_auto_push=False)
    orch.mcp.get_nifty_spot_and_breadth = MagicMock(return_value={
        "nifty50": 25300.0, "nifty_change_pct": 0.2, "nifty_vwap": 25250.0,
        "india_vix": 13.0, "advances": 30, "declines": 20,
        "heavyweights_green": 7, "heavyweights_total": 10, "market_open": True,
    })
    orch.mcp.get_nifty_historical_ohlcv = MagicMock(return_value=[1] * 100)
    orch.mcp.get_nifty_option_chain_bundle = MagicMock(return_value={
        "expiry": "29-Dec-2026", "lot_size": 65, "atm_strike": 25300.0,
        "pcr": 1.1, "max_pain": 25300.0, "call_oi_wall": 25400.0, "put_oi_floor": 25200.0,
        "strikes": [{"strike": 25300.0, "ce_ltp": 85.0, "pe_ltp": 70.0}],
        "source": "mock", "entry_eligible": True, "is_synthetic": False,
    })
    orch.mcp.verify_pulled_bundle = MagicMock(return_value=(True, "OK"))
    orch.mcp.get_nse_market_news_headlines = MagicMock(return_value=[])
    orch.brain.train_nifty_models = MagicMock(return_value="trained")
    orch.brain.crosscheck_news = MagicMock(return_value={"sentiment": "neutral", "score": 0.0, "conflict": False, "severe_halt": False, "summary": "ok"})
    orch.brain.active_stack_label = "mock"
    orch._trained_today = "2099-01-01"
    cand = {"underlying": "NIFTY", "expiry": "29-Dec-2026", "strike": 25300.0, "option_type": "CE",
            "lot_size": 65, "lots": 1, "ltp": 85.0, "iv_pct": 13.5, "ml_win_prob": 0.70}
    orch.brain.research_and_rank_strikes = MagicMock(return_value={
        "bias": "BULLISH_CE", "ce_score": 0.70, "pe_score": 0.30,
        "candidates": [cand], "strike_rejections": [], "atm_quote": {}, "summary": "bull",
    })
    orch.brain.evaluate_option_trade = MagicMock(return_value={
        "action": "BUY", "candidate": cand, "sl_premium": 70.0, "target_premium": 112.0, "reason": "go",
    })

    # 1. Flat with allow_new_entries=False -> opens NO trade
    orch.run_five_stage_cycle(allow_new_entries=False)
    assert orch.ledger.state["open_position"] is None

    # 2. Open position already exists -> still monitors and closes on target hit
    orch.ledger.open_option_buy("NIFTY", "29-Dec-2026", 25300.0, "CE", 65, 1, 85.0, 25300.0, 13.5, 70.0, 112.0, 0.70, "neutral", 0.0, "open")
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(115.0, 13.5, False))
    orch.run_five_stage_cycle(allow_new_entries=False)
    assert orch.ledger.state["open_position"] is None
    assert len(orch.ledger.state["closed_trades"]) == 1
    assert orch.ledger.state["closed_trades"][0]["exit_reason"] == "TARGET_HIT"
