import re
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

# Stub heavy ML/pandas dependencies so runner imports cleanly without network/pandas ABI issues
for _mod, _attr in (("src.ai_ml_brain", "NseOptionsBrain"), ("src.mcp_market_client", "NseBseMcpClient")):
    if _mod not in sys.modules:
        _stub = ModuleType(_mod)
        setattr(_stub, _attr, MagicMock)
        sys.modules[_mod] = _stub

from src.crypto_publisher import load_encrypted_json  # noqa: E402
from src.groww_broker import today_ist_str  # noqa: E402
from src.runner import NseOptionsOrchestrator  # noqa: E402


def _make_buy_orch(tmp_path: Path, fresh_prem: float, used_synth: bool):
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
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
    orch.mcp.lookup_specific_option_quote = MagicMock(return_value=(fresh_prem, 14.0, used_synth))
    orch.brain.crosscheck_news = MagicMock(return_value={"sentiment": "neutral", "score": 0.0, "conflict": False, "severe_halt": False, "summary": "ok"})
    orch.brain.active_stack_label = "mock"
    orch._trained_today = today_ist_str()

    cand = {
        "contract": "NIFTY 29-Dec-2026 25300 CE", "underlying": "NIFTY", "expiry": "29-Dec-2026",
        "strike": 25300.0, "option_type": "CE", "lot_size": 65, "lots": 1,
        "ltp": 85.0, "iv_pct": 13.5, "ml_win_prob": 0.70,
    }
    orch.brain.research_and_rank_strikes = MagicMock(return_value={
        "bias": "BULLISH_CE", "ce_score": 0.70, "pe_score": 0.30,
        "lgbm_prior_ce": 0.64, "lgbm_prior_pe": 0.38,
        "candidates": [cand], "strike_rejections": [], "atm_quote": {}, "summary": "bull",
    })
    orch.brain.evaluate_option_trade = MagicMock(return_value={
        "action": "BUY", "candidate": cand, "sl_premium": 70.05, "target_premium": 112.76, "reason": "go",
    })
    return orch


def test_ai_ml_brain_neutralizes_daily_prior_to_half_and_exports_lgbm_values():
    src = (Path(__file__).resolve().parents[1] / "src" / "ai_ml_brain.py").read_text(encoding="utf-8")
    assert re.search(r"prior_ce\s*=\s*0\.50", src)
    assert re.search(r"prior_pe\s*=\s*0\.50", src)
    assert '"lgbm_prior_ce": round(self.daily_prior_ce, 4)' in src
    assert '"lgbm_prior_pe": round(self.daily_prior_pe, 4)' in src


def test_requote_rejects_synthetic_fallback(tmp_path: Path):
    orch = _make_buy_orch(tmp_path, fresh_prem=85.0, used_synth=True)
    orch.run_five_stage_cycle(allow_new_entries=True)
    assert orch.ledger.state["open_position"] is None
    dec = load_encrypted_json(tmp_path / "data" / "cycles" / f"{today_ist_str()}.enc", "testpass")
    assert dec["cycles"][-1]["gate"] == "REQUOTE_SYNTHETIC_REJECTED"
    assert dec["cycles"][-1]["lgbm_prior_ce"] == 0.64


def test_requote_aborts_if_drift_exceeds_1_5_pct(tmp_path: Path):
    orch = _make_buy_orch(tmp_path, fresh_prem=87.0, used_synth=False)  # +2.35% > 1.5%
    orch.run_five_stage_cycle(allow_new_entries=True)
    assert orch.ledger.state["open_position"] is None
    dec = load_encrypted_json(tmp_path / "data" / "cycles" / f"{today_ist_str()}.enc", "testpass")
    assert dec["cycles"][-1]["gate"] == "REQUOTE_DRIFT_ABORT"


def test_requote_recalculates_sl_target_and_lots_on_valid_fresh_quote(tmp_path: Path):
    orch = _make_buy_orch(tmp_path, fresh_prem=86.0, used_synth=False)  # +1.18% <= 1.5%
    orch.run_five_stage_cycle(allow_new_entries=True)
    pos = orch.ledger.state["open_position"]
    assert pos is not None
    expected_slipped = round(86.0 * 1.005, 2)
    assert pos["entry_premium"] == expected_slipped
    assert pos["stop_loss_premium"] == round(expected_slipped * 0.82, 2)
    assert pos["target_premium"] == round(expected_slipped * 1.32, 2)
