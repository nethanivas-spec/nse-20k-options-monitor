from pathlib import Path
from src.crypto_publisher import load_encrypted_json
from src.groww_broker import GrowwOptionsLedger


def test_cycle_log_appends_and_never_truncates(tmp_path: Path):
    led = GrowwOptionsLedger(state_dir=tmp_path, passcode="testpass")
    assert hasattr(led, "append_cycle_log"), "append_cycle_log not implemented"

    for i in range(150):
        led.append_cycle_log({
            "time_ist": f"2026-12-28 09:{i % 60:02d}:00 IST",
            "bias": "NEUTRAL_RANGE",
            "gate": "NEUTRAL_REGIME",
            "ce_score": 0.48,
            "pe_score": 0.31,
            "reason": f"cycle {i}",
            "expiry": "29-Dec-2026",
            "dte_days": 1.2,
            "atm_ce_premium": 85.0,
            "atm_pe_premium": 70.0,
            "atm_ce_delta": 0.54,
            "atm_pe_delta": -0.46,
            "atm_ce_bid": None,
            "atm_ce_ask": None,
            "atm_pe_bid": None,
            "atm_pe_ask": None,
            "strike_rejections": [{"strike": 25300, "option_type": "CE", "reason": "risk_budget"}],
        }, date_str="2026-12-28")

    enc_path = tmp_path / "cycles" / "2026-12-28.enc"
    assert enc_path.exists()
    data = load_encrypted_json(enc_path, "testpass")
    assert len(data["cycles"]) == 150
