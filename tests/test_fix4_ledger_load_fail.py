from pathlib import Path
import pytest

from src.groww_broker import GrowwOptionsLedger


def test_corrupt_ledger_enc_raises_and_is_not_overwritten(tmp_path: Path):
    enc_file = tmp_path / "ledger.enc"
    original_content = '{"v":1,"bad":"corrupt"}'
    enc_file.write_text(original_content, encoding="utf-8")

    with pytest.raises(Exception):
        GrowwOptionsLedger(state_dir=tmp_path, passcode="testpass")

    assert enc_file.read_text(encoding="utf-8") == original_content


def test_wrong_passcode_raises_and_preserves_ledger_enc(tmp_path: Path):
    led = GrowwOptionsLedger(state_dir=tmp_path, passcode="correctpass")
    led.save()
    saved_bytes = (tmp_path / "ledger.enc").read_bytes()

    with pytest.raises(Exception):
        GrowwOptionsLedger(state_dir=tmp_path, passcode="wrongpass")

    assert (tmp_path / "ledger.enc").read_bytes() == saved_bytes
