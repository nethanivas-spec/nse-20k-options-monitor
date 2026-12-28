import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

# Stub heavy ML/pandas dependencies so runner imports cleanly in lightweight test envs
for _mod, _attr in (("src.ai_ml_brain", "NseOptionsBrain"), ("src.mcp_market_client", "NseBseMcpClient")):
    if _mod not in sys.modules:
        _stub = ModuleType(_mod)
        setattr(_stub, _attr, MagicMock)
        sys.modules[_mod] = _stub

from src.runner import git_sync_encrypted_state  # noqa: E402


def test_forced_git_push_retries_with_backoff_and_returns_false_on_exhaustion(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "docs" / "encrypted_state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "ledger.enc").write_text("{}", encoding="utf-8")

    push_calls = 0

    def fake_run(cmd, **kwargs):
        nonlocal push_calls
        m = MagicMock()
        m.returncode = 0
        if cmd[:2] == ["git", "diff"]:
            m.returncode = 1
        elif cmd[:2] == ["git", "push"]:
            push_calls += 1
            raise RuntimeError("push failed")
        return m

    with patch("src.runner.subprocess.run", side_effect=fake_run), patch("src.runner.time.sleep") as mock_sleep:
        ok = git_sync_encrypted_state(tmp_path, "test", max_retries=3)

    assert ok is False
    assert push_calls == 3
    assert mock_sleep.call_count == 2


def test_workflow_blocks_new_entries_when_morning_session_failed():
    wf = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "indian_1k_mock_test.yml").read_text(encoding="utf-8")
    assert "needs.morning_session.result" in wf
    assert "--no-new-entries" in wf
