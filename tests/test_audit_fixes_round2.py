from pathlib import Path
from unittest.mock import MagicMock, patch
import subprocess
import sys
from types import ModuleType

for _mod, _attr in (("src.ai_ml_brain", "NseOptionsBrain"), ("src.mcp_market_client", "NseBseMcpClient")):
    if _mod not in sys.modules:
        _stub = ModuleType(_mod)
        setattr(_stub, _attr, MagicMock)
        sys.modules[_mod] = _stub

from src.runner import git_sync_encrypted_state  # noqa: E402


def test_git_sync_returns_false_when_push_fails_then_fetch_fails_with_unpushed_commit(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "docs" / "encrypted_state.json").write_text('{"x":1}', encoding="utf-8")
    (tmp_path / "data" / "ledger.enc").write_text('{"y":1}', encoding="utf-8")

    # Simulate: attempt 1 commits locally, push fails; attempt 2 fetch fails, diff --cached --quiet is 0
    def fake_run(cmd, **kwargs):
        m = MagicMock()
        m.returncode = 0
        if cmd[:2] == ["git", "fetch"]:
            m.returncode = 1
        elif cmd[:2] == ["git", "diff"]:
            m.returncode = 0
        elif cmd[:2] == ["git", "push"]:
            raise subprocess.CalledProcessError(1, cmd)
        return m

    with patch("src.runner.subprocess.run", side_effect=fake_run), patch("src.runner.time.sleep"):
        ok = git_sync_encrypted_state(tmp_path, "test", max_retries=2)
    assert ok is False


def test_cycle_log_only_staged_on_forced_push(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "data" / "cycles").mkdir(parents=True)
    (tmp_path / "docs" / "encrypted_state.json").write_text('{"x":1}', encoding="utf-8")
    (tmp_path / "data" / "ledger.enc").write_text('{"y":1}', encoding="utf-8")
    (tmp_path / "data" / "cycles" / "2026-12-28.enc").write_text('{"c":1}', encoding="utf-8")

    added_cmds = []

    def fake_run(cmd, **kwargs):
        m = MagicMock()
        m.returncode = 0
        if cmd[:2] == ["git", "add"]:
            added_cmds.append(cmd)
        elif cmd[:2] == ["git", "diff"]:
            m.returncode = 1
        return m

    with patch("src.runner.subprocess.run", side_effect=fake_run):
        git_sync_encrypted_state(tmp_path, "90s", max_retries=1, include_cycles=False)
        assert not any("data/cycles" in c for c in added_cmds)
        added_cmds.clear()
        git_sync_encrypted_state(tmp_path, "forced", max_retries=3, include_cycles=True)
        assert any("data/cycles" in c for c in added_cmds)
