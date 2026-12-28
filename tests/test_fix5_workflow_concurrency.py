from pathlib import Path
import re


def test_workflow_cancel_in_progress_is_false():
    wf = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "indian_1k_mock_test.yml").read_text(encoding="utf-8")
    m = re.search(r"cancel-in-progress:\s*(.+)", wf)
    assert m is not None, "cancel-in-progress not found in workflow"
    assert m.group(1).strip().lower() == "false"
