import re
from pathlib import Path
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "mcp_market_client.py"


def _load_boilerplate_matcher():
    text = SRC.read_text(encoding="utf-8")
    ns = {"re": re}
    m = re.search(r"boilerplate_noise\s*=\s*\((.*?)\)", text, re.DOTALL)
    assert m, "boilerplate_noise not found"
    exec(f"boilerplate_noise = ({m.group(1)})", ns)
    p = re.search(r"boilerplate_pattern\s*=\s*.*", text)
    if p:
        exec(p.group(0), ns)
        return lambda line: bool(ns["boilerplate_pattern"].search(line.lower()))
    return lambda line: any(bp in f" {line.lower()} " for bp in ns["boilerplate_noise"])


def test_segment_is_not_filtered_as_egm():
    matcher = _load_boilerplate_matcher()
    assert matcher("[RELIANCE] Revenue rises 14% in retail segment") is False
    assert matcher("[TCS] New banking segment contract wins") is False


@pytest.mark.parametrize("headline", [
    "[HDFCBANK] Outcome of AGM held on 28-Dec-2026",
    "[INFY] Notice of EGM scheduled next week",
    "[RELIANCE] Closure of trading window",
])
def test_real_boilerplate_is_still_filtered(headline):
    matcher = _load_boilerplate_matcher()
    assert matcher(headline) is True
