import re
from pathlib import Path
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "ai_ml_brain.py"


def _load_severe_matcher():
    """Loads SEVERE_RISK_KEYWORDS and the matcher function/expression from ai_ml_brain.py without network or torch."""
    text = SRC.read_text(encoding="utf-8")
    ns = {"re": re}
    # Extract SEVERE_RISK_KEYWORDS tuple
    m = re.search(r"SEVERE_RISK_KEYWORDS\s*=\s*\([^)]*\)", text, re.DOTALL)
    assert m, "SEVERE_RISK_KEYWORDS not found"
    exec(m.group(0), ns)

    # Check if _SEVERE_RISK_PATTERN helper exists (after fix)
    p = re.search(r"_SEVERE_RISK_PATTERN\s*=\s*.*", text)
    if p:
        exec(p.group(0), ns)
        return lambda joined: bool(ns["_SEVERE_RISK_PATTERN"].search(joined))
    # Pre-fix substring matching
    return lambda joined: any(k in joined for k in ns["SEVERE_RISK_KEYWORDS"])


@pytest.mark.parametrize("headline", [
    "company awarded major infrastructure contract worth rs 500 crore",
    "it firm launches new enterprise software platform",
    "board approves issuance of convertible warrants",
    "management gives positive forward guidance for q4",
])
def test_false_positive_substrings_do_not_match_war(headline):
    matcher = _load_severe_matcher()
    assert matcher(headline.lower()) is False


@pytest.mark.parametrize("headline", [
    "breaking: war erupts affecting global oil supply",
    "nse triggers circuit breaker after sharp selloff",
    "exchange announces trading halt in index futures",
    "company faces insolvency proceedings",
    "sebi ban imposed on promoter entity",
    "emergency rate hike shocks bond market",
    "major corporate fraud uncovered",
    "sovereign debt default fears rise",
])
def test_real_severe_keywords_match(headline):
    matcher = _load_severe_matcher()
    assert matcher(headline.lower()) is True
