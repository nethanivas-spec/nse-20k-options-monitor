import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "ai_ml_brain.py"


def _eval_hw_ratio(spot_info):
    text = SRC.read_text(encoding="utf-8")
    # Extract the exact heavyweights ratio snippet from research_and_rank_strikes
    m = re.search(r"(\s+hw_tot_raw[\s\S]*?hw_green_ratio\s*=.*|\s+hw_tot\s*=[\s\S]*?hw_green_ratio\s*=.*)", text)
    assert m, "heavyweights ratio snippet not found"
    snippet = "\n".join(line.strip() for line in m.group(1).splitlines() if line.strip())
    ns = {"spot_info": spot_info}
    exec(snippet, ns)
    return ns["hw_green_ratio"]


def test_zero_green_stays_zero():
    assert _eval_hw_ratio({"heavyweights_green": 0, "heavyweights_total": 10}) == 0.0


def test_missing_or_zero_total_defaults_to_half():
    assert _eval_hw_ratio({"heavyweights_green": None, "heavyweights_total": 10}) == 0.5
    assert _eval_hw_ratio({"heavyweights_green": 0, "heavyweights_total": 0}) == 0.5
    assert _eval_hw_ratio({"heavyweights_green": 3, "heavyweights_total": None}) == 0.5
    assert _eval_hw_ratio({}) == 0.5


def test_nonzero_green_computes_ratio():
    assert _eval_hw_ratio({"heavyweights_green": 7, "heavyweights_total": 10}) == 0.7
