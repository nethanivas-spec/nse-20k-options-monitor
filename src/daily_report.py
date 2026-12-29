"""
Daily Post-Close Report Generator (Encrypted Full Report + Safe Public Actions Summary).

Summarizes:
  - start_time_ist / end_time_ist
  - errors (count + summaries)
  - data_gaps (gaps > 120s between consecutive cycles)
  - synthetic_polls (count & %)
  - signals (taken/rejected/synthetic excluded/clean outcomes)
  - rejection_reasons (counts by gate)
  - trades (full trade summary saved in encrypted `data/reports/YYYY-MM-DD.enc`)
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .crypto_publisher import load_encrypted_json, save_encrypted_json
from .groww_broker import today_ist_str
from .signal_tracker import summarize_signals


def _parse_ist_ts(ts_str: str) -> Optional[datetime]:
    s = (ts_str or "").replace(" IST", "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def build_daily_report(
    *,
    date_str: str,
    cycles: List[Dict[str, Any]],
    signals: List[Dict[str, Any]],
    ledger_state: Dict[str, Any],
    gap_threshold_sec: int = 120,
) -> Dict[str, Any]:
    """Builds a structured daily operational & paper-trading report."""
    cycle_times = [_parse_ist_ts(str(c.get("time_ist", ""))) for c in cycles]
    valid_times = [t for t in cycle_times if t is not None]

    start_time_ist = cycles[0].get("time_ist") if cycles else None
    end_time_ist = cycles[-1].get("time_ist") if cycles else None

    data_gaps: List[Dict[str, Any]] = []
    for idx in range(1, len(valid_times)):
        delta = (valid_times[idx] - valid_times[idx - 1]).total_seconds()
        if delta > gap_threshold_sec:
            data_gaps.append(
                {
                    "from_ist": valid_times[idx - 1].strftime("%Y-%m-%d %H:%M:%S IST"),
                    "to_ist": valid_times[idx].strftime("%Y-%m-%d %H:%M:%S IST"),
                    "gap_seconds": int(delta),
                }
            )

    rejection_reasons: Dict[str, int] = {}
    synthetic_polls = 0
    for c in cycles:
        gate = str(c.get("gate") or "UNKNOWN")
        if gate != "EXECUTED_BUY":
            rejection_reasons[gate] = rejection_reasons.get(gate, 0) + 1
        reason_l = str(c.get("reason") or "").lower()
        if gate == "SYNTHETIC_CHAIN_BLOCK" or "synthetic" in reason_l or c.get("is_synthetic"):
            synthetic_polls += 1

    # Extract today's error/warning thoughts from ledger
    errors: List[Dict[str, str]] = []
    for t in ledger_state.get("thought_stream", []):
        ts = str(t.get("time_ist") or "")
        lvl = str(t.get("level") or "").upper()
        if ts.startswith(date_str) and lvl in ("ERROR", "WARN"):
            errors.append(
                {
                    "time_ist": ts,
                    "tag": str(t.get("tag") or ""),
                    "message": str(t.get("message") or ""),
                }
            )

    trades_today = [
        t for t in ledger_state.get("closed_trades", [])
        if str(t.get("entry_date") or "") == date_str or str(t.get("exit_date") or "") == date_str
    ]
    trades_summary = {
        "count": len(trades_today),
        "wins": sum(1 for t in trades_today if float(t.get("net_pnl", 0.0)) > 0),
        "losses": sum(1 for t in trades_today if float(t.get("net_pnl", 0.0)) <= 0),
        "net_pnl": round(sum(float(t.get("net_pnl", 0.0)) for t in trades_today), 2),
        "exit_reasons": [str(t.get("exit_reason") or "") for t in trades_today],
    }

    total_cycles = len(cycles)
    return {
        "date": date_str,
        "start_time_ist": start_time_ist,
        "end_time_ist": end_time_ist,
        "total_cycles": total_cycles,
        "errors_count": len(errors),
        "errors": errors,
        "data_gaps_count": len(data_gaps),
        "data_gaps": data_gaps,
        "synthetic_polls": synthetic_polls,
        "synthetic_polls_pct": round((synthetic_polls / max(1, total_cycles)) * 100.0, 2) if total_cycles else 0.0,
        "signals": summarize_signals(signals),
        "rejection_reasons": rejection_reasons,
        "trades": trades_summary,
    }


def save_daily_report(report: Dict[str, Any], passcode: str, state_dir: str | Path) -> Path:
    d = str(report["date"])
    path = Path(state_dir) / "reports" / f"{d}.enc"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_encrypted_json(report, passcode, path)
    return path


def format_public_markdown_summary(report: Dict[str, Any]) -> str:
    """
    Formats a safe non-financial Markdown summary for GitHub Actions `$GITHUB_STEP_SUMMARY`.
    Never includes balances, passcode, tokens, or decrypted rupee P&L amounts.
    """
    sig = report.get("signals", {})
    tr = report.get("trades", {})
    rej_rows = "\n".join(
        f"| `{k}` | {v} |" for k, v in sorted(report.get("rejection_reasons", {}).items(), key=lambda x: -x[1])
    ) or "| (none) | 0 |"

    return (
        f"### Daily Engine Report — {report.get('date')}\n\n"
        f"| Metric | Value |\n"
        f"|---|---|\n"
        f"| Start Time | `{report.get('start_time_ist') or 'N/A'}` |\n"
        f"| End Time | `{report.get('end_time_ist') or 'N/A'}` |\n"
        f"| Total Cycles | {report.get('total_cycles', 0)} |\n"
        f"| Errors / Warnings | {report.get('errors_count', 0)} |\n"
        f"| Data Gaps (>120s) | {report.get('data_gaps_count', 0)} |\n"
        f"| Synthetic Polls | {report.get('synthetic_polls', 0)} ({report.get('synthetic_polls_pct', 0)}%) |\n"
        f"| Signals (Total / Clean / Synthetic Excluded) | {sig.get('total_signals', 0)} / {sig.get('clean_signal_count', 0)} / {sig.get('synthetic_excluded_count', 0)} |\n"
        f"| Trades Taken (W / L) | {tr.get('count', 0)} ({tr.get('wins', 0)} / {tr.get('losses', 0)}) |\n\n"
        f"#### Rejection Reasons (Cycle Log)\n\n"
        f"| Gate | Count |\n"
        f"|---|---:|\n"
        f"{rej_rows}\n"
    )


def generate_report_for_date(
    *,
    state_dir: str | Path,
    passcode: str,
    date_str: Optional[str] = None,
) -> Dict[str, Any]:
    sdir = Path(state_dir)
    d = date_str or today_ist_str()

    cycle_path = sdir / "cycles" / f"{d}.enc"
    cycles_doc = load_encrypted_json(cycle_path, passcode) if cycle_path.exists() else {}
    cycles = (cycles_doc or {}).get("cycles", []) if isinstance(cycles_doc, dict) else []

    sig_path = sdir / "signals" / f"{d}.enc"
    sig_doc = load_encrypted_json(sig_path, passcode) if sig_path.exists() else {}
    signals = (sig_doc or {}).get("signals", []) if isinstance(sig_doc, dict) else []

    led_path = sdir / "ledger.enc"
    ledger_state = load_encrypted_json(led_path, passcode) if led_path.exists() else {}
    ledger_state = ledger_state if isinstance(ledger_state, dict) else {}

    report = build_daily_report(
        date_str=d,
        cycles=cycles,
        signals=signals,
        ledger_state=ledger_state,
    )
    save_daily_report(report, passcode, sdir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate encrypted daily NSE paper-trading report")
    parser.add_argument("--date", default=today_ist_str(), help="Report date YYYY-MM-DD (IST)")
    parser.add_argument("--state-dir", default=None, help="Directory holding ledger.enc, cycles/, signals/")
    args = parser.parse_args()

    passcode = os.environ.get("MONITOR_PASSCODE", "").strip()
    if not passcode:
        raise SystemExit("ERROR: MONITOR_PASSCODE is required.")

    repo_root = Path(__file__).resolve().parents[1]
    sdir = Path(args.state_dir) if args.state_dir else (repo_root / "data")
    report = generate_report_for_date(state_dir=sdir, passcode=passcode, date_str=args.date)
    md = format_public_markdown_summary(report)
    print(md, flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write("\n" + md + "\n")


if __name__ == "__main__":
    main()
