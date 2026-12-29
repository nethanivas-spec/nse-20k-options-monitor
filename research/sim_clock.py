"""
Historical IST Clock Patch for Research Backtests (lives strictly under research/).

Patches ALL wall-clock calls in imported `src/` modules:
  - `src.theta_decay.datetime` (lines 136, 259: `datetime.now(IST)`)
  - `src.groww_broker.datetime` (line 40: `datetime.now(IST)`)
  - `src.groww_broker.now_ist` (line 39: used by `now_ist_str`, `today_ist_str`, etc.)
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

import pytz

import src.groww_broker as gb
import src.theta_decay as td

IST = pytz.timezone("Asia/Kolkata")


def make_ist_dt(d, hhmm: int) -> datetime:
    return IST.localize(datetime(d.year, d.month, d.day, int(hhmm) // 60, int(hhmm) % 60, 0))


@contextmanager
def frozen_historical_clock(bar_dt_ist: datetime) -> Iterator[None]:
    """Context manager pinning all imported src/ clock helpers to `bar_dt_ist`."""
    target = bar_dt_ist if bar_dt_ist.tzinfo is not None else IST.localize(bar_dt_ist)

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return target.astimezone(tz) if tz is not None else target.replace(tzinfo=None)

    orig_td_dt = td.datetime
    orig_gb_dt = gb.datetime
    orig_gb_now = gb.now_ist

    td.datetime = _FrozenDatetime  # type: ignore[assignment]
    gb.datetime = _FrozenDatetime  # type: ignore[assignment]
    gb.now_ist = lambda: target  # type: ignore[assignment]
    try:
        yield
    finally:
        td.datetime = orig_td_dt  # type: ignore[assignment]
        gb.datetime = orig_gb_dt  # type: ignore[assignment]
        gb.now_ist = orig_gb_now  # type: ignore[assignment]
