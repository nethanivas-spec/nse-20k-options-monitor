"""
Official NSE Equity / F&O Weekday Trading Holidays (2026 & 2027).

Used alongside the live `nse_holidays` MCP check so holiday skipping stays
reliable even if NSE blocks GitHub Actions datacenter IPs (HTTP 403).
"""

from __future__ import annotations

from typing import Dict, Optional

# Format: "YYYY-MM-DD": "Holiday Name"
NSE_TRADING_HOLIDAYS: Dict[str, str] = {
    # 2026 (Weekday closures)
    "2026-01-15": "Municipal Corporation Election - Maharashtra",
    "2026-01-26": "Republic Day",
    "2026-03-03": "Holi",
    "2026-03-26": "Shri Ram Navami",
    "2026-03-31": "Shri Mahavir Jayanti",
    "2026-04-03": "Good Friday",
    "2026-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2026-05-01": "Maharashtra Day",
    "2026-05-28": "Bakri Id",
    "2026-06-26": "Muharram",
    "2026-09-14": "Ganesh Chaturthi",
    "2026-10-02": "Mahatma Gandhi Jayanti",
    "2026-10-20": "Dussehra",
    "2026-11-10": "Diwali-Balipratipada",
    "2026-11-24": "Prakash Gurpurb Sri Guru Nanak Dev",
    "2026-12-25": "Christmas",
    # 2027 (Weekday closures)
    "2027-01-26": "Republic Day",
    "2027-03-10": "Id-Ul-Fitr (Ramadan Eid)",
    "2027-03-22": "Holi",
    "2027-03-26": "Good Friday",
    "2027-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2027-04-15": "Shri Ram Navami",
    "2027-04-19": "Shri Mahavir Jayanti",
    "2027-05-17": "Bakri Id",
    "2027-06-16": "Muharram",
    "2027-10-29": "Diwali Laxmi Pujan",
}


def get_holiday_name(date_str: str) -> Optional[str]:
    return NSE_TRADING_HOLIDAYS.get(str(date_str).strip())


def is_static_nse_holiday(date_str: str) -> bool:
    return str(date_str).strip() in NSE_TRADING_HOLIDAYS
