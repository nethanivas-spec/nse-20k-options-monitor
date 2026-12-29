"""
NSE-Focused Streamable HTTP MCP Client (`bshada/nse-bse-mcp`) for ₹20,000 Options Trading.

Stage 1 ("Pull the data and verify"):
- Live NIFTY 50 Spot, Intraday VWAP, India VIX & Market Open/Close Status
- Historical NIFTY 50 OHLCV & VIX History
- NIFTY 50 Heavyweight Constituents Breadth (`HDFCBANK`, `RELIANCE`, `ICICIBANK`, `INFY`, `TCS`, etc.)
- Live NSE Option Chain V3 (`nse_get_expiry_dates`, `nse_filtered_option_chain`,
  `nse_compile_option_chain`, `nse_fno_lots`)
- Live NSE Corporate Announcements (`nse_corporate_announcements`) for News Cross-Check
- Strict Data Verification Gate (`verify_data_bundle`) before Stage 2 runs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytz
import requests
import yfinance as yf

from .nse_holidays import is_static_nse_holiday
from .theta_decay import bs_option_price, parse_nse_expiry_ist

IST = pytz.timezone("Asia/Kolkata")

NIFTY_HEAVYWEIGHTS = [
    "HDFCBANK", "RELIANCE", "ICICIBANK", "INFY", "TCS",
    "BHARTIARTL", "SBIN", "LT", "ITC", "AXISBANK",
]

# SEBI / NSE 2026 Default Index Lot Sizes (overridden dynamically by `nse_fno_lots` when available)
DEFAULT_NSE_LOTS = {
    "NIFTY": 65,
    "BANKNIFTY": 30,
    "FINNIFTY": 60,
    "MIDCPNIFTY": 120,
}


def _next_nse_nifty_expiries(ref_dt: datetime, count: int = 3) -> List[str]:
    """Computes upcoming weekly NSE NIFTY expiry dates (Tuesdays) in DD-Mon-YYYY format."""
    out: List[str] = []
    cur = ref_dt
    while len(out) < count:
        # NSE NIFTY weekly expiry = Tuesday (weekday 1)
        days_ahead = (1 - cur.weekday()) % 7
        candidate = cur + timedelta(days=days_ahead)
        # If today is expiry day past 15:25 IST, roll to next week
        if days_ahead == 0 and (cur.hour * 60 + cur.minute) >= (15 * 60 + 25):
            cur = cur + timedelta(days=1)
            continue
        fmt = candidate.strftime("%d-%b-%Y")
        if fmt not in out:
            out.append(fmt)
        cur = candidate + timedelta(days=1)
    return out


def parse_nse_chain_timestamp_ist(ts_str: str) -> Optional[datetime]:
    """Parses NSE option-chain `records.timestamp` (e.g. '28-Dec-2026 10:32:41') as Asia/Kolkata datetime."""
    s = (ts_str or "").strip()
    if not s:
        return None
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%d-%B-%Y %H:%M:%S"):
        try:
            return IST.localize(datetime.strptime(s, fmt))
        except ValueError:
            continue
    return None


class NseBseMcpClient:
    """Client for bshada/nse-bse-mcp Streamable HTTP server focused on NSE Spot & Options."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:3000",
        local_repo_dir: Optional[str | Path] = None,
        auto_start: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mcp_url = f"{self.base_url}/mcp"
        self.health_url = f"{self.base_url}/health"
        self.local_repo_dir = (
            Path(local_repo_dir)
            if local_repo_dir
            else Path(__file__).resolve().parents[1] / "nse-bse-mcp"
        )
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0
        self._req_id_lock = threading.Lock()
        self._lot_cache: Dict[str, int] = dict(DEFAULT_NSE_LOTS)
        self._nse_http: Optional[requests.Session] = None
        self._nse_cookie_ts: float = 0.0
        self._news_cache: List[str] = []
        self._news_cache_ts: float = 0.0

        if auto_start:
            self.ensure_server_running()

    def is_healthy(self) -> bool:
        try:
            resp = requests.get(self.health_url, timeout=3)
            return resp.status_code == 200 and resp.json().get("status") == "ok"
        except Exception:
            return False

    def ensure_server_running(self, wait_seconds: int = 25) -> bool:
        if self.is_healthy():
            return True

        env = os.environ.copy()
        env.setdefault("PORT", self.base_url.split(":")[-1])

        dist_entry = self.local_repo_dir / "dist" / "index.js"
        node_bin = shutil.which("node")
        mcp_bin = shutil.which("nse-bse-mcp")
        npx_bin = shutil.which("npx")

        if dist_entry.exists() and node_bin:
            cmd = [node_bin, str(dist_entry)]
            cwd = str(self.local_repo_dir)
        elif mcp_bin:
            cmd = [mcp_bin]
            cwd = None
        elif npx_bin:
            cmd = [npx_bin, "-y", "nse-bse-mcp@0.1.5"]
            cwd = None
        else:
            return False

        self._proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if self.is_healthy():
                return True
            time.sleep(0.6)
        return self.is_healthy()

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

    def call_tool(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None, timeout: int | float = 22) -> Any:
        with self._req_id_lock:
            self._req_id += 1
            req_id = self._req_id
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        resp = requests.post(self.mcp_url, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()

        body_text = resp.text.strip()
        rpc_obj = None
        if resp.headers.get("content-type", "").startswith("text/event-stream") or body_text.startswith("event:"):
            for line in body_text.splitlines():
                if line.startswith("data:"):
                    candidate = line[len("data:"):].strip()
                    if candidate:
                        rpc_obj = json.loads(candidate)
        else:
            rpc_obj = resp.json()

        if not rpc_obj:
            raise RuntimeError(f"Empty MCP response from {tool_name}")
        if "error" in rpc_obj:
            raise RuntimeError(f"MCP RPC error ({tool_name}): {rpc_obj['error']}")

        result = rpc_obj.get("result", {})
        if result.get("isError"):
            err_txt = " ".join(c.get("text", "") for c in result.get("content", []))
            raise RuntimeError(err_txt)

        text_blocks = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        raw_text = "\n".join(text_blocks).strip()
        return self._extract_json_from_mcp_text(raw_text)

    @staticmethod
    def _extract_json_from_mcp_text(raw_text: str) -> Any:
        if not raw_text:
            return None
        try:
            return json.loads(raw_text)
        except Exception:
            pass
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", raw_text)
        if match:
            snippet = match.group(1)
            snippet = re.sub(r"\n*\[\.\.\.\s+\d+\s+more words truncated[\s\S]*$", "", snippet).strip()
            try:
                return json.loads(snippet)
            except Exception:
                pass
        return raw_text

    # ------------------------------------------------------------------
    # NSE Holiday & Lot Size Queries
    # ------------------------------------------------------------------

    def is_nse_holiday(self, date_str: str) -> bool:
        if is_static_nse_holiday(date_str):
            return True
        try:
            data = self.call_tool("nse_holidays", {"type": "trading"})
            raw_str = json.dumps(data) if not isinstance(data, str) else data
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            return dt.strftime("%d-%b-%Y").lower() in raw_str.lower()
        except Exception:
            return False

    def get_lot_size(self, symbol: str = "NIFTY") -> int:
        sym = symbol.upper().strip()
        if len(self._lot_cache) == len(DEFAULT_NSE_LOTS):
            try:
                lots = self.call_tool("nse_fno_lots", {"max_items": 250})
                if isinstance(lots, dict):
                    for k, v in lots.items():
                        if isinstance(v, (int, float)) and int(v) > 0:
                            self._lot_cache[str(k).upper().strip()] = int(v)
            except Exception:
                pass
        return int(self._lot_cache.get(sym, DEFAULT_NSE_LOTS.get(sym, 65)))

    # ------------------------------------------------------------------
    # NIFTY 50 Spot, Intraday VWAP, History & Heavyweights
    # ------------------------------------------------------------------

    def get_nifty_spot_and_breadth(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "nifty50": None,
            "nifty_open": None,
            "nifty_high": None,
            "nifty_low": None,
            "nifty_prev_close": None,
            "nifty_change_pct": None,
            "nifty_vwap": None,
            "india_vix": None,
            "market_open": False,
            "advances": None,
            "declines": None,
            "heavyweights_green": 0,
            "heavyweights_total": 0,
            "heavyweight_leaders": [],
            "data_source": "nse-bse-mcp (NSE)",
        }

        # 1. Market open/close state + NIFTY 50 via `nse_get_market_status`
        try:
            status = self.call_tool("nse_get_market_status", {})
            states = status if isinstance(status, list) else (status.get("marketState", []) if isinstance(status, dict) else [])
            for st in states:
                if isinstance(st, dict) and str(st.get("market", "")).lower().startswith("capital"):
                    info["market_open"] = "open" in str(st.get("marketStatus", "")).lower()
                    if st.get("last"):
                        info["nifty50"] = float(st["last"])
                    if st.get("percentChange") is not None:
                        info["nifty_change_pct"] = float(st["percentChange"])
                    break
        except Exception:
            pass

        # 2. All NSE indices (`NIFTY 50` OHLC + `INDIA VIX`) via `nse_list_indices`
        try:
            idx_resp = self.call_tool("nse_list_indices", {"max_items": 40})
            rows = idx_resp.get("data", idx_resp) if isinstance(idx_resp, dict) else idx_resp
            if isinstance(rows, list):
                for r in rows:
                    nm = str(r.get("index", r.get("indexSymbol", ""))).upper()
                    if nm == "NIFTY 50":
                        info["nifty50"] = float(r.get("last") or info["nifty50"] or 0)
                        info["nifty_open"] = float(r.get("open") or info["nifty50"] or 0)
                        info["nifty_high"] = float(r.get("high") or info["nifty50"] or 0)
                        info["nifty_low"] = float(r.get("low") or info["nifty50"] or 0)
                        info["nifty_prev_close"] = float(r.get("previousClose") or info["nifty50"] or 0)
                        info["nifty_change_pct"] = float(r.get("percentChange") or info["nifty_change_pct"] or 0.0)
                        if r.get("advances") is not None:
                            info["advances"] = int(str(r.get("advances") or 0))
                            info["declines"] = int(str(r.get("declines") or 0))
                    elif "INDIA VIX" in nm:
                        info["india_vix"] = round(float(r.get("last") or 0), 2)
        except Exception:
            pass

        # 3. NIFTY 50 Constituents & Top-10 Heavyweights via `nse_list_stocks_by_index`
        try:
            c_resp = self.call_tool(
                "nse_list_stocks_by_index",
                {
                    "index": "NIFTY 50",
                    "max_items": 55,
                    "fields": ["symbol", "lastPrice", "pChange", "open", "dayHigh", "dayLow", "totalTradedValue"],
                },
            )
            rows = c_resp.get("data", c_resp) if isinstance(c_resp, dict) else c_resp
            if isinstance(rows, list):
                adv, dec, hw_green, hw_tot = 0, 0, 0, 0
                hw_list = []
                for r in rows:
                    sym = str(r.get("symbol", "")).upper().strip()
                    if not sym or "NIFTY" in sym:
                        continue
                    pc = float(r.get("pChange") or 0.0)
                    if pc >= 0:
                        adv += 1
                    else:
                        dec += 1
                    if sym in NIFTY_HEAVYWEIGHTS:
                        hw_tot += 1
                        if pc > 0:
                            hw_green += 1
                        hw_list.append({"symbol": sym, "ltp": float(r.get("lastPrice") or 0), "pchange": round(pc, 2)})
                if adv + dec > 0:
                    info["advances"] = adv
                    info["declines"] = dec
                info["heavyweights_green"] = hw_green
                info["heavyweights_total"] = hw_tot
                info["heavyweight_leaders"] = sorted(hw_list, key=lambda x: abs(x["pchange"]), reverse=True)[:5]
        except Exception:
            pass

        # 3b. Cloud-IP / Truncation Fallback for Top-10 NIFTY Heavyweights breadth
        if info["heavyweights_total"] < 5:
            try:
                hw_tickers = [f"{s}.NS" for s in NIFTY_HEAVYWEIGHTS]
                hw_df = yf.download(hw_tickers, period="2d", interval="1d", progress=False, threads=False)
                if not hw_df.empty and "Close" in hw_df:
                    closes = hw_df["Close"].dropna(how="all")
                    if len(closes) >= 2:
                        hw_green, hw_tot, hw_list = 0, 0, []
                        for s in NIFTY_HEAVYWEIGHTS:
                            col = f"{s}.NS"
                            if col in closes.columns and closes[col].dropna().shape[0] >= 2:
                                vals = closes[col].dropna()
                                prev_v, last_v = float(vals.iloc[-2]), float(vals.iloc[-1])
                                if prev_v > 0:
                                    pc = ((last_v - prev_v) / prev_v) * 100.0
                                    hw_tot += 1
                                    if pc > 0:
                                        hw_green += 1
                                    hw_list.append({"symbol": s, "ltp": round(last_v, 2), "pchange": round(pc, 2)})
                        if hw_tot > 0:
                            info["heavyweights_green"] = hw_green
                            info["heavyweights_total"] = hw_tot
                            info["heavyweight_leaders"] = sorted(hw_list, key=lambda x: abs(x["pchange"]), reverse=True)[:5]
            except Exception:
                pass

        # 4. Compute Volume-Weighted Intraday NIFTY 50 VWAP (via `NIFTYBEES.NS` 5m volume proxy)
        #    + Intraday 5m Momentum (15m/30m return, Intraday RSI-14, and 09:15-09:30 Opening Range Breakout)
        info.setdefault("vwap_source", "TypicalPrice-TWAP")
        info.setdefault("ret_15m_pct", 0.0)
        info.setdefault("ret_30m_pct", 0.0)
        info.setdefault("intraday_rsi_14", 50.0)
        info.setdefault("orb_breakout", "INSIDE_ORB")
        try:
            n_5m = yf.Ticker("^NSEI").history(period="2d", interval="5m")
            if not n_5m.empty:
                last_day = n_5m.index[-1].date()
                day_bars = n_5m[n_5m.index.date == last_day]
                if day_bars.empty:
                    day_bars = n_5m.tail(30)
                tp = (day_bars["High"] + day_bars["Low"] + day_bars["Close"]) / 3.0
                vwap_val = float(tp.mean())

                # Volume-weight using NIFTYBEES.NS ETF 5m traded volume (since ^NSEI index reports 0 native volume)
                try:
                    bees_5m = yf.Ticker("NIFTYBEES.NS").history(period="2d", interval="5m")
                    if not bees_5m.empty:
                        bees_day = bees_5m[bees_5m.index.date == last_day]
                        common_idx = day_bars.index.intersection(bees_day.index)
                        if len(common_idx) >= 3:
                            vols = bees_day.loc[common_idx, "Volume"].clip(lower=0.0)
                            if float(vols.sum()) > 0:
                                vwap_val = float((tp.loc[common_idx] * vols).sum() / vols.sum())
                                info["vwap_source"] = "NIFTYBEES-VolWeighted-VWAP"
                except Exception:
                    pass

                info["nifty_vwap"] = round(vwap_val, 2)

                # Intraday 15m / 30m momentum, 5m RSI-14, and 09:15-09:30 Opening Range Breakout (ORB)
                closes_all = n_5m["Close"].dropna()
                if len(closes_all) >= 16:
                    d5 = closes_all.diff()
                    up5 = d5.clip(lower=0.0).rolling(14).mean().iloc[-1]
                    dn5 = (-d5.clip(upper=0.0)).rolling(14).mean().iloc[-1]
                    info["intraday_rsi_14"] = round(100.0 - (100.0 / (1.0 + (float(up5) / max(1e-9, float(dn5))))), 1)

                day_closes = day_bars["Close"].dropna()
                curr_px = float(info["nifty50"] or (day_closes.iloc[-1] if not day_closes.empty else 0.0))
                if curr_px > 0 and len(day_closes) >= 4:
                    p15 = float(day_closes.iloc[-4])
                    info["ret_15m_pct"] = round(((curr_px - p15) / p15) * 100.0, 3) if p15 > 0 else 0.0
                if curr_px > 0 and len(day_closes) >= 7:
                    p30 = float(day_closes.iloc[-7])
                    info["ret_30m_pct"] = round(((curr_px - p30) / p30) * 100.0, 3) if p30 > 0 else 0.0
                if curr_px > 0 and len(day_bars) >= 3:
                    orb_bars = day_bars.iloc[:3]  # 09:15 - 09:30 IST opening range
                    orb_h = float(orb_bars["High"].max())
                    orb_l = float(orb_bars["Low"].min())
                    if curr_px > orb_h * 1.0004:
                        info["orb_breakout"] = "BULL_ORB"
                    elif curr_px < orb_l * 0.9996:
                        info["orb_breakout"] = "BEAR_ORB"

                if not info["nifty50"]:
                    last_c = float(day_bars["Close"].iloc[-1])
                    prev_bars = n_5m[n_5m.index.date < last_day]
                    prev_c = float(prev_bars["Close"].iloc[-1]) if not prev_bars.empty else float(day_bars["Open"].iloc[0])
                    info["nifty50"] = round(last_c, 2)
                    info["nifty_open"] = round(float(day_bars["Open"].iloc[0]), 2)
                    info["nifty_high"] = round(float(day_bars["High"].max()), 2)
                    info["nifty_low"] = round(float(day_bars["Low"].min()), 2)
                    info["nifty_prev_close"] = round(prev_c, 2)
                    info["nifty_change_pct"] = round(((last_c - prev_c) / prev_c) * 100.0, 2)
                    info["data_source"] = "nse-bse-mcp + YF-NSE-Fallback"
            if not info["india_vix"]:
                v_df = yf.Ticker("^INDIAVIX").history(period="5d")
                if not v_df.empty:
                    info["india_vix"] = round(float(v_df["Close"].iloc[-1]), 2)
        except Exception:
            pass

        if not info["nifty_vwap"] and info["nifty50"]:
            h = info["nifty_high"] or info["nifty50"]
            l = info["nifty_low"] or info["nifty50"]
            info["nifty_vwap"] = round((h + l + info["nifty50"]) / 3.0, 2)

        return info

    def get_nifty_historical_ohlcv(self) -> pd.DataFrame:
        """Fetches 1-year daily NIFTY 50 historical OHLCV for LightGBM directional & volatility training."""
        try:
            df = yf.Ticker("^NSEI").history(period="1y", interval="1d")
            if not df.empty and len(df) >= 80:
                return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception:
            pass
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # NSE Option Chain V3 Pull (`nse_get_expiry_dates` + `nse_filtered_option_chain` + `nse_compile_option_chain`)
    # ------------------------------------------------------------------

    def _fetch_live_nse_v3_chain(self, expiry: str) -> Optional[Tuple[Dict[str, Any], str]]:
        """
        Multi-tier live NSE NIFTY V3 Option Chain fetcher:
          Tier 1: `nse-bse-mcp` `nse_filtered_option_chain` with adaptive `strike_range`
                  (works around `nse-bse-api` computing `strikeInterval = sortedStrikes[1] - sortedStrikes[0] = 500..1000`,
                   which caused `strike_range=10` to return 179 strikes > 3,500 words and hit MCP metadata truncation).
          Tier 2: Direct cookie-primed Python `requests.Session` against NSE `/api/option-chain-v3`
                  (survives MCP subprocess restarts or JSON truncation).
        """
        # Tier 1: Adaptive `nse_filtered_option_chain` via `nse-bse-mcp`
        for sr in (1, 0.35, 8):
            try:
                filtered = self.call_tool(
                    "nse_filtered_option_chain",
                    {"symbol": "NIFTY", "expiry": expiry, "strike_range": sr},
                )
                if not isinstance(filtered, dict):
                    continue
                if "_metadata" in filtered:
                    # Exceeded 3,500-word cap (far-OTM step >= 2000); next loop tries 0.35
                    continue
                rows = filtered.get("data")
                if isinstance(rows, list):
                    if len(rows) < 9 and sr != 8:
                        # Far-OTM step was 50/100; jump to sr=8
                        continue
                    if len(rows) >= 5:
                        return filtered, "nse-bse-mcp (NSE V3 Live Option Chain)"
            except Exception as exc:
                print(f"[MCP-WARN] Tier-1 nse_filtered_option_chain (sr={sr}) failed: {exc}", flush=True)
                break

        # Tier 2: Direct cookie-primed Python HTTP client against NSE `/api/option-chain-v3`
        try:
            now_ts = time.time()
            if self._nse_http is None or (now_ts - self._nse_cookie_ts > 240.0):
                sess = requests.Session()
                sess.headers.update(
                    {
                        "User-Agent": (
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                        ),
                        "Accept": "application/json, text/plain, */*",
                        "Accept-Language": "en-US,en;q=0.9",
                        "Referer": "https://www.nseindia.com/option-chain",
                    }
                )
                sess.get("https://www.nseindia.com/option-chain", timeout=10)
                self._nse_http = sess
                self._nse_cookie_ts = now_ts

            resp = self._nse_http.get(
                "https://www.nseindia.com/api/option-chain-v3",
                params={"type": "Indices", "symbol": "NIFTY", "expiry": expiry},
                timeout=12,
            )
            if resp.status_code in (401, 403):
                self._nse_cookie_ts = 0.0
            resp.raise_for_status()
            raw = resp.json()
            rec = raw.get("records") or {}
            all_rows = rec.get("data") or []
            underlying = float(rec.get("underlyingValue") or 0.0)
            if underlying > 8000 and len(all_rows) >= 5:
                atm = float(50 * round(underlying / 50.0))
                near_rows = [
                    r for r in all_rows
                    if abs(float(r.get("strikePrice") or 0) - atm) <= 750.0
                ]
                if len(near_rows) >= 5:
                    return (
                        {
                            "symbol": "NIFTY",
                            "underlyingValue": underlying,
                            "atmStrike": atm,
                            "timestamp": rec.get("timestamp", ""),
                            "data": near_rows,
                        },
                        "Direct NSE V3 Live Option Chain (Cookie-Primed)",
                    )
        except Exception as exc:
            print(f"[MCP-WARN] Tier-2 Direct NSE V3 Option Chain failed: {exc}", flush=True)

        return None

    def get_nifty_option_chain_bundle(self, spot_hint: Optional[float] = None, vix_hint: Optional[float] = None) -> Dict[str, Any]:
        """
        Pulls live NSE NIFTY Option Chain via 3-tier `nse-bse-mcp` + Direct NSE V3 + Spot/VIX fallback.
        Smart Expiry Rule: If nearest expiry is TODAY and IST >= 13:30 (severe 0-DTE afternoon decay),
        automatically rolls to the next weekly expiry!
        """
        now = datetime.now(IST)
        expiries: List[str] = []

        try:
            exp_resp = self.call_tool("nse_get_expiry_dates", {"symbol": "NIFTY"})
            if isinstance(exp_resp, list):
                expiries = [str(x) for x in exp_resp if x]
            elif isinstance(exp_resp, dict) and isinstance(exp_resp.get("expiryDates"), list):
                expiries = [str(x) for x in exp_resp["expiryDates"] if x]
        except Exception:
            expiries = []

        if not expiries:
            expiries = _next_nse_nifty_expiries(now, count=3)

        # Smart expiry selection: roll off 0-DTE at or after 13:30 IST on expiry day (exact IST clock check)
        selected_expiry = expiries[0]
        try:
            exp0_dt = parse_nse_expiry_ist(expiries[0])
            past_0dte_1330 = (now.date() > exp0_dt.date()) or (
                now.date() == exp0_dt.date() and (now.hour, now.minute) >= (13, 30)
            )
            if past_0dte_1330 and len(expiries) > 1:
                selected_expiry = expiries[1]
        except Exception:
            pass

        lot_size = self.get_lot_size("NIFTY")

        # Tier 1 & Tier 2: Pull live NSE V3 Option Chain
        live_res = self._fetch_live_nse_v3_chain(selected_expiry)
        if live_res is not None:
            filtered, src_label = live_res
            underlying = float(filtered.get("underlyingValue") or spot_hint or 0)
            atm = float(filtered.get("atmStrike") or (50 * round(underlying / 50)))
            strikes_out = []
            for row in filtered["data"]:
                ce = row.get("CE") or {}
                pe = row.get("PE") or {}
                strikes_out.append(
                    {
                        "strike": float(row["strikePrice"]),
                        "ce_ltp": float(ce.get("lastPrice") or 0.0),
                        "ce_chg": float(ce.get("change") or 0.0),
                        "ce_oi": int(round(float(ce.get("openInterest") or 0))),
                        "ce_oi_chg": int(round(float(ce.get("changeinOpenInterest") or 0))),
                        "ce_iv": float(ce.get("impliedVolatility") or vix_hint or 14.0),
                        "ce_vol": int(round(float(ce.get("totalTradedVolume") or 0))),
                        "pe_ltp": float(pe.get("lastPrice") or 0.0),
                        "pe_chg": float(pe.get("change") or 0.0),
                        "pe_oi": int(round(float(pe.get("openInterest") or 0))),
                        "pe_oi_chg": int(round(float(pe.get("changeinOpenInterest") or 0))),
                        "pe_iv": float(pe.get("impliedVolatility") or vix_hint or 14.0),
                        "pe_vol": int(round(float(pe.get("totalTradedVolume") or 0))),
                    }
                )
            tot_ce_oi = sum(s["ce_oi"] for s in strikes_out)
            tot_pe_oi = sum(s["pe_oi"] for s in strikes_out)
            pcr = round(tot_pe_oi / max(1, tot_ce_oi), 2) if (tot_ce_oi + tot_pe_oi) > 0 else 1.0
            call_wall = max(strikes_out, key=lambda s: s["ce_oi"])["strike"] if strikes_out else (atm + 200)
            put_floor = max(strikes_out, key=lambda s: s["pe_oi"])["strike"] if strikes_out else (atm - 200)
            best_pain_strike = atm
            best_pain_loss = None
            for cand in strikes_out:
                ks = cand["strike"]
                loss = sum(
                    max(0.0, ks - s["strike"]) * s["ce_oi"] + max(0.0, s["strike"] - ks) * s["pe_oi"]
                    for s in strikes_out
                )
                if best_pain_loss is None or loss < best_pain_loss:
                    best_pain_loss = loss
                    best_pain_strike = ks
            # Keep central 13 strikes around ATM (50-pt NIFTY intervals) for clean UI & candidate scan
            strikes_central = sorted(strikes_out, key=lambda s: abs(s["strike"] - atm))[:13]
            strikes_central.sort(key=lambda s: s["strike"])
            return {
                "symbol": "NIFTY",
                "underlying": round(underlying, 2),
                "expiry": selected_expiry,
                "chain_timestamp": str(filtered.get("timestamp") or ""),
                "is_synthetic": False,
                "all_expiries": expiries[:4],
                "lot_size": lot_size,
                "atm_strike": atm,
                "pcr": pcr,
                "max_pain": float(best_pain_strike),
                "call_oi_wall": float(call_wall),
                "put_oi_floor": float(put_floor),
                "strikes": strikes_central,
                "source": src_label,
            }

        # Cloud-IP Fallback: Calibrate Black-Scholes strikes directly from live NIFTY 50 Spot + Live India VIX
        spot = float(spot_hint or 24000.0)
        iv = max(10.0, float(vix_hint or 14.5))
        atm = float(50 * round(spot / 50.0))
        exp_dt = parse_nse_expiry_ist(selected_expiry)
        t_years = max(300.0, (exp_dt - now).total_seconds()) / (365.0 * 86400.0)

        strikes_out = []
        for offset in range(-5, 6):
            k = atm + (offset * 50.0)
            # Mild realistic volatility skew (OTM puts carry slight skew)
            skew_iv = iv + max(0.0, (atm - k) / 500.0) * 1.1
            ce_p = max(1.5, round(bs_option_price(spot, k, t_years, 0.0675, skew_iv / 100.0, "CE"), 2))
            pe_p = max(1.5, round(bs_option_price(spot, k, t_years, 0.0675, (skew_iv + 0.4) / 100.0, "PE"), 2))
            strikes_out.append(
                {
                    "strike": k,
                    "ce_ltp": ce_p,
                    "ce_chg": 0.0,
                    "ce_oi": int(max(10000, 140000 - abs(offset - 2) * 22000)),
                    "ce_oi_chg": 0,
                    "ce_iv": round(skew_iv, 2),
                    "ce_vol": 50000,
                    "pe_ltp": pe_p,
                    "pe_chg": 0.0,
                    "pe_oi": int(max(10000, 140000 - abs(offset + 2) * 22000)),
                    "pe_oi_chg": 0,
                    "pe_iv": round(skew_iv + 0.4, 2),
                    "pe_vol": 50000,
                }
            )
        return {
            "symbol": "NIFTY",
            "underlying": round(spot, 2),
            "expiry": selected_expiry,
            "chain_timestamp": "",
            "is_synthetic": True,
            "all_expiries": expiries[:4],
            "lot_size": lot_size,
            "atm_strike": atm,
            "pcr": 1.0,
            "max_pain": atm,
            "call_oi_wall": atm + 150.0,
            "put_oi_floor": atm - 150.0,
            "strikes": strikes_out,
            "source": "Spot+VIX Calibrated Option Chain (Cloud-IP Fallback)",
        }

    def lookup_specific_option_quote(
        self,
        expiry: str,
        strike: float,
        option_type: str,
        spot_hint: float,
        contract_iv_hint: float,
    ) -> Tuple[float, float, bool]:
        """
        Returns `(live_premium, live_iv_pct, is_synthetic_fallback)` for an open held NIFTY option contract.
        Retries once on transient NSE 403/timeout. If emergency Black-Scholes MTM is needed, it strictly uses
        `contract_iv_hint` (`pos['last_iv']`, the contract's actual last-known IV) — NEVER `india_vix`!
        """
        opt = option_type.upper()
        for attempt in range(2):
            live_res = self._fetch_live_nse_v3_chain(expiry)
            if live_res is not None:
                filtered, _ = live_res
                for row in filtered.get("data") or []:
                    if abs(float(row.get("strikePrice") or 0) - float(strike)) < 0.5:
                        leg = row.get(opt) or {}
                        ltp = float(leg.get("lastPrice") or 0.0)
                        iv = float(leg.get("impliedVolatility") or contract_iv_hint or 14.5)
                        if ltp > 0:
                            return round(ltp, 2), round(iv, 2), False
            if attempt == 0:
                time.sleep(0.8)

        # Emergency MTM Fallback using the contract's own last-known IV (NEVER india_vix)
        now = datetime.now(IST)
        exp_dt = parse_nse_expiry_ist(expiry)
        t_years = max(300.0, (exp_dt - now).total_seconds()) / (365.0 * 86400.0)
        iv = max(6.0, float(contract_iv_hint or 15.0))
        theo = max(0.5, round(bs_option_price(spot_hint, strike, t_years, 0.0675, iv / 100.0, opt), 2))
        return theo, round(iv, 2), True

    # ------------------------------------------------------------------
    # NSE Corporate Announcements & Circulars for Stage-3 News Cross-Check
    # ------------------------------------------------------------------

    def get_nse_market_news_headlines(self, days_back: int = 1, timeout: int = 5) -> List[str]:
        """
        Pulls today/overnight (`days_back=1`) material NSE corporate filings across top NIFTY 50 heavyweights.
        Cached for 5 minutes (300s) and stripped of compliance/board-meeting/rating/AGM boilerplate.
        """
        now_ts = time.time()
        if self._news_cache_ts > 0 and (now_ts - self._news_cache_ts < 300.0):
            return list(self._news_cache)

        boilerplate_noise = (
            "trading window",
            "loss of share certificate",
            "loss of share certificates",
            "duplicate share",
            "newspaper publication",
            "newspaper advertisement",
            "analyst / institutional investor meet",
            "analyst/institutional investor meet",
            "schedule of analyst",
            "intimation of schedule",
            "investor meet",
            "investor meets",
            "investor meeting",
            "investor meetings",
            "analyst meet",
            "analyst meets",
            "analyst meeting",
            "analyst meetings",
            "board meeting",
            "board meetings",
            "credit rating",
            "credit ratings",
            "reaffirmation of",
            "regulation 30",
            "reg 30",
            "reg. 30",
            "annual general meeting",
            "extraordinary general meeting",
            "agm",
            "agms",
            "egm",
            "egms",
            "book closure",
            "record date",
            "transcript of",
            "audio recording",
            "esop",
            "esops",
            "esos",
            "allotment of equity shares under employee",
            "postal ballot",
            "scrutinizer",
            "iepf",
            "compliance certificate",
        )
        boilerplate_pattern = re.compile(r"\b(?:" + "|".join(re.escape(bp) for bp in boilerplate_noise) + r")\b")

        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=max(1, int(days_back)))
        headlines: List[str] = []
        seen_ids: set[str] = set()

        # Pull general NSE corporate announcements + top NIFTY heavyweights within ONE total <=5s budget
        total_budget = max(0.5, min(5.0, float(timeout)))
        deadline = time.monotonic() + total_budget
        for sym in (None, "HDFCBANK", "RELIANCE", "ICICIBANK", "INFY", "TCS"):
            remaining = deadline - time.monotonic()
            if remaining <= 0.1:
                break
            try:
                args: Dict[str, Any] = {
                    "from_date": start_dt.strftime("%Y-%m-%d"),
                    "to_date": end_dt.strftime("%Y-%m-%d"),
                    "max_items": 5,
                }
                if sym:
                    args["symbol"] = sym
                rows = self.call_tool("nse_corporate_announcements", args, timeout=min(5.0, remaining))
                if isinstance(rows, list):
                    for r in rows[:4]:
                        fid = str(r.get("seq_id") or r.get("an_dt") or r.get("dt") or "") + "|" + str(r.get("symbol") or sym or "")
                        if fid and fid in seen_ids:
                            continue
                        seen_ids.add(fid)
                        comp = str(r.get("symbol") or r.get("sm_name") or sym or "NSE").strip().upper()
                        desc = str(r.get("desc") or r.get("subject") or "").strip()
                        att = str(r.get("attchmntText") or "").strip()
                        line = f"[{comp}] {desc} - {att}".strip(" -")
                        if boilerplate_pattern.search(line.lower()):
                            continue
                        if len(line) > 12 and line not in headlines:
                            headlines.append(line[:220])
            except Exception:
                continue
            if len(headlines) >= 8:
                break

        self._news_cache = headlines[:8]
        self._news_cache_ts = now_ts
        return list(self._news_cache)

    # ------------------------------------------------------------------
    # Stage 1 Verification Gate
    # ------------------------------------------------------------------

    @staticmethod
    def verify_pulled_bundle(
        spot_info: Dict[str, Any],
        hist_df: pd.DataFrame,
        chain_bundle: Dict[str, Any],
        ref_now_ist: Optional[datetime] = None,
    ) -> Tuple[bool, str]:
        """
        Validates integrity of NIFTY 50 spot, historical OHLCV, and NSE Option Chain.
        Also enforces two entry-eligibility integrity gates (`chain_bundle['entry_eligible']`):
          1. Hard-blocks new `BUY` entries on Tier-3 synthetic Black-Scholes chains (`is_synthetic == True`).
          2. Hard-blocks new `BUY` entries during market hours (`09:15–15:30 IST`) if NSE option chain
             `records.timestamp` is missing or older than `180 seconds` (`is_stale == True`).
        (Returns `ok=True` so open-position SL/Theta/15:15 square-off monitoring still executes safely.)
        """
        spot = spot_info.get("nifty50")
        if not spot or float(spot) < 8000:
            return False, f"VERIFY_FAILED: Invalid NIFTY 50 spot ({spot})."
        if hist_df is None or len(hist_df) < 60:
            return False, f"VERIFY_FAILED: Insufficient NIFTY 50 historical candles ({0 if hist_df is None else len(hist_df)} rows)."
        strikes = chain_bundle.get("strikes") or []
        valid_strikes = [s for s in strikes if s.get("ce_ltp", 0) > 0 and s.get("pe_ltp", 0) > 0]
        if len(valid_strikes) < 5:
            return False, f"VERIFY_FAILED: Option chain incomplete ({len(valid_strikes)} valid strikes)."
        lot = int(chain_bundle.get("lot_size") or 0)
        if lot <= 0:
            return False, "VERIFY_FAILED: Invalid NSE F&O lot size."

        now = ref_now_ist or datetime.now(IST)
        if now.tzinfo is None:
            now = IST.localize(now)
        ist_min = now.hour * 60 + now.minute
        in_live_session = (now.weekday() < 5) and ((9 * 60 + 15) <= ist_min <= (15 * 60 + 30))

        is_synthetic = bool(chain_bundle.get("is_synthetic", False))
        ts_raw = str(chain_bundle.get("chain_timestamp") or "").strip()
        ts_dt = parse_nse_chain_timestamp_ist(ts_raw)
        chain_age_sec: Optional[float] = (now - ts_dt).total_seconds() if ts_dt is not None else None

        is_stale = False
        if not is_synthetic and in_live_session:
            if chain_age_sec is None or chain_age_sec > 180.0:
                is_stale = True

        entry_eligible = (not is_synthetic) and (not is_stale)
        block_reason = ""
        gate_tag = ""
        if is_synthetic:
            block_reason = (
                "SYNTHETIC_CHAIN_ENTRY_BLOCKED: Live NSE V3 option chain unavailable "
                "(Tier-3 Black-Scholes active) — new BUY entries fail-closed to WAIT."
            )
            gate_tag = " [NEW BUY BLOCKED: SYNTHETIC FALLBACK]"
        elif is_stale:
            age_lbl = f"{chain_age_sec:.0f}s old" if chain_age_sec is not None else "missing timestamp"
            block_reason = (
                f"STALE_CHAIN_ENTRY_BLOCKED: NSE option chain timestamp '{ts_raw or 'N/A'}' is {age_lbl} "
                "(>180s limit during 09:15-15:30 IST) — new BUY entries fail-closed to WAIT."
            )
            gate_tag = f" [NEW BUY BLOCKED: STALE CHAIN ({age_lbl})]"

        chain_bundle["is_synthetic"] = is_synthetic
        chain_bundle["is_stale"] = is_stale
        chain_bundle["chain_age_sec"] = round(chain_age_sec, 1) if chain_age_sec is not None else None
        chain_bundle["entry_eligible"] = entry_eligible
        chain_bundle["entry_block_reason"] = block_reason

        ts_note = f", ChainTS={ts_raw} ({chain_age_sec:.0f}s)" if (ts_raw and chain_age_sec is not None) else ""
        msg = (
            f"VERIFIED OK{gate_tag}: NIFTY 50 @ {spot:,.2f} (VWAP {spot_info.get('nifty_vwap'):,.2f}, VIX {spot_info.get('india_vix')}) | "
            f"{len(hist_df)}d History | Expiry {chain_bundle['expiry']} (Lot={lot}, {len(valid_strikes)} strikes, "
            f"PCR={chain_bundle['pcr']}, MaxPain={chain_bundle['max_pain']:,.0f}{ts_note}) via {chain_bundle['source']}."
        )
        return True, msg
