"""
10+ Year NIFTY 50 Daily Signal Study (20-Day Breakout & Pullback in Trend).

Executes the exact pre-registered specification in `research/daily_signals_spec.md`
in a single deterministic pass (Dev <= 2022, OOS 2023+ run once, zero tuning, no options).
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[1]
COST_RT = 0.0010  # 0.10% (10 bps) round-trip cost
HOLD_SESSIONS = 4  # Enter Open[t+1], exit Close[t+4] (4 trading sessions)
MC_TRIALS = 2000
RNG_SEED = 20261230


def download_clean_nifty() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    raw = yf.download("^NSEI", start="2010-01-01", end="2026-12-30", auto_adjust=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    raw_count = len(raw)

    df = raw[["Open", "High", "Low", "Close"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # Exclude today's incomplete bar (2026-12-30) if returned
    df = df[df.index.date <= date(2026, 12, 29)]

    valid_mask = (
        df["Open"].notna()
        & df["High"].notna()
        & df["Low"].notna()
        & df["Close"].notna()
        & (df["Open"] > 0)
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
        & (df["High"] >= df["Low"])
    )
    bad_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy().reset_index().rename(columns={"index": "Date", "Price": "Date"})
    if "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})
    df["d"] = pd.to_datetime(df["Date"]).dt.date

    meta = {
        "raw_rows": raw_count,
        "clean_rows": int(len(df)),
        "bad_or_dropped_rows": bad_rows,
        "date_start": str(df["d"].iloc[0]),
        "date_end": str(df["d"].iloc[-1]),
        "years_spanned": round((df["d"].iloc[-1] - df["d"].iloc[0]).days / 365.25, 2),
    }
    return df, meta


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["prev_high_20"] = out["High"].shift(1).rolling(20, min_periods=20).max()
    out["prev_low_20"] = out["Low"].shift(1).rolling(20, min_periods=20).min()
    out["sma_200"] = out["Close"].rolling(200, min_periods=200).mean()
    out["min_close_5"] = out["Close"].rolling(5, min_periods=5).min()
    out["max_close_5"] = out["Close"].rolling(5, min_periods=5).max()

    warm = out["sma_200"].notna() & out["prev_high_20"].notna()
    out["20d_breakout__LONG"] = warm & (out["Close"] > out["prev_high_20"])
    out["20d_breakout__SHORT"] = warm & (out["Close"] < out["prev_low_20"])
    out["pullback_trend__LONG"] = warm & (out["Close"] > out["sma_200"]) & (out["Close"] <= out["min_close_5"] + 1e-9)
    out["pullback_trend__SHORT"] = warm & (out["Close"] < out["sma_200"]) & (out["Close"] >= out["max_close_5"] - 1e-9)

    # Precompute 4-session forward returns (entry Open[t+1], exit Close[t+4])
    entry_open = out["Open"].shift(-1)
    exit_close = out["Close"].shift(-HOLD_SESSIONS)
    out["entry_date"] = out["d"].shift(-1)
    out["exit_date"] = out["d"].shift(-HOLD_SESSIONS)
    out["fwd_long_gross"] = (exit_close / entry_open) - 1.0
    out["fwd_short_gross"] = (entry_open / exit_close) - 1.0
    return out


def eligible_indices(df: pd.DataFrame, period: str) -> List[int]:
    idxs: List[int] = []
    cutoff = date(2022, 12, 31)
    oos_start = date(2023, 1, 1)
    for i in range(len(df)):
        row = df.iloc[i]
        if pd.isna(row["sma_200"]) or pd.isna(row["fwd_long_gross"]) or pd.isna(row["exit_date"]):
            continue
        if period == "dev_le_2022":
            if row["d"] <= cutoff and row["entry_date"] <= cutoff and row["exit_date"] <= cutoff:
                idxs.append(i)
        elif period == "oos_2023_plus":
            if row["d"] >= oos_start:
                idxs.append(i)
    return idxs


def simulate_non_overlapping(df: pd.DataFrame, elig: List[int], sig_col: str, side: str) -> List[float]:
    elig_set = set(elig)
    gross_col = "fwd_long_gross" if side == "LONG" else "fwd_short_gross"
    rets: List[float] = []
    next_allowed = -1
    for i in elig:
        if i < next_allowed or i not in elig_set:
            continue
        if bool(df.iloc[i][sig_col]):
            net_r = float(df.iloc[i][gross_col]) - COST_RT
            rets.append(net_r)
            next_allowed = i + HOLD_SESSIONS  # Signal at Close[t+4] enters Open[t+5] -> zero session overlap
    return rets


def compute_metrics(rets: List[float]) -> Dict[str, Any]:
    n = len(rets)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "mean_net_pct": 0.0,
            "cum_net_pct": 0.0,
            "profit_factor": 0.0,
            "max_loss_streak": 0,
            "max_dd_pct": 0.0,
        }
    arr = np.array(rets, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    pos_sum = float(wins.sum()) if len(wins) else 0.0
    neg_sum = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(pos_sum / neg_sum, 2) if neg_sum > 1e-12 else (99.0 if pos_sum > 0 else 0.0)

    # Max consecutive losing streak & compounded max drawdown (%)
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    streak = 0
    max_streak = 0
    for r in arr:
        if r <= 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
        eq *= max(0.01, 1.0 + r)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)

    return {
        "trades": n,
        "win_rate_pct": round(float((arr > 0).mean() * 100.0), 1),
        "mean_net_pct": round(float(arr.mean() * 100.0), 3),
        "cum_net_pct": round(float((eq - 1.0) * 100.0), 2),
        "profit_factor": pf,
        "max_loss_streak": int(max_streak),
        "max_dd_pct": round(float(max_dd * 100.0), 2),
    }


def random_baseline(
    df: pd.DataFrame,
    elig: List[int],
    n_trades: int,
    side: str,
    rng: np.random.Generator,
) -> Dict[str, float]:
    if n_trades <= 0 or not elig:
        return {"rand_same_dir_mean_pct": 0.0, "rand_same_dir_p90_pct": 0.0, "rand_coinflip_mean_pct": 0.0, "mc_means": []}

    long_net = (df.iloc[elig]["fwd_long_gross"].to_numpy(dtype=float) - COST_RT)
    short_net = (df.iloc[elig]["fwd_short_gross"].to_numpy(dtype=float) - COST_RT)
    same_pool = long_net if side == "LONG" else short_net
    m = len(elig)

    same_means = np.empty(MC_TRIALS, dtype=float)
    coin_means = np.empty(MC_TRIALS, dtype=float)

    for k in range(MC_TRIALS):
        # Sample non-overlapping positions spaced by >= HOLD_SESSIONS indices
        order = rng.permutation(m)
        chosen: List[int] = []
        blocked = np.zeros(m, dtype=bool)
        for idx in order:
            if not blocked[idx]:
                chosen.append(int(idx))
                if len(chosen) == n_trades:
                    break
                lo = max(0, idx - (HOLD_SESSIONS - 1))
                hi = min(m, idx + HOLD_SESSIONS)
                blocked[lo:hi] = True
        c_arr = np.array(chosen, dtype=int)
        same_means[k] = float(same_pool[c_arr].mean() * 100.0)
        flips = rng.integers(0, 2, size=len(c_arr))
        coin_vals = np.where(flips == 1, long_net[c_arr], short_net[c_arr])
        coin_means[k] = float(coin_vals.mean() * 100.0)

    return {
        "rand_same_dir_mean_pct": round(float(same_means.mean()), 3),
        "rand_same_dir_p90_pct": round(float(np.percentile(same_means, 90)), 3),
        "rand_coinflip_mean_pct": round(float(coin_means.mean()), 3),
        "mc_means": same_means.tolist(),
    }


def main() -> None:
    df, meta = download_clean_nifty()
    df = add_signals(df)
    dev_elig = eligible_indices(df, "dev_le_2022")
    oos_elig = eligible_indices(df, "oos_2023_plus")

    meta["dev_eligible_days"] = len(dev_elig)
    meta["dev_range"] = f"{df.iloc[dev_elig[0]]['d']} .. {df.iloc[dev_elig[-1]]['d']}"
    meta["oos_eligible_days"] = len(oos_elig)
    meta["oos_range"] = f"{df.iloc[oos_elig[0]]['d']} .. {df.iloc[oos_elig[-1]]['d']}"

    rng = np.random.default_rng(RNG_SEED)
    results: Dict[str, Dict[str, Any]] = {}

    variants = [
        ("20d_breakout", "LONG"),
        ("20d_breakout", "SHORT"),
        ("pullback_trend", "LONG"),
        ("pullback_trend", "SHORT"),
    ]

    for sig, side in variants:
        col = f"{sig}__{side}"
        key = f"{sig}__{side}"
        results[key] = {}
        for p_name, elig in (("dev_le_2022", dev_elig), ("oos_2023_plus", oos_elig)):
            rets = simulate_non_overlapping(df, elig, col, side)
            m = compute_metrics(rets)
            rb = random_baseline(df, elig, m["trades"], side, rng)
            mc = np.array(rb.pop("mc_means"), dtype=float)
            pct_rank = round(float((mc < m["mean_net_pct"]).mean() * 100.0), 1) if len(mc) else 0.0
            m.update(rb)
            m["pct_vs_same_dir_rand"] = pct_rank
            results[key][p_name] = m

        # Evaluate strict pre-registered pass mark across BOTH Dev and OOS
        d_m = results[key]["dev_le_2022"]
        o_m = results[key]["oos_2023_plus"]
        c1_count = (d_m["trades"] >= 30) and (o_m["trades"] >= 10)
        c2_profit = (
            d_m["mean_net_pct"] > 0.0
            and o_m["mean_net_pct"] > 0.0
            and d_m["profit_factor"] >= 1.15
            and o_m["profit_factor"] >= 1.15
        )
        c3_random = (
            d_m["mean_net_pct"] > d_m["rand_same_dir_mean_pct"]
            and o_m["mean_net_pct"] > o_m["rand_same_dir_mean_pct"]
            and d_m["pct_vs_same_dir_rand"] >= 90.0
            and o_m["pct_vs_same_dir_rand"] > 50.0
        )
        c4_dd = (d_m["max_dd_pct"] <= 20.0) and (o_m["max_dd_pct"] <= 20.0)
        results[key]["verdict"] = "PASS" if (c1_count and c2_profit and c3_random and c4_dd) else "FAIL"
        results[key]["checks"] = {
            "sample_size": c1_count,
            "net_profit_and_pf": c2_profit,
            "beats_random_timing": c3_random,
            "drawdown_le_20pct": c4_dd,
        }

    out_json = REPO_ROOT / "research" / "daily_signals_results.json"
    out_json.write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")

    # Build concise markdown report
    lines = [
        "# 10+ Year NIFTY 50 Daily Signal Study — Results",
        "",
        f"- **Data:** `^NSEI` daily OHLC, `{meta['date_start']}` → `{meta['date_end']}` (`{meta['clean_rows']}` clean bars, `{meta['bad_or_dropped_rows']}` dropped, `{meta['years_spanned']}` years; no options).",
        f"- **Dev (`<= 2022`):** `{meta['dev_range']}` (`{meta['dev_eligible_days']}` eligible bars after 200d SMA warm-up).",
        f"- **OOS (`2023+`, run once):** `{meta['oos_range']}` (`{meta['oos_eligible_days']}` eligible bars).",
        "- **Execution & Cost:** Enter `Open[t+1]`, exit `Close[t+4]` (4 sessions, non-overlapping per signal+side), **`0.10%` (10 bps) round-trip cost** deducted per trade.",
        "",
        "## Results (Long & Short Reported Separately, After 0.10% Cost)",
        "",
        "| Signal | Side | Split | Trades | Win % | Mean Net/Trade | Cum Net | PF | Worst Streak | Max DD | Same-Dir Rand Mean (Pctile) | Coin-Flip Rand Mean | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sig, side in variants:
        key = f"{sig}__{side}"
        verd = results[key]["verdict"]
        for p_label, p_key in (("<=2022 (Dev)", "dev_le_2022"), ("2023+ (OOS)", "oos_2023_plus")):
            m = results[key][p_key]
            lines.append(
                f"| `{sig}` | **{side}** | {p_label} | {m['trades']} | {m['win_rate_pct']}% | "
                f"**{m['mean_net_pct']:+.3f}%** | {m['cum_net_pct']:+.2f}% | {m['profit_factor']:.2f} | "
                f"{m['max_loss_streak']} losses | {m['max_dd_pct']:.2f}% | "
                f"{m['rand_same_dir_mean_pct']:+.3f}% (p{m['pct_vs_same_dir_rand']:.0f}) | "
                f"{m['rand_coinflip_mean_pct']:+.3f}% | **{verd}** |"
            )

    out_md = REPO_ROOT / "research" / "daily_signals_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"meta": meta, "results": results}, indent=2))


if __name__ == "__main__":
    main()
