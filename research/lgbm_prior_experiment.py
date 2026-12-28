"""
Offline Walk-Forward Experiment: Does the Daily LightGBM Prior Beat the Constant Base Rate?

PASS RULE (declared before running):
  A model passes ONLY if it beats (a) Constant Base Rate on BOTH Brier score AND Log Loss:
    1. Overall across all walk-forward out-of-sample (OOS) months,
    2. In strictly more than half (> 50%) of OOS calendar years, AND
    3. On the locked final 12 months (evaluated once at the very end).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

IST = pytz.timezone("Asia/Kolkata")

FEATURE_COLS = [
    "ret_1d", "ret_3d", "ret_5d", "rsi_14", "macd_norm",
    "atr_pct_14", "ema9_21_spread", "dist_sma20_pct", "dist_sma50_pct",
    "bb_pos", "close_in_range",
]


def build_features(df: pd.DataFrame, extra: bool = False) -> pd.DataFrame:
    out = df.copy()
    c, h, l, o = out["Close"], out["High"], out["Low"], out["Open"]
    out["ret_1d"] = c.pct_change(1) * 100.0
    out["ret_3d"] = c.pct_change(3) * 100.0
    out["ret_5d"] = c.pct_change(5) * 100.0

    delta = c.diff()
    up = delta.clip(lower=0.0).rolling(14).mean()
    down = (-delta.clip(upper=0.0)).rolling(14).mean().replace(0, 1e-9)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + (up / down)))

    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    out["ema9_21_spread"] = ((ema9 - ema21) / c) * 100.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_norm"] = ((macd - sig) / c) * 100.0

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_pct_14"] = (tr.rolling(14).mean() / c) * 100.0

    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    out["dist_sma20_pct"] = ((c - sma20) / sma20) * 100.0
    out["dist_sma50_pct"] = ((c - sma50) / sma50) * 100.0

    std20 = c.rolling(20).std().replace(0, 1e-6)
    out["bb_pos"] = ((c - (sma20 - 2 * std20)) / (4 * std20)).clip(-0.5, 1.5)
    out["close_in_range"] = ((c - l) / (h - l).replace(0, 1e-6)).clip(0.0, 1.0)

    if extra:
        out["gap_pct"] = ((o - prev_c) / prev_c) * 100.0
        out["range_pct"] = ((h - l) / c) * 100.0
        atr5 = tr.rolling(5).mean()
        atr20 = tr.rolling(20).mean().replace(0, 1e-6)
        out["atr_ratio_5_20"] = atr5 / atr20

    next_open = o.shift(-1)
    up_move = ((h.shift(-1) - next_open) / next_open) * 100.0
    dn_move = ((next_open - l.shift(-1)) / next_open) * 100.0
    out["target_ce"] = ((up_move >= 0.55) & (up_move > dn_move)).astype(int)
    out["target_pe"] = ((dn_move >= 0.55) & (dn_move > up_move)).astype(int)
    return out


def make_lgb_baseline():
    return lgb.LGBMClassifier(
        n_estimators=80, max_depth=3, num_leaves=7, min_child_samples=30,
        reg_alpha=1.0, reg_lambda=2.0, learning_rate=0.04, random_state=42, verbose=-1,
    )


def make_lgb_heavy_reg():
    return lgb.LGBMClassifier(
        n_estimators=50, max_depth=2, num_leaves=4, min_child_samples=60,
        reg_alpha=2.0, reg_lambda=5.0, learning_rate=0.03, random_state=42, verbose=-1,
    )


def calibration_slope_err(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(abs(np.mean(y_prob) - np.mean(y_true)))


def run_experiment() -> None:
    print("Downloading 10y daily ^NSEI OHLCV...")
    raw = yf.Ticker("^NSEI").history(period="10y", interval="1d")
    today_ist = datetime.now(IST).date()
    raw = raw[pd.to_datetime(raw.index).date < today_ist].copy()

    # Data quality audit
    n_raw = len(raw)
    bad_ohlc = int(((raw["High"] < raw["Low"]) | (raw["Close"] <= 0) | (raw["Open"] <= 0)).sum())
    n_na = int(raw[["Open", "High", "Low", "Close"]].isna().any(axis=1).sum())
    df_clean = raw[["Open", "High", "Low", "Close"]].dropna()
    df_clean = df_clean[(df_clean["High"] >= df_clean["Low"]) & (df_clean["Close"] > 0) & (df_clean["Open"] > 0)]

    all_bdays = pd.bdate_range(df_clean.index.min().date(), df_clean.index.max().date())
    missing_weekdays = len(set(all_bdays.date) - set(pd.to_datetime(df_clean.index).date))

    print(f"DATA RANGE: {df_clean.index.min().date()} to {df_clean.index.max().date()} | Rows={len(df_clean)} (raw={n_raw}, bad_ohlc={bad_ohlc}, na={n_na}, missing_weekdays_holidays={missing_weekdays})")

    feat_base = build_features(df_clean, extra=False).iloc[:-1].dropna(subset=FEATURE_COLS + ["target_ce", "target_pe"])
    feat_extra = build_features(df_clean, extra=True).iloc[:-1].dropna(subset=FEATURE_COLS + ["gap_pct", "range_pct", "atr_ratio_5_20", "target_ce", "target_pe"])
    extra_cols = FEATURE_COLS + ["gap_pct", "range_pct", "atr_ratio_5_20"]

    # Align indices
    common_idx = feat_base.index.intersection(feat_extra.index)
    feat_base = feat_base.loc[common_idx]
    feat_extra = feat_extra.loc[common_idx]

    months = pd.to_datetime(feat_base.index).to_period("M")
    unique_months = sorted(months.unique())
    # Require at least 18 months of history before first OOS month; lock last 12 months
    oos_months = unique_months[18:]
    locked_months = set(oos_months[-12:])
    print(f"Total usable rows: {len(feat_base)} | OOS months: {len(oos_months)} ({oos_months[0]}..{oos_months[-1]}) | Locked 12m: {oos_months[-12]}..{oos_months[-1]}")

    models = [
        "a_base_rate",
        "b_logreg",
        "c_lgb_1y",
        "d_lgb_all",
        "v1_heavy_reg_lgb",
        "v2_extra_feat_lgb",
        "v3_isotonic_lgb",
    ]

    records = []
    for m in oos_months:
        test_mask = (months == m)
        train_mask = (months < m)
        if train_mask.sum() < 252 or test_mask.sum() == 0:
            continue

        Xb_tr, Xb_te = feat_base.loc[train_mask, FEATURE_COLS], feat_base.loc[test_mask, FEATURE_COLS]
        Xe_tr, Xe_te = feat_extra.loc[train_mask, extra_cols], feat_extra.loc[test_mask, extra_cols]

        for side in ("ce", "pe"):
            tgt = f"target_{side}"
            y_tr = feat_base.loc[train_mask, tgt].values
            y_te = feat_base.loc[test_mask, tgt].values
            base_p = float(np.clip(y_tr.mean(), 0.01, 0.99))

            preds = {}
            preds["a_base_rate"] = np.full(len(y_te), base_p)

            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42))
            lr.fit(Xb_tr, y_tr)
            preds["b_logreg"] = np.clip(lr.predict_proba(Xb_te)[:, 1], 0.01, 0.99)

            # (c) 1-year LightGBM (~252 rows)
            lgb1 = make_lgb_baseline()
            lgb1.fit(Xb_tr.iloc[-252:], y_tr[-252:])
            preds["c_lgb_1y"] = np.clip(lgb1.predict_proba(Xb_te)[:, 1], 0.01, 0.99)

            # (d) All-data LightGBM
            lgba = make_lgb_baseline()
            lgba.fit(Xb_tr, y_tr)
            preds["d_lgb_all"] = np.clip(lgba.predict_proba(Xb_te)[:, 1], 0.01, 0.99)

            # v1: Heavy reg LightGBM
            lgbv1 = make_lgb_heavy_reg()
            lgbv1.fit(Xb_tr, y_tr)
            preds["v1_heavy_reg_lgb"] = np.clip(lgbv1.predict_proba(Xb_te)[:, 1], 0.01, 0.99)

            # v2: Extra features LightGBM
            lgbv2 = make_lgb_baseline()
            lgbv2.fit(Xe_tr, y_tr)
            preds["v2_extra_feat_lgb"] = np.clip(lgbv2.predict_proba(Xe_te)[:, 1], 0.01, 0.99)

            # v3: Isotonic calibrated LightGBM (fit on first 80% of past, calibrate on recent 20%)
            split = int(len(Xb_tr) * 0.8)
            lgbv3 = make_lgb_baseline()
            lgbv3.fit(Xb_tr.iloc[:split], y_tr[:split])
            cal_raw = lgbv3.predict_proba(Xb_tr.iloc[split:])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(cal_raw, y_tr[split:])
            raw_te = lgbv3.predict_proba(Xb_te)[:, 1]
            preds["v3_isotonic_lgb"] = np.clip(iso.predict(raw_te), 0.01, 0.99)

            for i in range(len(y_te)):
                row = {
                    "date": str(feat_base.loc[test_mask].index[i].date()),
                    "year": int(feat_base.loc[test_mask].index[i].year),
                    "is_locked_12m": m in locked_months,
                    "side": side,
                    "y": int(y_te[i]),
                    "base_rate": base_p,
                }
                for mname in models:
                    row[mname] = float(preds[mname][i])
                records.append(row)

    res = pd.DataFrame(records)
    out_dir = Path(__file__).resolve().parent
    res.to_csv(out_dir / "oos_predictions.csv", index=False)

    print("\n=== OVERALL & LOCKED 12M RESULTS (CE + PE COMBINED) ===")
    summary = {}
    for scope_name, sub in [("OVERALL", res), ("LOCKED_12M", res[res["is_locked_12m"]])]:
        print(f"\n--- {scope_name} (N={len(sub)} predictions, {len(sub)//2} days) ---")
        print(f"{'Model':20s} | {'Brier':>7s} | {'LogLoss':>7s} | {'CalErr':>7s}")
        print("-" * 50)
        summary[scope_name] = {}
        for mname in models:
            bs = brier_score_loss(sub["y"], sub[mname])
            ll = log_loss(sub["y"], sub[mname])
            ce = calibration_slope_err(sub["y"].values, sub[mname].values)
            summary[scope_name][mname] = {"brier": round(bs, 5), "logloss": round(ll, 5), "cal_err": round(ce, 5)}
            print(f"{mname:20s} | {bs:7.5f} | {ll:7.5f} | {ce:7.5f}")

    # Per-year win count vs base rate
    years = sorted(res["year"].unique())
    print("\n=== PER-YEAR BRIER / LOGLOSS VS BASE RATE ===")
    year_wins = {m: 0 for m in models if m != "a_base_rate"}
    for yr in years:
        sub = res[res["year"] == yr]
        bs_a = brier_score_loss(sub["y"], sub["a_base_rate"])
        ll_a = log_loss(sub["y"], sub["a_base_rate"])
        line = f"{yr} (N={len(sub)//2:3d}d): base=({bs_a:.4f},{ll_a:.4f})"
        for mname in year_wins:
            bs_m = brier_score_loss(sub["y"], sub[mname])
            ll_m = log_loss(sub["y"], sub[mname])
            beat = (bs_m < bs_a) and (ll_m < ll_a)
            if beat:
                year_wins[mname] += 1
            line += f" | {mname[:7]}=({bs_m:.4f},{ll_m:.4f}{'*' if beat else ' '})"
        print(line)

    print(f"\nYears beating base rate on BOTH Brier & LogLoss (out of {len(years)} years): {year_wins}")

    # How often does current 1y LightGBM prior differ from 0.50 enough to matter (>= 0.05)?
    prior_c = np.clip(0.36 + 0.14 * (res["c_lgb_1y"] / np.maximum(0.12, res["base_rate"])), 0.34, 0.70)
    shift_05 = float((np.abs(prior_c - 0.50) >= 0.05).mean() * 100.0)
    shift_08 = float((np.abs(prior_c - 0.50) >= 0.08).mean() * 100.0)
    print(f"\n1y LightGBM prior |prior - 0.50| >= 0.05: {shift_05:.1f}% of predictions | >= 0.08: {shift_08:.1f}%")

    (out_dir / "experiment_summary.json").write_text(json.dumps({"summary": summary, "year_wins": year_wins, "total_years": len(years)}, indent=2))


if __name__ == "__main__":
    run_experiment()
