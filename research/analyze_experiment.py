"""
Follow-up analysis on ml-experiment:
  1. Separate CE and PE Brier / LogLoss / CalErr
  2. Direction test on big-move days (CE=1 vs PE=1) vs a volatility-only model (atr_pct_14)
  3. Monthly block bootstrap (1,000 resamples, keeping CE+PE same-day pairs together) for 95% CI vs base rate
  4. Live daily_prior comparison between c_lgb_1y (current) and v1_heavy_reg_lgb (proposed)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lgbm_prior_experiment import build_features

OUT_DIR = Path(__file__).resolve().parent
MODELS = [
    "a_base_rate",
    "b_logreg",
    "c_lgb_1y",
    "d_lgb_all",
    "v1_heavy_reg_lgb",
    "v2_extra_feat_lgb",
    "v3_isotonic_lgb",
]


def run_vol_only_walkforward(oos_dates: set[str]) -> pd.DataFrame:
    raw = yf.Ticker("^NSEI").history(period="10y", interval="1d")
    raw = raw[pd.to_datetime(raw.index).date < pd.Timestamp("2026-12-28").date()][["Open", "High", "Low", "Close"]].dropna()
    feat = build_features(raw, extra=False).iloc[:-1].dropna(subset=["atr_pct_14", "target_ce", "target_pe"])
    months = pd.to_datetime(feat.index).to_period("M")
    unique_months = sorted(months.unique())[18:]

    rows = []
    for m in unique_months:
        tr = months < m
        te = months == m
        if tr.sum() < 252 or te.sum() == 0:
            continue
        X_tr, X_te = feat.loc[tr, ["atr_pct_14"]], feat.loc[te, ["atr_pct_14"]]
        preds = {}
        for side in ("ce", "pe"):
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, random_state=42))
            lr.fit(X_tr, feat.loc[tr, f"target_{side}"].values)
            preds[side] = np.clip(lr.predict_proba(X_te)[:, 1], 0.01, 0.99)
        for i, dt in enumerate(feat.loc[te].index):
            dstr = str(dt.date())
            if dstr in oos_dates:
                rows.append({"date": dstr, "vol_only_ce": float(preds["ce"][i]), "vol_only_pe": float(preds["pe"][i])})
    return pd.DataFrame(rows)


def main() -> None:
    res = pd.read_csv(OUT_DIR / "oos_predictions.csv")
    res["month"] = res["date"].str.slice(0, 7)

    # 1. Separate CE and PE results
    print("=== 1. SEPARATE CE & PE RESULTS (OVERALL N=2046d | LOCKED_12M N=240d) ===")
    for side in ("ce", "pe"):
        for scope, sub in [("OVERALL", res[res["side"] == side]), ("LOCKED_12M", res[(res["side"] == side) & (res["is_locked_12m"])])]:
            print(f"\n--- {side.upper()} {scope} (N={len(sub)}d, base_y={sub['y'].mean():.4f}) ---")
            print(f"{'Model':20s} | {'Brier':>7s} | {'LogLoss':>7s} | {'CalErr':>7s}")
            for m in MODELS:
                bs = brier_score_loss(sub["y"], sub[m])
                ll = log_loss(sub["y"], sub[m])
                ce = abs(sub[m].mean() - sub["y"].mean())
                print(f"{m:20s} | {bs:7.5f} | {ll:7.5f} | {ce:7.5f}")

    # 2. Direction test on big-move days (CE=1 vs PE=1) + Volatility-only model
    ce_df = res[res["side"] == "ce"].set_index("date")
    pe_df = res[res["side"] == "pe"].set_index("date")
    vol_df = run_vol_only_walkforward(set(ce_df.index)).set_index("date")

    big_mask = (ce_df["y"] == 1) | (pe_df["y"] == 1)
    y_up = ce_df.loc[big_mask, "y"].values  # 1 if big up day, 0 if big down day
    usual_up_rate = float(y_up.mean())
    print(f"\n=== 2. DIRECTION TEST ON BIG-MOVE DAYS (N={big_mask.sum()} days, usual up-rate={usual_up_rate:.4f}) ===")
    print(f"{'Model':20s} | {'Dir Acc':>7s} | {'Dir Brier':>9s} | {'Dir LogLoss':>11s}")
    print("-" * 56)
    for m in MODELS:
        p_c = ce_df.loc[big_mask, m].values
        p_p = pe_df.loc[big_mask, m].values
        p_up = np.clip(p_c / np.maximum(1e-6, p_c + p_p), 0.01, 0.99)
        acc = float(((p_up >= 0.5) == (y_up == 1)).mean())
        print(f"{m:20s} | {acc:7.4f} | {brier_score_loss(y_up, p_up):9.5f} | {log_loss(y_up, p_up):11.5f}")

    vp_c = vol_df.loc[big_mask, "vol_only_ce"].values
    vp_p = vol_df.loc[big_mask, "vol_only_pe"].values
    vp_up = np.clip(vp_c / np.maximum(1e-6, vp_c + vp_p), 0.01, 0.99)
    v_acc = float(((vp_up >= 0.5) == (y_up == 1)).mean())
    print(f"{'vol_only (atr_14)':20s} | {v_acc:7.4f} | {brier_score_loss(y_up, vp_up):9.5f} | {log_loss(y_up, vp_up):11.5f}")

    # 3. Monthly block bootstrap (1,000 resamples, keeping CE+PE same-day pairs together)
    rng = np.random.default_rng(42)
    months = res["month"].unique()
    month_groups = [res[res["month"] == m] for m in months]
    n_m = len(month_groups)

    boot_diffs = {m: {"brier": [], "logloss": []} for m in MODELS if m != "a_base_rate"}
    for _ in range(1000):
        idx = rng.integers(0, n_m, size=n_m)
        sample = pd.concat([month_groups[i] for i in idx], ignore_index=True)
        y_s = sample["y"].values
        bs_a = brier_score_loss(y_s, sample["a_base_rate"].values)
        ll_a = log_loss(y_s, sample["a_base_rate"].values)
        for m in boot_diffs:
            boot_diffs[m]["brier"].append(brier_score_loss(y_s, sample[m].values) - bs_a)
            boot_diffs[m]["logloss"].append(log_loss(y_s, sample[m].values) - ll_a)

    print("\n=== 3. MONTHLY BLOCK BOOTSTRAP 95% CI (MODEL - BASE_RATE; negative = beats base) ===")
    print(f"{'Model':20s} | {'dBrier [95% CI]':>26s} | {'dLogLoss [95% CI]':>26s}")
    print("-" * 78)
    for m in boot_diffs:
        db = np.array(boot_diffs[m]["brier"])
        dl = np.array(boot_diffs[m]["logloss"])
        print(
            f"{m:20s} | {db.mean():+.5f} [{np.percentile(db,2.5):+.5f}, {np.percentile(db,97.5):+.5f}] | "
            f"{dl.mean():+.5f} [{np.percentile(dl,2.5):+.5f}, {np.percentile(dl,97.5):+.5f}]"
        )

    # 4. Live daily_prior comparison: c_lgb_1y vs v1_heavy_reg_lgb
    p_cur = np.clip(0.36 + 0.14 * (res["c_lgb_1y"] / np.maximum(0.12, res["base_rate"])), 0.34, 0.70)
    p_new = np.clip(0.36 + 0.14 * (res["v1_heavy_reg_lgb"] / np.maximum(0.12, res["base_rate"])), 0.34, 0.70)
    diff = np.abs(p_cur - p_new)
    print("\n=== 4. LIVE daily_prior DIFFERENCE: c_lgb_1y vs v1_heavy_reg_lgb ===")
    print(f"Mean |diff|: {diff.mean():.4f} | Median |diff|: {np.median(diff):.4f} | Max |diff|: {diff.max():.4f}")
    print(f"Differ >= 0.03: {(diff >= 0.03).mean()*100:.1f}% | >= 0.05: {(diff >= 0.05).mean()*100:.1f}% | >= 0.08: {(diff >= 0.08).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
