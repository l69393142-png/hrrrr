#!/usr/bin/env python3
"""Train and evaluate time-ordered, calibrated severe-weather probability models.

This script intentionally refuses to train when the chronological training
window does not contain enough positive and negative events. It does not
manufacture labels or predictors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "sbcape_jkg",
    "sbcin_jkg",
    "lowest_level_cape_jkg",
    "lowest_level_cin_jkg",
    "mlcape_jkg",
    "mlcin_jkg",
    "mucape_jkg",
    "mucin_jkg",
    "srh_0_1km_m2s2",
    "srh_0_3km_m2s2",
    "bulk_shear_0_1km_ms",
    "bulk_shear_0_3km_ms",
    "bulk_shear_0_6km_ms",
    "lcl_height_agl_m",
    "lfc_height_agl_m",
    "el_height_agl_m",
    "lapse_rate_700_500_c_km",
    "lapse_rate_850_500_c_km",
    "dcape_jkg",
    "precipitable_water_mm",
    "ehi_0_1_index",
    "ehi_0_3_index",
    "stp_fixed_layer_index",
    "scp_fixed_layer_proxy_index",
    "k_index_c",
    "showalter_index_c",
    "total_totals_index_c",
    "forecast_hour",
    "model_agreement",
    "refs_prob_cape_gt1000",
    "refs_prob_cape_gt2000",
    "refs_prob_cape_gt3000",
    "refs_prob_cin_lt50",
    "refs_prob_srh03_gt200",
    "refs_prob_srh03_gt400",
    "refs_prob_uphl_gt75",
    "refs_prob_uphl_gt150",
    "refs_prob_refc_gt40",
    "refs_prob_refc_gt50",
    "refs_prob_wind10_gt20_6",
    "refs_prob_wind10_gt25_7",
    "refs_prob_wind10_gt30_9",
    "refs_prob_vwsh06_gt20_6",
]

TARGETS = {
    "tornado": "tornado_event",
    "significant_tornado": "significant_tornado_event",
    "severe_wind": "severe_wind_event",
    "severe_hail": "severe_hail_event",
}


def reliability_table(y_true, probabilities, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.digitize(probabilities, edges[1:-1], right=True)
    rows = []
    for index in range(bins):
        mask = bucket == index
        if not mask.any():
            continue
        rows.append({
            "bin_lower": float(edges[index]),
            "bin_upper": float(edges[index + 1]),
            "sample_count": int(mask.sum()),
            "mean_forecast_probability": float(np.mean(probabilities[mask])),
            "observed_event_rate": float(np.mean(y_true[mask])),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Curated CSV of predictor rows and event labels.")
    parser.add_argument("--output-dir", default="trained_models")
    parser.add_argument("--min-positives", type=int, default=30)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    required = {"valid_time", *FEATURES, *TARGETS.values()}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(missing))

    frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["valid_time"]).sort_values("valid_time").reset_index(drop=True)
    if len(frame) < 100:
        raise SystemExit("At least 100 time-ordered samples are required before training.")

    split_at = int(len(frame) * 0.80)
    train = frame.iloc[:split_at].copy()
    test = frame.iloc[split_at:].copy()
    if train.empty or test.empty:
        raise SystemExit("Could not create chronological train/test partitions.")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "dataset_rows": int(len(frame)),
        "train_rows": int(len(train)),
        "holdout_rows": int(len(test)),
        "train_end_utc": train["valid_time"].max().isoformat(),
        "holdout_start_utc": test["valid_time"].min().isoformat(),
        "feature_columns": FEATURES,
        "models": {},
        "warning": "Research baseline only. Do not publish operational probabilities until independent case verification and review.",
    }

    X_train = train[FEATURES].replace([np.inf, -np.inf], np.nan)
    X_test = test[FEATURES].replace([np.inf, -np.inf], np.nan)

    splitter = TimeSeriesSplit(n_splits=args.splits)
    for split_number, (fit_idx, calibration_idx) in enumerate(splitter.split(X_train), start=1):
        for target_name, target_column in TARGETS.items():
            y_fold = train[target_column].astype(int).iloc[fit_idx]
            y_cal = train[target_column].astype(int).iloc[calibration_idx]
            if y_fold.nunique() < 2 or y_cal.nunique() < 2:
                raise SystemExit(
                    f"{target_name}: time split {split_number} lacks both event and non-event examples. "
                    "Collect more historical cases; do not use random shuffling to hide this issue."
                )

    for target_name, target_column in TARGETS.items():
        y_train = train[target_column].astype(int)
        y_test = test[target_column].astype(int)
        positives = int(y_train.sum())
        negatives = int((1 - y_train).sum())
        if positives < args.min_positives or negatives < args.min_positives:
            metrics["models"][target_name] = {
                "status": "not_trained",
                "positive_training_cases": positives,
                "negative_training_cases": negatives,
                "reason": "Insufficient event examples for a defensible calibrated model.",
            }
            continue
        if y_test.nunique() < 2:
            metrics["models"][target_name] = {
                "status": "not_evaluated",
                "reason": "Chronological holdout contains only one class.",
            }
            continue

        base = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                solver="lbfgs",
            )),
        ])
        calibrated = CalibratedClassifierCV(
            estimator=base,
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=args.splits),
        )
        calibrated.fit(X_train, y_train)
        probabilities = calibrated.predict_proba(X_test)[:, 1]

        model_metrics = {
            "status": "trained_research_baseline",
            "positive_training_cases": positives,
            "negative_training_cases": negatives,
            "holdout_event_rate": float(y_test.mean()),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
            "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "reliability": reliability_table(y_test.to_numpy(), probabilities),
        }
        joblib.dump(
            {
                "estimator": calibrated,
                "features": FEATURES,
                "target": target_column,
                "trained_through": train["valid_time"].max().isoformat(),
                "holdout_start": test["valid_time"].min().isoformat(),
                "model_type": "calibrated_logistic_baseline",
            },
            output / (target_name + ".joblib"),
        )
        metrics["models"][target_name] = model_metrics

    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
