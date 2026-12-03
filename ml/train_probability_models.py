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
    "temperature_2m_c", "dewpoint_2m_c", "surface_pressure_hpa",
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



def chronological_case_split(frame: pd.DataFrame, train_fraction: float = 0.8):
    """Split whole weather cases chronologically; never split rows from one case."""
    if "case_id" not in frame:
        raise ValueError("case_id is required to prevent event/grid-cell leakage.")
    case_order = frame.groupby("case_id", sort=False)["valid_time"].min().sort_values(kind="mergesort")
    if len(case_order) < 2:
        raise ValueError("At least two distinct cases are required.")
    split_at = min(max(int(len(case_order) * train_fraction), 1), len(case_order) - 1)
    train_ids = set(case_order.index[:split_at])
    holdout_ids = set(case_order.index[split_at:])
    train = frame[frame["case_id"].isin(train_ids)].sort_values("valid_time").reset_index(drop=True)
    holdout = frame[frame["case_id"].isin(holdout_ids)].sort_values("valid_time").reset_index(drop=True)
    if set(train["case_id"]) & set(holdout["case_id"]):
        raise RuntimeError("A case crossed the chronological holdout boundary.")
    return train, holdout


def grouped_time_splits(frame: pd.DataFrame, n_splits: int = 3):
    """Create chronological calibration folds grouped by independent case_id."""
    case_order = frame.groupby("case_id", sort=False)["valid_time"].min().sort_values(kind="mergesort")
    if len(case_order) <= n_splits:
        raise ValueError(f"Need at least {n_splits + 1} independent cases for calibration.")
    splits = []
    for fit_case_idx, cal_case_idx in TimeSeriesSplit(n_splits=n_splits).split(np.arange(len(case_order))):
        fit_ids = set(case_order.index[fit_case_idx])
        cal_ids = set(case_order.index[cal_case_idx])
        if fit_ids & cal_ids:
            raise RuntimeError("A case crossed a calibration fold boundary.")
        fit_rows = np.flatnonzero(frame["case_id"].isin(fit_ids).to_numpy())
        cal_rows = np.flatnonzero(frame["case_id"].isin(cal_ids).to_numpy())
        splits.append((fit_rows, cal_rows))
    return splits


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
    parser.add_argument("--min-positive-cases", type=int, default=30)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    required = {"case_id", "valid_time", "label_quality", *FEATURES, *TARGETS.values()}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(missing))

    frame["case_id"] = frame["case_id"].astype("string").str.strip()
    frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["case_id", "valid_time", "label_quality"])
    frame = frame[frame["case_id"].ne("")]
    frame["label_quality"] = frame["label_quality"].astype(str).str.lower().str.strip()
    unfiltered_rows = int(len(frame))
    frame = frame[frame["label_quality"] == "quality_controlled"].copy()
    for target_column in TARGETS.values():
        frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
        frame.loc[~frame[target_column].isin([0, 1]), target_column] = np.nan
    frame = frame.sort_values(["valid_time", "case_id"]).reset_index(drop=True)
    if len(frame) < 100:
        raise SystemExit("At least 100 quality-controlled samples are required. Preliminary SPC reports are not used for training.")
    if frame["case_id"].nunique() < args.splits + 2:
        raise SystemExit("Too few independent cases for chronological training and calibration.")

    train, test = chronological_case_split(frame, 0.8)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "unfiltered_labeled_rows": unfiltered_rows,
        "dataset_label_quality": "quality_controlled only",
        "dataset_rows": int(len(frame)),
        "dataset_cases": int(frame["case_id"].nunique()),
        "train_cases": int(train["case_id"].nunique()),
        "holdout_cases": int(test["case_id"].nunique()),
        "train_rows": int(len(train)),
        "holdout_rows": int(len(test)),
        "train_end_utc": train["valid_time"].max().isoformat(),
        "holdout_start_utc": test["valid_time"].min().isoformat(),
        "feature_columns": FEATURES,
        "models": {},
        "operational_status": "research_only",
        "warning": "Research baseline only. Do not publish operational probabilities until independent case verification and review.",
    }

    for target_name, target_column in TARGETS.items():
        train_target = train.dropna(subset=[target_column]).copy().reset_index(drop=True)
        test_target = test.dropna(subset=[target_column]).copy().reset_index(drop=True)
        if train_target.empty or test_target.empty:
            metrics["models"][target_name] = {
                "status": "not_evaluated",
                "reason": "No quality-controlled labels for this hazard in both partitions.",
            }
            continue
        y_train = train_target[target_column].astype(int)
        y_test = test_target[target_column].astype(int)
        X_train = train_target[FEATURES].replace([np.inf, -np.inf], np.nan)
        X_test = test_target[FEATURES].replace([np.inf, -np.inf], np.nan)
        positives = int(train_target.loc[y_train == 1, "case_id"].nunique())
        negatives = int(train_target.loc[y_train == 0, "case_id"].nunique())
        if positives < args.min_positive_cases or negatives < args.min_positive_cases:
            metrics["models"][target_name] = {
                "status": "not_trained",
                "positive_event_cases": positives,
                "negative_non_event_cases": negatives,
                "reason": "Insufficient independent quality-controlled event/non-event cases.",
            }
            continue
        if y_test.nunique() < 2:
            metrics["models"][target_name] = {
                "status": "not_evaluated",
                "reason": "Chronological quality-controlled holdout contains only one class.",
            }
            continue
        try:
            cv_splits = grouped_time_splits(train_target, args.splits)
        except ValueError as exc:
            metrics["models"][target_name] = {"status": "not_trained", "reason": str(exc)}
            continue
        invalid_fold = None
        for split_number, (fit_idx, calibration_idx) in enumerate(cv_splits, start=1):
            y_fit = y_train.iloc[fit_idx]
            y_cal = y_train.iloc[calibration_idx]
            if y_fit.nunique() < 2 or y_cal.nunique() < 2:
                invalid_fold = split_number
                break
        if invalid_fold is not None:
            metrics["models"][target_name] = {
                "status": "not_trained",
                "reason": f"Chronological calibration fold {invalid_fold} lacks both classes.",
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
            cv=cv_splits,
            ensemble=True,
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
                "trained_through": train_target["valid_time"].max().isoformat(),
                "holdout_start": test_target["valid_time"].min().isoformat(),
                "model_type": "case_grouped_calibrated_logistic_baseline",
            },
            output / (target_name + ".joblib"),
        )
        metrics["models"][target_name] = model_metrics

    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
