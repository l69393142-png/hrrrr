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
    "lcl_pressure_hpa",
    "lfc_height_agl_m",
    "lfc_pressure_hpa",
    "el_height_agl_m",
    "el_pressure_hpa",
    "eml_like_steep_midlevel_lapse_rate",
    "eml_base_pressure_hpa",
    "eml_top_pressure_hpa",
    "eml_depth_km",
    "eml_mean_lapse_rate_c_km",
    "temperature_2m_c",
    "dewpoint_2m_c",
    "freezing_level_height_agl_m",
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
    "model_hrrr",
    "model_rap",
    "model_rrfs",
    "model_refs",
    "model_gfs",
    "model_ifs",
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
    "significant_wind": "significant_wind_event",
    "severe_hail": "severe_hail_event",
    "significant_hail": "significant_hail_event",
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


def drop_conflicting_case_labels(frame: pd.DataFrame, target_column: str):
    """Remove every model row for a case whose reviewed labels disagree."""
    label_counts = frame.groupby("case_id")[target_column].nunique(dropna=True)
    conflicting_cases = set(label_counts[label_counts > 1].index)
    return frame[~frame["case_id"].isin(conflicting_cases)].copy(), conflicting_cases


def chronological_case_split(frame, train_fraction=0.80):
    """Split whole event/day cases in time order; never split neighboring cells from one case."""
    case_times = frame.groupby("case_id")["valid_time"].min().sort_values()
    split_at = int(len(case_times) * train_fraction)
    if split_at < 1 or split_at >= len(case_times):
        raise ValueError("Not enough distinct cases for a chronological holdout.")
    train_cases = set(case_times.index[:split_at])
    train = frame[frame["case_id"].isin(train_cases)].copy().reset_index(drop=True)
    test = frame[~frame["case_id"].isin(train_cases)].copy().reset_index(drop=True)
    return train, test


def chronological_case_folds(frame, n_splits):
    """Return TimeSeriesSplit indices over unique cases, expanded back to row indices."""
    case_times = frame.groupby("case_id")["valid_time"].min().sort_values()
    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds = []
    for fit_case_idx, calibration_case_idx in splitter.split(case_times):
        fit_cases = set(case_times.index[fit_case_idx])
        calibration_cases = set(case_times.index[calibration_case_idx])
        fit_rows = np.flatnonzero(frame["case_id"].isin(fit_cases).to_numpy())
        calibration_rows = np.flatnonzero(frame["case_id"].isin(calibration_cases).to_numpy())
        folds.append((fit_rows, calibration_rows))
    return folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Curated CSV of predictor rows and event labels.")
    parser.add_argument("--output-dir", default="trained_models")
    parser.add_argument("--min-positives", type=int, default=30)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    if "model" not in frame.columns:
        raise SystemExit("Training CSV must include the model ID for each archived row.")
    model_ids = ("hrrr", "rap", "rrfs", "refs", "gfs", "ifs")
    model_values = frame["model"].astype("string").str.lower()
    for model_id in model_ids:
        frame[f"model_{model_id}"] = model_values.eq(model_id).astype(float)
    required = {"case_id", "label_quality", "valid_time", "model", *FEATURES, *TARGETS.values()}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(missing))

    frame["valid_time"] = pd.to_datetime(frame["valid_time"], utc=True, errors="coerce")
    frame["case_id"] = frame["case_id"].astype("string")
    frame["label_quality"] = frame["label_quality"].astype("string").str.lower()
    frame = frame.dropna(subset=["valid_time", "case_id"])
    frame = frame[frame["case_id"].str.strip().ne("")]
    frame = frame[frame["label_quality"].isin(["quality_controlled", "reviewed"])].copy()
    for target_column in TARGETS.values():
        raw = frame[target_column]
        numeric = pd.to_numeric(raw, errors="coerce")
        text_labels = raw.astype("string").str.strip().str.lower()
        numeric = numeric.where(
            numeric.isin([0, 1]),
            text_labels.map({"true": 1.0, "false": 0.0}),
        )
        frame[target_column] = numeric.where(numeric.isin([0, 1]), np.nan)
    if frame.empty:
        raise SystemExit("No quality-controlled/reviewed labeled cases are available. Preliminary reports are not training truth.")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "eligible_quality_controlled_rows": int(len(frame)),
        "quality_controlled_cases": int(frame["case_id"].nunique()),
        "feature_columns": FEATURES,
        "models": {},
        "split_method": "chronological case-group holdout and case-group calibration folds",
        "label_policy": "Only quality_controlled/reviewed binary labels are used; unknown labels are excluded, never converted to non-events.",
        "warning": "Research baseline only. Do not publish operational probabilities until independent case verification and review.",
    }

    for target_name, target_column in TARGETS.items():
        target_frame, conflicting_cases = drop_conflicting_case_labels(frame, target_column)
        labeled = target_frame.dropna(subset=[target_column]).sort_values("valid_time").copy()
        if labeled["case_id"].nunique() < 10 or len(labeled) < 100:
            metrics["models"][target_name] = {
                "status": "not_trained",
                "labeled_rows": int(len(labeled)),
                "case_count": int(labeled["case_id"].nunique()),
                "conflicting_cases_excluded": int(len(conflicting_cases)),
                "reason": "Insufficient quality-controlled labeled cases.",
            }
            continue
        train, test = chronological_case_split(labeled, 0.80)
        train_case_labels = train.groupby("case_id")[target_column].max().astype(int)
        positives = int((train_case_labels == 1).sum())
        negatives = int((train_case_labels == 0).sum())
        if positives < args.min_positives or negatives < args.min_positives:
            metrics["models"][target_name] = {
                "status": "not_trained",
                "positive_training_cases": positives,
                "negative_training_cases": negatives,
                "reason": "Insufficient distinct positive and negative cases for a defensible calibrated model.",
            }
            continue

        folds = chronological_case_folds(train, args.splits)
        bad_fold = None
        for split_number, (fit_idx, calibration_idx) in enumerate(folds, start=1):
            fit_labels = train.iloc[fit_idx].groupby("case_id")[target_column].max()
            calibration_labels = train.iloc[calibration_idx].groupby("case_id")[target_column].max()
            if fit_labels.nunique() < 2 or calibration_labels.nunique() < 2:
                bad_fold = split_number
                break
        if bad_fold is not None:
            metrics["models"][target_name] = {
                "status": "not_trained",
                "positive_training_cases": positives,
                "negative_training_cases": negatives,
                "reason": f"Chronological calibration fold {bad_fold} lacks both event classes.",
            }
            continue

        y_train = train[target_column].astype(int)
        y_test = test[target_column].astype(int)
        if y_test.nunique() < 2:
            metrics["models"][target_name] = {
                "status": "not_evaluated",
                "reason": "Chronological case-group holdout contains only one class.",
            }
            continue
        X_train = train[FEATURES].replace([np.inf, -np.inf], np.nan)
        X_test = test[FEATURES].replace([np.inf, -np.inf], np.nan)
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
            cv=folds,
        )
        calibrated.fit(X_train, y_train)
        probabilities = calibrated.predict_proba(X_test)[:, 1]

        model_metrics = {
            "status": "trained_research_baseline",
            "conflicting_cases_excluded": int(len(conflicting_cases)),
            "positive_training_cases": positives,
            "negative_training_cases": negatives,
            "training_rows": int(len(train)),
            "holdout_rows": int(len(test)),
            "holdout_cases": int(test["case_id"].nunique()),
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
                "split_method": "chronological case-group split",
            },
            output / (target_name + ".joblib"),
        )
        metrics["models"][target_name] = model_metrics

    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
