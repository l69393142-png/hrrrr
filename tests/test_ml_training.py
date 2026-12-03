import pandas as pd
import pytest

from ml.train_probability_models import chronological_case_split, grouped_time_splits


def sample_cases(count=12, rows_per_case=3):
    rows = []
    base = pd.Timestamp("2024-01-01T00:00:00Z")
    for case_number in range(count):
        for row_number in range(rows_per_case):
            rows.append({
                "case_id": f"case-{case_number:03d}",
                "valid_time": base + pd.Timedelta(days=case_number, hours=row_number),
                "feature": float(case_number + row_number),
            })
    return pd.DataFrame(rows)


def test_chronological_split_keeps_each_case_in_one_partition():
    frame = sample_cases()
    train, holdout = chronological_case_split(frame, train_fraction=0.75)

    assert set(train["case_id"]).isdisjoint(set(holdout["case_id"]))
    assert train["valid_time"].max() < holdout["valid_time"].min()
    assert train["case_id"].nunique() == 9
    assert holdout["case_id"].nunique() == 3


def test_calibration_folds_are_chronological_and_case_grouped():
    train, _ = chronological_case_split(sample_cases(), train_fraction=0.75)
    folds = grouped_time_splits(train, n_splits=3)

    assert len(folds) == 3
    for fit_indices, calibration_indices in folds:
        fit = train.iloc[fit_indices]
        calibration = train.iloc[calibration_indices]
        assert set(fit["case_id"]).isdisjoint(set(calibration["case_id"]))
        assert fit["valid_time"].max() < calibration["valid_time"].min()


def test_split_rejects_missing_case_identifier():
    frame = sample_cases().drop(columns=["case_id"])
    with pytest.raises(ValueError, match="case_id"):
        chronological_case_split(frame)


def test_calibration_rejects_too_few_independent_cases():
    frame = sample_cases(count=3)
    with pytest.raises(ValueError, match="independent cases"):
        grouped_time_splits(frame, n_splits=3)
