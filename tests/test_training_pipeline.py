import pandas as pd

from ml.train_probability_models import chronological_case_folds, chronological_case_split


def sample_frame(case_count=8, rows_per_case=3):
    rows = []
    for case_index in range(case_count):
        for cell in range(rows_per_case):
            rows.append({
                "case_id": f"case-{case_index:02d}",
                "valid_time": pd.Timestamp("2024-01-01T00:00:00Z") + pd.Timedelta(days=case_index, minutes=cell),
                "cell": cell,
            })
    return pd.DataFrame(rows)


def test_holdout_split_keeps_every_case_together_and_in_time_order():
    frame = sample_frame()
    train, test = chronological_case_split(frame, 0.75)
    assert set(train.case_id).isdisjoint(set(test.case_id))
    assert train.valid_time.max() < test.valid_time.min()
    assert train.case_id.nunique() == 6
    assert test.case_id.nunique() == 2


def test_calibration_folds_do_not_split_cases_between_fit_and_calibration():
    frame = sample_frame().reset_index(drop=True)
    folds = chronological_case_folds(frame, n_splits=3)
    assert len(folds) == 3
    for fit_rows, calibration_rows in folds:
        fit_cases = set(frame.iloc[fit_rows].case_id)
        calibration_cases = set(frame.iloc[calibration_rows].case_id)
        assert fit_cases.isdisjoint(calibration_cases)
        assert frame.iloc[fit_rows].valid_time.max() < frame.iloc[calibration_rows].valid_time.min()
