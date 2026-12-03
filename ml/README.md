# SkyCommand probability-model research pipeline

This is a training/evaluation scaffold, not an operational forecast model.
It intentionally does not generate percentages from CAPE/STP thresholds.

## Why this exists

A NADOCAST-style severe-weather probability system needs historical model
predictors matched to verified events, independent chronological validation,
calibration, and ongoing reliability monitoring. A deterministic ingredients
formula is not a calibrated tornado probability.

## Required CSV columns

Each row represents a defined geographic grid cell and forecast valid time.
The CSV must include:

- `valid_time` (UTC timestamp)
- Predictor columns listed in `train_probability_models.py`
- Binary event labels: `tornado_event`, `significant_tornado_event`,
  `severe_wind_event`, `severe_hail_event`

Predictors include native model CAPE/CIN, lowest-model-level parcel diagnostics,
ML/MU CAPE/CIN, 0–1/0–3 km SRH, 0–1/0–3/0–6 km bulk shear, LCL/LFC/EL heights,
700–500 and 850–500 hPa lapse rates, DCAPE, precipitable water, EHI, fixed-layer
STP, an explicitly labeled fixed-layer SCP proxy, stability indices, REFS
environmental threshold probabilities, forecast hour, and model agreement.
Every feature must be computed from real model data and must use only information
available at the forecast issuance time.

Labels should be created from quality-controlled SPC/NCEI reports and tornado
tracks using documented space/time matching rules. Deduplicate reports, account
for reporting bias, and retain a case-level identifier to prevent neighboring
grid cells from leaking the same event across train/test partitions.

## Train

Install the separate research dependencies:

```bash
python -m pip install -r ml/requirements.txt
python ml/train_probability_models.py --input curated_training_rows.csv --output-dir trained_models
```

The script sorts samples by valid time, trains on the earliest 80%, and
evaluates on the latest 20%. Calibration uses chronological TimeSeriesSplit
folds. It writes one model per hazard plus Brier score, log loss, ROC-AUC,
average precision, and reliability-bin data.

The script refuses to train a hazard model if it lacks enough positive and
negative events or if a time-ordered calibration fold has only one class.

## Before operational use

1. Build a multi-year, multi-season archive of HRRR, RAP, RRFS, and ensemble predictors.
2. Match model runs to tornado, significant tornado, severe wind, and hail observations.
3. Split by date/case, not random grid rows.
4. Compare against climatology and SPC outlook baselines.
5. Inspect reliability diagrams and Brier skill scores by season, region, lead time, and hazard.
6. Run in shadow mode and publish verification before displaying calibrated probabilities.
7. Re-train and monitor drift as model versions and reporting practices change.

A trained model is still not automatically operationally trustworthy. The metrics
and independent verification must support the intended use.
