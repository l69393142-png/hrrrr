# SkyCommand multi-model weather engine

This repository contains the Python GRIB2 processing API deployed on Render and
Base44 backend-function proxies for calling it without exposing the API key.

## Live service

- Render service: `hrrrr`
- API: https://hrrrr.onrender.com
- Public liveness endpoint: `GET /status`
- Public live model inventory: `GET /model-status` (cached for five minutes)
- Protected model inventory: `GET /health`
- Protected model catalog: `GET /catalog`
- Protected grid extraction: `GET /field`
- Protected point consensus: `POST /point-consensus`

## Model support

| Model | Grid spacing | Current backend product | Forecast range |
|---|---:|---|---:|
| HRRR | 3 km | sfc / prs | up to 48 h |
| RAP | 13 km | awp130pgrb | up to 21 h |
| RRFS | 3 km | 2dfld / prslev | up to 84 h (cycle-dependent) |
| REFS | 3 km | mean / prob (ensemble mean and parameter probabilities) | up to 60 h (starts at F01) |
| GFS | ~25 km | 0p25 | up to 384 h (16 days) |
| ECMWF IFS | ~9 km | oper | up to 240 h (10 days) |

GFS supplies global deterministic guidance through 16 days; ECMWF IFS operational
guidance extends through 10 days. The first global-model integration is intended
for synoptic/environmental context and soundings, not direct high-resolution storm
mode prediction. Convective-scale detail is limited by their coarser grids.

Actual product availability depends on the run and forecast hour. RRFS post-processed
products are on 3-hour cycle intervals; the API checks the real GRIB inventory rather
than assuming every run or field exists. Herbie supports the NOAA model data sources
used by these adapters.

## Multi-model point guidance

- `POST /point-consensus` compares explicitly selected model runs.
- `POST /forecast-consensus` discovers each model's latest available cycle,
  selects a forecast hour that matches a requested UTC valid time, and returns
  a same-valid-time model median and spread where at least two compatible
  models have real data. It never fills missing values or invents a model.
- This blend is descriptive numerical guidance, not a severe-hazard probability
  and not a statistically skill-weighted blend.

## Field catalog

The API checks the actual GRIB inventory before returning a field:

- Thermodynamics: `sbcape`, `sbcin`, `mlcape`, `mucape`, `mucin`
- Reflectivity/precipitation: `refc`, `precip`, `maxref_1km`
- Wind speed: surface, 925, 850, 700, 500, 300, and 250 mb
- Storm diagnostics: `srh_0_1`, `srh_0_3`, `maxuphl_2_5`, `gust`
- Temperature/moisture: 2 m, 850 mb, and 700 mb temperature/dewpoint; 700/850/500 mb RH
- Pressure/heights: `mslp`, 850/700/500/300/250 mb heights, `freezing_level`
- Other: `pwat`, 700/500 mb vertical velocity
- REFS-only threshold probabilities: CAPE above 1000/2000 J/kg, CIN below -50 J/kg,
  0–3 km SRH above 200/400 m²/s², 2–5 km updraft helicity above 75/150 m²/s²,
  composite reflectivity above 40/50 dBZ, 10 m wind above 20.6/25.72/30.9 m/s,
  and 0–6 km vertical wind shear above 20.6 m/s. These are REFS neighborhood probabilities
  returned in percent for environmental/model parameters, not tornado or severe-hazard
  event probabilities.

A field may be absent in a particular model run. Absent fields are returned as
unavailable; missing values are never filled with zero. Wind speed is only returned
when both U and V components are present. Grid responses include the two-dimensional
latitude/longitude arrays, dimensions, units, cycle, forecast hour, valid time,
resolution, and nulls for missing cells.

## Calibrated severe-hazard probabilities

`GET /probability-status` reports whether the tornado, significant-tornado,
severe-wind, and large-hail probability models are operational. The endpoint
currently reports `not_trained`. The 1–90% display target is not activated
until archived predictors, verified event labels, chronological validation,
and probability calibration are complete. The system does not convert CAPE,
SRH, STP, SCP, or REFS environmental threshold probabilities into fabricated
hazard-event probabilities.

## Model soundings

`POST /sounding` returns a real model pressure-level profile with temperature,
dewpoint, U/V wind, and geopotential-height data where available. MetPy derives
lowest-model-level parcel CAPE/CIN, mixed-layer and most-unstable CAPE/CIN,
DCAPE, LCL/LFC/EL, 0–1/0–3/0–6 km shear, Bunkers motion, 0–1/0–3 km SRH,
EHI, fixed-layer STP, K-index, Showalter, Total Totals, precipitable water,
freezing level, and a 700–500 hPa steep-lapse-rate signal.

The lowest available pressure level is used as the parcel base; this is not a
terrain-corrected surface parcel. Model 2 m temperature/dewpoint are returned
separately. EML-like lapse-rate flags and fixed-layer SCP are diagnostic signals,
not official classifications or calibrated severe-weather probabilities.

The Base44 proxy is `get-model-sounding`. Live CI smoke tests exercise HRRR,
GFS, and ECMWF IFS soundings.

## SPC outlook and refresh services

The Base44 function `get-nws-alerts` proxies actual active National Weather
Service alerts with a 60-second cache.

The Base44 function `get-spc-outlooks` proxies official NOAA/SPC Day 1–2
categorical, tornado, hail, and wind layers; Day 3 categorical and severe
probability; and Day 4–8 severe probability GIS layers. It returns official
source geometry and attributes with a 15-minute cache. Day 9–10 are reserved
for clearly labeled SkyCommand model guidance, not official SPC outlooks.

A separate GitHub Actions workflow checks live model availability every six
hours and can also be run manually. It refreshes model-cycle metadata only; it
does not claim to generate calibrated severe-weather probabilities.

## Authentication

Protected routes require:

`X-API-Key: YOUR_PRIVATE_TOKEN`

The Base44 field proxy accepts HRRR, RAP, RRFS, REFS, GFS, and ECMWF IFS.
The Render service reads the token from the environment variable
`SKYCOMMAND_API_TOKEN`. Never commit the token to GitHub or place it in browser
JavaScript. The same value belongs in Base44 backend secrets only.

A token was previously exposed during setup. Rotate it before public launch:
generate a new random value, set it as Render's `SKYCOMMAND_API_TOKEN`, and set
the exact same value in Base44's `SKYCOMMAND_API_TOKEN` secret. Do not paste it
into chat or a source file.

## Base44 backend functions

The repository contains these Base44 CLI function definitions:

- `base44/functions/get-hrrr-status/entry.ts`
- `base44/functions/get-hrrr-field/entry.ts`
- `base44/functions/get-model-consensus/entry.ts`

They use Base44's Deno HTTP-handler runtime and read secrets from server-side
environment variables. They are intentionally limited to public NOAA weather
data; the Render API token never reaches the browser. Configure these Base44 secrets:

- `HRRR_BRIDGE_URL` = `https://hrrrr.onrender.com`
- `SKYCOMMAND_API_TOKEN` = the private token matching Render

Deploy the functions from a linked Base44 project with:

```bash
npx base44 functions deploy
```

The repository must first be linked to the actual Base44 app and authenticated
with the Base44 CLI. This Render/GitHub connection does not itself grant access
to a Base44 app or its CLI credentials.

Frontend calls should use the Base44 SDK function invocation, not call Render
directly. Function names are `get-hrrr-status`, `get-hrrr-field`, and
`get-model-consensus`. Example:

```ts
import { base44 } from "@/api/base44Client";

const status = await base44.functions.invoke("get-hrrr-status");
const grid = await base44.functions.invoke("get-hrrr-field", {
  model: "rrfs",
  field: "sbcape",
  cycle: "2026-12-03T00:00:00Z",
  hour: 3,
  stride: 8
});
```

The field function accepts `model`, `field`, `cycle`, `hour`, and `stride`.
The consensus function accepts a JSON body with `field`, `latitude`,
`longitude`, and model `runs`.

## Probability-model research scaffold

The isolated `ml/` folder now contains a chronological training/evaluation pipeline. It requires a curated historical dataset with real atmospheric predictors and verified event labels. It trains calibrated research baselines and reports Brier score, log loss, ROC-AUC, average precision, and reliability bins. It does not publish operational probabilities until the dataset and independent verification support them.

## Multi-model consensus

`POST /point-consensus` samples a selected field at a latitude/longitude from
the model runs supplied by the caller. Example:

```json
{
  "field": "sbcape",
  "latitude": 44.25,
  "longitude": -85.7,
  "runs": [
    {"model": "hrrr", "cycle": "2026-12-03T00:00:00Z", "hour": 3},
    {"model": "rap", "cycle": "2026-12-03T00:00:00Z", "hour": 3},
    {"model": "rrfs", "cycle": "2026-12-03T00:00:00Z", "hour": 3}
  ]
}
```

The service uses Herbie's native-grid nearest-point sampler (not a coarse
downsampled map), returns the actual gridpoint distance and valid time, and
calculates median, mean, and spread only when at least two available samples
share the same valid time. This is transparent model agreement guidance, not a
skill-weighted forecast.
REFS starts at forecast hour 1; a requested hour 0 is normalized to F01 so
valid-time metadata does not incorrectly label it as the initialization hour.

## Important science/verification boundaries

- HRRR, RAP, and RRFS are forecast models, not observed radar.
- Keep official NWS watches/warnings separate from model-derived guidance.
- The current consensus endpoint is not NADOCAST and does not produce calibrated
  tornado, significant tornado, hail, or wind probabilities.
- A true probability system requires archived model predictors, quality-controlled
  storm reports/tornado tracks, event matching, independent training/validation,
  probability calibration, reliability diagrams, and ongoing verification.
- Do not publish experimental ingredient scores as percentages or official warnings.
- NOAA implemented RRFS and REFS as replacements for HREF and other legacy regional systems.
- REFS ensemble-mean fields are now included as a fourth model source. Its dedicated
  probability product is a separate layer from a calibrated tornado/hail/wind event model.

## Local development

Python 3.11+ is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:SKYCOMMAND_API_TOKEN = "your-private-random-secret"
uvicorn app:app --host 0.0.0.0 --port 8000
```

The public `/` and `/status` routes are liveness checks. `/health`, `/catalog`,
`/field`, and `/point-consensus` require the API key.
