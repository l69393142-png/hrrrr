# SkyCommand HRRR starter bridge

This is a starter connection, not a finished operational severe-weather processor.

## Why a separate Python service?
HRRR files are GRIB2 numerical-model files. Herbie can locate/download model files,
and xarray/cfgrib can read selected messages. Base44 backend functions are Deno
functions, so use a small Python service for GRIB2 processing and let Base44 call it.

## Run locally (Windows PowerShell)

1. Install Python 3.11+.
2. Open this folder in PowerShell.
3. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Set a private token:

   ```powershell
   $env:SKYCOMMAND_API_TOKEN = "replace-with-a-long-random-secret"
   ```

5. Start the service:

   ```powershell
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

6. Open `http://127.0.0.1:8000/docs` and test `/health`.

The local service is only reachable from your computer. Base44 cannot call
127.0.0.1 on your computer. Deploy this service to a Python-capable host with
persistent/background execution, or run it on a server with a public HTTPS URL.

## Test HRRR inventory

POST `/hrrr/inventory` with:

```json
{
  "model_run_utc": "2026-12-02 12:00",
  "forecast_hour": 1
}
```

Add header:

`Authorization: Bearer YOUR_SECRET`

Use a model cycle that has finished publishing. HRRR files are large; start with
one forecast hour and a limited subset rather than downloading every field/hour.

## Base44 setup

1. In Base44, create a backend function named `getHrrrStatus`.
2. Use the example in `base44_function_example.js`.
3. Add backend secrets:
   - `HRRR_BRIDGE_URL` = your deployed service's HTTPS base URL
   - `SKYCOMMAND_API_TOKEN` = the same private token configured on the Python service
4. Call the Base44 function from the dashboard. Never expose the token in frontend code.
5. Add a scheduled automation only after the service is deployed and tested.
   Base44 scheduled automations use UTC cron schedules.

## Severe-weather data plan

HRRR fields must be checked in the model inventory before selecting GRIB messages.
The production processor should extract and/or derive:

- Surface: 2 m temperature/dewpoint, 10 m wind, surface pressure, MSLP,
  precipitation, surface-based CAPE/CIN when present.
- Pressure/native profiles: temperature, dewpoint/specific humidity, U/V wind,
  geopotential height on levels needed for vertical calculations.
- Derived: 0–1 km / 0–3 km / 0–6 km bulk shear, SRH, lapse rates, LCL,
  freezing level, precipitable water, and parcel-based CAPE/CIN.
- Model-specific: simulated reflectivity and updraft-helicity fields where
  available in the selected HRRR product/run.

Not every requested index is a direct field in every HRRR product. Some must be
calculated from vertical profiles, and exact selectors vary by product and run.
Do not publish missing values as zero. Return null plus a quality/availability flag.

## Important operational rules

- HRRR is forecast guidance, not live observed radar.
- Show model initialization time, forecast hour, valid time, and data age.
- Keep official NWS warnings separate from model-derived AI alerts.
- Do not label model updraft helicity as a confirmed tornado or a tornado warning.
- Limit geographic extraction to the Northern Michigan region to reduce bandwidth.
