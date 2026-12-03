# SkyCommand HRRR processing bridge

This repository contains the Python service deployed at https://hrrrr.onrender.com
and Base44 backend-function examples for securely calling it.

## Current status and limitations

- The Render FastAPI service starts and exposes `/`, `/health`, and `/field`.
- Requests to `/health` and `/field` require the `X-API-Key` header.
- The currently implemented direct HRRR fields are: `sbcape`, `sbcin`,
  `wind_sfc`, `wind_850`, `wind_500`, `refc`, and `precip`.
- Other requested parameters are not implemented yet. They must remain unavailable,
  not be shown as zero or fabricated.
- This first version supports HRRR only. RAP and HREF are not connected.
- HRRR is forecast model guidance, not observed radar or official NWS warnings.
- The decoded grid is downsampled for delivery; the response includes the cycle,
  forecast hour, units, bounding box, dimensions, and values.

## Render configuration

Render service: `hrrrr`
URL: https://hrrrr.onrender.com
Repository: https://github.com/l69393142-png/hrrrr

Required Render environment variable:

- `SKYCOMMAND_API_TOKEN`: a long random secret. Keep it private.

The same secret must be stored in Base44 as a backend secret. Do not put it in
browser JavaScript, a public GitHub file, or a frontend environment variable.

If the token has ever been pasted into a public chat, rotate it and update both
Render and Base44 with the new value.

## Base44 setup

These files use the current Base44 CLI folder layout:

- `base44/functions/get-hrrr-status/entry.ts`
- `base44/functions/get-hrrr-field/entry.ts`

Link the repository to the Base44 app, then deploy the functions with the Base44 CLI (`npx base44 functions deploy get-hrrr-status get-hrrr-field`). The app's Base44 project must be linked in the CLI before deployment.

Add these secrets in Base44's backend secrets/settings area:

- `HRRR_BRIDGE_URL` = `https://hrrrr.onrender.com`
- `SKYCOMMAND_API_TOKEN` = the exact same secret value configured on Render

Both functions use the Render service's required `X-API-Key` header.
Do not use `Authorization: Bearer`; this service does not accept that header.

The frontend should call the Base44 functions, never the Render service directly.
That keeps the private token out of browser requests.

## Example frontend calls

Use the Base44 SDK's function invocation method in your app:

- `getHrrrStatus` to retrieve the latest available cycle and fields.
- `getHrrrField` with query parameters `field`, `cycle`, `hour`, and `stride`.

The exact SDK invocation syntax depends on the Base44 project template. Keep the
function names and parameter names consistent with the backend files.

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

Test the public service root at `http://127.0.0.1:8000/`. The protected
`/health` and `/field` routes require `X-API-Key`.

## Next engineering work

1. Verify HRRR inventory and a real field extraction against a current cycle.
2. Add the remaining direct HRRR fields only after confirming their GRIB selectors.
3. Derive profile-based fields (shear, SRH, lapse rates, LCL, etc.) from real
   vertical profiles with unit tests.
4. Add RAP and HREF as separate model providers.
5. Build a trained, independently verified probability model before publishing
   calibrated tornado, wind, or hail probabilities. Parameter thresholds alone
   must not be labelled as NADOCAST probabilities.
