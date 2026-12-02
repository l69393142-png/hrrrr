
import os
import re
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query
from herbie import Herbie

app = FastAPI(title="SkyCommand HRRR Bridge", version="2.0.0")

SERVICE_NAME = "skycommand-hrrr-bridge"


def check_api_key(
    x_api_key: str | None,
    authorization: str | None
):
    expected = os.getenv("SKYCOMMAND_API_TOKEN")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Server API token is not configured."
        )

    bearer = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()

    if x_api_key != expected and bearer != expected:
        raise HTTPException(status_code=401, detail="Invalid API key.")


def make_hrrr(date: str, cycle: int, fxx: int, product: str):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise HTTPException(status_code=400, detail="Date must be YYYY-MM-DD.")

    if cycle < 0 or cycle > 23:
        raise HTTPException(status_code=400, detail="Cycle must be 0 through 23.")

    if fxx < 0 or fxx > 48:
        raise HTTPException(status_code=400, detail="Forecast hour must be 0 through 48.")

    if product not in ("sfc", "prs"):
        raise HTTPException(status_code=400, detail="Product must be sfc or prs.")

    try:
        run_time = datetime.strptime(
            f"{date} {cycle:02d}:00", "%Y-%m-%d %H:%M"
        )
        return Herbie(
            run_time,
            model="hrrr",
            product=product,
            fxx=fxx
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not locate that HRRR run: {str(exc)[:300]}"
        )


@app.get("/")
def root():
    return {
        "service": SERVICE_NAME,
        "status": "online",
        "model": "HRRR",
        "endpoints": [
            "/health",
            "/hrrr/inventory",
            "/hrrr/grid"
        ]
    }


@app.get("/health")
def health():
    return {
        "service": SERVICE_NAME,
        "status": "online",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": "HRRR",
        "note": "Bridge online. HRRR data endpoints are available."
    }


@app.get("/hrrr/inventory")
def hrrr_inventory(
    date: str,
    cycle: int = Query(0, ge=0, le=23),
    fxx: int = Query(0, ge=0, le=48),
    product: str = "sfc",
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None)
):
    check_api_key(x_api_key, authorization)

    h = make_hrrr(date, cycle, fxx, product)

    try:
        inventory = h.inventory()
        records = inventory.head(500).to_dict(orient="records")

        cleaned = []
        for record in records:
            cleaned.append({
                str(key): (
                    value.item() if hasattr(value, "item")
                    else str(value) if value is not None
                    else None
                )
                for key, value in record.items()
            })

        return {
            "model": "HRRR",
            "date": date,
            "cycle_utc": cycle,
            "forecast_hour": fxx,
            "product": product,
            "count_returned": len(cleaned),
            "inventory": cleaned,
            "note": "Inventory describes fields available in this model file. It does not mean every field has been extracted."
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"HRRR inventory request failed: {str(exc)[:500]}"
        )


@app.get("/hrrr/grid")
def hrrr_grid(
    date: str,
    search: str = Query(..., min_length=3, max_length=100),
    cycle: int = Query(0, ge=0, le=23),
    fxx: int = Query(0, ge=0, le=48),
    product: str = "sfc",
    stride: int = Query(8, ge=1, le=30),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None)
):
    check_api_key(x_api_key, authorization)

    h = make_hrrr(date, cycle, fxx, product)

    try:
        ds = h.xarray(search)

        if ds is None or len(ds.data_vars) == 0:
            raise HTTPException(
                status_code=404,
                detail="No data fields matched that search in this HRRR file."
            )

        lat_name = next(
            (name for name in ("latitude", "lat") if name in ds.coords),
            None
        )
        lon_name = next(
            (name for name in ("longitude", "lon") if name in ds.coords),
            None
        )

        if not lat_name or not lon_name:
            raise HTTPException(
                status_code=502,
                detail="HRRR data was read, but latitude/longitude coordinates were not found."
            )

        lat = ds[lat_name].values[::stride, ::stride]
        lon = ds[lon_name].values[::stride, ::stride]

        fields = {}
        for name in ds.data_vars:
            if name == "gribfile_projection":
                continue

            variable = ds[name]
            if variable.ndim < 2:
                continue

            values = variable.values
            if values.ndim > 2:
                values = values.reshape((-1,) + values.shape[-2:])[0]

            values = values[::stride, ::stride]
            values = np.where(np.isfinite(values), values, None)

            fields[name] = {
                "units": variable.attrs.get("units"),
                "long_name": variable.attrs.get("long_name", name),
                "values": values.tolist()
            }

        if not fields:
            raise HTTPException(
                status_code=404,
                detail="No two-dimensional weather fields were found."
            )

        return {
            "model": "HRRR",
            "date": date,
            "cycle_utc": cycle,
            "forecast_hour": fxx,
            "valid_time_utc": str(ds.coords.get("valid_time", "not supplied").values)
                if "valid_time" in ds.coords else None,
            "product": product,
            "search": search,
            "grid_stride": stride,
            "grid_shape": list(lat.shape),
            "latitude": lat.tolist(),
            "longitude": lon.tolist(),
            "fields": fields,
            "note": "Values are sampled from the real HRRR grid. Null means missing data; no values are invented."
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"HRRR grid extraction failed: {str(exc)[:500]}"
        )
