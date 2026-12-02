
import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query
from herbie import Herbie

app = FastAPI(title="SkyCommand HRRR Processing Service", version="1.0.0")

SERVICE = "skycommand-hrrr-bridge"

# Only direct fields with known HRRR GRIB message patterns are enabled.
# Composite parameters will be added after their calculation logic is verified.
FIELD_MAP = {
    "sbcape": ("sfc", r":CAPE:surface:"),
    "sbcin": ("sfc", r":CIN:surface:"),
    "wind_sfc": ("sfc", r":(UGRD|VGRD):10 m"),
    "wind_850": ("prs", r":(UGRD|VGRD):850 mb"),
    "wind_500": ("prs", r":(UGRD|VGRD):500 mb"),
    "refc": ("sfc", r":REFC:"),
    "precip": ("sfc", r":APCP:surface:"),
}


def authorize(x_api_key: str | None):
    expected = os.getenv("SKYCOMMAND_API_TOKEN")
    if not expected:
        raise HTTPException(503, "SKYCOMMAND_API_TOKEN is not configured.")
    if not x_api_key or x_api_key != expected:
        raise HTTPException(401, "Invalid API key.")


def make_hrrr(cycle: datetime, hour: int, product: str):
    cycle = cycle.astimezone(timezone.utc).replace(tzinfo=None)
    return Herbie(
        cycle,
        model="hrrr",
        product=product,
        fxx=hour
    )


def inventory_text(h):
    inv = h.inventory()
    if inv is None or len(inv) == 0:
        return []
    if "search_this" in inv.columns:
        return inv["search_this"].fillna("").astype(str).tolist()
    return inv.astype(str).agg(" ".join, axis=1).tolist()


def matches_field(messages, field_id):
    pattern = FIELD_MAP[field_id][1]
    return any(re.search(pattern, message, re.IGNORECASE) for message in messages)


def parse_cycle(value: str):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        raise HTTPException(
            400,
            "cycle must be an ISO timestamp, for example 2026-12-02T18:00:00Z"
        )


@lru_cache(maxsize=1)
def discover_latest_cycle():
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    # Recent HRRR cycles may not be published immediately. Check backward.
    for back in range(1, 13):
        cycle = now - timedelta(hours=back)
        try:
            h = make_hrrr(cycle, 0, "sfc")
            messages = inventory_text(h)
            if messages:
                return cycle, messages
        except Exception:
            continue
    return None, []


def available_fields(cycle, sfc_messages):
    fields = []
    prs_messages = []
    try:
        prs_messages = inventory_text(make_hrrr(cycle, 0, "prs"))
    except Exception:
        pass

    for field_id, (product, pattern) in FIELD_MAP.items():
        source = sfc_messages if product == "sfc" else prs_messages
        if matches_field(source, field_id):
            fields.append(field_id)
    return fields


@app.get("/")
def root():
    return {
        "service": SERVICE,
        "version": "1.0.0",
        "status": "online",
        "endpoints": ["/health", "/field"]
    }


@app.get("/health")
def health(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    authorize(x_api_key)

    cycle, sfc_messages = discover_latest_cycle()
    if cycle is None:
        return {
            "status": "ok",
            "service": SERVICE,
            "version": "1.0.0",
            "models": [],
            "note": "Service is online, but no recent HRRR cycle could be located."
        }

    fields = available_fields(cycle, sfc_messages)
    return {
        "status": "ok",
        "service": SERVICE,
        "version": "1.0.0",
        "models": [{
            "id": "hrrr",
            "cycles": [{
                "cycle": cycle.isoformat().replace("+00:00", "Z"),
                "hours": [0],
                "fields": fields
            }]
        }],
        "note": "Only fields found in the actual HRRR inventory are advertised. Forecast-hour support will be expanded after validation."
    }


@app.get("/field")
def get_field(
    model: str = Query("hrrr"),
    field: str = Query(...),
    cycle: str = Query(...),
    hour: int = Query(0, ge=0, le=48),
    stride: int = Query(5, ge=1, le=20),
    x_api_key: str | None = Header(default=None, alias="X-API-Key")
):
    authorize(x_api_key)

    if model.lower() != "hrrr":
        raise HTTPException(400, "Only HRRR is enabled in this first release.")

    if field not in FIELD_MAP:
        return {
            "available": False,
            "model": model,
            "field": field,
            "reason": "This field has not been implemented and verified yet."
        }

    cycle_time = parse_cycle(cycle)
    product, pattern = FIELD_MAP[field]

    try:
        h = make_hrrr(cycle_time, hour, product)
        messages = inventory_text(h)

        if not matches_field(messages, field):
            return {
                "available": False,
                "model": model,
                "field": field,
                "cycle": cycle,
                "hour": hour,
                "reason": "Field not present in this HRRR cycle/product."
            }

        ds = h.xarray(pattern)

        if ds is None or not ds.data_vars:
            return {
                "available": False,
                "model": model,
                "field": field,
                "cycle": cycle,
                "hour": hour,
                "reason": "The matching GRIB message could not be decoded."
            }

        lat_name = next(
            (n for n in ("latitude", "lat") if n in ds.coords), None
        )
        lon_name = next(
            (n for n in ("longitude", "lon") if n in ds.coords), None
        )

        if lat_name is None or lon_name is None:
            raise RuntimeError("Decoded grid has no latitude/longitude coordinates.")

        lat = np.asarray(ds[lat_name].values)
        lon = np.asarray(ds[lon_name].values)

        if lat.ndim == 1 and lon.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)

        data_vars = [
            (name, var) for name, var in ds.data_vars.items()
            if name != "gribfile_projection" and var.ndim >= 2
        ]

        if not data_vars:
            raise RuntimeError("No two-dimensional data variable was decoded.")

        if field.startswith("wind_"):
            u_var = next(
                (v for n, v in data_vars
                 if n.lower() in ("u", "u10", "10u", "ugrd")),
                None
            )
            v_var = next(
                (v for n, v in data_vars
                 if n.lower() in ("v", "v10", "10v", "vgrd")),
                None
            )
            if u_var is None or v_var is None:
                raise RuntimeError("Both U and V wind components are required.")
            u = np.asarray(u_var.values).squeeze()
            v = np.asarray(v_var.values).squeeze()
            values = np.sqrt(u ** 2 + v ** 2)
            units = "m/s"
        else:
            variable = data_vars[0][1]
            values = np.asarray(variable.values).squeeze()
            units = variable.attrs.get("units", "unknown")

        if values.ndim != 2 or lat.ndim != 2 or lon.ndim != 2:
            raise RuntimeError("Expected a two-dimensional horizontal grid.")

        # Normalize longitudes to -180..180.
        lon = ((lon + 180) % 360) - 180

        # Arrange rows north-to-south and columns west-to-east.
        row_order = np.argsort(np.nanmean(lat, axis=1))[::-1]
        col_order = np.argsort(np.nanmean(lon, axis=0))
        values = values[row_order, :][:, col_order]
        lat = lat[row_order, :][:, col_order]
        lon = lon[row_order, :][:, col_order]

        # Downsample for web delivery while preserving the full model domain.
        values = values[::stride, ::stride]
        lat = lat[::stride, ::stride]
        lon = lon[::stride, ::stride]

        finite = np.isfinite(values)
        if not finite.any():
            raise RuntimeError("The decoded field contains no valid grid values.")

        bbox = [
            float(np.nanmin(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lon)),
            float(np.nanmax(lat))
        ]

        safe_values = [
            None if not np.isfinite(v) else float(v)
            for v in values.ravel(order="C")
        ]

        return {
            "available": True,
            "model": "hrrr",
            "field": field,
            "cycle": cycle_time.isoformat().replace("+00:00", "Z"),
            "hour": hour,
            "units": units,
            "bbox": bbox,
            "width": int(values.shape[1]),
            "height": int(values.shape[0]),
            "values": safe_values,
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
            "note": "Real HRRR grid values, downsampled for delivery. Missing cells are null."
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            502,
            f"HRRR extraction failed: {str(exc)[:400]}"
        )
