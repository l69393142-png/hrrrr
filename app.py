import os
import re
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from herbie import Herbie

app = FastAPI(
    title="SkyCommand Multi-Model Weather Engine",
    version="3.0.0",
    description="Authenticated six-model severe-weather guidance API with native GRIB2 extraction and multi-model consensus."
)

SERVICE = "skycommand-model-engine"
VERSION = "3.0.0"

# Model products are deliberately explicit. RAP uses one pressure-level
# product containing both surface and pressure-level fields.
MODEL_CONFIG = {
    "hrrr": {
        "herbie_model": "hrrr",
        "products": {"sfc": "sfc", "prs": "prs"},
        "cycle_interval": 1,
        "search_hours": 12,
        "max_forecast_hour": 48,
        "resolution_km": 3,
    },
    "rap": {
        "herbie_model": "rap",
        "products": {"sfc": "awp130pgrb", "prs": "awp130pgrb"},
        "cycle_interval": 1,
        "search_hours": 12,
        "max_forecast_hour": 21,
        "resolution_km": 13,
    },
    "rrfs": {
        "herbie_model": "rrfs",
        "products": {"sfc": "2dfld", "prs": "prslev"},
        "cycle_interval": 3,
        "search_hours": 18,
        "max_forecast_hour": 84,
        "resolution_km": 3,
    },
    "refs": {
        "herbie_model": "refs",
        "products": {"sfc": "mean", "prs": "mean", "prob": "prob"},
        "cycle_interval": 6,
        "search_hours": 24,
        "max_forecast_hour": 60,
        "resolution_km": 3,
        "priority": ["aws", "nomads"],
    },
    "gfs": {
        "herbie_model": "gfs",
        "products": {"sfc": "pgrb2.0p25", "prs": "pgrb2.0p25"},
        "cycle_interval": 6,
        "search_hours": 36,
        "max_forecast_hour": 384,
        "resolution_km": 25,
        "priority": ["aws", "nomads", "google"],
    },
    "ifs": {
        "herbie_model": "ifs",
        "products": {"sfc": "oper", "prs": "oper"},
        "cycle_interval": 12,
        "search_hours": 36,
        "max_forecast_hour": 240,
        "resolution_km": 9,
        "priority": ["ecmwf", "azure", "aws"],
    },
}

# Selectors are checked against the real GRIB inventory before extraction.
# Fields not present in a particular model/run are reported unavailable.
FIELD_SPECS = {
    "sbcape": {"group": "sfc", "pattern": r":CAPE:surface:"},
    "sbcin": {"group": "sfc", "pattern": r":CIN:surface:"},
    "mlcape": {"group": "sfc", "pattern": r":CAPE:90-0 mb above ground:"},
    "mucape": {"group": "sfc", "pattern": r":CAPE:180-0 mb above ground:"},
    "mucin": {"group": "sfc", "pattern": r":CIN:180-0 mb above ground:"},
    "refc": {"group": "sfc", "pattern": r":REFC:"},
    "precip": {"group": "sfc", "pattern": r":APCP:"},
    "wind_sfc": {
        "group": "sfc", "pattern": r":(UGRD|VGRD):10 m",
        "model_patterns": {"ifs": r":(10u|10v):sfc:"}
    },
    "wind_925": {
        "group": "prs", "pattern": r":(UGRD|VGRD):925 mb",
        "model_patterns": {"ifs": r":(u|v):925:pl:"}
    },
    "wind_850": {
        "group": "prs", "pattern": r":(UGRD|VGRD):850 mb",
        "model_patterns": {"ifs": r":(u|v):850:pl:"}
    },
    "wind_700": {
        "group": "prs", "pattern": r":(UGRD|VGRD):700 mb",
        "model_patterns": {"ifs": r":(u|v):700:pl:"}
    },
    "wind_500": {
        "group": "prs", "pattern": r":(UGRD|VGRD):500 mb",
        "model_patterns": {"ifs": r":(u|v):500:pl:"}
    },
    "wind_300": {
        "group": "prs", "pattern": r":(UGRD|VGRD):300 mb",
        "model_patterns": {"ifs": r":(u|v):300:pl:"}
    },
    "wind_250": {
        "group": "prs", "pattern": r":(UGRD|VGRD):250 mb",
        "model_patterns": {"ifs": r":(u|v):250:pl:"}
    },
    "t2m": {
        "group": "sfc", "pattern": r":TMP:2 m",
        "model_patterns": {"ifs": r":2t:sfc:"}
    },
    "td2m": {
        "group": "sfc", "pattern": r":DPT:2 m",
        "model_patterns": {"ifs": r":2d:sfc:"}
    },
    "mslp": {
        "group": "sfc", "pattern": r":PRMSL:mean sea level:",
        "model_patterns": {"ifs": r":msl:sfc:"}
    },
    "t850": {
        "group": "prs", "pattern": r":TMP:850 mb",
        "model_patterns": {"ifs": r":t:850:pl:"}
    },
    "td850": {
        "group": "prs", "pattern": r":DPT:850 mb",
        "model_patterns": {"ifs": r":d:850:pl:"}
    },
    "rh700": {
        "group": "prs", "pattern": r":RH:700 mb",
        "model_patterns": {"ifs": r":r:700:pl:"}
    },
    "hgt500": {
        "group": "prs", "pattern": r":HGT:500 mb",
        "model_patterns": {"ifs": r":gh:500:pl:"}
    },
    "t700": {"group": "prs", "pattern": r":TMP:700 mb"},
    "td700": {"group": "prs", "pattern": r":DPT:700 mb"},
    "rh850": {"group": "prs", "pattern": r":RH:850 mb"},
    "rh500": {"group": "prs", "pattern": r":RH:500 mb"},
    "hgt700": {"group": "prs", "pattern": r":HGT:700 mb"},
    "hgt300": {"group": "prs", "pattern": r":HGT:300 mb"},
    "hgt250": {"group": "prs", "pattern": r":HGT:250 mb"},
    "srh_0_1": {"group": "sfc", "pattern": r":HLCY:1000-0 m above ground"},
    "srh_0_3": {"group": "sfc", "pattern": r":HLCY:3000-0 m above ground"},
    "pwat": {"group": "sfc", "pattern": r":PWAT:entire atmosphere"},
    "gust": {"group": "sfc", "pattern": r":GUST:surface"},
    "maxuphl_2_5": {"group": "sfc", "pattern": r":MXUPHL:5000-2000 m above ground"},
    "maxref_1km": {"group": "sfc", "pattern": r":MAXREF:1000 m above ground"},
    "snow_accum": {"group": "sfc", "pattern": r":ASNOW:surface"},
    "snow_depth": {"group": "sfc", "pattern": r":SNOD:surface"},
    "vvel_700": {"group": "prs", "pattern": r":VVEL:700 mb"},
    "vvel_500": {"group": "prs", "pattern": r":VVEL:500 mb"},
    "freezing_level": {"group": "prs", "pattern": r":HGT:0C isotherm"},
    # REFS probability product: neighborhood probabilities of parameter thresholds,
    # not tornado/hail/wind event probabilities.
    "refs_prob_cape_gt1000": {
        "group": "prob", "models": ["refs"],
        "pattern": r":CAPE:90-0 mb above ground:\d+ hour fcst:prob >1000:prob fcst 0/14:"
    },
    "refs_prob_cape_gt2000": {
        "group": "prob", "models": ["refs"],
        "pattern": r":CAPE:90-0 mb above ground:\d+ hour fcst:prob >2000:prob fcst 0/14:"
    },
    "refs_prob_cape_gt3000": {
        "group": "prob", "models": ["refs"],
        "pattern": r":CAPE:90-0 mb above ground:\d+ hour fcst:prob >3000:prob fcst 0/14:"
    },
    "refs_prob_cin_lt50": {
        "group": "prob", "models": ["refs"],
        "pattern": r":CIN:90-0 mb above ground:\d+ hour fcst:prob <-50:prob fcst 0/14:"
    },
    "refs_prob_srh03_gt200": {
        "group": "prob", "models": ["refs"],
        "pattern": r":HLCY:3000-0 m above ground:\d+ hour fcst:prob >200:prob fcst 0/14:"
    },
    "refs_prob_srh03_gt400": {
        "group": "prob", "models": ["refs"],
        "pattern": r":HLCY:3000-0 m above ground:\d+ hour fcst:prob >400:prob fcst 0/14:"
    },
    "refs_prob_uphl_gt75": {
        "group": "prob", "models": ["refs"],
        "pattern": r":MXUPHL:5000-2000 m above ground:\d+ hour fcst:prob >75:prob fcst 0/14:"
    },
    "refs_prob_uphl_gt150": {
        "group": "prob", "models": ["refs"],
        "pattern": r":MXUPHL:5000-2000 m above ground:\d+ hour fcst:prob >150:prob fcst 0/14:"
    },
    "refs_prob_refc_gt40": {
        "group": "prob", "models": ["refs"],
        "pattern": r":REFC:entire atmosphere \(considered as a single layer\):\d+ hour fcst:prob >40:prob fcst 0/14:"
    },
    "refs_prob_refc_gt50": {
        "group": "prob", "models": ["refs"],
        "pattern": r":REFC:entire atmosphere \(considered as a single layer\):\d+ hour fcst:prob >50:prob fcst 0/14:"
    },
    "refs_prob_wind10_gt20_6": {
        "group": "prob", "models": ["refs"],
        "pattern": r":WIND:10 m above ground:\d+ hour fcst:prob >20.6:prob fcst 0/14:"
    },
    "refs_prob_wind10_gt25_7": {
        "group": "prob", "models": ["refs"],
        "pattern": r":WIND:10 m above ground:\d+ hour fcst:prob >25.72:prob fcst 0/14:"
    },
    "refs_prob_wind10_gt30_9": {
        "group": "prob", "models": ["refs"],
        "pattern": r":WIND:10 m above ground:\d+ hour fcst:prob >30.9:prob fcst 0/14:"
    },
    "refs_prob_vwsh06_gt20_6": {
        "group": "prob", "models": ["refs"],
        "pattern": r":VWSH:0-6000 m above ground:\d+ hour fcst:prob >20.6:prob fcst 0/14:"
    },
}

WIND_FIELDS = {
    "wind_sfc", "wind_925", "wind_850", "wind_700",
    "wind_500", "wind_300", "wind_250"
}


def authorize(x_api_key: str | None):
    expected = os.getenv("SKYCOMMAND_API_TOKEN")
    if not expected:
        raise HTTPException(503, "SKYCOMMAND_API_TOKEN is not configured.")
    if not x_api_key or x_api_key != expected:
        raise HTTPException(401, "Invalid API key.")


def parse_cycle(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        raise HTTPException(
            400,
            "cycle must be an ISO timestamp, for example 2026-12-02T18:00:00Z",
        )


def normalize_forecast_hour(model: str, hour: int) -> int:
    # REFS files begin at F01; Herbie resolves F00 to F01, so label it honestly.
    if model == "refs" and hour == 0:
        return 1
    return hour


def make_model(model: str, cycle: datetime, hour: int, group: str):
    config = MODEL_CONFIG[model]
    product = config["products"][group]
    cycle_naive = cycle.astimezone(timezone.utc).replace(tzinfo=None)
    kwargs = {
        "date": cycle_naive,
        "model": config["herbie_model"],
        "product": product,
        "fxx": normalize_forecast_hour(model, hour),
        "priority": config.get("priority", ["aws", "nomads"]),
    }
    if model in {"rrfs", "refs"}:
        kwargs["domain"] = "conus"
    return Herbie(**kwargs)


def inventory_text(h) -> tuple[str, ...]:
    inv = h.inventory()
    if inv is None or len(inv) == 0:
        return tuple()
    if "search_this" in inv.columns:
        return tuple(inv["search_this"].fillna("").astype(str).tolist())
    return tuple(inv.astype(str).agg(" ".join, axis=1).tolist())


FIELD_SHORT_NAMES = {
    "t2m": {"2t", "t2m"},
    "td2m": {"2d", "d2m"},
    "mslp": {"msl", "prmsl"},
    "t850": {"t", "tmp"},
    "td850": {"d", "dpt"},
    "rh700": {"r", "rh"},
    "hgt500": {"gh", "hgt"},
}


def decode_field_dataset(h, pattern: str, field: str):
    decoded = h.xarray(pattern)
    if not isinstance(decoded, (list, tuple)):
        return decoded

    datasets = [
        item for item in decoded
        if item is not None and hasattr(item, "data_vars") and item.data_vars
    ]
    if not datasets:
        return None

    if field in WIND_FIELDS:
        return xr.merge(
            datasets,
            compat="override",
            join="outer",
            combine_attrs="drop_conflicts",
        )

    expected = FIELD_SHORT_NAMES.get(field, set())
    for dataset in datasets:
        for name, variable in dataset.data_vars.items():
            short_name = str(variable.attrs.get("GRIB_shortName", "")).lower()
            if name.lower() in expected or short_name in expected:
                return dataset

    if len(datasets) == 1:
        return datasets[0]
    return xr.merge(
        datasets,
        compat="override",
        join="outer",
        combine_attrs="drop_conflicts",
    )


@lru_cache(maxsize=96)
def cached_inventory(model: str, cycle_iso: str, hour: int, group: str):
    cycle = parse_cycle(cycle_iso)
    h = make_model(model, cycle, hour, group)
    return inventory_text(h)


def field_is_present(messages, field: str, model: str | None = None) -> bool:
    spec = FIELD_SPECS[field]
    pattern = spec.get("model_patterns", {}).get(model, spec["pattern"])
    hits = [m for m in messages if re.search(pattern, m, re.IGNORECASE)]
    if field in WIND_FIELDS:
        if model == "ifs":
            has_u = any(re.search(r":(?:10u|u):", m, re.IGNORECASE) for m in hits)
            has_v = any(re.search(r":(?:10v|v):", m, re.IGNORECASE) for m in hits)
        else:
            has_u = any(re.search(r":UGRD:", m, re.IGNORECASE) for m in hits)
            has_v = any(re.search(r":VGRD:", m, re.IGNORECASE) for m in hits)
        return has_u and has_v
    return bool(hits)


def model_inventory(model: str, cycle: datetime, hour: int = 0):
    groups = {}
    by_product = {}
    hour = normalize_forecast_hour(model, hour)
    for group, product in MODEL_CONFIG[model]["products"].items():
        if product not in by_product:
            by_product[product] = cached_inventory(
                model,
                cycle.isoformat(),
                hour,
                group,
            )
        groups[group] = by_product[product]
    return groups


def available_fields(model: str, inventories: dict) -> list[str]:
    available = []
    for field, spec in FIELD_SPECS.items():
        allowed_models = spec.get("models")
        if allowed_models and model not in allowed_models:
            continue
        messages = inventories.get(spec["group"], tuple())
        if field_is_present(messages, field, model):
            available.append(field)
    return available


def discover_latest_cycle(model: str):
    config = MODEL_CONFIG[model]
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    interval = config["cycle_interval"]
    now = now.replace(hour=(now.hour // interval) * interval)

    for back in range(config["search_hours"] + 1):
        cycle = now - timedelta(hours=back)
        if cycle.hour % interval:
            continue
        try:
            inventories = model_inventory(model, cycle, 1 if model == "refs" else 0)
            if any(inventories.values()):
                return cycle, inventories, None
        except Exception as exc:
            last_error = str(exc)[:180]
            continue
    return None, {}, locals().get("last_error", "No recent model cycle found.")


def extract_grid(model: str, field: str, cycle: datetime, hour: int, stride: int):
    if model not in MODEL_CONFIG:
        raise HTTPException(400, f"Unsupported model. Choose from {list(MODEL_CONFIG)}.")
    if field not in FIELD_SPECS:
        raise HTTPException(
            400,
            f"Unsupported field. Supported fields: {list(FIELD_SPECS)}",
        )
    max_hour = MODEL_CONFIG[model]["max_forecast_hour"]
    if model in {"hrrr", "rrfs"} and cycle.hour not in {0, 6, 12, 18}:
        max_hour = 18
    if model == "ifs" and cycle.hour not in {0, 12}:
        raise HTTPException(400, "IFS operational runs are available at 00Z and 12Z.")
    if model == "gfs" and cycle.hour not in {0, 6, 12, 18}:
        raise HTTPException(400, "GFS cycles are available at 00Z, 06Z, 12Z and 18Z.")
    if hour < 0 or hour > max_hour:
        raise HTTPException(
            400,
            f"{model.upper()} forecast hour must be 0-{max_hour} for this cycle.",
        )

    spec = FIELD_SPECS[field]
    allowed_models = spec.get("models")
    if allowed_models and model not in allowed_models:
        raise HTTPException(400, f"{field} is only available from {allowed_models}.")
    hour = normalize_forecast_hour(model, hour)
    if not forecast_hour_is_supported(model, hour):
        raise HTTPException(400, f"{model.upper()} forecast hour {hour} is not an available output step.")
    group = spec["group"]
    pattern = spec.get("model_patterns", {}).get(model, spec["pattern"])
    h = make_model(model, cycle, hour, group)
    messages = inventory_text(h)

    if not field_is_present(messages, field, model):
        return {
            "available": False,
            "model": model,
            "field": field,
            "cycle": cycle.isoformat().replace("+00:00", "Z"),
            "hour": hour,
            "reason": "Field is not present in this model cycle/product inventory.",
        }

    ds = decode_field_dataset(h, pattern, field)
    if ds is None or not ds.data_vars:
        raise RuntimeError("The GRIB selector matched but no data variables decoded.")

    lat_name = next((n for n in ("latitude", "lat") if n in ds.coords), None)
    lon_name = next((n for n in ("longitude", "lon") if n in ds.coords), None)
    if lat_name is None or lon_name is None:
        raise RuntimeError("Decoded GRIB grid has no latitude/longitude coordinates.")

    lat = np.asarray(ds[lat_name].values)
    lon = np.asarray(ds[lon_name].values)
    if lat.ndim == 1 and lon.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)

    data_vars = [
        (name, var)
        for name, var in ds.data_vars.items()
        if name != "gribfile_projection" and var.ndim >= 2
    ]
    if not data_vars:
        raise RuntimeError("No horizontal data variable was decoded.")

    if field in WIND_FIELDS:
        def component_var(component):
            for name, var in data_vars:
                attrs = var.attrs
                short = str(attrs.get("GRIB_shortName", "")).lower()
                long_name = str(attrs.get("GRIB_name", "")).lower()
                key = name.lower()
                if component == "u" and (
                    key in {"u", "u10", "10u", "ugrd"}
                    or short == "u"
                    or "u-component of wind" in long_name
                ):
                    return var
                if component == "v" and (
                    key in {"v", "v10", "10v", "vgrd"}
                    or short == "v"
                    or "v-component of wind" in long_name
                ):
                    return var
            return None

        u_var = component_var("u")
        v_var = component_var("v")
        if u_var is None or v_var is None:
            raise RuntimeError(
                "Wind speed requires both U and V components; one or both were not decoded."
            )
        u = np.asarray(u_var.values).squeeze()
        v = np.asarray(v_var.values).squeeze()
        values = np.hypot(u, v)
        units = "m/s"
    else:
        variable = data_vars[0][1]
        values = np.asarray(variable.values).squeeze()
        units = str(variable.attrs.get("units", "unknown"))

    if values.ndim != 2 or lat.ndim != 2 or lon.ndim != 2:
        raise RuntimeError("Expected a two-dimensional horizontal grid.")
    if values.shape != lat.shape or values.shape != lon.shape:
        raise RuntimeError("Field and coordinate grid dimensions do not match.")

    is_parameter_probability = field.startswith("refs_prob_")
    if is_parameter_probability:
        probability_min = float(np.nanmin(values))
        probability_max = float(np.nanmax(values))
        if probability_min < 0 or probability_max > 100:
            raise RuntimeError(
                "REFS probability grid is outside the expected 0-100 percent range."
            )
        units = "%"

    lon = ((lon + 180.0) % 360.0) - 180.0
    values = values[::stride, ::stride]
    lat = lat[::stride, ::stride]
    lon = lon[::stride, ::stride]

    finite = np.isfinite(values)
    if not finite.any():
        raise RuntimeError("Decoded field contains no finite values.")

    safe_values = [
        None if not np.isfinite(v) else float(v)
        for v in values.ravel(order="C")
    ]
    safe_lat = [
        None if not np.isfinite(v) else float(v)
        for v in lat.ravel(order="C")
    ]
    safe_lon = [
        None if not np.isfinite(v) else float(v)
        for v in lon.ravel(order="C")
    ]

    valid_time = cycle + timedelta(hours=hour)
    return {
        "available": True,
        "model": model,
        "field": field,
        "cycle": cycle.isoformat().replace("+00:00", "Z"),
        "forecast_hour": hour,
        "valid_time": valid_time.isoformat().replace("+00:00", "Z"),
        "units": units,
        "resolution_km": MODEL_CONFIG[model]["resolution_km"],
        "product_type": (
            "REFS neighborhood probability of an environmental parameter threshold"
            if is_parameter_probability else "deterministic or ensemble-mean model field"
        ),
        "bbox": [
            float(np.nanmin(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lon)),
            float(np.nanmax(lat)),
        ],
        "width": int(values.shape[1]),
        "height": int(values.shape[0]),
        "values": safe_values,
        "latitudes": safe_lat,
        "longitudes": safe_lon,
        "min": float(np.nanmin(values)),
        "max": float(np.nanmax(values)),
        "note": (
            "REFS parameter-exceedance probability in percent; this is not a tornado or severe-hazard probability."
            if is_parameter_probability
            else "Real decoded model grid. Missing cells are null; grid is downsampled."
        ),
    }


@app.get("/")
def root():
    return {
        "service": SERVICE,
        "version": VERSION,
        "status": "online",
        "models": list(MODEL_CONFIG),
        "endpoints": ["/status", "/model-status", "/health", "/catalog", "/field", "/point-consensus", "/forecast-consensus"],
    }


@app.get("/status")
def public_status():
    # Lightweight public liveness endpoint; it does not expose secrets or data grids.
    return {
        "service": SERVICE,
        "version": VERSION,
        "status": "online",
        "models_configured": list(MODEL_CONFIG),
        "fields_configured": list(FIELD_SPECS),
        "authentication": "X-API-Key required for data endpoints",
    }


@app.get("/catalog")
def catalog(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    authorize(x_api_key)
    return {
        "models": {
            name: {
                "resolution_km": cfg["resolution_km"],
                "max_forecast_hour": cfg["max_forecast_hour"],
                "cycle_interval_hours": cfg["cycle_interval"],
                "products": cfg["products"],
            }
            for name, cfg in MODEL_CONFIG.items()
        },
        "fields": FIELD_SPECS,
        "wind_fields_require_both_components": True,
    }


_MODEL_STATUS_CACHE = {"timestamp": 0.0, "payload": None}


def build_model_status():
    now = time.monotonic()
    cached = _MODEL_STATUS_CACHE["payload"]
    if cached is not None and now - _MODEL_STATUS_CACHE["timestamp"] < 300:
        return cached

    model_status = {}
    for model in MODEL_CONFIG:
        try:
            cycle, inventories, error = discover_latest_cycle(model)
            if cycle is None:
                model_status[model] = {
                    "status": "unavailable",
                    "latest_cycle": None,
                    "fields": [],
                    "reason": error,
                }
            else:
                model_status[model] = {
                    "status": "available",
                    "latest_cycle": cycle.isoformat().replace("+00:00", "Z"),
                    "fields": available_fields(model, inventories),
                    "resolution_km": MODEL_CONFIG[model]["resolution_km"],
                }
        except Exception as exc:
            model_status[model] = {
                "status": "error",
                "latest_cycle": None,
                "fields": [],
                "reason": str(exc)[:180],
            }

    online = sum(1 for item in model_status.values() if item["status"] == "available")
    payload = {
        "status": "ok" if online == len(MODEL_CONFIG) else "degraded",
        "service": SERVICE,
        "version": VERSION,
        "models": model_status,
        "checked_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "cache_seconds": 300,
        "note": "Availability is determined from actual GRIB inventories, not assumed from configuration.",
    }
    _MODEL_STATUS_CACHE["timestamp"] = now
    _MODEL_STATUS_CACHE["payload"] = payload
    return payload


@app.get("/model-status")
def public_model_status():
    # Model availability metadata is public NOAA data; no API key is returned.
    return build_model_status()


@app.get("/health")
def health(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    authorize(x_api_key)
    return build_model_status()


@app.get("/field")
def get_field(
    model: str = Query("hrrr"),
    field: str = Query(...),
    cycle: str = Query(...),
    hour: int = Query(0, ge=0, le=84),
    stride: int = Query(5, ge=1, le=30),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)
    model = model.lower()
    if model not in MODEL_CONFIG:
        raise HTTPException(400, f"Unsupported model. Choose from {list(MODEL_CONFIG)}.")
    cycle_time = parse_cycle(cycle)
    try:
        return extract_grid(model, field, cycle_time, hour, stride)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"{model.upper()} extraction failed: {str(exc)[:350]}")


def extract_point(model: str, field: str, cycle: datetime, hour: int, latitude: float, longitude: float):
    if model not in MODEL_CONFIG:
        raise HTTPException(400, f"Unsupported model: {model}.")
    if field not in FIELD_SPECS:
        raise HTTPException(400, f"Unsupported field: {field}.")

    spec = FIELD_SPECS[field]
    allowed_models = spec.get("models")
    if allowed_models and model not in allowed_models:
        raise HTTPException(400, f"{field} is only available from {allowed_models}.")

    hour = normalize_forecast_hour(model, hour)
    if not forecast_hour_is_supported(model, hour):
        raise HTTPException(400, f"{model.upper()} forecast hour {hour} is not an available output step.")
    max_hour = MODEL_CONFIG[model]["max_forecast_hour"]
    if model in {"hrrr", "rrfs"} and cycle.hour not in {0, 6, 12, 18}:
        max_hour = 18
    if model == "ifs" and cycle.hour not in {0, 12}:
        raise HTTPException(400, "IFS operational runs are available at 00Z and 12Z.")
    if model == "gfs" and cycle.hour not in {0, 6, 12, 18}:
        raise HTTPException(400, "GFS cycles are available at 00Z, 06Z, 12Z and 18Z.")
    if hour < 0 or hour > max_hour:
        raise HTTPException(400, f"{model.upper()} forecast hour must be 0-{max_hour} for this cycle.")

    group = spec["group"]
    pattern = spec.get("model_patterns", {}).get(model, spec["pattern"])
    h = make_model(model, cycle, hour, group)
    messages = inventory_text(h)
    if not field_is_present(messages, field, model):
        return {
            "available": False,
            "model": model,
            "field": field,
            "reason": "Field is not present in this model cycle/product inventory.",
        }

    ds = decode_field_dataset(h, pattern, field)
    if ds is None or not ds.data_vars:
        raise RuntimeError("The GRIB selector matched but no data variables decoded.")

    data_vars = [
        (name, var)
        for name, var in ds.data_vars.items()
        if name != "gribfile_projection" and var.ndim >= 2
    ]
    if not data_vars:
        raise RuntimeError("No horizontal data variable was decoded.")

    if field in WIND_FIELDS:
        def component_var(component):
            for name, var in data_vars:
                attrs = var.attrs
                short = str(attrs.get("GRIB_shortName", "")).lower()
                long_name = str(attrs.get("GRIB_name", "")).lower()
                key = name.lower()
                if component == "u" and (
                    key in {"u", "u10", "10u", "ugrd"} or short == "u"
                    or "u-component of wind" in long_name
                ):
                    return var
                if component == "v" and (
                    key in {"v", "v10", "10v", "vgrd"} or short == "v"
                    or "v-component of wind" in long_name
                ):
                    return var
            return None

        u_var = component_var("u")
        v_var = component_var("v")
        if u_var is None or v_var is None:
            raise RuntimeError("Wind speed requires both U and V components.")
        ds = ds.assign(skycommand_wind_speed=np.hypot(u_var, v_var))
        variable_name = "skycommand_wind_speed"
        units = "m/s"
    else:
        variable_name, variable = data_vars[0]
        units = str(variable.attrs.get("units", "unknown"))

    points = pd.DataFrame({
        "latitude": [latitude],
        "longitude": [longitude],
    })
    picked = ds.herbie.pick_points(points, method="nearest")
    value = float(np.asarray(picked[variable_name].values).squeeze())
    if not np.isfinite(value):
        raise RuntimeError("Nearest native grid cell has no finite value.")

    if field.startswith("refs_prob_"):
        if value < 0 or value > 100:
            raise RuntimeError("REFS probability value is outside the expected 0-100 percent range.")
        units = "%"

    actual_lat = float(np.asarray(picked["latitude"].values).squeeze())
    actual_lon = float(np.asarray(picked["longitude"].values).squeeze())
    actual_lon = ((actual_lon + 180.0) % 360.0) - 180.0
    distance_km = float(np.asarray(picked["point_grid_distance"].values).squeeze())
    valid_time = cycle + timedelta(hours=hour)

    return {
        "available": True,
        "model": model,
        "field": field,
        "value": value,
        "units": units,
        "cycle": cycle.isoformat().replace("+00:00", "Z"),
        "forecast_hour": hour,
        "valid_time": valid_time.isoformat().replace("+00:00", "Z"),
        "grid_latitude": actual_lat,
        "grid_longitude": actual_lon,
        "distance_km": distance_km,
        "resolution_km": MODEL_CONFIG[model]["resolution_km"],
        "sampling": "nearest native model grid point",
        "product_type": (
            "REFS neighborhood probability of an environmental parameter threshold"
            if field.startswith("refs_prob_") else "deterministic or ensemble-mean model field"
        ),
    }


class ModelRun(BaseModel):
    model: Literal["hrrr", "rap", "rrfs", "refs", "gfs", "ifs"]
    cycle: str
    hour: int = Field(ge=0, le=384)


class ConsensusRequest(BaseModel):
    field: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    runs: list[ModelRun] = Field(min_length=1, max_length=6)


class ForecastConsensusRequest(BaseModel):
    field: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    valid_time: str
    models: list[Literal["hrrr", "rap", "rrfs", "refs", "gfs", "ifs"]] = Field(
        default_factory=lambda: list(MODEL_CONFIG),
        min_length=1,
        max_length=6,
    )


def forecast_hour_is_supported(model: str, hour: int) -> bool:
    if hour < 0 or hour > MODEL_CONFIG[model]["max_forecast_hour"]:
        return False
    if model == "refs":
        return hour == 1 or (hour >= 3 and hour % 3 == 0)
    if model == "rrfs":
        return hour % 3 == 0
    if model == "gfs" and hour > 120:
        return hour % 3 == 0 if hour <= 240 else hour % 6 == 0
    if model == "ifs":
        return hour % 3 == 0 if hour <= 144 else hour % 6 == 0
    return True


@app.post("/forecast-consensus")
def forecast_consensus(
    request: ForecastConsensusRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)
    if request.field not in FIELD_SPECS:
        raise HTTPException(400, f"Unsupported field. Choose from {list(FIELD_SPECS)}.")

    target_time = parse_cycle(request.valid_time)
    if target_time.minute or target_time.second or target_time.microsecond:
        raise HTTPException(400, "valid_time must be an exact UTC hour.")
    samples = []
    for model in request.models:
        cycle, _inventories, error = discover_latest_cycle(model)
        if cycle is None:
            samples.append({
                "model": model,
                "available": False,
                "reason": error or "No recent model cycle found.",
            })
            continue

        hour = int((target_time - cycle).total_seconds() // 3600)
        if target_time < cycle or not forecast_hour_is_supported(model, hour):
            samples.append({
                "model": model,
                "available": False,
                "cycle": cycle.isoformat().replace("+00:00", "Z"),
                "forecast_hour": hour,
                "reason": "No supported forecast hour from the latest available cycle matches this valid time.",
            })
            continue

        try:
            sample = extract_point(
                model,
                request.field,
                cycle,
                hour,
                request.latitude,
                request.longitude,
            )
            samples.append(sample)
        except Exception as exc:
            samples.append({
                "model": model,
                "field": request.field,
                "available": False,
                "cycle": cycle.isoformat().replace("+00:00", "Z"),
                "forecast_hour": hour,
                "reason": str(exc)[:180],
            })

    usable = [item for item in samples if item.get("available")]
    units = {item.get("units") for item in usable}
    valid_times = {item.get("valid_time") for item in usable}
    compatible = len(units) == 1 and None not in units and len(valid_times) == 1
    values = [float(item["value"]) for item in usable] if compatible else []

    blend = None
    if values:
        blend = {
            "method": "unweighted model median",
            "value": float(np.median(values)),
            "units": next(iter(units)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "spread": float(np.max(values) - np.min(values)),
            "model_count": len(values),
            "model_names": [item["model"] for item in usable],
            "interpretation": "Descriptive numerical model consensus, not a calibrated severe-weather probability.",
        }

    return {
        "field": request.field,
        "requested_valid_time": target_time.isoformat().replace("+00:00", "Z"),
        "latitude": request.latitude,
        "longitude": request.longitude,
        "blend_available": blend is not None and len(values) >= 2,
        "blend": blend,
        "samples": samples,
        "note": "Models are included only when their latest available run contains the requested valid time and field. No missing values are filled or extrapolated.",
    }


@app.post("/point-consensus")
def point_consensus(
    request: ConsensusRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)
    if request.field not in FIELD_SPECS:
        raise HTTPException(400, f"Unsupported field. Choose from {list(FIELD_SPECS)}.")
    names = [run.model for run in request.runs]
    if len(names) != len(set(names)):
        raise HTTPException(400, "Provide each model at most once.")

    samples = []
    for run in request.runs:
        cycle = parse_cycle(run.cycle)
        if not forecast_hour_is_supported(run.model, normalize_forecast_hour(run.model, run.hour)):
            samples.append({
                "model": run.model,
                "field": request.field,
                "available": False,
                "reason": "Requested forecast hour is not an available output step for this model.",
            })
            continue
        try:
            sample = extract_point(
                run.model,
                request.field,
                cycle,
                run.hour,
                request.latitude,
                request.longitude,
            )
            samples.append(sample)
        except Exception as exc:
            samples.append({
                "model": run.model,
                "field": request.field,
                "available": False,
                "reason": str(exc)[:180],
            })

    usable = [item for item in samples if item.get("available")]
    values = [item["value"] for item in usable]
    valid_times = {item.get("valid_time") for item in usable}
    same_valid_time = len(valid_times) == 1 and None not in valid_times
    has_consensus = len(values) >= 2 and same_valid_time
    if has_consensus:
        center = float(np.median(values))
        spread = float(max(values) - min(values))
        mean = float(np.mean(values))
    else:
        center = spread = mean = None

    return {
        "field": request.field,
        "location": {
            "latitude": request.latitude,
            "longitude": request.longitude,
        },
        "models": samples,
        "consensus": {
            "available": has_consensus,
            "same_valid_time": same_valid_time,
            "reason": None if has_consensus else (
                "At least two available model samples at the same valid time are required."
            ),
            "median": center,
            "mean": mean,
            "spread": spread,
            "model_count": len(values),
            "method": "Unweighted median and spread of native-grid nearest-point samples.",
            "valid_time_note": "Consensus is calculated only when every available model sample has the same valid_time. Different valid times are never blended.",
        },
        "guidance_classification": "experimental model consensus only; not a calibrated severe-weather probability",
    }

