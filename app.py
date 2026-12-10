import os
import json
import hashlib
from pathlib import Path
import re
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from io import BytesIO
import gzip
from urllib.request import Request, urlopen
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from herbie import Herbie
from stormlab_sim import SimulationRequest, run_simulation, scenario_catalog

app = FastAPI(
    title="SkyCommand Multi-Model Weather Engine",
    version="3.0.0",
    description="Authenticated six-model severe-weather guidance API with native GRIB2 extraction and multi-model consensus."
)

# Public CORS is needed for the read-only, synthetic StormLab game endpoints.
# Existing model endpoints still enforce X-API-Key authentication.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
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
    "precip": {"group": "sfc", "pattern": r":APCP:", "model_patterns": {"ifs": r":tp:sfc:"}},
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
    "surface_pressure": {"group": "sfc", "pattern": r":PRES:surface:", "model_patterns": {"ifs": r":sp:sfc:"}},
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
    "t700": {"group": "prs", "pattern": r":TMP:700 mb", "model_patterns": {"ifs": r":t:700:pl:"}},
    "td700": {"group": "prs", "pattern": r":DPT:700 mb"},
    "rh850": {"group": "prs", "pattern": r":RH:850 mb"},
    "rh500": {"group": "prs", "pattern": r":RH:500 mb"},
    "hgt700": {"group": "prs", "pattern": r":HGT:700 mb", "model_patterns": {"ifs": r":gh:700:pl:"}},
    "hgt300": {"group": "prs", "pattern": r":HGT:300 mb", "model_patterns": {"ifs": r":gh:300:pl:"}},
    "hgt250": {"group": "prs", "pattern": r":HGT:250 mb", "model_patterns": {"ifs": r":gh:250:pl:"}},
    "srh_0_1": {"group": "sfc", "pattern": r":HLCY:1000-0 m above ground"},
    "srh_0_3": {"group": "sfc", "pattern": r":HLCY:3000-0 m above ground"},
    "pwat": {"group": "sfc", "pattern": r":PWAT:entire atmosphere", "model_patterns": {"ifs": r":tcw:sfc:"}},
    "gust": {"group": "sfc", "pattern": r":GUST:surface", "model_patterns": {"ifs": r":10fg:sfc:"}},
    "maxuphl_2_5": {"group": "sfc", "pattern": r":MXUPHL:5000-2000 m above ground"},
    "maxref_1km": {"group": "sfc", "pattern": r":MAXREF:1000 m above ground"},
    "snow_accum": {"group": "sfc", "pattern": r":ASNOW:surface"},
    "snow_depth": {"group": "sfc", "pattern": r":SNOD:surface"},
    "vvel_700": {"group": "prs", "pattern": r":VVEL:700 mb", "model_patterns": {"ifs": r":w:700:pl:"}},
    "vvel_500": {"group": "prs", "pattern": r":VVEL:500 mb", "model_patterns": {"ifs": r":w:500:pl:"}},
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
        "pattern": r":WIND:10 m above ground:\d+ hour fcst:prob >25.7:prob fcst 0/14:"
    },
    "refs_prob_wind10_gt30_9": {
        "group": "prob", "models": ["refs"],
        "pattern": r":WIND:10 m above ground:\d+ hour fcst:prob >30.9:prob fcst 0/14:"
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
    # Since 2026-10-20, Herbie's default IFS product is the 0.1° surface
    # file. Pressure-level soundings and wind fields must explicitly request
    # the separate levtype="pl" product.
    if model == "ifs":
        kwargs["levtype"] = "pl" if group == "prs" else "sfc"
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
    "surface_pressure": {"pres", "sp"},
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
    messages = inventory_text(h)
    # Herbie can expose an IDX inventory before the matching GRIB2 object has
    # finished publishing. Do not advertise a cycle as usable without the data file.
    if messages and not getattr(h, "grib", None):
        return tuple()
    return messages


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
        # IFS surface and pressure files share the "oper" stream name but
        # are distinct GRIB files at 0.1-degree resolution.
        if model == "ifs":
            groups[group] = cached_inventory(model, cycle.isoformat(), hour, group)
            continue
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
            # Use a real surface field as the cycle-ready sentinel. A pressure
            # IDX alone must not make a cycle look live when its surface GRIB
            # file (used by the grid smoke test and common diagnostics) is absent.
            if field_is_present(inventories.get("sfc", tuple()), "t2m", model):
                return cycle, inventories, None
        except Exception as exc:
            last_error = str(exc)[:180]
            continue
    return None, {}, locals().get("last_error", "No recent model cycle found.")


def discover_cycle_for_valid_time(model: str, field: str, target_time: datetime):
    """Find the newest model cycle whose requested field/lead actually exists at target_time."""
    if model not in MODEL_CONFIG:
        return None, None, f"Unsupported model: {model}"
    if field not in FIELD_SPECS:
        return None, None, f"Unsupported field: {field}"
    spec = FIELD_SPECS[field]
    allowed_models = spec.get("models")
    if allowed_models and model not in allowed_models:
        return None, None, f"{field} is only available from {allowed_models}."

    config = MODEL_CONFIG[model]
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    interval = config["cycle_interval"]
    latest = now.replace(hour=(now.hour // interval) * interval)
    last_error = None

    for back in range(config["search_hours"] + 1):
        cycle = latest - timedelta(hours=back)
        if cycle.hour % interval:
            continue
        delta_seconds = (target_time - cycle).total_seconds()
        if delta_seconds < 0 or delta_seconds % 3600:
            continue
        hour = int(delta_seconds // 3600)
        if not forecast_hour_is_supported(model, hour):
            continue
        try:
            inventory = cached_inventory(
                model,
                cycle.isoformat(),
                normalize_forecast_hour(model, hour),
                spec["group"],
            )
            if field_is_present(inventory, field, model):
                return cycle, hour, None
        except Exception as exc:
            last_error = str(exc)[:180]
            continue

    return None, None, last_error or "No recent model cycle contains this field at the requested valid time."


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
        "endpoints": ["/status", "/model-status", "/probability-status", "/health", "/catalog", "/field", "/field-valid-time", "/ncei-events", "/point-consensus", "/forecast-consensus", "/sounding"],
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


@app.get("/probability-status")
def probability_status():
    return {
        "status": "not_trained",
        "operational": False,
        "hazards": ["tornado", "significant_tornado", "severe_wind", "significant_wind", "severe_hail", "significant_hail"],
        "target_probability_display_range": [1, 90],
        "model_version": None,
        "calibration": "not_available",
        "verification": "not_available",
        "reason": (
            "No calibrated event-probability model artifact is available. "
            "Environmental indices and ensemble parameter probabilities are not "
            "tornado, hail, or damaging-wind event probabilities."
        ),
        "training_pipeline": "Case-grouped chronological research training with calibrated logistic baselines and Brier/log-loss/reliability outputs.",
        "required_before_activation": [
            "multi-season, time-matched archived model predictors across regions and forecast leads",
            "reviewed NCEI/SPC positive event labels and independently verified non-event labels",
            "case-grouped chronological train/calibration/holdout splits with no neighboring-grid leakage",
            "comparison against climatology and official SPC outlook baselines",
            "reliability, Brier skill, discrimination, and regional/seasonal/lead-time verification",
            "shadow-mode evaluation and documented human review before operational publication",
        ],
    }


@app.get("/health")
def health(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    authorize(x_api_key)
    return build_model_status()


def extract_grid_for_valid_time(model: str, field: str, valid_time: str, stride: int):
    if model not in MODEL_CONFIG:
        raise HTTPException(400, f"Unsupported model. Choose from {list(MODEL_CONFIG)}.")
    if field not in FIELD_SPECS:
        raise HTTPException(400, f"Unsupported field. Supported fields: {list(FIELD_SPECS)}.")

    target = parse_cycle(valid_time)
    if target.minute or target.second or target.microsecond:
        raise HTTPException(400, "valid_time must be an exact UTC hour.")

    latest_cycle, _inventories, error = discover_latest_cycle(model)
    if latest_cycle is None:
        return {
            "available": False, "model": model, "field": field,
            "requested_valid_time": target.isoformat().replace("+00:00", "Z"),
            "reason": error or "No recent model cycle is available.",
        }

    interval = MODEL_CONFIG[model]["cycle_interval"]
    lookback = MODEL_CONFIG[model]["search_hours"]
    last_reason = None
    for offset in range(0, lookback + interval, interval):
        cycle = latest_cycle - timedelta(hours=offset)
        if model == "ifs" and cycle.hour not in {0, 12}:
            continue
        if model == "gfs" and cycle.hour not in {0, 6, 12, 18}:
            continue
        if target < cycle:
            continue
        hour = int((target - cycle).total_seconds() // 3600)
        if not forecast_hour_is_supported(model, hour):
            continue
        try:
            grid = extract_grid(model, field, cycle, hour, stride)
            if not grid.get("available"):
                last_reason = grid.get("reason")
                continue
            actual_valid = parse_cycle(grid.get("valid_time", ""))
            if actual_valid != target:
                last_reason = "Model file valid time did not match the requested UTC time."
                continue
            grid["requested_valid_time"] = target.isoformat().replace("+00:00", "Z")
            grid["cycle_fallback_hours"] = offset
            grid["cycle_selection"] = "latest available model cycle for exact valid time"
            return grid
        except Exception as exc:
            last_reason = str(exc)[:220]

    return {
        "available": False,
        "model": model,
        "field": field,
        "requested_valid_time": target.isoformat().replace("+00:00", "Z"),
        "reason": last_reason or "No published model cycle contains this field at the requested valid time.",
    }


NCEI_INDEX_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
NCEI_CACHE = {}


def ncei_timezone_offset(value):
    match = re.search(r"([A-Z]{2,5})\s*([+-]\d+(?:\.\d+)?)", str(value).upper())
    return float(match.group(2)) if match else None


def ncei_local_time_to_utc(value, timezone_value):
    parsed = pd.to_datetime(value, errors="coerce")
    offset = ncei_timezone_offset(timezone_value)
    if pd.isna(parsed) or offset is None:
        return None
    local_time = parsed.to_pydatetime().replace(tzinfo=None)
    return (local_time - timedelta(hours=offset)).replace(tzinfo=timezone.utc)


def load_ncei_storm_events(year: int):
    cached = NCEI_CACHE.get(year)
    if cached and time.monotonic() - cached["timestamp"] < 6 * 3600:
        return cached["events"], cached["source_url"]

    request = Request(NCEI_INDEX_URL, headers={"User-Agent": "SkyCommand severe-weather research/1.0"})
    with urlopen(request, timeout=30) as response:
        index_html = response.read().decode("utf-8", errors="replace")

    pattern = re.compile(
        rf'href="(StormEvents_details-ftp_v1\.0_d{year}_c(\d{{8}})\.csv\.gz)"',
        re.IGNORECASE,
    )
    matches = pattern.findall(index_html)
    if not matches:
        raise HTTPException(404, f"NCEI Storm Events details file for {year} was not found.")
    filename = max(matches, key=lambda item: item[1])[0]
    source_url = NCEI_INDEX_URL + filename

    request = Request(source_url, headers={"User-Agent": "SkyCommand severe-weather research/1.0"})
    with urlopen(request, timeout=120) as response:
        compressed = response.read()

    required_columns = {
        "EVENT_ID", "EVENT_TYPE", "BEGIN_DATE_TIME", "END_DATE_TIME",
        "BEGIN_LAT", "BEGIN_LON", "MAGNITUDE", "MAGNITUDE_TYPE",
        "TOR_F_SCALE", "STATE", "CZ_NAME", "CZ_TIMEZONE",
    }
    with gzip.GzipFile(fileobj=BytesIO(compressed)) as stream:
        frame = pd.read_csv(
            stream,
            low_memory=False,
            usecols=lambda column: str(column).strip().upper().lstrip("\ufeff") in required_columns,
            dtype={"EVENT_ID": "string"},
        )
    frame.columns = [str(column).strip().upper().lstrip("\ufeff") for column in frame.columns]
    missing = required_columns.difference(frame.columns)
    if missing:
        raise HTTPException(502, f"NCEI file is missing required columns: {sorted(missing)}")

    frame = frame[frame["EVENT_TYPE"].astype(str).str.lower().isin(
        {"tornado", "hail", "thunderstorm wind"}
    )]
    events = []

    for row in frame.to_dict("records"):
        event_id = str(row.get("EVENT_ID", "")).strip()
        if not event_id or event_id.lower() in {"nan", "<na>"}:
            continue
        begin_utc = ncei_local_time_to_utc(
            row.get("BEGIN_DATE_TIME"),
            row.get("CZ_TIMEZONE"),
        )
        if begin_utc is None:
            continue

        try:
            latitude = float(row.get("BEGIN_LAT"))
            longitude = float(row.get("BEGIN_LON"))
        except (TypeError, ValueError):
            continue
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            continue

        raw_type = str(row.get("EVENT_TYPE", "")).strip().lower()
        magnitude = None
        magnitude_unit = ""
        notes = f"NCEI Storm Events {year}; event {event_id}"

        if raw_type == "tornado":
            event_type = "tornado"
            scale = str(row.get("TOR_F_SCALE", "")).strip().upper()
            scale_match = re.search(r"EF([0-5])", scale)
            if scale_match:
                magnitude = float(scale_match.group(1))
                magnitude_unit = "EF"
                notes += f"; {scale}"
            else:
                notes += "; tornado rating not supplied"
        elif raw_type == "hail":
            event_type = "hail"
            try:
                magnitude = float(row.get("MAGNITUDE"))
            except (TypeError, ValueError):
                continue
            if not pd.notna(magnitude) or magnitude < 0:
                continue
            magnitude_unit = "in"
            notes += f"; hail {magnitude:.2f} in"
        else:
            event_type = "wind"
            try:
                knots = float(row.get("MAGNITUDE"))
            except (TypeError, ValueError):
                continue
            if not pd.notna(knots) or knots <= 0:
                continue
            magnitude = knots * 1.150779448
            magnitude_unit = "mph"
            notes += f"; thunderstorm wind {knots:.1f} kt ({magnitude:.1f} mph)"

        events.append({
            "source": "NCEI",
            "source_report_id": event_id,
            "event_type": event_type,
            "begin_time": begin_utc.isoformat().replace("+00:00", "Z"),
            "latitude": latitude,
            "longitude": longitude,
            "magnitude": magnitude,
            "magnitude_unit": magnitude_unit,
            "state": str(row.get("STATE", "")).strip() or None,
            "county": str(row.get("CZ_NAME", "")).strip() or None,
            "quality_status": "reviewed",
            "notes": notes,
        })

    NCEI_CACHE[year] = {"timestamp": time.monotonic(), "events": events, "source_url": source_url}
    return events, source_url


@app.get("/ncei-events")
def get_ncei_events(
    year: int = Query(..., ge=1996, le=2026),
    offset: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=500),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)
    try:
        events, source_url = load_ncei_storm_events(year)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"NCEI Storm Events download failed: {str(exc)[:180]}")
    page = events[offset:offset + limit]
    return {
        "year": year,
        "source": "NOAA NCEI Storm Events Database",
        "source_url": source_url,
        "total_events": len(events),
        "offset": offset,
        "limit": limit,
        "has_more": offset + limit < len(events),
        "items": page,
        "retrieved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "note": "NCEI event times were converted from local standard time using each record's CZ_TIMEZONE offset. Wind magnitudes were converted from knots to mph. These are reviewed positive event reports, not negative/no-event labels.",
    }


@app.get("/field-valid-time")
def get_field_for_valid_time(
    model: str = Query("gfs"),
    field: str = Query(...),
    valid_time: str = Query(...),
    stride: int = Query(5, ge=1, le=30),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)
    model = model.lower()
    return extract_grid_for_valid_time(model, field, valid_time, stride)


@app.get("/field")
def get_field(
    model: str = Query("hrrr"),
    field: str = Query(...),
    cycle: str = Query(...),
    hour: int = Query(0, ge=0, le=384),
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



def _profile_variable(dataset, short_names, pressure_dim, param_ids=()):
    expected_ids = {int(value) for value in param_ids}
    for name, variable in dataset.data_vars.items():
        attrs = variable.attrs
        short_name = str(attrs.get("GRIB_shortName", "")).lower()
        cf_name = str(attrs.get("GRIB_cfName", "")).lower()
        long_name = str(attrs.get("GRIB_name", "")).lower()
        try:
            param_id = int(attrs.get("GRIB_paramId"))
        except (TypeError, ValueError):
            param_id = None
        name_match = name.lower() in short_names or short_name in short_names
        metadata_match = any(
            token in (cf_name + " " + long_name)
            for token in short_names
            if len(token) > 2
        )
        id_match = param_id in expected_ids if expected_ids else False
        if (name_match or metadata_match or id_match) and pressure_dim in variable.dims:
            return variable
    return None


def _profile_values(variable):
    if variable is None:
        return None
    values = np.asarray(variable.values).squeeze()
    return values if values.ndim == 1 else None


def _quantity_value(value, target_unit):
    try:
        magnitude = np.asarray(value.to(target_unit).magnitude).squeeze()
        if magnitude.size != 1:
            return None
        result = float(magnitude)
        return result if np.isfinite(result) else None
    except Exception:
        return None


def detect_eml_layer(pressure_hpa, temperature_c, height_agl_m):
    pressure = np.asarray(pressure_hpa, dtype=float)
    temperature = np.asarray(temperature_c, dtype=float)
    height = np.asarray(height_agl_m, dtype=float)
    if not (len(pressure) == len(temperature) == len(height)) or len(pressure) < 3:
        return None

    segments = []
    current = None
    for index in range(len(pressure) - 1):
        p_lower = pressure[index]
        p_upper = pressure[index + 1]
        z_lower = height[index]
        z_upper = height[index + 1]
        t_lower = temperature[index]
        t_upper = temperature[index + 1]
        p_mid = (p_lower + p_upper) / 2.0
        depth = z_upper - z_lower
        if not (400 <= p_mid <= 750) or not np.isfinite(depth) or depth <= 100:
            qualifying = False
            lapse = None
        else:
            lapse = (t_lower - t_upper) / (depth / 1000.0)
            qualifying = np.isfinite(lapse) and lapse >= 7.5

        if qualifying:
            if current is None:
                current = {"start": index, "end": index + 1, "depth": depth, "weighted_lapse": lapse * depth}
            elif current["end"] == index:
                current["end"] = index + 1
                current["depth"] += depth
                current["weighted_lapse"] += lapse * depth
            else:
                segments.append(current)
                current = {"start": index, "end": index + 1, "depth": depth, "weighted_lapse": lapse * depth}
        elif current is not None:
            segments.append(current)
            current = None

    if current is not None:
        segments.append(current)
    if not segments:
        return None

    best = max(segments, key=lambda segment: segment["depth"])
    if best["depth"] < 1000:
        return None
    start = best["start"]
    end = best["end"]
    return {
        "base_pressure_hpa": float(pressure[start]),
        "top_pressure_hpa": float(pressure[end]),
        "base_height_agl_m": float(height[start]),
        "top_height_agl_m": float(height[end]),
        "depth_km": float(best["depth"] / 1000.0),
        "mean_lapse_rate_c_km": float(best["weighted_lapse"] / best["depth"]),
    }


def detect_eml_layer(pressure_hpa, temperature_c, height_agl_m):
    """Detect a deep, steep midlevel lapse-rate layer in the 700-400 hPa layer."""
    pressure = np.asarray(pressure_hpa, dtype=float).reshape(-1)
    temperature = np.asarray(temperature_c, dtype=float).reshape(-1)
    height = np.asarray(height_agl_m, dtype=float).reshape(-1)
    if not (len(pressure) == len(temperature) == len(height)) or len(pressure) < 3:
        return None

    valid = np.isfinite(pressure) & np.isfinite(temperature) & np.isfinite(height)
    pressure, temperature, height = pressure[valid], temperature[valid], height[valid]
    if len(pressure) < 3:
        return None

    order = np.argsort(pressure)[::-1]
    pressure, temperature, height = pressure[order], temperature[order], height[order]
    midlevel = (pressure <= 700.0) & (pressure >= 400.0)
    if midlevel.sum() < 3:
        return None

    p_layer = pressure[midlevel]
    t_layer = temperature[midlevel]
    z_layer = height[midlevel]
    base_height = float(z_layer[0])
    top_height = float(z_layer[-1])
    depth_km = (top_height - base_height) / 1000.0
    if not np.isfinite(depth_km) or depth_km < 2.0:
        return None
    if np.any(np.diff(z_layer) <= 0):
        return None

    mean_lapse = float((t_layer[0] - t_layer[-1]) / depth_km)
    if not np.isfinite(mean_lapse) or mean_lapse < 7.5:
        return None

    return {
        "base_pressure_hpa": float(p_layer[0]),
        "top_pressure_hpa": float(p_layer[-1]),
        "base_height_agl_m": base_height,
        "top_height_agl_m": top_height,
        "depth_km": round(float(depth_km), 1),
        "mean_lapse_rate_c_km": float(mean_lapse),
    }


def merge_pressure_hypercubes(datasets):
    import xarray as xr

    try:
        return xr.combine_by_coords(
            datasets,
            data_vars="all",
            coords="minimal",
            compat="no_conflicts",
            join="outer",
            combine_attrs="override",
        )
    except Exception:
        return xr.merge(datasets, compat="no_conflicts", join="outer")


def extract_sounding(model: str, cycle: datetime, hour: int, latitude: float, longitude: float):
    if model not in MODEL_CONFIG:
        raise HTTPException(400, f"Unsupported model: {model}.")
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

    surface_pressure_hpa = None
    surface_pressure_error = None
    try:
        surface_pressure_sample = extract_point(model, "surface_pressure", cycle, hour, latitude, longitude)
        if surface_pressure_sample.get("available"):
            raw_pressure = float(surface_pressure_sample["value"])
            pressure_units = str(surface_pressure_sample.get("units", "Pa")).lower()
            if pressure_units in {"pa", "pascal", "pascals"}:
                raw_pressure /= 100.0
            if 500.0 <= raw_pressure <= 1100.0:
                surface_pressure_hpa = raw_pressure
            else:
                surface_pressure_error = f"Surface pressure value outside expected range: {raw_pressure} hPa"
        else:
            surface_pressure_error = surface_pressure_sample.get("reason", "Surface pressure unavailable.")
    except Exception as exc:
        surface_pressure_error = str(exc)[:180]


    surface = {}
    for field, key in (("t2m", "temperature_2m_c"), ("td2m", "dewpoint_2m_c")):
        try:
            value = extract_point(model, field, cycle, hour, latitude, longitude)
            if value.get("available"):
                numeric = float(value["value"])
                if str(value.get("units", "")).lower() in {"k", "kelvin"}:
                    numeric -= 273.15
                surface[key] = numeric if np.isfinite(numeric) else None
            else:
                surface[key] = None
        except Exception as exc:
            surface[key] = None
            surface_pressure_error = (surface_pressure_error + "; " if surface_pressure_error else "") + f"{field}: {str(exc)[:120]}"
    surface["surface_pressure_hpa"] = surface_pressure_hpa

    h = make_model(model, cycle, hour, "prs")
    selector = r":(t|d|u|v|gh|r):" if model == "ifs" else r":(TMP|DPT|UGRD|VGRD|HGT|RH):"
    decoded = h.xarray(selector)

    def has_pressure_levels(dataset):
        if dataset is None or not hasattr(dataset, "data_vars") or not dataset.data_vars:
            return False
        names = {str(name).lower() for name in list(dataset.coords) + list(dataset.dims)}
        return any("isobaric" in name or name == "pressure" for name in names)

    if isinstance(decoded, (list, tuple)):
        # cfgrib can return multiple hypercubes for one selector. Keep only
        # pressure-level datasets; surface/height-above-ground hypercubes
        # must never be merged into the vertical sounding profile.
        datasets = [item for item in decoded if has_pressure_levels(item)]
        if not datasets:
            dimensions = [
                dict(item.sizes) for item in decoded
                if item is not None and hasattr(item, "sizes")
            ]
            raise RuntimeError(
                "No isobaric pressure-level GRIB datasets decoded for this sounding. "
                f"Available dataset dimensions: {dimensions[:8]}"
            )
        # Pressure-level GRIBs often split lower/middle/upper levels into
        # separate cfgrib hypercubes with the same coordinate name. Combine
        # by coordinate so GFS does not silently retain only the sparse
        # upper-atmosphere hypercube.
        ds = merge_pressure_hypercubes(datasets)
    else:
        ds = decoded
        if not has_pressure_levels(ds):
            dimensions = dict(ds.sizes) if ds is not None and hasattr(ds, "sizes") else {}
            raise RuntimeError(
                "Decoded GRIB dataset has no isobaric pressure coordinate. "
                f"Available dimensions: {dimensions}"
            )

    if ds is None or not ds.data_vars:
        raise RuntimeError("No pressure-level fields decoded for this sounding.")

    picked = ds.herbie.pick_points(
        pd.DataFrame({"latitude": [latitude], "longitude": [longitude]}),
        method="nearest",
    )
    pressure_candidates = [
        name for name in list(picked.coords) + list(picked.dims)
        if "isobaric" in name.lower() or name.lower() == "pressure"
    ]
    pressure_candidates = list(dict.fromkeys(
        name for name in pressure_candidates if name in picked
    ))
    temperature_candidates = []
    for candidate_name in pressure_candidates:
        candidate_variable = _profile_variable(
            picked, {"t", "tmp", "temperature", "air_temperature"},
            candidate_name, {130}
        )
        candidate_values = _profile_values(candidate_variable)
        if candidate_values is not None:
            temperature_candidates.append(
                (len(candidate_values), candidate_name, candidate_variable)
            )
    if not temperature_candidates:
        raise RuntimeError(
            "No temperature profile matched a usable isobaric pressure coordinate. "
            f"Available dimensions: {dict(picked.sizes)}"
        )

    pressure_candidate_debug = [
        {
            "coordinate": str(candidate_name),
            "levels": int(level_count),
            "units": str(picked[candidate_name].attrs.get("units", "")),
            "raw_levels": np.asarray(picked[candidate_name].values).reshape(-1)[:12].tolist(),
            "temperature_variable": str(variable.name),
        }
        for level_count, candidate_name, variable in temperature_candidates
    ]

    # GRIB can contain multiple isobaric coordinate systems/hypercubes.
    # Select the temperature profile with the greatest number of levels,
    # rather than accidentally using a sparse upper-stratosphere coordinate.
    _, pressure_name, temperature_var = max(
        temperature_candidates, key=lambda item: item[0]
    )
    pressure_raw = np.asarray(picked[pressure_name].values).squeeze()
    pressure_units = str(picked[pressure_name].attrs.get("units", "")).lower()
    pressure = np.asarray(pressure_raw, dtype=float)
    if "pa" in pressure_units and "hpa" not in pressure_units:
        # Some GRIB decoders expose isobaricInhPa values with a Pa label.
        # Convert only when the coordinate magnitude confirms values are Pa.
        if np.isfinite(pressure).any() and np.nanmax(np.abs(pressure)) > 2000:
            pressure = pressure / 100.0

    dewpoint_var = _profile_variable(
        picked, {"d", "dpt", "td", "dewpoint", "dew_point_temperature"}, pressure_name, {168}
    )
    relative_humidity_var = _profile_variable(
        picked, {"r", "rh", "relative_humidity"}, pressure_name, {157}
    )
    u_var = _profile_variable(picked, {"u", "ugrd", "eastward_wind"}, pressure_name, {131})
    v_var = _profile_variable(picked, {"v", "vgrd", "northward_wind"}, pressure_name, {132})
    height_var = _profile_variable(picked, {"gh", "hgt", "z", "geopotential"}, pressure_name, {156})

    def picked_values(variable):
        if variable is None:
            return None
        return _profile_values(variable)

    temperature = picked_values(temperature_var)
    dewpoint = picked_values(dewpoint_var)
    relative_humidity = picked_values(relative_humidity_var)
    u_wind = picked_values(u_var)
    v_wind = picked_values(v_var)
    height = picked_values(height_var)

    if temperature is None or (dewpoint is None and relative_humidity is None):
        available = {
            name: {
                "short_name": variable.attrs.get("GRIB_shortName"),
                "param_id": variable.attrs.get("GRIB_paramId"),
                "cf_name": variable.attrs.get("GRIB_cfName"),
                "name": variable.attrs.get("GRIB_name"),
                "dims": list(variable.dims),
            }
            for name, variable in picked.data_vars.items()
        }
        raise RuntimeError(
            "Temperature plus dewpoint or relative humidity pressure-level profiles are required. "
            f"Decoded variables: {available}"
        )
    if u_wind is not None and len(u_wind) != len(pressure):
        u_wind = None
    if v_wind is not None and len(v_wind) != len(pressure):
        v_wind = None
    if height is not None and (
        len(height) != len(pressure) or not np.isfinite(height).all()
    ):
        height = None

    temp_units = str(temperature_var.attrs.get("units", "K")).lower()
    if temp_units in {"k", "kelvin"}:
        temperature = temperature - 273.15

    if dewpoint is not None:
        dew_units = str(dewpoint_var.attrs.get("units", "K")).lower()
        if dew_units in {"k", "kelvin"}:
            dewpoint = dewpoint - 273.15
        dewpoint_source = "model pressure-level dewpoint"
    else:
        rh_units = str(relative_humidity_var.attrs.get("units", "%")).lower()
        if rh_units in {"%", "percent", "percentage"} or (
            np.isfinite(relative_humidity).any() and np.nanmax(relative_humidity) > 1.5
        ):
            relative_humidity = relative_humidity / 100.0
        relative_humidity = np.clip(relative_humidity, 1.0e-4, 1.0)
        dewpoint = np.asarray(
            mpcalc.dewpoint_from_relative_humidity(
                temperature * units.degC,
                relative_humidity * units.dimensionless,
            ).to("degC").magnitude
        )
        dewpoint_source = "derived from model pressure-level relative humidity"

    if not (len(pressure) == len(temperature) == len(dewpoint)):
        raise RuntimeError("Pressure, temperature, and dewpoint profile lengths do not match.")
    order = np.argsort(pressure)[::-1]
    pressure = np.asarray(pressure[order], dtype=float).reshape(-1)
    temperature = np.asarray(temperature[order], dtype=float).reshape(-1)
    dewpoint = np.asarray(dewpoint[order], dtype=float).reshape(-1)
    if u_wind is not None:
        u_wind = u_wind[order]
    if v_wind is not None:
        v_wind = v_wind[order]
    if height is not None:
        height = height[order]

    unique = np.concatenate(([True], np.diff(pressure) < 0))
    pressure = pressure[unique]
    temperature = temperature[unique]
    dewpoint = dewpoint[unique]
    if u_wind is not None:
        u_wind = u_wind[unique]
    if v_wind is not None:
        v_wind = v_wind[unique]
    if height is not None:
        height = height[unique]

    valid = (
        np.isfinite(pressure)
        & np.isfinite(temperature)
        & np.isfinite(dewpoint)
        & (pressure > 0)
    )
    pressure = pressure[valid]
    temperature = temperature[valid]
    dewpoint = dewpoint[valid]
    if u_wind is not None:
        u_wind = u_wind[valid]
    if v_wind is not None:
        v_wind = v_wind[valid]
    if height is not None:
        height = height[valid]

    if surface_pressure_hpa is not None:
        above_ground = pressure <= (surface_pressure_hpa + 1.0)
        if int(np.count_nonzero(above_ground)) >= 5:
            pressure = pressure[above_ground]
            temperature = temperature[above_ground]
            dewpoint = dewpoint[above_ground]
            if u_wind is not None:
                u_wind = u_wind[above_ground]
            if v_wind is not None:
                v_wind = v_wind[above_ground]
            if height is not None:
                height = height[above_ground]

    if len(pressure) < 5:
        raise RuntimeError("Fewer than five valid above-ground pressure levels are available.")

    height_source = "model geopotential height"
    if height is not None and len(height) == len(pressure):
        height_units = str(height_var.attrs.get("units", "")).lower()
        if "m**2" in height_units or "m^2" in height_units or "m2" in height_units:
            height = height / 9.80665
    else:
        height = np.asarray(
            mpcalc.pressure_to_height_std(pressure * units.hPa).to("m").magnitude
        )
        height_source = "standard-atmosphere pressure-height estimate"

    height = height - float(height[0])

    surface_level_added = False
    surface_temp = surface.get("temperature_2m_c")
    surface_dewpoint = surface.get("dewpoint_2m_c")
    if (
        surface_pressure_hpa is not None
        and surface_temp is not None
        and surface_dewpoint is not None
        and np.isfinite(surface_temp)
        and np.isfinite(surface_dewpoint)
        and surface_pressure_hpa > float(pressure[0]) + 0.5
    ):
        mean_temperature_k = ((surface_temp + surface_dewpoint) / 2.0) + 273.15
        delta_height_m = (
            287.05 * mean_temperature_k / 9.80665
            * float(np.log(surface_pressure_hpa / float(pressure[0])))
        )
        height = np.asarray(height, dtype=float) + delta_height_m
        height = np.insert(height, 0, 0.0)
        pressure = np.insert(pressure, 0, surface_pressure_hpa)
        temperature = np.insert(temperature, 0, surface_temp)
        dewpoint = np.insert(dewpoint, 0, surface_dewpoint)
        if u_wind is not None:
            u_wind = np.insert(u_wind, 0, u_wind[0])
        if v_wind is not None:
            v_wind = np.insert(v_wind, 0, v_wind[0])
        surface_level_added = True

    p_q = pressure * units.hPa
    t_q = temperature * units.degC
    td_q = dewpoint * units.degC
    z_q = height * units.m

    diagnostics = {}
    errors = {}
    if surface_pressure_error:
        errors["surface_pressure"] = surface_pressure_error
    errors["profile_debug"] = (
        f"surface_pressure_hpa={surface_pressure_hpa}; pressure_name={pressure_name}; "
        f"pressure_units={pressure_units}; pressure_raw_head={np.asarray(pressure_raw).reshape(-1)[:5].tolist()}; "
        f"pressure_shape={pressure.shape}; temperature_shape={temperature.shape}; dewpoint_shape={dewpoint.shape}; "
        f"pressure_head={pressure[:5].tolist()}; pressure_tail={pressure[-5:].tolist()}; "
        f"pressure_candidates={pressure_candidate_debug}"
    )

    def height_at_pressure(pressure_quantity):
        try:
            value = float(pressure_quantity.to("hPa").magnitude)
            if not np.isfinite(value) or value <= 0:
                return None
            result = float(np.interp(np.log(value), np.log(pressure[::-1]), height[::-1]))
            return result if np.isfinite(result) else None
        except Exception:
            return None

    def store_quantity(name, quantity, unit):
        diagnostics[name] = _quantity_value(quantity, unit)

    sbcape = mlcape = mucape = None
    try:
        sbcape, sbcin = mpcalc.surface_based_cape_cin(p_q, t_q, td_q)
        store_quantity("lowest_level_cape_jkg", sbcape, "J/kg")
        store_quantity("lowest_level_cin_jkg", sbcin, "J/kg")
    except Exception as exc:
        errors["sbcape"] = str(exc)[:180]
    try:
        mlcape, mlcin = mpcalc.mixed_layer_cape_cin(p_q, t_q, td_q, depth=100 * units.hPa)
        store_quantity("mlcape_jkg", mlcape, "J/kg")
        store_quantity("mlcin_jkg", mlcin, "J/kg")
    except Exception as exc:
        errors["mlcape"] = str(exc)[:180]
    try:
        mucape, mucin = mpcalc.most_unstable_cape_cin(p_q, t_q, td_q, depth=300 * units.hPa)
        store_quantity("mucape_jkg", mucape, "J/kg")
        store_quantity("mucin_jkg", mucin, "J/kg")
    except Exception as exc:
        errors["mucape"] = str(exc)[:180]

    try:
        dcape_result = mpcalc.downdraft_cape(p_q, t_q, td_q)
        store_quantity("dcape_jkg", dcape_result[0], "J/kg")
    except Exception as exc:
        errors["dcape"] = str(exc)[:180]

    try:
        parcel_profile = mpcalc.parcel_profile(p_q, t_q[0], td_q[0])
        lifted_index = mpcalc.lifted_index(p_q, t_q, parcel_profile)
        store_quantity("lifted_index_c", lifted_index, "delta_degC")
    except Exception as exc:
        errors["lifted_index"] = str(exc)[:180]

    for diagnostic_name, diagnostic_function, target_unit in (
        ("k_index_c", mpcalc.k_index, "degC"),
        ("total_totals_index_c", mpcalc.total_totals_index, "delta_degC"),
        ("showalter_index_c", mpcalc.showalter_index, "delta_degC"),
    ):
        try:
            store_quantity(diagnostic_name, diagnostic_function(p_q, t_q, td_q), target_unit)
        except Exception as exc:
            errors[diagnostic_name] = str(exc)[:180]

    try:
        precipitable_water = mpcalc.precipitable_water(p_q, td_q)
        store_quantity("precipitable_water_mm", precipitable_water, "mm")
    except Exception as exc:
        errors["precipitable_water"] = str(exc)[:180]

    try:
        lcl_pressure, lcl_temperature = mpcalc.lcl(p_q[0], t_q[0], td_q[0])
        store_quantity("lcl_pressure_hpa", lcl_pressure, "hPa")
        store_quantity("lcl_temperature_c", lcl_temperature, "degC")
        lcl_h = height_at_pressure(lcl_pressure)
        diagnostics["lcl_height_agl_m"] = lcl_h
    except Exception as exc:
        errors["lcl"] = str(exc)[:180]
        lcl_h = None

    try:
        lfc_pressure, lfc_temperature = mpcalc.lfc(p_q, t_q, td_q)
        store_quantity("lfc_pressure_hpa", lfc_pressure, "hPa")
        store_quantity("lfc_temperature_c", lfc_temperature, "degC")
        diagnostics["lfc_height_agl_m"] = height_at_pressure(lfc_pressure)
    except Exception as exc:
        errors["lfc"] = str(exc)[:180]

    try:
        el_pressure, el_temperature = mpcalc.el(p_q, t_q, td_q)
        store_quantity("el_pressure_hpa", el_pressure, "hPa")
        store_quantity("el_temperature_c", el_temperature, "degC")
        diagnostics["el_height_agl_m"] = height_at_pressure(el_pressure)
    except Exception as exc:
        errors["el"] = str(exc)[:180]

    if u_wind is not None and v_wind is not None and len(u_wind) == len(pressure) and len(v_wind) == len(pressure):
        wind_valid = np.isfinite(u_wind) & np.isfinite(v_wind)
        if wind_valid.sum() >= 5:
            p_w = pressure[wind_valid] * units.hPa
            u_q = u_wind[wind_valid] * units("m/s")
            v_q = v_wind[wind_valid] * units("m/s")
            z_w = height[wind_valid] * units.m
            for depth_km in (1, 3, 6):
                try:
                    du, dv = mpcalc.bulk_shear(p_w, u_q, v_q, height=z_w, depth=depth_km * units.km)
                    diagnostics[f"bulk_shear_0_{depth_km}km_ms"] = _quantity_value(
                        mpcalc.wind_speed(du, dv), "m/s"
                    )
                except Exception as exc:
                    errors[f"bulk_shear_0_{depth_km}km"] = str(exc)[:180]

            try:
                right_motion, left_motion, mean_motion = mpcalc.bunkers_storm_motion(
                    p_w, u_q, v_q, z_w
                )
                diagnostics["bunkers_right_u_ms"] = _quantity_value(right_motion[0], "m/s")
                diagnostics["bunkers_right_v_ms"] = _quantity_value(right_motion[1], "m/s")
                for depth_km in (1, 3):
                    try:
                        positive, negative, total = mpcalc.storm_relative_helicity(
                            z_w, u_q, v_q, depth=depth_km * units.km,
                            storm_u=right_motion[0], storm_v=right_motion[1],
                        )
                        diagnostics[f"srh_0_{depth_km}km_m2s2"] = _quantity_value(
                            total, "m^2/s^2"
                        )
                    except Exception as exc:
                        errors[f"srh_0_{depth_km}km"] = str(exc)[:180]
            except Exception as exc:
                errors["bunkers_motion"] = str(exc)[:180]

            if sbcape is not None and lcl_h is not None:
                try:
                    shear6 = mpcalc.wind_speed(
                        *mpcalc.bulk_shear(p_w, u_q, v_q, height=z_w, depth=6 * units.km)
                    )
                    srh1 = diagnostics.get("srh_0_1km_m2s2")
                    if srh1 is not None:
                        diagnostics["ehi_0_1_index"] = (
                            _quantity_value(sbcape, "J/kg") * srh1 / 160000.0
                        )
                        srh3 = diagnostics.get("srh_0_3km_m2s2")
                        if srh3 is not None:
                            diagnostics["ehi_0_3_index"] = (
                                _quantity_value(sbcape, "J/kg") * srh3 / 160000.0
                            )
                            if mucape is not None:
                                diagnostics["scp_fixed_layer_proxy_index"] = (
                                    _quantity_value(mucape, "J/kg") / 1000.0
                                    * (srh3 / 50.0)
                                    * (_quantity_value(shear6, "m/s") / 20.0)
                                )
                        stp = mpcalc.significant_tornado(
                            sbcape, lcl_h * units.m,
                            srh1 * units("m^2/s^2"), shear6,
                        )
                        store_quantity("stp_fixed_layer_index", stp, "dimensionless")
                except Exception as exc:
                    errors["stp_ehi"] = str(exc)[:180]

    def level_value(target_hpa):
        index = int(np.argmin(np.abs(pressure - target_hpa)))
        if abs(pressure[index] - target_hpa) > 20:
            return None
        return float(temperature[index]), float(height[index])

    level700 = level_value(700)
    level500 = level_value(500)
    level850 = level_value(850)
    if level700 and level500 and level500[1] > level700[1]:
        lapse = (level700[0] - level500[0]) / ((level500[1] - level700[1]) / 1000.0)
        diagnostics["lapse_rate_700_500_c_km"] = float(lapse)

    eml_layer = detect_eml_layer(pressure, temperature, height)
    diagnostics["eml_like_steep_midlevel_lapse_rate"] = eml_layer is not None
    if eml_layer is not None:
        diagnostics["eml_base_pressure_hpa"] = eml_layer["base_pressure_hpa"]
        diagnostics["eml_top_pressure_hpa"] = eml_layer["top_pressure_hpa"]
        diagnostics["eml_base_height_agl_m"] = eml_layer["base_height_agl_m"]
        diagnostics["eml_top_height_agl_m"] = eml_layer["top_height_agl_m"]
        diagnostics["eml_depth_km"] = eml_layer["depth_km"]
        diagnostics["eml_mean_lapse_rate_c_km"] = eml_layer["mean_lapse_rate_c_km"]
    if level850 and level500 and level500[1] > level850[1]:
        diagnostics["lapse_rate_850_500_c_km"] = float(
            (level850[0] - level500[0]) / ((level500[1] - level850[1]) / 1000.0)
        )

    freezing = np.where((temperature[:-1] >= 0) & (temperature[1:] < 0))[0]
    freezing_level = None
    if len(freezing):
        idx = int(freezing[0])
        fraction = temperature[idx] / (temperature[idx] - temperature[idx + 1])
        freezing_level = {
            "pressure_hpa": float(pressure[idx] + fraction * (pressure[idx + 1] - pressure[idx])),
            "height_agl_m": float(height[idx] + fraction * (height[idx + 1] - height[idx])),
        }


    profile = []
    for index in range(len(pressure)):
        profile.append({
            "pressure_hpa": float(pressure[index]),
            "temperature_c": float(temperature[index]),
            "dewpoint_c": float(dewpoint[index]),
            "u_wind_ms": None if u_wind is None or not np.isfinite(u_wind[index]) else float(u_wind[index]),
            "v_wind_ms": None if v_wind is None or not np.isfinite(v_wind[index]) else float(v_wind[index]),
            "height_agl_m": float(height[index]),
        })

    return {
        "available": True,
        "model": model,
        "cycle": cycle.isoformat().replace("+00:00", "Z"),
        "forecast_hour": hour,
        "valid_time": (cycle + timedelta(hours=hour)).isoformat().replace("+00:00", "Z"),
        "location": {
            "requested_latitude": latitude,
            "requested_longitude": longitude,
            "grid_latitude": float(np.asarray(picked["latitude"].values).squeeze()),
            "grid_longitude": float(np.asarray(picked["longitude"].values).squeeze()),
            "grid_distance_km": float(np.asarray(picked["point_grid_distance"].values).squeeze()),
        },
        "profile": profile,
        "surface_2m": surface,
        "surface_level_added": surface_level_added,
        "diagnostics": diagnostics,
        "diagnostic_errors": errors,
        "height_source": height_source,
        "dewpoint_source": dewpoint_source,
        "parcel_reference": ("Synthetic surface parcel uses 2 m temperature/dewpoint and model surface pressure; lowest-level winds are extended to the surface." if surface_level_added else "Lowest available above-ground pressure level; not a full terrain-following surface parcel."),
        "eml_note": "The EML-like flag is a steep 700-500 hPa lapse-rate signal, not a full elevated-mixed-layer classification.",
        "probability_note": "CAPE, shear, SRH, EHI, and STP are environmental diagnostics/indices, not calibrated tornado or severe-weather probabilities.",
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


class SoundingRequest(BaseModel):
    model: Literal["hrrr", "rap", "rrfs", "refs", "gfs", "ifs"]
    cycle: str
    hour: int = Field(ge=0, le=384)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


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


@app.post("/sounding")
def sounding(
    request: SoundingRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)
    cycle = parse_cycle(request.cycle)
    return extract_sounding(
        request.model,
        cycle,
        request.hour,
        request.latitude,
        request.longitude,
    )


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
        cycle, hour, error = discover_cycle_for_valid_time(model, request.field, target_time)
        if cycle is None:
            samples.append({
                "model": model,
                "available": False,
                "reason": error or "No recent model cycle contains this field at the requested valid time.",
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



@app.get("/sim/scenarios")
def sim_scenarios():
    """List synthetic StormLab scenario presets. No live data is used."""
    return scenario_catalog()


@app.post("/sim/run")
def sim_run(request: SimulationRequest):
    """Run one environment-driven synthetic weather-game timestep."""
    return run_simulation(request)
