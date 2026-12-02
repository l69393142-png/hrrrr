"""
SkyCommand HRRR bridge — starter service.

This service demonstrates:
1) locating an HRRR run with Herbie,
2) inspecting the model inventory,
3) returning a small health/status payload to Base44.

It intentionally does NOT claim to calculate every severe-weather index yet.
The exact GRIB message selectors should be confirmed against each product's
inventory before production extraction is enabled.
"""
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from herbie import Herbie
import os

app = FastAPI(title="SkyCommand HRRR Bridge", version="0.1.0")
API_TOKEN = os.getenv("SKYCOMMAND_API_TOKEN", "")

class LatestRequest(BaseModel):
    # UTC model initialization time, e.g. "2026-12-02 12:00"
    model_run_utc: str
    forecast_hour: int = 1

def authorize(token):
    if API_TOKEN and token != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.get("/health")
def health():
    return {
        "service": "skycommand-hrrr-bridge",
        "status": "online",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": "HRRR",
        "note": "Bridge online; model extraction is a separate processing step."
    }

@app.post("/hrrr/inventory")
def hrrr_inventory(body: LatestRequest, authorization: str = Header(default="")):
    authorize(authorization)
    try:
        h = Herbie(
            body.model_run_utc,
            model="hrrr",
            product="sfc",
            fxx=body.forecast_hour
        )
        inv = h.inventory()
        # Keep the response bounded; full inventory can be large.
        preview = inv.head(100).to_dict(orient="records") if hasattr(inv, "head") else str(inv)[:12000]
        return {
            "model": "HRRR",
            "product": "sfc",
            "model_run_utc": body.model_run_utc,
            "forecast_hour": body.forecast_hour,
            "inventory_preview": preview,
            "status": "inventory_retrieved",
            "source_note": "Forecast model guidance, not observed radar."
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HRRR retrieval failed: {exc}")

@app.get("/")
def root():
    return {"message": "SkyCommand HRRR bridge is running. See /docs"}
