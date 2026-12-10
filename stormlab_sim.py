"""Environment-driven procedural weather game engine for SkyCommand StormLab.

All output is synthetic game data. It is not an observation, forecast, warning,
or replacement for National Weather Service products.
"""
from __future__ import annotations

from typing import Literal
from uuid import uuid4
import math

import numpy as np
from pydantic import BaseModel, Field


SCENARIOS = {
    "spring_supercell": {"name": "Spring supercell setup", "cape": 2400, "shear": 25, "srh": 260, "cin": -65, "moisture": .94, "lift": 1.0, "u": 13, "v": 5},
    "high_shear_low_cape": {"name": "High-shear / low-CAPE", "cape": 550, "shear": 30, "srh": 340, "cin": -28, "moisture": .78, "lift": 1.15, "u": 17, "v": 7},
    "cap_bust": {"name": "Capped warm sector", "cape": 1500, "shear": 22, "srh": 180, "cin": -190, "moisture": .92, "lift": .62, "u": 12, "v": 4},
    "squall_line": {"name": "Organized squall line", "cape": 1850, "shear": 19, "srh": 145, "cin": -48, "moisture": .96, "lift": 1.28, "u": 15, "v": 3},
    "dryline": {"name": "Dryline initiation", "cape": 2250, "shear": 24, "srh": 205, "cin": -82, "moisture": .90, "lift": 1.10, "u": 14, "v": 4},
    "quiet_day": {"name": "Quiet / weakly forced day", "cape": 180, "shear": 9, "srh": 45, "cin": -115, "moisture": .52, "lift": .45, "u": 7, "v": 2},
}


class SimulationRequest(BaseModel):
    scenario: Literal["spring_supercell", "high_shear_low_cape", "cap_bust", "squall_line", "dryline", "quiet_day"] = "spring_supercell"
    hour: int = Field(default=0, ge=0, le=72)
    # Omit seed for a fresh, non-repeatable run; provide one to replay a scenario.
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    grid_width: int = Field(default=64, ge=40, le=100)
    grid_height: int = Field(default=32, ge=20, le=60)


def scenario_catalog() -> dict:
    return {"simulation_only": True, "scenarios": [{"id": key, "name": value["name"]} for key, value in SCENARIOS.items()]}


def run_simulation(request: SimulationRequest) -> dict:
    cfg = SCENARIOS[request.scenario]
    # Fresh runs receive independent entropy. A supplied seed is for replay/testing.
    seed = request.seed if request.seed is not None else int.from_bytes(__import__("secrets").token_bytes(8), "big")
    rng = np.random.default_rng(seed)
    w, h, hour = request.grid_width, request.grid_height, request.hour
    lon, lat = np.meshgrid(np.linspace(-124, -67, w), np.linspace(24, 49, h))

    # A migrating low and curved frontal boundaries organize the entire environment.
    low_lon = -101.5 + .10 * hour + rng.uniform(-1.2, 1.2)
    low_lat = 34.0 + .025 * hour + rng.uniform(-.7, .7)
    cold_front = low_lon + .20 * (lat - low_lat) + .0009 * (lat - low_lat) ** 2
    warm_front_lat = low_lat + .06 * (lon - low_lon)
    dryline_lon = low_lon - 3.0 + .035 * hour
    warm_side = 1 / (1 + np.exp(np.clip(-(lon - cold_front) / 1.25, -30, 30)))
    warm_sector = warm_side / (1 + np.exp(np.clip((lat - warm_front_lat) / 1.3, -30, 30)))
    cold_air = 1 - warm_side
    front_distance = np.abs(lon - cold_front)
    dryline_distance = np.abs(lon - dryline_lon)

    daylight = max(0, math.sin(math.pi * ((hour % 24) - 6) / 12))
    gulf_feed = np.exp(-((lat - 30.5) / 8.5) ** 2) * np.exp(-((lon + 91) / 23) ** 2)
    moisture = np.clip(.12 + cfg["moisture"] * .68 * gulf_feed + .26 * warm_sector, .03, 1)
    moisture *= 1 - .48 * cold_air
    moisture = np.clip(moisture, .02, 1)
    temperature = 18 + 13 * warm_sector + 4 * daylight - 12 * cold_air
    dewpoint = np.minimum(-2 + 19 * moisture - 7 * cold_air, temperature - .4)

    frontal_lift = .72 * np.exp(-(front_distance / 2.0) ** 2)
    dryline_lift = (.62 if request.scenario == "dryline" else .22) * np.exp(-(dryline_distance / 1.15) ** 2)
    lift = np.clip(cfg["lift"] * (.20 + frontal_lift + dryline_lift), 0, 2.2)
    instability = np.clip((.12 + .88 * warm_sector) * (.45 + .55 * moisture) * (.62 + .38 * daylight), 0, 1)
    cape = cfg["cape"] * instability * np.clip(.72 + .38 * lift, 0, 1.35)
    cin = cfg["cin"] * (.72 + .50 * (1 - lift)) * (.85 + .15 * cold_air)
    cin = np.where(lift > 1, cin * .66, cin)
    radius = np.sqrt(((lon - low_lon) * np.cos(np.deg2rad(lat))) ** 2 + (lat - low_lat) ** 2)
    shear = cfg["shear"] * (.82 + .18 * np.exp(-(radius / 12) ** 2))
    srh = cfg["srh"] * (.70 + .30 * np.exp(-(radius / 9) ** 2)) * (.65 + .35 * warm_sector)
    # Synthetic storm-relative helicity is bounded and explicitly game-only.
    lcl = np.clip(2200 - 1550 * moisture + 250 * cold_air, 150, 3000)
    stp = np.clip((cape / 1500) * (srh / 150) * (shear / 20) * np.clip((2000 - lcl) / 1000, 0, 1.5), 0, 8)
    ehi = (cape * srh) / 160000
    lift_rate = lift * 0.1
    precipitable_water = np.clip(8 + moisture * 40, 5, 55)

    # Every environmental field is shaped by the same evolving air masses/fronts.
    noise = rng.normal(0, 1, size=(h, w))
    cape = np.clip(cape + noise * 35 * warm_sector, 0, 6000)
    shear = np.clip(shear + noise * .3, 0, 60)
    srh = np.clip(srh + noise * 5 * warm_sector, 0, 900)
    reflectivity = np.zeros((h, w), dtype=float)
    rotation = np.zeros((h, w), dtype=float)

    # Convective initiation requires buoyancy, moisture, lift, and overcoming CIN.
    initiation = (cape > 350) & (moisture > .35) & (lift > .48) & (cin > -220)
    if request.scenario == "cap_bust":
        initiation &= (lift > .92) & (cape > 900)
    eligible = np.argwhere(initiation)
    storms = []
    used_cells: set[tuple[int, int]] = set()
    if len(eligible):
        # Candidate scores depend on the local environment, not a random event picker.
        scores = []
        for y, x in eligible:
            score = (cape[y, x] / 1800) * moisture[y, x] * (lift[y, x] + .1) * (shear[y, x] / 22 + .2)
            scores.append(max(0, score))
        # Event count emerges from the area and strength of favorable environment.
        expected = min(12, int(np.sum(initiation) / 105) + (1 if np.max(cape) > 1800 else 0))
        order = np.argsort(np.asarray(scores))[::-1]
        for rank in order:
            if len(storms) >= expected:
                break
            y, x = map(int, eligible[rank])
            if any((y-yy)**2 + (x-xx)**2 < 30 for yy, xx in used_cells):
                continue
            used_cells.add((y, x))
            local_cape, local_shear, local_srh = float(cape[y, x]), float(shear[y, x]), float(srh[y, x])
            local_lift, local_moisture = float(lift[y, x]), float(moisture[y, x])
            # Mode is diagnosed from the environment. RNG only perturbs intensity/timing.
            if local_shear >= 23 and local_srh >= 170 and local_cape >= 500:
                mode = "supercell"
            elif local_shear >= 15 and local_cape >= 700:
                mode = "organized multicell"
            else:
                mode = "pulse / multicell"
            strength = np.clip((local_cape / 1800) * (local_shear / 22) * local_moisture * (local_lift / .8), .05, 2.5)
            duration = int(np.clip(2 + strength * 3 + rng.integers(0, 3), 2, 10))
            cell_id = str(uuid4())
            reflectivity[y, x] = float(np.clip(25 + strength * 24 + rng.normal(0, 2), 10, 75))
            rotation[y, x] = float(np.clip((local_srh / 3.5) * (local_shear / 25) * rng.uniform(.75, 1.2), 0, 120))
            storms.append({
                "id": cell_id, "mode": mode, "grid_x": x, "grid_y": y,
                "longitude": float(lon[y, x]), "latitude": float(lat[y, x]),
                "cape_jkg": round(local_cape), "deep_layer_shear_ms": round(local_shear, 1),
                "srh_m2s2": round(local_srh), "estimated_duration_hours": duration,
                "reflectivity_dbz": round(float(reflectivity[y, x]), 1),
                "rotation_game_index": round(float(rotation[y, x]), 1),
                "environment_score": round(float(strength), 3),
                "event_id": str(uuid4()),
            })

    # Storm footprints and radar echoes are generated from each storm's environment.
    for storm in storms:
        y, x = storm["grid_y"], storm["grid_x"]
        radius_cells = 1 + int(storm["reflectivity_dbz"] // 24)
        for yy in range(max(0, y-radius_cells), min(h, y+radius_cells+1)):
            for xx in range(max(0, x-radius_cells), min(w, x+radius_cells+1)):
                dist = math.sqrt((yy-y)**2 + (xx-x)**2)
                if dist <= radius_cells:
                    echo = storm["reflectivity_dbz"] - dist * 12 + rng.normal(0, 1.2)
                    reflectivity[yy, xx] = max(reflectivity[yy, xx], float(np.clip(echo, 5, 75)))
                    rotation[yy, xx] = max(rotation[yy, xx], float(storm["rotation_game_index"] * math.exp(-dist)))

    products = []
    peak_srh = float(np.max(srh))
    peak_shear = float(np.max(shear))
    if storms and float(np.max(cape)) > 700 and peak_shear > 15:
        products.append({"kind": "WATCH", "title": "Tornado watch (game)" if peak_srh > 200 else "Severe thunderstorm watch (game)", "reason": "Instability, deep-layer shear, and convective initiation overlap in the simulated environment."})
    if any(storm["mode"] == "supercell" and storm["rotation_game_index"] > 55 and storm["reflectivity_dbz"] > 48 for storm in storms):
        products.append({"kind": "MCD", "title": "Mesoscale discussion (game)", "reason": "A simulated rotating storm is sustained in a favorable local environment."})
    if any(storm["reflectivity_dbz"] > 60 and storm["rotation_game_index"] > 75 for storm in storms):
        products.append({"kind": "WARNING", "title": "Severe storm warning (game)", "reason": "A simulated storm crossed the game reflectivity and rotation thresholds."})
    def grid(a, digits=1):
        return np.round(a, digits).tolist()

    return {
        "simulation_only": True,
        "disclaimer": "Entirely synthetic weather-game output. No live observations, model data, official outlooks, watches, or warnings are used.",
        "run_id": str(uuid4()),
        "seed": seed,
        "scenario": request.scenario,
        "scenario_name": cfg["name"],
        "simulation_hour": hour,
        "valid_time_label": f"SIM +{hour:02d}h",
        "domain": {"west": -124, "east": -67, "south": 24, "north": 49, "width": w, "height": h},
        "coordinates": {"longitudes": grid(lon, 3), "latitudes": grid(lat, 3)},
        "environment": {
            "temperature_c": grid(temperature), "dewpoint_c": grid(dewpoint),
            "cape_jkg": grid(cape, 0), "cin_jkg": grid(cin, 0),
            "deep_layer_shear_ms": grid(shear), "srh_m2s2": grid(srh, 0),
            "stp_game_index": grid(stp, 2), "ehi_game_index": grid(ehi, 2),
            "lift_index": grid(lift, 2), "vertical_motion_game": grid(lift_rate, 3),
            "precipitable_water_mm": grid(precipitable_water, 1),
            "moisture_fraction": grid(moisture, 2),
        },
        "radar": {"reflectivity_dbz": grid(reflectivity), "rotation_game_index": grid(rotation)},
        "boundaries": {
            "cold_front": [{"longitude": float(cold_front[y, 0]), "latitude": float(lat[y, 0])} for y in range(h)],
            "warm_front": [{"longitude": float(lon[0, x]), "latitude": float(warm_front_lat[0, x])} for x in range(w)],
            "dryline": [{"longitude": float(dryline_lon), "latitude": float(lat[y, 0])} for y in range(h)],
            "surface_low": {"longitude": low_lon, "latitude": low_lat, "pressure_hpa_game": round(1008 - 3 * cfg["lift"], 1)},
        },
        "storms": storms,
        "products": products,
        "diagnostic_notes": {
            "cape": "Synthetic game CAPE; spatially tied to moisture, heating, and warm-sector position.",
            "cin": "Synthetic cap; stronger lift can erode it.",
            "shear_srh": "Synthetic kinematic fields organized around the moving low and warm sector.",
            "stp_ehi": "Game indices only; not calibrated probabilities or real meteorological diagnostics.",
            "initiation": "Storms require favorable local CAPE, moisture, lift, and CIN. Scenario presets set the initial environment.",
        },
    }
