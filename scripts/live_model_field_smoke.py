import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import (
    MODEL_CONFIG,
    ConsensusRequest,
    ForecastConsensusRequest,
    ModelRun,
    discover_latest_cycle,
    discover_cycle_for_valid_time,
    extract_grid,
    extract_grid_for_valid_time,
    extract_point,
    forecast_consensus,
    forecast_hour_is_supported,
    point_consensus,
)


def main():
    results = []
    cycles = {}
    for model in MODEL_CONFIG:
        cycle, inventories, error = discover_latest_cycle(model)
        if cycle is None:
            raise SystemExit(f"{model}: no live model cycle found ({error})")

        cycles[model] = cycle
        grid = extract_grid(model, "t2m", cycle, 0, 100)
        if not grid.get("available"):
            raise SystemExit(f"{model}: live t2m field unavailable: {grid.get('reason')}")

        result = {
            "model": model,
            "cycle": grid["cycle"],
            "valid_time": grid["valid_time"],
            "units": grid["units"],
            "minimum": grid["min"],
            "maximum": grid["max"],
            "sample_grid": f'{grid["width"]}x{grid["height"]}',
        }
        results.append(result)
        print(result)

        point = extract_point(model, "t2m", cycle, 0, 40.0, -100.0)
        if not point.get("available"):
            raise SystemExit(f"{model}: native point sample unavailable")
        print({
            "model": model,
            "point_value": point["value"],
            "point_units": point["units"],
            "native_grid_distance_km": point["distance_km"],
            "valid_time": point["valid_time"],
        })

    refs_cycle, _, refs_error = discover_latest_cycle("refs")
    if refs_cycle is None:
        raise SystemExit("REFS: no live cycle found (" + str(refs_error) + ")")
    refs_probability = extract_grid("refs", "refs_prob_cape_gt2000", refs_cycle, 1, 100)
    if not refs_probability.get("available"):
        raise SystemExit("REFS probability field failed: " + str(refs_probability.get("reason")))
    if refs_probability["units"] != "%":
        raise SystemExit("REFS threshold probability was not labeled in percent.")
    if not (0 <= refs_probability["min"] <= refs_probability["max"] <= 100):
        raise SystemExit("REFS threshold probability values are outside 0-100%.")
    print({
        "model": "refs",
        "field": "refs_prob_cape_gt2000",
        "cycle": refs_probability["cycle"],
        "valid_time": refs_probability["valid_time"],
        "units": refs_probability["units"],
        "minimum": refs_probability["min"],
        "maximum": refs_probability["max"],
    })

    # Verify Day-10 global pressure-level coverage at a fixed valid time.
    # A newly initialized cycle may not have published its long-lead file yet,
    # so fall back to the newest earlier cycle that actually contains it.
    for model in ("gfs", "ifs"):
        target_time = cycles[model] + timedelta(hours=228)
        run_cycle, run_hour, reason = discover_cycle_for_valid_time(
            model, "hgt500", target_time
        )
        if run_cycle is None:
            raise SystemExit(f"{model}: Day-10 500 mb height unavailable: {reason}")
        long_field = extract_grid(model, "hgt500", run_cycle, run_hour, 100)
        if not long_field.get("available"):
            raise SystemExit(f"{model}: Day-10 500 mb height failed: {long_field.get('reason')}")
        expected_valid = target_time.isoformat().replace("+00:00", "Z")
        if long_field["valid_time"] != expected_valid:
            raise SystemExit(f"{model}: Day-10 valid time was not preserved during cycle fallback.")
        print({
            "model": model,
            "field": "hgt500",
            "cycle": long_field["cycle"],
            "forecast_hour": long_field["forecast_hour"],
            "valid_time": long_field["valid_time"],
            "units": long_field["units"],
        })

    if len(results) != 6:
        raise SystemExit("Did not successfully decode a live field from all six models.")

    latest_cycle = max(cycles.values())
    next_three_hour = ((latest_cycle.hour // 3) + 1) * 3
    target_valid_time = latest_cycle.replace(
        hour=0, minute=0, second=0, microsecond=0
    ) + timedelta(hours=next_three_hour)

    runs = []
    for model, cycle in cycles.items():
        hour = int((target_valid_time - cycle).total_seconds() // 3600)
        if forecast_hour_is_supported(model, hour):
            runs.append(ModelRun(
                model=model,
                cycle=cycle.isoformat().replace("+00:00", "Z"),
                hour=hour,
            ))

    if len(runs) < 4:
        raise SystemExit(
            f"Only {len(runs)} models support common valid time {target_valid_time.isoformat()}."
        )

    os.environ["SKYCOMMAND_API_TOKEN"] = "ci-smoke-token"
    consensus = point_consensus(
        ConsensusRequest(
            field="t2m",
            latitude=40.0,
            longitude=-100.0,
            runs=runs,
        ),
        x_api_key="ci-smoke-token",
    )
    if not consensus["consensus"]["available"]:
        raise SystemExit("Same-valid-time multi-model point consensus failed: " + str(consensus["consensus"]))
    print({"multi_model_consensus": consensus["consensus"], "valid_time": target_valid_time.isoformat()})

    automatic = forecast_consensus(
        ForecastConsensusRequest(
            field="t2m",
            latitude=40.0,
            longitude=-100.0,
            valid_time=target_valid_time.isoformat().replace("+00:00", "Z"),
        ),
        x_api_key="ci-smoke-token",
    )
    if not automatic["blend_available"] or automatic["blend"]["model_count"] < 2:
        raise SystemExit(
            "Automatic valid-time consensus failed: " + str(automatic.get("blend"))
        )
    print({
        "automatic_consensus": automatic["blend"],
        "requested_valid_time": automatic["requested_valid_time"],
    })


if __name__ == "__main__":
    main()
