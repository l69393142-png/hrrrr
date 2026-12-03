import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import (
    MODEL_CONFIG,
    ConsensusRequest,
    ModelRun,
    discover_latest_cycle,
    extract_grid,
    extract_point,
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

    if len(results) != 4:
        raise SystemExit("Did not successfully decode a live field from all four models.")

    target_valid_time = max(
        cycle + timedelta(hours=1 if model == "refs" else 0)
        for model, cycle in cycles.items()
    )
    runs = []
    for model, cycle in cycles.items():
        hour = int((target_valid_time - cycle).total_seconds() // 3600)
        runs.append(ModelRun(
            model=model,
            cycle=cycle.isoformat().replace("+00:00", "Z"),
            hour=hour,
        ))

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
        raise SystemExit("Same-valid-time four-model point consensus failed: " + str(consensus["consensus"]))
    print({"four_model_consensus": consensus["consensus"], "valid_time": target_valid_time.isoformat()})


if __name__ == "__main__":
    main()
