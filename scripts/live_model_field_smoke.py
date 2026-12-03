import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import MODEL_CONFIG, discover_latest_cycle, extract_grid


def main():
    results = []
    for model in MODEL_CONFIG:
        cycle, inventories, error = discover_latest_cycle(model)
        if cycle is None:
            raise SystemExit(f"{model}: no live model cycle found ({error})")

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

    if len(results) != 4:
        raise SystemExit("Did not successfully decode a live field from all four models.")


if __name__ == "__main__":
    main()
