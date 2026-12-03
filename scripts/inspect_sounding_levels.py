import re
from app import discover_latest_cycle, model_inventory


def main():
    for model in ("hrrr", "rap", "rrfs", "gfs", "ifs"):
        cycle, _, error = discover_latest_cycle(model)
        if cycle is None:
            print({"model": model, "error": error})
            continue
        inventory = model_inventory(model, cycle, 0)
        pressure = inventory.get("prs", ())
        levels = {}
        for variable in ("TMP", "DPT", "UGRD", "VGRD", "HGT", "RH"):
            values = set()
            for message in pressure:
                if f":{variable}:" not in message:
                    continue
                match = re.search(r":([0-9.]+) mb(?::|$)", message)
                if match:
                    values.add(float(match.group(1)))
            levels[variable] = sorted(values, reverse=True)
        print({
            "model": model,
            "cycle": cycle.isoformat(),
            "pressure_inventory_count": len(pressure),
            "levels": levels,
        })


if __name__ == "__main__":
    main()
