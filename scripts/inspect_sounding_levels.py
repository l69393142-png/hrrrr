import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from herbie import Herbie
from app import discover_latest_cycle, model_inventory


def main():
    for model in ("hrrr", "rap", "rrfs", "refs", "gfs", "ifs"):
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

    gfs_cycle, _, _ = discover_latest_cycle("gfs")
    if gfs_cycle is not None:
        for product in ("pgrb2.0p25", "pgrb2b.0p25"):
            try:
                h = Herbie(gfs_cycle.replace(tzinfo=None), model="gfs", product=product, fxx=0)
                inv = h.inventory()
                pressure = inv[inv["variable"].astype(str).isin(["TMP", "DPT", "UGRD", "VGRD", "HGT", "RH"])]
                levels = sorted(set(pressure["level"].astype(str)), reverse=True)
                print({
                    "model": "gfs",
                    "product": product,
                    "grib_available": bool(getattr(h, "grib", None)),
                    "pressure_message_count": len(pressure),
                    "pressure_levels": levels,
                })
            except Exception as exc:
                print({"model": "gfs", "product": product, "error": str(exc)[:200]})


if __name__ == "__main__":
    main()
