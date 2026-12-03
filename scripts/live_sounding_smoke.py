import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import discover_latest_cycle, extract_sounding


def main():
    models = ["hrrr", "gfs", "ifs"]
    minimum_levels = {"hrrr": 20, "gfs": 20, "ifs": 10}
    results = []
    for model in models:
        cycle, _inventory, error = discover_latest_cycle(model)
        if cycle is None:
            raise SystemExit(f"{model}: no current cycle for sounding test ({error})")

        sounding = extract_sounding(
            model=model,
            cycle=cycle,
            hour=0,
            latitude=40.0,
            longitude=-100.0,
        )
        profile = sounding.get("profile", [])
        diagnostics = sounding.get("diagnostics", {})
        if len(profile) < minimum_levels[model]:
            raise SystemExit(
                f"{model}: only {len(profile)} sounding levels decoded; "
                f"expected at least {minimum_levels[model]} for a usable profile"
            )
        if diagnostics.get("mlcape_jkg") is None and diagnostics.get("mucape_jkg") is None:
            debug = {
                "surface_2m": sounding.get("surface_2m"),
                "surface_level_added": sounding.get("surface_level_added"),
                "pressure_first_last": (
                    [profile[0].get("pressure_hpa"), profile[-1].get("pressure_hpa")]
                    if profile else None
                ),
                "diagnostics": diagnostics,
                "diagnostic_errors": sounding.get("diagnostic_errors"),
                "profile_debug": sounding.get("diagnostic_errors", {}).get("profile_debug"),
            }
            raise SystemExit(
                f"{model}: no parcel CAPE diagnostic was produced; debug={debug}"
            )

        result = {
            "model": model,
            "cycle": sounding["cycle"],
            "valid_time": sounding["valid_time"],
            "levels": len(profile),
            "pressure_levels_hpa": [round(level.get("pressure_hpa", 0), 1) for level in profile],
            "surface_2m": sounding["surface_2m"],
            "mlcape_jkg": diagnostics.get("mlcape_jkg"),
            "mucape_jkg": diagnostics.get("mucape_jkg"),
            "mlcin_jkg": diagnostics.get("mlcin_jkg"),
            "srh_0_1km_m2s2": diagnostics.get("srh_0_1km_m2s2"),
            "srh_0_3km_m2s2": diagnostics.get("srh_0_3km_m2s2"),
            "bulk_shear_0_6km_ms": diagnostics.get("bulk_shear_0_6km_ms"),
            "lcl_height_agl_m": diagnostics.get("lcl_height_agl_m"),
            "lfc_height_agl_m": diagnostics.get("lfc_height_agl_m"),
            "el_height_agl_m": diagnostics.get("el_height_agl_m"),
            "height_source": sounding["height_source"],
            "diagnostic_errors": sounding["diagnostic_errors"],
        }
        print(result)
        results.append(result)

    if len(results) != len(models):
        raise SystemExit("Not all selected global and mesoscale model soundings passed.")


if __name__ == "__main__":
    main()
