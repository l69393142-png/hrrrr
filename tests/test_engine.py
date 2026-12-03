import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.train_probability_models import drop_conflicting_case_labels

from app import (
    FIELD_SPECS,
    detect_eml_layer,
    MODEL_CONFIG,
    detect_eml_layer,
    available_fields,
    cached_inventory,
    field_is_present,
    extract_grid_for_valid_time,
    forecast_hour_is_supported,
    make_model,
    merge_pressure_hypercubes,
    model_inventory,
    ncei_local_time_to_utc,
    ncei_timezone_offset,
    normalize_forecast_hour,
    parse_cycle,
    probability_status,
)


def test_all_six_models_are_configured():
    assert set(MODEL_CONFIG) == {"hrrr", "rap", "rrfs", "refs", "gfs", "ifs"}
    assert MODEL_CONFIG["rap"]["products"]["sfc"] == "awp130pgrb"
    assert MODEL_CONFIG["rrfs"]["products"]["sfc"] == "2dfld"
    assert MODEL_CONFIG["rrfs"]["products"]["prs"] == "prslev"
    assert MODEL_CONFIG["refs"]["products"]["sfc"] == "mean"
    assert MODEL_CONFIG["refs"]["products"]["prob"] == "prob"
    assert MODEL_CONFIG["refs"]["cycle_interval"] == 6
    assert MODEL_CONFIG["gfs"]["products"]["sfc"] == "pgrb2.0p25"
    assert MODEL_CONFIG["gfs"]["max_forecast_hour"] == 384
    assert MODEL_CONFIG["ifs"]["products"]["sfc"] == "oper"
    assert MODEL_CONFIG["ifs"]["cycle_interval"] == 12
    assert MODEL_CONFIG["ifs"]["max_forecast_hour"] == 240


def test_cycle_parser_normalizes_utc():
    value = parse_cycle("2026-12-03T12:00:00Z")
    assert value == datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def test_wind_requires_both_vector_components():
    only_u = [":UGRD:10 m above ground:"]
    both = [":UGRD:10 m above ground:", ":VGRD:10 m above ground:"]
    assert field_is_present(only_u, "wind_sfc") is False
    assert field_is_present(both, "wind_sfc") is True


def test_cape_field_is_inventory_driven():
    assert field_is_present([":CAPE:surface:"], "sbcape") is True
    assert field_is_present([], "sbcape") is False


def test_field_catalog_has_profile_and_surface_data():
    expected = {
        "sbcape", "sbcin", "mlcape", "mucape", "mucin",
        "wind_sfc", "wind_925", "wind_850", "wind_700", "wind_500",
        "wind_300", "wind_250", "t2m", "td2m", "t850", "td850",
        "rh700", "hgt500", "srh_0_1", "srh_0_3", "pwat", "gust",
        "refs_prob_cape_gt1000", "refs_prob_cape_gt2000",
        "refs_prob_cape_gt3000", "refs_prob_cin_lt50",
        "refs_prob_srh03_gt200", "refs_prob_srh03_gt400",
        "refs_prob_uphl_gt75", "refs_prob_uphl_gt150",
        "refs_prob_refc_gt40", "refs_prob_refc_gt50",
        "refs_prob_wind10_gt20_6", "refs_prob_wind10_gt25_7",
        "refs_prob_wind10_gt30_9", "refs_prob_vwsh06_gt20_6",
    }
    assert expected.issubset(FIELD_SPECS)



def test_refs_starts_at_forecast_hour_one():
    assert normalize_forecast_hour("refs", 0) == 1
    assert normalize_forecast_hour("refs", 3) == 3
    assert normalize_forecast_hour("hrrr", 0) == 0


def test_refs_probability_selector_matches_exact_threshold():
    message = ":CAPE:90-0 mb above ground:1 hour fcst:prob >2000:prob fcst 0/14:"
    assert field_is_present([message], "refs_prob_cape_gt2000") is True
    assert field_is_present([message], "refs_prob_cape_gt1000") is False


def test_refs_only_fields_do_not_appear_in_deterministic_models():
    inventory = {
        "prob": (
            ":CAPE:90-0 mb above ground:1 hour fcst:prob >2000:prob fcst 0/14:",
        )
    }
    assert "refs_prob_cape_gt2000" not in available_fields("hrrr", inventory)



def test_ifs_uses_ecmwf_parameter_names():
    assert field_is_present([":2t:sfc:g:0001:od:fc:oper"], "t2m", "ifs")
    assert field_is_present([":2d:sfc:g:0001:od:fc:oper"], "td2m", "ifs")
    assert field_is_present([":t:850:pl:g:0001:od:fc:oper"], "t850", "ifs")
    assert field_is_present([":gh:500:pl:g:0001:od:fc:oper"], "hgt500", "ifs")


def test_ifs_wind_requires_u_and_v_components():
    only_u = [":10u:sfc:g:0001:od:fc:oper"]
    both = [":10u:sfc:g:0001:od:fc:oper", ":10v:sfc:g:0001:od:fc:oper"]
    assert field_is_present(only_u, "wind_sfc", "ifs") is False
    assert field_is_present(both, "wind_sfc", "ifs") is True



def test_forecast_hour_intervals_for_all_model_families():
    assert forecast_hour_is_supported("hrrr", 7)
    assert forecast_hour_is_supported("rap", 21)
    assert forecast_hour_is_supported("rrfs", 6)
    assert not forecast_hour_is_supported("rrfs", 7)
    assert forecast_hour_is_supported("refs", 1)
    assert not forecast_hour_is_supported("refs", 0)
    assert forecast_hour_is_supported("refs", 3)
    assert forecast_hour_is_supported("gfs", 120)
    assert forecast_hour_is_supported("gfs", 123)
    assert forecast_hour_is_supported("gfs", 246)
    assert not forecast_hour_is_supported("gfs", 247)
    assert forecast_hour_is_supported("ifs", 144)
    assert forecast_hour_is_supported("ifs", 150)
    assert not forecast_hour_is_supported("ifs", 151)



def test_hazard_probabilities_stay_disabled_until_calibrated_model_exists():
    status = probability_status()
    assert status["status"] == "not_trained"
    assert status["operational"] is False
    assert set(status["hazards"]) == {
        "tornado", "significant_tornado", "severe_wind", "significant_wind",
        "severe_hail", "significant_hail"
    }
    assert status["target_probability_display_range"] == [1, 90]



def test_ifs_inventory_reads_surface_and_pressure_products_separately(monkeypatch):
    calls = []

    def fake_inventory(model, cycle_iso, hour, group):
        calls.append(group)
        return (group,)

    monkeypatch.setattr("app.cached_inventory", fake_inventory)
    cycle = datetime(2026, 12, 3, 0, tzinfo=timezone.utc)
    inventory = model_inventory("ifs", cycle, 0)

    assert calls == ["sfc", "prs"]
    assert inventory["sfc"] == ("sfc",)
    assert inventory["prs"] == ("prs",)


def test_ifs_pressure_fields_request_pressure_level_file(monkeypatch):
    captured = {}

    class FakeHerbie:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("app.Herbie", FakeHerbie)
    cycle = datetime(2026, 12, 3, 0, tzinfo=timezone.utc)
    make_model("ifs", cycle, 24, "prs")
    assert captured["levtype"] == "pl"
    make_model("ifs", cycle, 24, "sfc")
    assert captured["levtype"] == "sfc"


def test_ifs_additional_pressure_level_inventory_selectors():
    assert field_is_present([":t:700:pl:g:0001:od:fc:oper"], "t700", "ifs")
    assert field_is_present([":gh:700:pl:g:0001:od:fc:oper"], "hgt700", "ifs")
    assert field_is_present([":gh:300:pl:g:0001:od:fc:oper"], "hgt300", "ifs")
    assert field_is_present([":gh:250:pl:g:0001:od:fc:oper"], "hgt250", "ifs")



def test_gfs_valid_time_falls_back_to_previous_completed_cycle(monkeypatch):
    latest = datetime(2026, 12, 3, 0, tzinfo=timezone.utc)
    previous = latest - timedelta(hours=6)
    target = latest + timedelta(hours=228)
    calls = []

    monkeypatch.setattr("app.discover_latest_cycle", lambda model: (latest, {}, None))

    def fake_extract(model, field, cycle, hour, stride):
        calls.append((cycle, hour))
        if cycle == latest:
            raise ValueError("F228 has not been published yet")
        if cycle == previous and hour == 234:
            return {
                "available": True,
                "cycle": cycle.isoformat().replace("+00:00", "Z"),
                "forecast_hour": hour,
                "valid_time": target.isoformat().replace("+00:00", "Z"),
            }
        return {"available": False, "reason": "not present"}

    monkeypatch.setattr("app.extract_grid", fake_extract)
    result = extract_grid_for_valid_time(
        "gfs", "hgt500", target.isoformat().replace("+00:00", "Z"), 100
    )
    assert result["available"] is True
    assert result["forecast_hour"] == 234
    assert result["cycle_fallback_hours"] == 6
    assert parse_cycle(result["valid_time"]) == target
    assert calls[0] == (latest, 228)


def test_ifs_valid_time_falls_back_to_previous_00z_cycle(monkeypatch):
    latest = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
    previous = latest - timedelta(hours=12)
    target = latest + timedelta(hours=228)

    monkeypatch.setattr("app.discover_latest_cycle", lambda model: (latest, {}, None))

    def fake_extract(model, field, cycle, hour, stride):
        if cycle == previous and hour == 240:
            return {
                "available": True,
                "cycle": cycle.isoformat().replace("+00:00", "Z"),
                "forecast_hour": hour,
                "valid_time": target.isoformat().replace("+00:00", "Z"),
            }
        raise ValueError("forecast hour is not yet published")

    monkeypatch.setattr("app.extract_grid", fake_extract)
    result = extract_grid_for_valid_time(
        "ifs", "hgt500", target.isoformat().replace("+00:00", "Z"), 100
    )
    assert result["available"] is True
    assert result["forecast_hour"] == 240
    assert result["cycle_fallback_hours"] == 12
    assert parse_cycle(result["valid_time"]) == target



def test_ncei_local_standard_time_is_converted_to_utc():
    assert ncei_timezone_offset("CST-6") == -6
    assert ncei_timezone_offset("EST-5") == -5
    converted = ncei_local_time_to_utc("12/01/2025 18:00:00", "CST-6")
    assert converted == datetime(2025, 12, 2, 0, 0, tzinfo=timezone.utc)


def test_ncei_missing_timezone_is_not_guessed():
    assert ncei_local_time_to_utc("12/01/2025 18:00:00", "") is None



def test_eml_detector_returns_layer_base_top_and_depth():
    result = detect_eml_layer(
        [850, 700, 600, 500, 400],
        [25, 10, 0, -15, -30],
        [1000, 2500, 3700, 5100, 6500],
    )
    assert result is not None
    assert result["base_pressure_hpa"] == 700
    assert result["top_pressure_hpa"] == 400
    assert result["depth_km"] == 4.0
    assert result["mean_lapse_rate_c_km"] >= 7.5


def test_eml_detector_does_not_flag_shallow_or_weak_layer():
    result = detect_eml_layer(
        [850, 700, 600, 500, 400],
        [20, 12, 5, -3, -12],
        [1000, 2500, 3700, 5100, 6500],
    )
    assert result is None



def test_inventory_is_not_live_until_grib_file_is_published(monkeypatch):
    import pandas as pd

    class InventoryOnlyHerbie:
        grib = None

        def inventory(self):
            return pd.DataFrame({"search_this": [":TMP:2 m above ground:"]})

    monkeypatch.setattr("app.make_model", lambda *args, **kwargs: InventoryOnlyHerbie())
    cached_inventory.cache_clear()
    try:
        assert cached_inventory("rrfs", "2026-12-03T03:00:00+00:00", 0, "sfc") == ()
    finally:
        cached_inventory.cache_clear()



def test_training_export_conflicts_are_removed_per_case():
    import pandas as pd

    frame = pd.DataFrame({
        "case_id": ["case-a", "case-a", "case-b", "case-b"],
        "tornado_event": [1, 0, 1, None],
    })
    cleaned, conflicts = drop_conflicting_case_labels(frame, "tornado_event")
    assert conflicts == {"case-a"}
    assert set(cleaned["case_id"]) == {"case-b"}



def test_sounding_hypercubes_merge_all_pressure_levels():
    import numpy as np
    import xarray as xr

    first = xr.Dataset(
        {"t": (("isobaricInPa", "latitude", "longitude"), np.array([[[290.0]], [[285.0]]]))},
        coords={"isobaricInPa": [100000, 85000], "latitude": [40.0], "longitude": [-85.0]},
    )
    second = xr.Dataset(
        {"t": (("isobaricInPa", "latitude", "longitude"), np.array([[[275.0]], [[260.0]]]))},
        coords={"isobaricInPa": [70000, 50000], "latitude": [40.0], "longitude": [-85.0]},
    )
    merged = merge_pressure_hypercubes([first, second])
    assert merged.sizes["isobaricInPa"] == 4
    assert set(merged["isobaricInPa"].values.tolist()) == {100000, 85000, 70000, 50000}
