from datetime import timezone

from app import ncei_local_time_to_utc, ncei_timezone_offset


def test_ncei_standard_timezone_offsets():
    assert ncei_timezone_offset("CST-6") == -6
    assert ncei_timezone_offset("EDT-5") == -5
    assert ncei_timezone_offset("AKST-9") == -9
    assert ncei_timezone_offset("unknown") is None


def test_ncei_local_standard_time_converts_to_utc():
    converted = ncei_local_time_to_utc("06/01/2026 12:00:00 PM", "CDT-5")
    assert converted is not None
    assert converted.tzinfo == timezone.utc
    assert converted.isoformat() == "2026-06-01T17:00:00+00:00"


def test_ncei_invalid_time_or_timezone_is_skipped():
    assert ncei_local_time_to_utc("not a date", "CST-6") is None
    assert ncei_local_time_to_utc("06/01/2026 12:00:00 PM", "unknown") is None
