import sys
from pathlib import Path
from collections import Counter
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import load_ncei_storm_events


def main():
    events, source_url = load_ncei_storm_events(2025)
    if not events:
        raise SystemExit("NCEI 2025 Storm Events file returned no tornado/hail/wind reports.")
    counts = Counter(event["event_type"] for event in events)
    required = {"tornado", "hail", "wind"}
    if not required.issubset(counts):
        raise SystemExit(f"NCEI event categories missing: {sorted(required - set(counts))}")
    for event in events[:50]:
        if event["quality_status"] != "reviewed":
            raise SystemExit("NCEI report was not marked reviewed.")
        if not event["begin_time"].endswith("Z"):
            raise SystemExit("NCEI event time was not normalized to UTC.")
        datetime.fromisoformat(event["begin_time"].replace("Z", "+00:00"))
        if not (-90 <= event["latitude"] <= 90 and -180 <= event["longitude"] <= 180):
            raise SystemExit("NCEI report contains invalid coordinates.")
    print({
        "source_url": source_url,
        "total_reviewed_reports": len(events),
        "event_counts": dict(counts),
        "sample_time_utc": events[0]["begin_time"],
        "note": "Reviewed positive reports only; no-event labels are not inferred.",
    })


if __name__ == "__main__":
    main()
