from datetime import datetime, timedelta, timezone

from herbie import Herbie


def main():
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    latest = now.replace(hour=(now.hour // 6) * 6)
    last_error = None

    for back in range(0, 25, 6):
        cycle = latest - timedelta(hours=back)
        try:
            h = Herbie(
                cycle.replace(tzinfo=None),
                model="refs",
                product="prob",
                domain="conus",
                fxx=1,
            )
            inventory = h.inventory()
            if inventory is None or inventory.empty:
                continue

            print("REFS probability product cycle:", cycle.isoformat())
            print("Inventory columns:", list(inventory.columns))
            columns = [
                column for column in
                ("variable", "level", "forecast_time", "search_this")
                if column in inventory.columns
            ]
            selected = inventory[
                inventory["variable"].astype(str).str.upper().isin(
                    ["CAPE", "CIN", "HLCY", "MXUPHL", "REFC", "WIND", "VWSH"]
                )
            ]
            print(selected[columns].to_string(index=False, max_rows=100))
            return

        except Exception as exc:
            last_error = exc

    raise SystemExit("No REFS probability inventory could be read: " + str(last_error))


if __name__ == "__main__":
    main()
