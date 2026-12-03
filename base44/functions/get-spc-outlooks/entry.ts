const FEATURE_SERVICE =
  "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/SPC_wx_outlks/FeatureServer";

const LAYERS: Record<number, Record<string, number>> = {
  1: { categorical: 1, tornado: 3, hail: 5, wind: 7 },
  2: { categorical: 9, tornado: 11, hail: 13, wind: 15 },
  3: { categorical: 17, severe: 19 },
  4: { severe: 21 },
  5: { severe: 22 },
  6: { severe: 23 },
  7: { severe: 24 },
  8: { severe: 25 },
};

Deno.serve(async (req: Request) => {
  if (req.method !== "GET") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }

  const params = new URL(req.url).searchParams;
  const day = Number(params.get("day") ?? "1");
  const hazard = (params.get("hazard") ?? "categorical").toLowerCase();

  if (!Number.isInteger(day) || !LAYERS[day]) {
    return Response.json({ error: "SPC outlook day must be 1 through 8." }, { status: 400 });
  }

  const layer = LAYERS[day][hazard];
  if (layer === undefined) {
    return Response.json({
      error: "Unsupported SPC hazard for this day.",
      supportedHazards: Object.keys(LAYERS[day]),
    }, { status: 400 });
  }

  const target = new URL(FEATURE_SERVICE + "/" + layer + "/query");
  target.searchParams.set("where", "1=1");
  target.searchParams.set("outFields", "*");
  target.searchParams.set("returnGeometry", "true");
  target.searchParams.set("outSR", "4326");
  target.searchParams.set("f", "geojson");

  try {
    const upstream = await fetch(target, {
      headers: { "Accept": "application/geo+json, application/json" },
      signal: AbortSignal.timeout(60000),
    });
    if (!upstream.ok) {
      return Response.json({
        error: "Official SPC outlook service returned an error.",
        upstreamStatus: upstream.status,
      }, { status: 502 });
    }

    const body = await upstream.text();
    return new Response(body, {
      status: 200,
      headers: {
        "Content-Type": "application/geo+json",
        "Cache-Control": "public, max-age=900, s-maxage=900",
        "X-SkyCommand-Source": "NOAA-SPC",
        "X-SkyCommand-Outlook-Day": String(day),
        "X-SkyCommand-Outlook-Hazard": hazard,
      },
    });
  } catch {
    return Response.json({ error: "Could not reach the official SPC outlook service." }, { status: 502 });
  }
});
