const NWS_ALERTS = "https://api.weather.gov/alerts/active";

Deno.serve(async (req: Request) => {
  if (req.method !== "GET") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }

  const incoming = new URL(req.url);
  const area = (incoming.searchParams.get("area") ?? "").trim().toUpperCase();
  const status = (incoming.searchParams.get("status") ?? "actual").trim().toLowerCase();

  if (area && !/^[A-Z]{2}$/.test(area)) {
    return Response.json({ error: "area must be a two-letter state abbreviation." }, { status: 400 });
  }
  if (status !== "actual") {
    return Response.json({ error: "Only actual NWS alerts are supported." }, { status: 400 });
  }

  const target = new URL(NWS_ALERTS);
  target.searchParams.set("status", "actual");
  target.searchParams.set("message_type", "alert");
  if (area) target.searchParams.set("area", area);

  try {
    const upstream = await fetch(target, {
      headers: {
        "Accept": "application/geo+json",
        "User-Agent": "SkyCommand weather data client",
      },
      signal: AbortSignal.timeout(45000),
    });
    if (!upstream.ok) {
      return Response.json({
        error: "National Weather Service alerts API returned an error.",
        upstreamStatus: upstream.status,
      }, { status: 502 });
    }

    return new Response(await upstream.text(), {
      status: 200,
      headers: {
        "Content-Type": "application/geo+json",
        "Cache-Control": "public, max-age=60, s-maxage=60",
        "X-SkyCommand-Source": "NOAA-NWS",
      },
    });
  } catch {
    return Response.json({ error: "Could not reach the National Weather Service alerts API." }, { status: 502 });
  }
});
