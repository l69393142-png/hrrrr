const MODELS = new Set(["hrrr", "rap", "rrfs", "refs", "gfs", "ifs"]);

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }

  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing server secrets HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN." }, { status: 500 });
  }

  let body: Record<string, unknown>;
  try { body = await req.json(); }
  catch { return Response.json({ error: "Request body must be valid JSON." }, { status: 400 }); }

  const model = String(body.model ?? "").toLowerCase();
  const cycle = String(body.cycle ?? "");
  const hour = Number(body.hour);
  const latitude = Number(body.latitude);
  const longitude = Number(body.longitude);

  if (!MODELS.has(model)) {
    return Response.json({ error: "Model must be hrrr, rap, rrfs, refs, gfs, or ifs." }, { status: 400 });
  }
  if (!cycle || Number.isNaN(Date.parse(cycle))) {
    return Response.json({ error: "A valid ISO cycle timestamp is required." }, { status: 400 });
  }
  if (!Number.isInteger(hour) || hour < 0 || hour > 384) {
    return Response.json({ error: "Forecast hour must be an integer from 0 to 384." }, { status: 400 });
  }
  if (!Number.isFinite(latitude) || latitude < -90 || latitude > 90 ||
      !Number.isFinite(longitude) || longitude < -180 || longitude > 180) {
    return Response.json({ error: "Latitude or longitude is outside valid bounds." }, { status: 400 });
  }

  try {
    const upstream = await fetch(bridge.replace(/\/$/, "") + "/sounding", {
      method: "POST",
      headers: {
        "X-API-Key": token,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ model, cycle, hour, latitude, longitude }),
      signal: AbortSignal.timeout(180000)
    });
    return new Response(await upstream.text(), {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") || "application/json",
        "Cache-Control": "no-store"
      }
    });
  } catch {
    return Response.json({ error: "Sounding request failed upstream." }, { status: 502 });
  }
});
