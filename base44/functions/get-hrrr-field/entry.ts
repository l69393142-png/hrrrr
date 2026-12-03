const MODELS = new Set(["hrrr", "rap", "rrfs", "refs", "gfs", "ifs"]);
const FIELDS = new Set([
  "sbcape", "sbcin", "mlcape", "mucape", "mucin", "refc", "precip",
  "wind_sfc", "wind_925", "wind_850", "wind_700", "wind_500", "wind_300", "wind_250",
  "t2m", "td2m", "mslp", "t850", "td850", "rh700", "hgt500",
  "t700", "td700", "rh850", "rh500", "hgt700", "hgt300", "hgt250",
  "srh_0_1", "srh_0_3", "pwat", "gust", "maxuphl_2_5", "maxref_1km",
  "vvel_700", "vvel_500", "freezing_level",
  "refs_prob_cape_gt1000", "refs_prob_cape_gt2000", "refs_prob_cape_gt3000",
  "refs_prob_cin_lt50", "refs_prob_srh03_gt200", "refs_prob_srh03_gt400",
  "refs_prob_uphl_gt75", "refs_prob_uphl_gt150", "refs_prob_refc_gt40",
  "refs_prob_refc_gt50", "refs_prob_wind10_gt20_6", "refs_prob_wind10_gt25_7",
  "refs_prob_wind10_gt30_9", "refs_prob_vwsh06_gt20_6"
]);

Deno.serve(async (req: Request) => {
  if (req.method !== "GET" && req.method !== "POST") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }

  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing server secrets HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN." }, { status: 500 });
  }

  let params: Record<string, unknown> = {};
  if (req.method === "POST") {
    try { params = await req.json(); }
    catch { return Response.json({ error: "Request body must be valid JSON." }, { status: 400 }); }
  }
  const incoming = new URL(req.url);
  const read = (key: string, fallback: string) => {
    const value = params[key] ?? incoming.searchParams.get(key) ?? fallback;
    return String(value);
  };

  const model = read("model", "hrrr").toLowerCase();
  const field = read("field", "");
  const cycle = read("cycle", "");
  const hour = read("hour", "0");
  const stride = read("stride", "5");
  const validTime = read("valid_time", "");

  if (!MODELS.has(model)) return Response.json({ error: "Model must be hrrr, rap, rrfs, refs, gfs, or ifs." }, { status: 400 });
  if (!FIELDS.has(field)) return Response.json({ error: "Unsupported model field.", supportedFields: [...FIELDS] }, { status: 400 });
  if (!/^\d+$/.test(stride) || Number(stride) < 1 || Number(stride) > 30) {
    return Response.json({ error: "Invalid stride." }, { status: 400 });
  }

  let target: URL;
  if (validTime) {
    const parsed = new Date(validTime);
    if (Number.isNaN(parsed.getTime()) || parsed.getUTCMinutes() !== 0 || parsed.getUTCSeconds() !== 0) {
      return Response.json({ error: "valid_time must be an exact ISO UTC hour." }, { status: 400 });
    }
    target = new URL(bridge.replace(/\/$/, "") + "/field-valid-time");
    target.searchParams.set("valid_time", validTime);
  } else {
    if (!cycle || Number.isNaN(Date.parse(cycle))) return Response.json({ error: "A valid ISO cycle timestamp is required." }, { status: 400 });
    if (!/^\d+$/.test(hour)) return Response.json({ error: "Invalid forecast hour." }, { status: 400 });
    let maxHour = model === "gfs" ? 384 : model === "ifs" ? 240 : model === "rap" ? 21 : model === "hrrr" ? 48 : model === "refs" ? 60 : 84;
    const cycleHour = new Date(cycle).getUTCHours();
    if ((model === "hrrr" || model === "rrfs") && ![0, 6, 12, 18].includes(cycleHour)) maxHour = 18;
    if (model === "ifs" && ![0, 12].includes(cycleHour)) return Response.json({ error: "IFS operational runs are available at 00Z and 12Z." }, { status: 400 });
    if (model === "gfs" && ![0, 6, 12, 18].includes(cycleHour)) return Response.json({ error: "GFS cycles are available at 00Z, 06Z, 12Z and 18Z." }, { status: 400 });
    if (Number(hour) > maxHour) {
      return Response.json({ error: model.toUpperCase() + " forecast hour must be 0-" + maxHour + "." }, { status: 400 });
    }
    target = new URL(bridge.replace(/\/$/, "") + "/field");
    target.searchParams.set("cycle", cycle);
    target.searchParams.set("hour", hour);
  }
  target.searchParams.set("model", model);
  target.searchParams.set("field", field);
  target.searchParams.set("stride", stride);

  try {
    const upstream = await fetch(target, {
      headers: { "X-API-Key": token },
      signal: AbortSignal.timeout(120000)
    });
    return new Response(await upstream.text(), {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") || "application/json",
        "Cache-Control": "no-store"
      }
    });
  } catch {
    return Response.json({ error: "Model field request failed upstream." }, { status: 502 });
  }
});
