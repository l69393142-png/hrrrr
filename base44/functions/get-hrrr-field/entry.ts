// Base44 function: base44/functions/get-hrrr-field/entry.ts
// Query: field, cycle, hour (optional), stride (optional)
// The Render API token is never returned to the browser.

const FIELDS = new Set([
  "sbcape", "sbcin", "wind_sfc", "wind_850", "wind_500", "refc", "precip"
]);

Deno.serve(async (req) => {
  if (req.method !== "GET") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }
  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing HRRR backend secrets." }, { status: 500 });
  }

  const incoming = new URL(req.url);
  const field = incoming.searchParams.get("field") || "";
  const cycle = incoming.searchParams.get("cycle") || "";
  const hour = incoming.searchParams.get("hour") || "0";
  const stride = incoming.searchParams.get("stride") || "5";

  if (!FIELDS.has(field)) {
    return Response.json({
      available: false, field, supportedFields: [...FIELDS],
      reason: "Field is not implemented in the current HRRR bridge."
    }, { status: 400 });
  }
  if (!cycle || Number.isNaN(Date.parse(cycle))) {
    return Response.json({ error: "A valid ISO cycle timestamp is required." }, { status: 400 });
  }
  if (!/^\\d+$/.test(hour) || Number(hour) > 48 ||
      !/^\\d+$/.test(stride) || Number(stride) < 1 || Number(stride) > 20) {
    return Response.json({ error: "Invalid forecast hour or grid stride." }, { status: 400 });
  }

  const target = new URL(`${bridge.replace(/\/$/, "")}/field`);
  target.searchParams.set("model", "hrrr");
  target.searchParams.set("field", field);
  target.searchParams.set("cycle", cycle);
  target.searchParams.set("hour", hour);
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
    return Response.json({ error: "HRRR field request failed upstream." }, { status: 502 });
  }
});
