// Base44 backend function: functions/getHrrrField.js
// Query parameters: ?field=sbcape&cycle=2026-12-02T18:00:00Z&hour=0&stride=5
// Only the currently implemented fields are accepted.
// The Render API token stays on the Base44 server.

const ALLOWED_FIELDS = new Set([
  "sbcape", "sbcin", "wind_sfc", "wind_850", "wind_500", "refc", "precip"
]);

Deno.serve(async (req) => {
  if (req.method !== "GET") {
    return Response.json({ error: "Method not allowed" }, { status: 405 });
  }

  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json(
      { error: "Missing backend secrets: HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN" },
      { status: 500 }
    );
  }

  const incoming = new URL(req.url);
  const field = incoming.searchParams.get("field") || "";
  const cycle = incoming.searchParams.get("cycle") || "";
  const hour = incoming.searchParams.get("hour") || "0";
  const stride = incoming.searchParams.get("stride") || "5";

  if (!ALLOWED_FIELDS.has(field)) {
    return Response.json({
      available: false,
      field,
      supportedFields: [...ALLOWED_FIELDS],
      reason: "This field is not implemented in the current HRRR bridge."
    }, { status: 400 });
  }
  if (!cycle || !/^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}(:\\d{2})?(Z|[+-]\\d{2}:\\d{2})?$/.test(cycle)) {
    return Response.json({ error: "Provide cycle as an ISO timestamp." }, { status: 400 });
  }
  if (!/^\\d+$/.test(hour) || Number(hour) > 48 ||
      !/^\\d+$/.test(stride) || Number(stride) < 1 || Number(stride) > 20) {
    return Response.json({ error: "Invalid hour or stride." }, { status: 400 });
  }

  const target = new URL(`${bridge.replace(/\/$/, "")}/field`);
  target.searchParams.set("model", "hrrr");
  target.searchParams.set("field", field);
  target.searchParams.set("cycle", cycle);
  target.searchParams.set("hour", hour);
  target.searchParams.set("stride", stride);

  try {
    const response = await fetch(target, {
      method: "GET",
      headers: { "X-API-Key": token },
      signal: AbortSignal.timeout(120000)
    });
    const body = await response.text();
    return new Response(body, {
      status: response.status,
      headers: {
        "Content-Type": response.headers.get("content-type") || "application/json",
        "Cache-Control": "no-store"
      }
    });
  } catch {
    return Response.json(
      { error: "Could not retrieve the HRRR field from the processing service." },
      { status: 502 }
    );
  }
});
