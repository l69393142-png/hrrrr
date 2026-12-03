// Minimal Base44 backend function example.
// Store HRRR_BRIDGE_URL and SKYCOMMAND_API_TOKEN as Base44 backend secrets.
// The Render bridge expects X-API-Key (not Authorization: Bearer).

Deno.serve(async (_req) => {
  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");

  if (!bridge || !token) {
    return Response.json(
      { error: "Missing HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN secret" },
      { status: 500 }
    );
  }

  try {
    const response = await fetch(`${bridge.replace(/\/$/, "")}/health`, {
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
      { error: "Could not reach HRRR bridge" },
      { status: 502 }
    );
  }
});
