// Example Base44 backend function: functions/getHrrrStatus.js
// Store HRRR_BRIDGE_URL and SKYCOMMAND_API_TOKEN as Base44 secrets.
// Do not put tokens in browser/frontend code.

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
    const response = await fetch(`${bridge.replace(/\\/$/, "")}/health`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    const payload = await response.json();
    return Response.json(payload, { status: response.status });
  } catch (error) {
    return Response.json(
      { error: "Could not reach HRRR bridge", detail: String(error) },
      { status: 502 }
    );
  }
});
