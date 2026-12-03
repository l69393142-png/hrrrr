// Base44 backend function: functions/getHrrrStatus.js
// Base44 secrets required:
//   HRRR_BRIDGE_URL = https://hrrrr.onrender.com
//   SKYCOMMAND_API_TOKEN = same private value as Render's SKYCOMMAND_API_TOKEN
// Never put the token in frontend code.

Deno.serve(async () => {
  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");

  if (!bridge || !token) {
    return Response.json(
      { error: "Missing backend secrets: HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN" },
      { status: 500 }
    );
  }

  try {
    const response = await fetch(`${bridge.replace(/\/$/, "")}/health`, {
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
      { error: "Could not reach the HRRR processing service." },
      { status: 502 }
    );
  }
});
