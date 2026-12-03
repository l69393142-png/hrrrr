// Base44 function: base44/functions/get-hrrr-status/entry.ts
// Required Base44 backend secrets:
//   HRRR_BRIDGE_URL=https://hrrrr.onrender.com
//   SKYCOMMAND_API_TOKEN=<same private value as Render>
// Keep the Render token server-side.

Deno.serve(async () => {
  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing HRRR backend secrets." }, { status: 500 });
  }

  try {
    const upstream = await fetch(`${bridge.replace(/\/$/, "")}/health`, {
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
    return Response.json({ error: "HRRR service could not be reached." }, { status: 502 });
  }
});
