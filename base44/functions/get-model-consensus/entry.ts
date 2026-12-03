Deno.serve(async (req: Request) => {
  if (req.method !== "POST") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }

  const bridge = Deno.env.get("HRRR_BRIDGE_URL");
  const token = Deno.env.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing server secrets HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN." }, { status: 500 });
  }

  let body: unknown;
  try { body = await req.json(); }
  catch { return Response.json({ error: "Request body must be valid JSON." }, { status: 400 }); }

  const endpoint = typeof body === "object" && body !== null && "valid_time" in body
    ? "/forecast-consensus"
    : "/point-consensus";

  try {
    const upstream = await fetch(bridge.replace(/\/$/, "") + endpoint, {
      method: "POST",
      headers: {
        "X-API-Key": token,
        "Content-Type": "application/json"
      },
      body: JSON.stringify(body),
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
    return Response.json({ error: "Model consensus request failed upstream." }, { status: 502 });
  }
});
