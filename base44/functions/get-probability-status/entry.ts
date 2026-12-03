Deno.serve(async (_req: Request) => {
  const bridge = Deno.env.get("HRRR_BRIDGE_URL") || "https://hrrrr.onrender.com";

  try {
    const upstream = await fetch(bridge.replace(/\/$/, "") + "/probability-status", {
      headers: { "Accept": "application/json" },
      signal: AbortSignal.timeout(30000),
    });
    return new Response(await upstream.text(), {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") || "application/json",
        "Cache-Control": "public, max-age=300, s-maxage=300",
      },
    });
  } catch {
    return Response.json({ error: "Could not reach the probability-model status endpoint." }, { status: 502 });
  }
});
