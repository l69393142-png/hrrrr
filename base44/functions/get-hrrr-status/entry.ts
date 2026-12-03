import { createClientFromRequest } from "npm:@base44/sdk";
import { secrets } from "base44:runtime";

export default async function (req: Request): Promise<Response> {
  const base44 = createClientFromRequest(req);
  const user = await base44.auth.me();
  if (!user) return Response.json({ error: "Sign in required." }, { status: 401 });

  const bridge = secrets.get("HRRR_BRIDGE_URL");
  const token = secrets.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing server secrets HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN." }, { status: 500 });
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
    return Response.json({ error: "Could not reach the SkyCommand model engine." }, { status: 502 });
  }
}
