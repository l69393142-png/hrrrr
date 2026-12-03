import { createClientFromRequest } from "npm:@base44/sdk";
import { secrets } from "base44:runtime";

export default async function (req: Request): Promise<Response> {
  const base44 = createClientFromRequest(req);
  const user = await base44.auth.me();
  if (!user) return Response.json({ error: "Sign in required." }, { status: 401 });
  if (req.method !== "POST") return Response.json({ error: "Method not allowed." }, { status: 405 });

  const bridge = secrets.get("HRRR_BRIDGE_URL");
  const token = secrets.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing server secrets HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN." }, { status: 500 });
  }

  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: "Request body must be valid JSON." }, { status: 400 });
  }

  try {
    const upstream = await fetch(`${bridge.replace(/\/$/, "")}/point-consensus`, {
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
}
