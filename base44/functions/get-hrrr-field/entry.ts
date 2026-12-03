import { createClientFromRequest } from "npm:@base44/sdk";
import { secrets } from "base44:runtime";

const MODELS = new Set(["hrrr", "rap", "rrfs", "refs"]);
const FIELDS = new Set([
  "sbcape", "sbcin", "mlcape", "mucape", "mucin", "refc", "precip",
  "wind_sfc", "wind_850", "wind_700", "wind_500", "t2m", "td2m",
  "mslp", "t850", "td850", "rh700", "hgt500"
]);

export default async function (req: Request): Promise<Response> {
  const base44 = createClientFromRequest(req);
  const user = await base44.auth.me();
  if (!user) return Response.json({ error: "Sign in required." }, { status: 401 });
  if (req.method !== "GET" && req.method !== "POST") {
    return Response.json({ error: "Method not allowed." }, { status: 405 });
  }

  const bridge = secrets.get("HRRR_BRIDGE_URL");
  const token = secrets.get("SKYCOMMAND_API_TOKEN");
  if (!bridge || !token) {
    return Response.json({ error: "Missing server secrets HRRR_BRIDGE_URL or SKYCOMMAND_API_TOKEN." }, { status: 500 });
  }

  let params: Record<string, unknown> = {};
  if (req.method === "POST") {
    try { params = await req.json(); }
    catch { return Response.json({ error: "Request body must be valid JSON." }, { status: 400 }); }
  }
  const incoming = new URL(req.url);
  const read = (key: string, fallback: string) => {
    const value = params[key] ?? incoming.searchParams.get(key) ?? fallback;
    return String(value);
  };

  const model = read("model", "hrrr").toLowerCase();
  const field = read("field", "");
  const cycle = read("cycle", "");
  const hour = read("hour", "0");
  const stride = read("stride", "5");

  if (!MODELS.has(model)) return Response.json({ error: "Model must be hrrr, rap, rrfs, or refs." }, { status: 400 });
  if (!FIELDS.has(field)) return Response.json({ error: "Unsupported model field.", supportedFields: [...FIELDS] }, { status: 400 });
  if (!cycle || Number.isNaN(Date.parse(cycle))) return Response.json({ error: "A valid ISO cycle timestamp is required." }, { status: 400 });
  if (!/^\d+$/.test(hour) || !/^\d+$/.test(stride) || Number(stride) < 1 || Number(stride) > 30) {
    return Response.json({ error: "Invalid forecast hour or stride." }, { status: 400 });
  }

  let maxHour = model === "rap" ? 21 : model === "hrrr" ? 48 : model === "refs" ? 60 : 84;
  const cycleHour = new Date(cycle).getUTCHours();
  if ((model === "hrrr" || model === "rrfs") && ![0, 6, 12, 18].includes(cycleHour)) {
    maxHour = 18;
  }
  if (Number(hour) > maxHour) {
    return Response.json({ error: model.toUpperCase() + " forecast hour must be 0-" + maxHour + "." }, { status: 400 });
  }

  const target = new URL(bridge.replace(/\/$/, "") + "/field");
  target.searchParams.set("model", model);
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
    return Response.json({ error: "Model field request failed upstream." }, { status: 502 });
  }
}
