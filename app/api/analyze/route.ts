import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const maxDuration = 60;

export async function POST(request: Request) {
  let payload: { text?: unknown; aspects?: unknown };
  const maxBytes = 48 * 1024;
  const reader = request.body?.getReader();
  if (!reader) return NextResponse.json({ error: "Send a valid JSON request." }, { status: 400 });
  try {
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let size = 0;
    let body = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        void reader.cancel().catch(() => {});
        return NextResponse.json({ error: "Analysis request is too large." }, { status: 413 });
      }
      body += decoder.decode(value, { stream: true });
    }
    const parsed: unknown = JSON.parse(body + decoder.decode());
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Expected object");
    payload = parsed;
  } catch {
    return NextResponse.json({ error: "Send a valid JSON object." }, { status: 400 });
  }

  const text = typeof payload.text === "string" ? payload.text.trim() : "";
  if (!text) {
    return NextResponse.json({ error: "Enter a review before analyzing it." }, { status: 400 });
  }
  if (Array.from(text).length > 4000) {
    return NextResponse.json({ error: "Keep the review under 4,000 characters." }, { status: 400 });
  }

  const rawAspects = payload.aspects;
  const invalidAspects = rawAspects != null && (
    !Array.isArray(rawAspects) || rawAspects.length > 20 ||
    rawAspects.some((item: unknown) => typeof item !== "string" || Array.from(item).length > 120)
  );
  if (invalidAspects) {
    return NextResponse.json({ error: "Enter up to 20 aspect terms of 120 characters each." }, { status: 422 });
  }
  const aspects = Array.isArray(rawAspects) ? rawAspects.map((item: string) => item.trim()).filter(Boolean) : [];

  const backend = process.env.ABSA_API_URL?.trim().replace(/\/$/, "");
  if (!backend) {
    return NextResponse.json(
      {
        error: "The Python inference service is not connected yet. Set ABSA_API_URL to the deployed FastAPI service URL, then restart/redeploy the web app.",
        code: "ABSA_BACKEND_NOT_CONFIGURED",
      },
      { status: 503 },
    );
  }

  try {
    const upstream = await fetch(`${backend}/analyze`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text, aspects: aspects.length ? aspects : null }),
      signal: AbortSignal.timeout(50_000),
      cache: "no-store",
    });
    const result = await upstream.json().catch(() => null);
    if (!result || typeof result !== "object" || Array.isArray(result)) {
      return NextResponse.json({ error: "The inference service returned an unreadable response." }, { status: 502 });
    }
    return NextResponse.json(result, { status: upstream.status, headers: { "Cache-Control": "no-store" } });
  } catch {
    return NextResponse.json(
      { error: "Could not reach the Python inference service. Check ABSA_API_URL and confirm the API is running." },
      { status: 502 },
    );
  }
}
