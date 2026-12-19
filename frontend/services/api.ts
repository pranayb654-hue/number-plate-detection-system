import type {
  BatchDetectResponse,
  DetectResponse,
  DirectOCRResponse,
  EvaluationReport,
  HealthStatus,
  PreprocessWorkspaceResponse,
  SessionStats,
} from "@/lib/types";

function resolveApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL;
  if (configured !== undefined && configured.trim() !== "") {
    return configured.trim().replace(/\/$/, "");
  }
  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    if (host !== "localhost" && host !== "127.0.0.1") {
      // Production same-origin fallback (e.g., Vercel Services rewrites /api/* -> backend)
      return "";
    }
  }
  return "http://127.0.0.1:8000";
}

export const API_BASE_URL = resolveApiBaseUrl();

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    if (typeof data?.message === "string") return data.message;
  } catch {
    // Ignore non-JSON error body
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${resolveApiBaseUrl()}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchSessionStats(): Promise<SessionStats> {
  const res = await fetch(`${resolveApiBaseUrl()}/api/session/stats`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function resetSessionStats(): Promise<SessionStats> {
  const res = await fetch(`${resolveApiBaseUrl()}/api/session/reset`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchEvaluationReport(): Promise<EvaluationReport> {
  const res = await fetch(`${resolveApiBaseUrl()}/api/evaluation/report`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function detectPlate(
  file: File,
  maxPlates = 5
): Promise<DetectResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(
    `${resolveApiBaseUrl()}/api/detect?detector=opencv_contour&max_plates=${maxPlates}`,
    {
      method: "POST",
      body: form,
    }
  );
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function detectBatchPlates(
  files: File[]
): Promise<BatchDetectResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  const res = await fetch(
    `${resolveApiBaseUrl()}/api/detect/batch?detector=opencv_contour`,
    {
      method: "POST",
      body: form,
    }
  );
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function preprocessWorkspaceImage(
  file: File
): Promise<PreprocessWorkspaceResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${resolveApiBaseUrl()}/api/preprocess`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function runDirectPlateOCR(
  file: File
): Promise<DirectOCRResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${resolveApiBaseUrl()}/api/ocr`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}
