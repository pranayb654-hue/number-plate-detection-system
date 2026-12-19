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

const VERCEL_SAFE_UPLOAD_BYTES = 3.8 * 1024 * 1024;

async function prepareUploadFile(file: File): Promise<File> {
  if (
    file.size <= VERCEL_SAFE_UPLOAD_BYTES ||
    typeof document === "undefined" ||
    typeof createImageBitmap === "undefined"
  ) {
    return file;
  }

  try {
    const bitmap = await createImageBitmap(file);
    const maxDim = 2048;
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    const targetW = Math.max(1, Math.round(bitmap.width * scale));
    const targetH = Math.max(1, Math.round(bitmap.height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      bitmap.close();
      return file;
    }
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);
    bitmap.close();

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.9)
    );
    if (!blob || blob.size >= file.size) return file;

    const baseName = file.name.replace(/\.[^.]+$/, "");
    return new File([blob], `${baseName}.jpg`, { type: "image/jpeg" });
  } catch {
    return file;
  }
}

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
  const ready = await prepareUploadFile(file);
  const form = new FormData();
  form.append("file", ready);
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
    form.append("files", await prepareUploadFile(file));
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
  const ready = await prepareUploadFile(file);
  const form = new FormData();
  form.append("file", ready);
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
