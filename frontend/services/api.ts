import type {
  BatchDetectResponse,
  CompareDetectorsResponse,
  DetectResponse,
  DetectorName,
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
  maxPlates = 8,
  detector: DetectorName = "yolo_plate"
): Promise<DetectResponse> {
  const ready = await prepareUploadFile(file);
  const form = new FormData();
  form.append("file", ready);
  const res = await fetch(
    `${resolveApiBaseUrl()}/api/detect?detector=${encodeURIComponent(detector)}&max_plates=${maxPlates}`,
    {
      method: "POST",
      body: form,
    }
  );
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function compareDetectors(
  file: File,
  maxPlates = 8
): Promise<CompareDetectorsResponse> {
  const ready = await prepareUploadFile(file);
  const form = new FormData();
  form.append("file", ready);
  const res = await fetch(
    `${resolveApiBaseUrl()}/api/detect/compare?max_plates=${maxPlates}`,
    {
      method: "POST",
      body: form,
    }
  );
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function detectBatchPlates(
  files: File[],
  detector: DetectorName = "yolo_plate"
): Promise<BatchDetectResponse> {
  const prepared = await Promise.all(files.map((f) => prepareUploadFile(f)));
  const MAX_CHUNK_BYTES = 3.2 * 1024 * 1024;

  const chunks: File[][] = [];
  let current: File[] = [];
  let currentBytes = 0;

  for (const f of prepared) {
    if (current.length > 0 && currentBytes + f.size > MAX_CHUNK_BYTES) {
      chunks.push(current);
      current = [];
      currentBytes = 0;
    }
    current.push(f);
    currentBytes += f.size;
  }
  if (current.length > 0) chunks.push(current);

  const aggregated: BatchDetectResponse = {
    total_files: 0,
    processed_files: 0,
    failed_files: 0,
    total_plates_detected: 0,
    total_processing_time_ms: 0,
    items: [],
  };

  for (const chunk of chunks) {
    const form = new FormData();
    for (const file of chunk) {
      form.append("files", file);
    }
    const res = await fetch(
      `${resolveApiBaseUrl()}/api/detect/batch?detector=${encodeURIComponent(detector)}`,
      {
        method: "POST",
        body: form,
      }
    );
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    const part: BatchDetectResponse = await res.json();
    aggregated.total_files += part.total_files;
    aggregated.processed_files += part.processed_files;
    aggregated.failed_files += part.failed_files;
    aggregated.total_plates_detected += part.total_plates_detected;
    aggregated.total_processing_time_ms += part.total_processing_time_ms;
    aggregated.items.push(...part.items);
  }

  aggregated.total_processing_time_ms =
    Math.round(aggregated.total_processing_time_ms * 100) / 100;
  return aggregated;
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
