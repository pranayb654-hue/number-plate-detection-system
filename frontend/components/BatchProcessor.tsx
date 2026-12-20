"use client";

import React, { useRef, useState } from "react";
import {
  CheckCircle2,
  Download,
  FileSpreadsheet,
  FolderUp,
  Loader2,
  ShieldCheck,
  Trash2,
  XCircle,
} from "lucide-react";
import { detectBatchPlates } from "@/services/api";
import type { BatchDetectResponse, DetectorName } from "@/lib/types";

interface BatchProcessorProps {
  onBatchCompleted?: (result: BatchDetectResponse) => void;
}

export function BatchProcessor({ onBatchCompleted }: BatchProcessorProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [detector, setDetector] = useState<DetectorName>("yolo_plate");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchDetectResponse | null>(
    null
  );

  const handleFilesSelected = (incoming: FileList | null) => {
    if (!incoming) return;
    const valid: File[] = [];
    for (const f of Array.from(incoming)) {
      const ext = f.name.split(".").pop()?.toLowerCase() || "";
      if (["jpg", "jpeg", "png", "webp"].includes(ext) && f.size <= 10 * 1024 * 1024) {
        valid.push(f);
      }
    }
    if (valid.length === 0) {
      setError("No valid JPG/JPEG/PNG/WEBP images under 10 MB selected.");
      return;
    }
    setFiles((prev) => [...prev, ...valid].slice(0, 20));
    setError(null);
    setBatchResult(null);
  };

  const handleRunBatch = async () => {
    if (files.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await detectBatchPlates(files, detector);
      setBatchResult(res);
      onBatchCompleted?.(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Batch processing request failed."
      );
    } finally {
      setLoading(false);
    }
  };

  const exportCsv = () => {
    if (!batchResult) return;
    const header = [
      "filename",
      "detection_status",
      "status_label",
      "plates_detected",
      "extracted_plate_text",
      "ocr_confidence_pct",
      "detection_confidence_pct",
      "indian_format_match",
      "state_code",
      "processing_time_ms",
      "error_message",
    ];
    const escape = (val: unknown) => {
      const str = String(val ?? "");
      return `"${str.replace(/"/g, '""')}"`;
    };
    const rows = batchResult.items.map((item) =>
      [
        item.filename,
        item.detection_status,
        item.status_label,
        item.num_plates_detected,
        item.primary_plate_text,
        item.ocr_confidence,
        item.detection_confidence,
        item.is_indian_format_match,
        item.state_code ?? "",
        item.processing_time_ms,
        item.error_message ?? "",
      ]
        .map(escape)
        .join(",")
    );
    const csv = [header.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "anpr_batch_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportJson = () => {
    if (!batchResult) return;
    const stripped = {
      ...batchResult,
      items: batchResult.items.map(({ annotated_image: _a, plates, ...rest }) => ({
        ...rest,
        plates: plates.map(
          ({
            cropped_plate_image: _c,
            grayscale_plate_image: _g,
            threshold_plate_image: _t,
            final_ocr_input_image: _f,
            ...pRest
          }) => pRest
        ),
      })),
    };
    const blob = new Blob([JSON.stringify(stripped, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "anpr_batch_results.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="surface-card rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold tracking-tight">
              Batch ANPR Processing
            </h2>
            <p className="text-sm text-muted">
              Queue up to 20 vehicle images for sequential YOLO11n ONNX or OpenCV
              localization and Tesseract 5 LSTM OCR, then export CSV or JSON reports.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Batch detector model"
              value={detector}
              onChange={(e) => setDetector(e.target.value as DetectorName)}
              className="text-xs px-3 py-1.5 rounded-lg elevated-card bg-slate-950/70 border border-[var(--border-subtle)] font-semibold"
            >
              <option value="yolo_plate">YOLO11n ONNX (Default)</option>
              <option value="opencv_contour">OpenCV Contour Baseline</option>
            </select>
            <span className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
              <ShieldCheck className="w-3.5 h-3.5" />
              In-memory only · No permanent image storage
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl elevated-card hover:border-sky-500/60 text-sm font-semibold transition"
          >
            <FolderUp className="w-4 h-4 text-sky-400" />
            Select Multiple Images ({files.length}/20)
          </button>

          <button
            type="button"
            onClick={handleRunBatch}
            disabled={loading || files.length === 0}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-sm font-bold transition"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Processing Batch...
              </>
            ) : (
              "Process All Images"
            )}
          </button>

          {files.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setFiles([]);
                setBatchResult(null);
                setError(null);
                if (inputRef.current) inputRef.current.value = "";
              }}
              className="inline-flex items-center gap-1.5 px-3 py-2.5 rounded-xl elevated-card hover:border-rose-500/50 text-xs font-medium transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear Queue
            </button>
          )}
        </div>

        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".jpg,.jpeg,.png,.webp"
          className="hidden"
          onChange={(e) => handleFilesSelected(e.target.files)}
        />

        {files.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {files.map((f, idx) => (
              <span
                key={`${f.name}-${idx}`}
                className="text-xs px-2.5 py-1 rounded-lg elevated-card font-mono flex items-center gap-2"
              >
                {f.name}
                <button
                  type="button"
                  aria-label={`Remove ${f.name}`}
                  onClick={() =>
                    setFiles((prev) => prev.filter((_, i) => i !== idx))
                  }
                  className="text-muted hover:text-rose-400"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}

        {error && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 p-3 text-sm text-rose-300">
            {error}
          </div>
        )}
      </div>

      {batchResult && (
        <div className="surface-card rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-4 text-sm">
              <span>
                Processed:{" "}
                <strong>
                  {batchResult.processed_files}/{batchResult.total_files}
                </strong>
              </span>
              <span>
                Total Plates:{" "}
                <strong className="text-emerald-400">
                  {batchResult.total_plates_detected}
                </strong>
              </span>
              <span>
                Batch Time:{" "}
                <strong className="font-mono">
                  {batchResult.total_processing_time_ms.toFixed(1)} ms
                </strong>
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl elevated-card hover:border-emerald-500/50 font-semibold transition"
              >
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
                Export CSV
              </button>
              <button
                type="button"
                onClick={exportJson}
                className="inline-flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-semibold transition"
              >
                <Download className="w-3.5 h-3.5" />
                Export JSON
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-muted uppercase">
                  <th className="py-2.5 pr-4">Filename</th>
                  <th className="py-2.5 pr-4">Status</th>
                  <th className="py-2.5 pr-4">Extracted Plate</th>
                  <th className="py-2.5 pr-4">OCR Conf</th>
                  <th className="py-2.5 pr-4">Format</th>
                  <th className="py-2.5 pr-4">Latency</th>
                  <th className="py-2.5">Notes / Errors</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {batchResult.items.map((item, idx) => (
                  <tr key={`${item.filename}-${idx}`}>
                    <td className="py-3 pr-4 font-mono font-medium">
                      {item.filename}
                    </td>
                    <td className="py-3 pr-4">
                      <span
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-medium ${
                          item.detection_status === "detected"
                            ? "bg-emerald-500/15 text-emerald-400"
                            : item.detection_status === "detected_ocr_uncertain"
                              ? "bg-amber-500/15 text-amber-400"
                              : "bg-rose-500/15 text-rose-400"
                        }`}
                      >
                        {item.detection_status === "detected" ? (
                          <CheckCircle2 className="w-3 h-3" />
                        ) : (
                          <XCircle className="w-3 h-3" />
                        )}
                        {item.status_label}
                      </span>
                    </td>
                    <td className="py-3 pr-4 font-mono font-bold text-sm">
                      {item.primary_plate_text || "—"}
                    </td>
                    <td className="py-3 pr-4 font-mono">
                      {item.ocr_confidence > 0
                        ? `${item.ocr_confidence.toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-3 pr-4">
                      {item.is_indian_format_match
                        ? `Indian (${item.state_code || "BH"})`
                        : "Unmatched"}
                    </td>
                    <td className="py-3 pr-4 font-mono">
                      {item.processing_time_ms.toFixed(1)} ms
                    </td>
                    <td className="py-3 text-muted max-w-xs truncate">
                      {item.error_message || "OK"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
