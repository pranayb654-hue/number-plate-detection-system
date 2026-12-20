"use client";

import React, { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileImage,
  GitCompare,
  Loader2,
  RefreshCw,
  ScanLine,
  Sparkles,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import { compareDetectors, detectPlate } from "@/services/api";
import type {
  CompareDetectorsResponse,
  DetectResponse,
  DetectorName,
} from "@/lib/types";
import { PlateBadge } from "@/components/PlateBadge";

interface DetectionStudioProps {
  onImageShared?: (file: File) => void;
  onDetectionCompleted?: (result: DetectResponse) => void;
}

const SAMPLE_FIXTURES = [
  {
    label: "HSRP White (MH12DE1433)",
    path: "/samples/syn_01_hsrp_white_mh12de1433.jpg",
    filename: "syn_01_hsrp_white_mh12de1433.jpg",
  },
  {
    label: "Commercial Yellow (DL1PA9021)",
    path: "/samples/syn_02_commercial_yellow_dl1pa9021.jpg",
    filename: "syn_02_commercial_yellow_dl1pa9021.jpg",
  },
  {
    label: "BH Series (22BH4512AB)",
    path: "/samples/syn_04_bh_series_22bh4512ab.jpg",
    filename: "syn_04_bh_series_22bh4512ab.jpg",
  },
  {
    label: "Two-Line Bike (AP39BM6412)",
    path: "/samples/syn_07_two_line_bike_ap39bm6412.jpg",
    filename: "syn_07_two_line_bike_ap39bm6412.jpg",
  },
  {
    label: "Multi-Plate Scene",
    path: "/samples/syn_08_multi_plate_scene.jpg",
    filename: "syn_08_multi_plate_scene.jpg",
  },
  {
    label: "Distant Vehicle",
    path: "/samples/syn_10_distant_pb10xy3421.jpg",
    filename: "syn_10_distant_pb10xy3421.jpg",
  },
  {
    label: "Blurred Plate",
    path: "/samples/syn_11_blurred_kl07cd5519.jpg",
    filename: "syn_11_blurred_kl07cd5519.jpg",
  },
  {
    label: "Crowded 3-Vehicle Traffic",
    path: "/samples/syn_12_crowded_traffic_3plates.jpg",
    filename: "syn_12_crowded_traffic_3plates.jpg",
  },
  {
    label: "Angled 14° Plate",
    path: "/samples/syn_13_angled_14deg_rj14uv9012.jpg",
    filename: "syn_13_angled_14deg_rj14uv9012.jpg",
  },
  {
    label: "No-Plate Taillights",
    path: "/samples/syn_14_no_plate_bumper_taillights.jpg",
    filename: "syn_14_no_plate_bumper_taillights.jpg",
  },
];

export function DetectionStudio({
  onImageShared,
  onDetectionCompleted,
}: DetectionStudioProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [detector, setDetector] = useState<DetectorName>("yolo_plate");
  const [loading, setLoading] = useState(false);
  const [compareLoading, setCompareLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [comparison, setComparison] = useState<CompareDetectorsResponse | null>(null);
  const [userCorrections, setUserCorrections] = useState<Record<number, string>>({});

  const acceptFile = (file: File) => {
    const ext = file.name.split(".").pop()?.toLowerCase() || "";
    if (!["jpg", "jpeg", "png", "webp"].includes(ext)) {
      setError("Unsupported file type. Please upload JPG, JPEG, PNG, or WEBP.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setError("File exceeds 10 MB limit.");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setComparison(null);
    setError(null);
    setUserCorrections({});
    onImageShared?.(file);
  };

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setComparison(null);
    setError(null);
    setUserCorrections({});
    if (inputRef.current) inputRef.current.value = "";
  };

  const handleDetect = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const data = await detectPlate(selectedFile, 8, detector);
      setResult(data);
      onDetectionCompleted?.(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Detection request failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleCompareMethods = async () => {
    if (!selectedFile) return;
    setCompareLoading(true);
    setError(null);
    try {
      const data = await compareDetectors(selectedFile, 8);
      setComparison(data);
      if (!result) {
        setResult(data.yolo_result);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Detector comparison failed.");
    } finally {
      setCompareLoading(false);
    }
  };

  const loadSampleFixture = async (samplePath: string, filename: string) => {
    try {
      setError(null);
      const res = await fetch(samplePath);
      const blob = await res.blob();
      const file = new File([blob], filename, { type: "image/jpeg" });
      acceptFile(file);
    } catch {
      setError("Failed to load sample synthetic fixture.");
    }
  };

  const handleDownloadJson = () => {
    if (!result) return;
    const exportPayload = {
      filename: result.filename,
      detection_status: result.detection_status,
      status_label: result.status_label,
      detector_used: result.detector_used,
      num_plates_detected: result.num_plates_detected,
      processing_time_ms: result.processing_time_ms,
      image_quality: result.image_quality,
      plates: result.plates.map((p) => ({
        plate_id: p.plate_id,
        bbox: p.bbox,
        detection_confidence: p.detection_confidence,
        machine_ocr_output: p.normalized_ocr_output,
        user_corrected_output: userCorrections[p.plate_id] ?? null,
        ocr_confidence: p.ocr_confidence,
        indian_format_match: p.validation.is_format_match,
        matched_format: p.validation.matched_format,
        state_code: p.validation.state_code,
        state_name: p.validation.state_name,
      })),
    };
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `anpr_result_${result.filename.replace(/\.[^.]+$/, "")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadAnnotated = () => {
    if (!result?.annotated_image) return;
    const a = document.createElement("a");
    a.href = result.annotated_image;
    a.download = `annotated_${result.filename.replace(/\.[^.]+$/, "")}.jpg`;
    a.click();
  };

  return (
    <div className="space-y-6">
      {/* Upload Card */}
      <div className="surface-card rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold tracking-tight">
              Number Plate Detection Studio
            </h2>
            <p className="text-sm text-muted">
              Upload any vehicle photograph to run Fine-Tuned YOLO11n ONNX plate localization
              (or compare with OpenCV contours), perspective rectification, and Tesseract 5 LSTM OCR.
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-medium text-muted">Detector:</span>
            <button
              type="button"
              onClick={() => setDetector("yolo_plate")}
              className={`text-xs px-3 py-1.5 rounded-lg font-semibold border transition ${
                detector === "yolo_plate"
                  ? "bg-emerald-600/20 text-emerald-300 border-emerald-500/50"
                  : "elevated-card text-muted hover:text-white"
              }`}
            >
              YOLO11n ONNX (Primary)
            </button>
            <button
              type="button"
              onClick={() => setDetector("opencv_contour")}
              className={`text-xs px-3 py-1.5 rounded-lg font-semibold border transition ${
                detector === "opencv_contour"
                  ? "bg-sky-600/20 text-sky-300 border-sky-500/50"
                  : "elevated-card text-muted hover:text-white"
              }`}
            >
              OpenCV Contour (Baseline)
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-[var(--border-subtle)]">
          <span className="text-xs text-muted flex items-center gap-1 mr-1">
            <Sparkles className="w-3.5 h-3.5 text-sky-400" />
            Synthetic Test Fixtures:
          </span>
          {SAMPLE_FIXTURES.map((s) => (
            <button
              key={s.filename}
              type="button"
              onClick={() => loadSampleFixture(s.path, s.filename)}
              className="text-[11px] px-2.5 py-1 rounded-lg elevated-card hover:border-sky-500/50 transition font-medium"
            >
              {s.label}
            </button>
          ))}
        </div>

        {/* Dropzone or Preview */}
        {!selectedFile ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0];
              if (f) acceptFile(f);
            }}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
            }}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-10 text-center transition ${
              dragActive
                ? "border-emerald-400 bg-emerald-500/10"
                : "border-[var(--border-subtle)] hover:border-sky-500/60 bg-slate-950/30"
            }`}
          >
            <div className="mx-auto w-14 h-14 rounded-2xl bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center mb-4">
              <Upload className="w-7 h-7 text-emerald-400" />
            </div>
            <p className="text-base font-semibold">
              Drag & drop a vehicle photo here, or click to browse
            </p>
            <p className="text-xs text-muted mt-1.5">
              Supports JPG, JPEG, PNG, WEBP up to 10 MB · Processed in memory (zero permanent storage)
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
            <div className="lg:col-span-7 rounded-xl overflow-hidden bg-slate-950/70 border border-[var(--border-subtle)] flex items-center justify-center max-h-80">
              {previewUrl && (
                <img
                  src={previewUrl}
                  alt="Uploaded vehicle preview"
                  className="max-h-80 w-auto object-contain"
                />
              )}
            </div>
            <div className="lg:col-span-5 space-y-4">
              <div className="elevated-card rounded-xl p-4 space-y-2 text-sm">
                <div className="flex items-center gap-2 font-semibold">
                  <FileImage className="w-4 h-4 text-sky-400" />
                  <span className="truncate">{selectedFile.name}</span>
                </div>
                <div className="text-xs text-muted space-y-1">
                  <p>Size: {(selectedFile.size / 1024).toFixed(1)} KB</p>
                  <p>Type: {selectedFile.type || "image"}</p>
                  <p>
                    Pipeline:{" "}
                    {detector === "yolo_plate"
                      ? "YOLO11n ONNX → Controlled Crop → Tesseract 5 LSTM"
                      : "OpenCV Contour → Controlled Crop → Tesseract 5 LSTM"}
                  </p>
                </div>
              </div>

              <div className="flex flex-col gap-2.5">
                <button
                  type="button"
                  onClick={handleDetect}
                  disabled={loading || compareLoading}
                  className="w-full inline-flex items-center justify-center gap-2 px-5 py-3.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white font-bold tracking-wide shadow-lg shadow-emerald-950/40 transition"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-5 h-5 animate-spin" />
                      RUNNING {detector === "yolo_plate" ? "YOLO11n" : "OPENCV"} &amp; TESSERACT...
                    </>
                  ) : (
                    <>
                      <ScanLine className="w-5 h-5" />
                      DETECT NUMBER PLATE
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={handleCompareMethods}
                  disabled={loading || compareLoading}
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl elevated-card hover:border-sky-500/60 disabled:opacity-60 text-sky-300 font-semibold text-xs transition"
                >
                  {compareLoading ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      COMPARING YOLO11n VS OPENCV...
                    </>
                  ) : (
                    <>
                      <GitCompare className="w-4 h-4" />
                      COMPARE YOLO11n VS OPENCV CONTOUR
                    </>
                  )}
                </button>

                <div className="grid grid-cols-3 gap-2">
                  <button
                    type="button"
                    onClick={() => inputRef.current?.click()}
                    className="inline-flex items-center justify-center gap-1.5 text-xs px-3 py-2 rounded-lg elevated-card hover:border-sky-500/50 transition font-medium"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Upload Another
                  </button>
                  <button
                    type="button"
                    onClick={handleClear}
                    className="inline-flex items-center justify-center gap-1.5 text-xs px-3 py-2 rounded-lg elevated-card hover:border-amber-500/50 transition font-medium"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Remove Image
                  </button>
                  <button
                    type="button"
                    onClick={handleClear}
                    className="inline-flex items-center justify-center gap-1.5 text-xs px-3 py-2 rounded-lg elevated-card hover:border-rose-500/50 transition font-medium"
                  >
                    <XCircle className="w-3.5 h-3.5" />
                    Clear Image
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) acceptFile(f);
          }}
        />

        {error && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 p-3.5 flex items-center gap-2.5 text-sm text-rose-300">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Detection & OCR Results */}
      {result && (
        <div className="space-y-6">
          {/* Status Summary Banner */}
          <div
            className={`surface-card rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4 border-l-4 ${
              result.detection_status === "detected"
                ? "border-l-emerald-500"
                : result.detection_status === "detected_ocr_uncertain"
                  ? "border-l-amber-500"
                  : "border-l-rose-500"
            }`}
          >
            <div className="flex items-start gap-3">
              {result.detection_status === "detected" ? (
                <CheckCircle2 className="w-6 h-6 text-emerald-400 shrink-0 mt-0.5" />
              ) : result.detection_status === "detected_ocr_uncertain" ? (
                <AlertCircle className="w-6 h-6 text-amber-400 shrink-0 mt-0.5" />
              ) : (
                <XCircle className="w-6 h-6 text-rose-400 shrink-0 mt-0.5" />
              )}
                <div>
                <div className="flex items-center gap-2.5 flex-wrap">
                  <span
                    className={`text-[11px] px-2.5 py-0.5 rounded-full font-bold border ${
                      result.detection_status === "detected"
                        ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/50"
                        : result.detection_status === "detected_ocr_uncertain"
                          ? "bg-amber-500/20 text-amber-300 border-amber-500/50"
                          : "bg-rose-500/20 text-rose-300 border-rose-500/50"
                    }`}
                  >
                    {result.detection_status === "detected"
                      ? "GREEN · Plate detected & OCR reliable"
                      : result.detection_status === "detected_ocr_uncertain"
                        ? "YELLOW · Plate detected, OCR needs manual review"
                        : "RED · No reliable plate detected"}
                  </span>
                  <h3 className="text-lg font-bold">{result.status_label}</h3>
                  <span className="text-xs font-mono px-2 py-0.5 rounded-md elevated-card">
                    {result.num_plates_detected} plate(s) · {result.processing_time_ms.toFixed(1)} ms
                  </span>
                </div>
                <p className="text-xs text-muted mt-1">
                  {result.error_message ||
                    `Resolution ${result.image_quality.width}×${result.image_quality.height}px · ${result.image_quality.adaptive_decisions.join(" ")}`}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 flex-wrap">
              <button
                type="button"
                onClick={handleDownloadAnnotated}
                className="inline-flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl elevated-card hover:border-emerald-500/50 font-semibold transition"
              >
                <Download className="w-3.5 h-3.5" />
                Download Annotated Image
              </button>
              <button
                type="button"
                onClick={handleDownloadJson}
                className="inline-flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-semibold transition"
              >
                <Download className="w-3.5 h-3.5" />
                Download Results JSON
              </button>
            </div>
          </div>

          {/* Original vs Annotated Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="surface-card rounded-2xl p-4 space-y-2.5">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-muted">
                <span>Original Vehicle Image</span>
                <span className="font-mono">
                  {result.image_quality.exif_transposed ? "EXIF Oriented" : "Native"}
                </span>
              </div>
              <div className="rounded-xl bg-slate-950/70 border border-[var(--border-subtle)] overflow-hidden flex items-center justify-center max-h-96">
                <img
                  src={result.original_image}
                  alt="Original vehicle"
                  className="max-h-96 w-auto object-contain"
                />
              </div>
            </div>

            <div className="surface-card rounded-2xl p-4 space-y-2.5">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-muted">
                <span>Annotated Detection Output</span>
                <span className="font-mono text-emerald-400">
                  {result.detector_used}
                </span>
              </div>
              <div className="rounded-xl bg-slate-950/70 border border-[var(--border-subtle)] overflow-hidden flex items-center justify-center max-h-96">
                <img
                  src={result.annotated_image}
                  alt="Annotated detection"
                  className="max-h-96 w-auto object-contain"
                />
              </div>
            </div>
          </div>

          {/* Individual Detected Plates */}
          {result.plates.length > 0 ? (
            <div className="space-y-5">
              {result.plates.map((plate) => (
                <PlateBadge
                  key={plate.plate_id}
                  plate={plate}
                  onCorrectionChange={(pid, val) =>
                    setUserCorrections((prev) => {
                      const next = { ...prev };
                      if (val === null) delete next[pid];
                      else next[pid] = val;
                      return next;
                    })
                  }
                />
              ))}
            </div>
          ) : (
            <div className="surface-card rounded-2xl p-8 text-center space-y-2">
              <XCircle className="w-10 h-10 text-rose-400 mx-auto" />
              <h4 className="font-semibold text-base">
                No Reliable Number Plate Localized
              </h4>
              <p className="text-sm text-muted max-w-xl mx-auto">
                RED Status: No candidate region satisfied the plate detector &amp; validation filters.
                Try comparing YOLO11n vs. OpenCV Contour or inspect edge/threshold maps in the Processing Workspace.
              </p>
            </div>
          )}

          {/* Side-by-Side Live Computer Vision Method Comparison */}
          {comparison && (
            <div className="surface-card rounded-2xl p-5 space-y-4 border border-sky-500/30">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
                <div>
                  <h3 className="font-bold text-base flex items-center gap-2">
                    <GitCompare className="w-4 h-4 text-sky-400" />
                    Computer Vision Detection Comparison (YOLO11n ONNX vs. OpenCV Contour)
                  </h3>
                  <p className="text-xs text-muted">
                    Identical upload evaluated independently across both localization engines.
                  </p>
                </div>
                <span className="text-xs font-mono px-2.5 py-1 rounded-lg elevated-card">
                  YOLO: {comparison.comparison_summary.yolo_plates_detected} ({comparison.comparison_summary.yolo_processing_time_ms.toFixed(0)} ms) · OpenCV: {comparison.comparison_summary.opencv_plates_detected} ({comparison.comparison_summary.opencv_processing_time_ms.toFixed(0)} ms)
                </span>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {[
                  { title: "Fine-Tuned YOLO11n (ONNX CPU)", badge: "Primary Learned Detector", res: comparison.yolo_result, color: "text-emerald-400" },
                  { title: "OpenCV Contour Heuristic", badge: "Classical Baseline", res: comparison.opencv_result, color: "text-amber-400" },
                ].map((side) => (
                  <div key={side.title} className="elevated-card rounded-xl p-4 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className={`text-xs font-bold ${side.color}`}>{side.title}</span>
                      <span className="text-[11px] font-mono text-muted">
                        {side.res.num_plates_detected} dets · {side.res.processing_time_ms.toFixed(1)} ms
                      </span>
                    </div>
                    <div className="rounded-lg bg-slate-950/70 overflow-hidden flex items-center justify-center max-h-64">
                      <img src={side.res.annotated_image} alt={side.title} className="max-h-64 w-auto object-contain" />
                    </div>
                    {side.res.plates.length > 0 ? (
                      <div className="space-y-1.5 text-xs">
                        {side.res.plates.map((p) => (
                          <div key={p.plate_id} className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-slate-950/50 border border-[var(--border-subtle)]">
                            <span className="font-mono">
                              #{p.plate_id} [{p.bbox.join(", ")}] →{" "}
                              <strong className="text-white">{p.normalized_ocr_output || "UNREADABLE"}</strong>
                            </span>
                            <span className="text-muted font-mono">
                              Det {p.detection_confidence.toFixed(0)}% · OCR {p.ocr_confidence.toFixed(0)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="text-xs text-muted">No plates localized by this detector.</p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
