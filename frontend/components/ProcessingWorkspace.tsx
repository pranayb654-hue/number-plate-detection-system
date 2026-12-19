"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Layers,
  Loader2,
  SlidersHorizontal,
  Upload,
} from "lucide-react";
import { preprocessWorkspaceImage } from "@/services/api";
import type { DetectResponse, PreprocessWorkspaceResponse } from "@/lib/types";

interface ProcessingWorkspaceProps {
  sharedFile: File | null;
  latestDetectResult: DetectResponse | null;
}

const STAGE_OPTIONS = [
  { key: "original_image", label: "Original (EXIF Corrected)" },
  { key: "grayscale_image", label: "Grayscale Conversion" },
  { key: "noise_reduced_image", label: "Noise Reduction (Bilateral/Gaussian)" },
  { key: "clahe_image", label: "CLAHE Contrast Enhancement" },
  { key: "edge_detected_image", label: "Auto-Canny Edge Detection" },
  { key: "otsu_threshold_image", label: "Otsu Binary Threshold" },
  { key: "adaptive_threshold_image", label: "Adaptive Gaussian Threshold" },
  { key: "morphological_image", label: "Morphological Open / Close" },
] as const;

type StageKey = (typeof STAGE_OPTIONS)[number]["key"];

export function ProcessingWorkspace({
  sharedFile,
  latestDetectResult,
}: ProcessingWorkspaceProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [data, setData] = useState<PreprocessWorkspaceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [leftStage, setLeftStage] = useState<StageKey>("original_image");
  const [rightStage, setRightStage] = useState<StageKey>("edge_detected_image");
  const [splitPct, setSplitPct] = useState<number>(50);

  const runPreprocess = async (file: File) => {
    setLoading(true);
    setError(null);
    try {
      const res = await preprocessWorkspaceImage(file);
      setData(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to preprocess image."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (latestDetectResult) {
      setData({
        filename: latestDetectResult.filename,
        processing_time_ms: latestDetectResult.processing_time_ms,
        contour_count: latestDetectResult.plates.length,
        image_quality: latestDetectResult.image_quality,
        previews: latestDetectResult.preprocessing_previews,
      });
    } else if (sharedFile) {
      void runPreprocess(sharedFile);
    }
  }, [sharedFile, latestDetectResult]);

  const primaryPlate = latestDetectResult?.plates?.[0] ?? null;

  return (
    <div className="space-y-6">
      {/* Header + Upload Bar */}
      <div className="surface-card rounded-2xl p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold tracking-tight">
            Image Processing & CV Pipeline Workspace
          </h2>
          <p className="text-sm text-muted">
            Inspect every OpenCV stage side-by-side and compare Original,
            Grayscale, Denoised, CLAHE, Canny Edges, Otsu/Adaptive Threshold,
            Cropped Plate, and Final OCR Input.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={loading}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-sm font-semibold transition"
          >
            {loading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Upload className="w-4 h-4" />
            )}
            Upload Image to Inspect
          </button>
          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void runPreprocess(f);
            }}
          />
        </div>
      </div>

      {error && (
        <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {!data && !loading && (
        <div className="surface-card rounded-2xl p-12 text-center space-y-3">
          <Layers className="w-10 h-10 text-sky-400 mx-auto" />
          <h3 className="font-semibold text-base">
            No Image Loaded in Workspace
          </h3>
          <p className="text-sm text-muted max-w-md mx-auto">
            Upload an image above or run a detection in the Detection Studio to
            inspect all intermediate OpenCV preprocessing stages and adaptive
            quality metrics.
          </p>
        </div>
      )}

      {data && (
        <>
          {/* Quality Diagnostics & Adaptive Decisions */}
          <div className="surface-card rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <Activity className="w-4 h-4 text-emerald-400" />
                Adaptive Image Quality Telemetry — {data.filename}
              </div>
              <span className="text-xs font-mono text-muted">
                {data.image_quality.width}×{data.image_quality.height}px ·{" "}
                {data.processing_time_ms.toFixed(1)} ms
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="elevated-card rounded-xl p-3">
                <div className="text-muted">Mean Brightness</div>
                <div className="text-lg font-mono font-bold mt-0.5">
                  {data.image_quality.mean_brightness}
                </div>
                <div className="text-[11px] text-sky-400">
                  {data.image_quality.is_dark
                    ? "Low-light scene"
                    : data.image_quality.is_bright
                      ? "High-exposure"
                      : "Balanced"}
                </div>
              </div>
              <div className="elevated-card rounded-xl p-3">
                <div className="text-muted">Contrast StdDev</div>
                <div className="text-lg font-mono font-bold mt-0.5">
                  {data.image_quality.contrast_std}
                </div>
                <div className="text-[11px] text-sky-400">
                  {data.image_quality.is_low_contrast
                    ? "CLAHE Boost Active"
                    : "Healthy Range"}
                </div>
              </div>
              <div className="elevated-card rounded-xl p-3">
                <div className="text-muted">Laplacian Sharpness</div>
                <div className="text-lg font-mono font-bold mt-0.5">
                  {data.image_quality.laplacian_sharpness}
                </div>
                <div className="text-[11px] text-sky-400">
                  {data.image_quality.is_blurry
                    ? "Mild Blur — Light Filter"
                    : "Crisp Edges"}
                </div>
              </div>
              <div className="elevated-card rounded-xl p-3">
                <div className="text-muted">EXIF Orientation</div>
                <div className="text-lg font-mono font-bold mt-0.5">
                  {data.image_quality.exif_transposed ? "Corrected" : "Standard"}
                </div>
                <div className="text-[11px] text-muted">
                  Auto-transposed via EXIF
                </div>
              </div>
            </div>

            <div className="rounded-xl elevated-card p-3 space-y-1">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                Adaptive Pipeline Decisions
              </div>
              {data.image_quality.adaptive_decisions.map((dec, i) => (
                <p key={i} className="text-xs text-slate-300">
                  • {dec}
                </p>
              ))}
            </div>
          </div>

          {/* Interactive Split-Comparison Slider */}
          <div className="surface-card rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <SlidersHorizontal className="w-4 h-4 text-sky-400" />
                Interactive Stage Comparator
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  aria-label="Left comparison stage"
                  value={leftStage}
                  onChange={(e) => setLeftStage(e.target.value as StageKey)}
                  className="px-3 py-1.5 rounded-lg elevated-card border border-[var(--border-subtle)] text-xs"
                >
                  {STAGE_OPTIONS.map((o) => (
                    <option key={o.key} value={o.key}>
                      Left: {o.label}
                    </option>
                  ))}
                </select>
                <span className="text-muted">vs</span>
                <select
                  aria-label="Right comparison stage"
                  value={rightStage}
                  onChange={(e) => setRightStage(e.target.value as StageKey)}
                  className="px-3 py-1.5 rounded-lg elevated-card border border-[var(--border-subtle)] text-xs"
                >
                  {STAGE_OPTIONS.map((o) => (
                    <option key={o.key} value={o.key}>
                      Right: {o.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="relative mx-auto max-w-3xl h-80 sm:h-96 rounded-xl overflow-hidden bg-slate-950 border border-[var(--border-subtle)] select-none">
              <img
                src={data.previews[rightStage]}
                alt="Right stage"
                className="absolute inset-0 w-full h-full object-contain"
              />
              <div
                className="absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              >
                <img
                  src={data.previews[leftStage]}
                  alt="Left stage"
                  className="w-full h-full object-contain"
                />
              </div>
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-emerald-400 shadow-[0_0_8px_rgba(16,185,129,0.9)]"
                style={{ left: `${splitPct}%` }}
              />
            </div>

            <div className="max-w-3xl mx-auto flex items-center gap-3 text-xs">
              <span className="font-mono text-muted w-16">0%</span>
              <input
                type="range"
                aria-label="Comparison split slider"
                min={5}
                max={95}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="w-full accent-emerald-500 cursor-pointer"
              />
              <span className="font-mono text-muted w-16 text-right">
                {splitPct}%
              </span>
            </div>
          </div>

          {/* All 8 Full-Image Stages + Cropped Plate & Final OCR Input */}
          <div className="surface-card rounded-2xl p-5 space-y-4">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-muted">
              Complete Processing Stage Gallery
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {STAGE_OPTIONS.map((stage, idx) => (
                <div
                  key={stage.key}
                  className="elevated-card rounded-xl p-3 space-y-2"
                >
                  <div className="flex items-center justify-between text-xs font-medium">
                    <span className="truncate">
                      {idx + 1}. {stage.label}
                    </span>
                  </div>
                  <div className="h-40 rounded-lg bg-slate-950/80 flex items-center justify-center overflow-hidden">
                    <img
                      src={data.previews[stage.key]}
                      alt={stage.label}
                      className="max-h-full max-w-full object-contain"
                    />
                  </div>
                </div>
              ))}
            </div>

            {primaryPlate && (
              <div className="pt-2 border-t border-[var(--border-subtle)] space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  Localized Plate & Final OCR Input (Plate #1)
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="elevated-card rounded-xl p-3 space-y-2">
                    <div className="text-xs font-medium">
                      9. Perspective-Corrected Cropped Plate
                    </div>
                    <div className="h-28 rounded-lg bg-slate-950 flex items-center justify-center p-2">
                      <img
                        src={primaryPlate.cropped_plate_image}
                        alt="Cropped plate"
                        className="max-h-full max-w-full object-contain"
                      />
                    </div>
                  </div>
                  <div className="elevated-card rounded-xl p-3 space-y-2">
                    <div className="text-xs font-medium">
                      10. Final Preprocessed OCR Input ({primaryPlate.best_variant})
                    </div>
                    <div className="h-28 rounded-lg bg-slate-950 flex items-center justify-center p-2">
                      <img
                        src={primaryPlate.final_ocr_input_image}
                        alt="Final OCR input"
                        className="max-h-full max-w-full object-contain"
                      />
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
