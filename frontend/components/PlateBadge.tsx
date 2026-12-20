"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Edit3,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type { DetectedPlate } from "@/lib/types";

interface PlateBadgeProps {
  plate: DetectedPlate;
  onCorrectionChange?: (plateId: number, correctedText: string | null) => void;
}

export function PlateBadge({ plate, onCorrectionChange }: PlateBadgeProps) {
  const machineText = plate.normalized_ocr_output;
  const [isEditing, setIsEditing] = useState(false);
  const [draftText, setDraftText] = useState(machineText);
  const [confirmedText, setConfirmedText] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setDraftText(plate.normalized_ocr_output);
    setConfirmedText(null);
    setIsEditing(false);
  }, [plate.plate_id, plate.normalized_ocr_output]);

  const activeText = confirmedText ?? machineText;
  const isUserCorrected =
    confirmedText !== null && confirmedText !== machineText;

  const uncertainIndices = new Set(
    plate.validation.uncertain_characters.map((u) => u.index)
  );

  const handleCopy = async () => {
    if (!activeText) return;
    try {
      await navigator.clipboard.writeText(activeText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback ignored if blocked in non-HTTPS
    }
  };

  const handleConfirm = () => {
    const cleaned = draftText.toUpperCase().replace(/[^A-Z0-9]/g, "");
    if (!cleaned) return;
    setConfirmedText(cleaned);
    setIsEditing(false);
    onCorrectionChange?.(plate.plate_id, cleaned);
  };

  const handleReset = () => {
    setConfirmedText(null);
    setDraftText(machineText);
    setIsEditing(false);
    onCorrectionChange?.(plate.plate_id, null);
  };

  const downloadImage = (dataUri: string, suffix: string) => {
    if (!dataUri) return;
    const link = document.createElement("a");
    link.href = dataUri;
    link.download = `plate_${plate.plate_id}_${activeText || "detected"}_${suffix}.png`;
    link.click();
  };

  return (
    <div className="surface-card rounded-2xl p-5 space-y-5 shadow-lg">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-4">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center justify-center w-8 h-8 rounded-lg bg-emerald-500/15 text-emerald-400 font-mono text-sm font-bold border border-emerald-500/30">
            #{plate.plate_id}
          </span>
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="font-semibold text-base">
                Detected Plate Region #{plate.plate_id}
              </h3>
              {plate.perspective_corrected && (
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-400 border border-sky-500/30 font-medium">
                  Perspective Rectified
                </span>
              )}
              <span
                className={`text-[11px] px-2.5 py-0.5 rounded-full font-semibold border ${
                  plate.ocr_status === "success"
                    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/50"
                    : plate.ocr_status === "uncertain"
                      ? "bg-amber-500/20 text-amber-300 border-amber-500/50"
                      : "bg-rose-500/20 text-rose-300 border-rose-500/50"
                }`}
              >
                {plate.ocr_status === "success"
                  ? "GREEN · Plate Detected & OCR Reliable"
                  : plate.ocr_status === "uncertain"
                    ? "YELLOW · Plate Detected — OCR Uncertain (Review)"
                    : "RED · OCR Failed (Manual Entry Needed)"}
              </span>
            </div>
            <p className="text-xs text-muted font-mono mt-0.5">
              Method: {plate.detector_method || plate.strategy} · BBox [{plate.bbox.join(", ")}] · AR {plate.aspect_ratio} · Det Conf{" "}
              {plate.detection_confidence.toFixed(1)}%
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => downloadImage(plate.cropped_plate_image, "crop")}
          className="text-xs px-3 py-1.5 rounded-lg elevated-card hover:border-emerald-500/50 transition font-medium"
        >
          Download Crop PNG
        </button>
      </div>

      {/* Prominent Indian HSRP Style Plate Output + Edit / Copy / Reset */}
      <div className="elevated-card rounded-xl p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs uppercase tracking-wider font-semibold text-muted">
              Recognized Registration Number
            </span>
            {isUserCorrected ? (
              <span className="text-[11px] px-2 py-0.5 rounded-md bg-sky-500/15 text-sky-400 border border-sky-500/30 font-medium">
                User-Corrected Output
              </span>
            ) : (
              <span className="text-[11px] px-2 py-0.5 rounded-md bg-slate-500/15 text-slate-300 border border-slate-500/30 font-medium">
                Machine OCR Output
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              onClick={handleCopy}
              disabled={!activeText}
              className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white font-medium transition"
            >
              {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? "Copied" : "Copy Number"}
            </button>
            {!isEditing && (
              <button
                type="button"
                onClick={() => {
                  setDraftText(activeText);
                  setIsEditing(true);
                }}
                className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg surface-card hover:border-sky-500/50 font-medium transition"
              >
                <Edit3 className="w-3.5 h-3.5" />
                Edit Text
              </button>
            )}
            {(isUserCorrected || isEditing) && (
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg surface-card hover:border-amber-500/50 font-medium transition"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            )}
          </div>
        </div>

        {isEditing ? (
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="text"
              aria-label="Edit extracted plate number"
              value={draftText}
              onChange={(e) =>
                setDraftText(e.target.value.toUpperCase().replace(/[^A-Z0-9]/g, ""))
              }
              maxLength={14}
              className="font-mono text-xl font-bold tracking-widest px-4 py-2.5 rounded-xl bg-slate-950/60 border border-sky-500/60 text-white focus:outline-none focus:ring-2 focus:ring-sky-500/40 uppercase w-64"
            />
            <button
              type="button"
              onClick={handleConfirm}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-sm font-semibold transition"
            >
              <CheckCircle2 className="w-4 h-4" />
              Confirm Correction
            </button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-5">
            {/* Indian HSRP Plate Visual Mock */}
            <div className="inline-flex items-stretch rounded-lg overflow-hidden border-2 border-slate-700 bg-white shadow-md">
              <div className="bg-[#1648a8] text-white px-2.5 py-2 flex flex-col items-center justify-center">
                <span className="w-3 h-3 rounded-full border border-blue-200/70 mb-1" />
                <span className="text-[10px] font-bold tracking-wider">IND</span>
              </div>
              <div className="px-4 py-2.5 flex items-center gap-0.5 font-mono text-2xl sm:text-3xl font-extrabold tracking-widest text-slate-900">
                {activeText ? (
                  activeText.split("").map((ch, idx) => {
                    const isUncertain = !isUserCorrected && uncertainIndices.has(idx);
                    return (
                      <span
                        key={`${idx}-${ch}`}
                        title={
                          isUncertain
                            ? "Uncertain character — verify manually"
                            : undefined
                        }
                        className={
                          isUncertain
                            ? "px-0.5 rounded bg-amber-200 text-amber-950 ring-1 ring-amber-500"
                            : undefined
                        }
                      >
                        {ch}
                      </span>
                    );
                  })
                ) : (
                  <span className="text-base font-semibold text-rose-600 tracking-normal">
                    UNREADABLE
                  </span>
                )}
              </div>
            </div>

            {/* Confidence & Engine Info */}
            <div className="space-y-1 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-muted">Machine OCR Raw:</span>
                <code className="font-mono px-1.5 py-0.5 rounded bg-slate-800/70 text-slate-200">
                  {plate.raw_ocr_output || "—"}
                </code>
                {isUserCorrected && (
                  <span className="text-muted">
                    (Normalized: <code className="font-mono">{machineText}</code>)
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3 flex-wrap">
                <span className="text-muted">
                  Det Conf:{" "}
                  <strong className="text-emerald-400">
                    {plate.detection_confidence.toFixed(1)}%
                  </strong>
                </span>
                <span className="text-muted" title="Raw Tesseract LSTM word score — not a calibrated statistical probability">
                  OCR Raw Score:{" "}
                  <strong className="text-[var(--text-primary)]">
                    {plate.ocr_confidence.toFixed(1)}%
                  </strong>{" "}
                  <span className="text-[10px] opacity-75">(uncalibrated)</span>
                </span>
                {plate.best_variant && (
                  <span className="text-muted">
                    Best Variant:{" "}
                    <code className="font-mono text-sky-400">
                      {plate.best_variant} (PSM {plate.best_psm})
                    </code>
                  </span>
                )}
              </div>
              {plate.error_message && (
                <p className="text-[11px] font-medium text-amber-300 pt-0.5">
                  {plate.error_message}
                </p>
              )}
            </div>
          </div>
        )}

        {/* Word / Character Confidence Strip */}
        {plate.char_confidences.length > 0 && (
          <div className="pt-1">
            <div className="text-[11px] text-muted mb-1.5">
              Character Confidence Map ({plate.ocr_engine})
            </div>
            <div className="flex flex-wrap gap-1.5">
              {machineText.split("").map((ch, idx) => {
                const conf = plate.char_confidences[idx] ?? plate.ocr_confidence;
                const low = conf < 70;
                return (
                  <div
                    key={idx}
                    className={`px-2 py-1 rounded-md border text-center font-mono text-xs ${
                      low
                        ? "bg-amber-500/10 border-amber-500/40 text-amber-300"
                        : "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                    }`}
                  >
                    <div className="font-bold">{ch}</div>
                    <div className="text-[10px] opacity-80">{Math.round(conf)}%</div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Original Crop, Processed Crop & All 7 OCR Preprocessing Variants */}
      <div className="space-y-4">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-muted mb-2.5">
            Cropped Plate & Selected OCR Input Stages
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {[
              { label: "1. Original Crop (Unrectified)", src: plate.original_crop_image || plate.cropped_plate_image },
              { label: "2. Processed Plate Crop", src: plate.cropped_plate_image },
              { label: "3. Original Grayscale", src: plate.grayscale_plate_image },
              {
                label: `4. Best OCR Input (${plate.best_variant || "otsu"})`,
                src: plate.final_ocr_input_image,
              },
            ].map((item) => (
              <div key={item.label} className="elevated-card rounded-xl p-2.5 space-y-1.5">
                <div className="text-[11px] font-medium text-muted truncate">
                  {item.label}
                </div>
                <div className="h-20 rounded-lg bg-slate-950/70 flex items-center justify-center overflow-hidden p-1">
                  {item.src ? (
                    <img
                      src={item.src}
                      alt={item.label}
                      className="max-h-full max-w-full object-contain"
                    />
                  ) : (
                    <span className="text-[11px] text-muted">Unavailable</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>

        {plate.ocr_variants_images && Object.keys(plate.ocr_variants_images).length > 0 && (
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-muted mb-2">
              All Generated OCR Preprocessing Variants ({Object.keys(plate.ocr_variants_images).length})
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2.5">
              {Object.entries(plate.ocr_variants_images).map(([vKey, vSrc]) => (
                <div key={vKey} className="elevated-card rounded-xl p-2 space-y-1">
                  <div className="text-[10px] font-mono text-sky-300 truncate">
                    {vKey.replace(/_/g, " ")}
                  </div>
                  <div className="h-16 rounded-lg bg-slate-950/70 flex items-center justify-center overflow-hidden p-1">
                    {vSrc ? (
                      <img src={vSrc} alt={vKey} className="max-h-full max-w-full object-contain" />
                    ) : (
                      <span className="text-[10px] text-muted">—</span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Indian Format Validation & Uncertain Characters */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="elevated-card rounded-xl p-4 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-semibold text-sm">
              {plate.validation.is_format_match ? (
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
              ) : (
                <ShieldAlert className="w-4 h-4 text-amber-400" />
              )}
              Indian Registration Pattern Check
            </div>
            <span
              className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${
                plate.validation.is_format_match
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "bg-amber-500/15 text-amber-400"
              }`}
            >
              {plate.validation.is_format_match ? "Format Matched" : "Review Needed"}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div>
              <span className="text-muted">Layout:</span>{" "}
              <span className="font-medium">
                {plate.validation.matched_format
                  ? plate.validation.matched_format.replace("_", " ").toUpperCase()
                  : "Non-standard / Unmatched"}
              </span>
            </div>
            <div>
              <span className="text-muted">State / UT:</span>{" "}
              <span className="font-medium">
                {plate.validation.state_name
                  ? `${plate.validation.state_code} (${plate.validation.state_name})`
                  : plate.validation.state_code || "—"}
              </span>
            </div>
          </div>

          {plate.validation.uncertain_characters.length > 0 && (
            <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-2.5 space-y-1">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-400">
                <AlertTriangle className="w-3.5 h-3.5" />
                Ambiguous Character Candidates (Manual Verification)
              </div>
              {plate.validation.uncertain_characters.map((u, idx) => (
                <p key={idx} className="text-[11px] text-amber-200/90">
                  • Char #{u.index + 1} (<code className="font-mono">{u.observed}</code> →{" "}
                  <code className="font-mono">{u.suggested_alternatives.join("/")}</code>):{" "}
                  {u.reason}
                </p>
              ))}
              {plate.validation.alternative_candidates.length > 0 && (
                <p className="text-[11px] text-sky-300 pt-1">
                  Suggested review candidate:{" "}
                  <code className="font-mono font-bold">
                    {plate.validation.alternative_candidates.join(", ")}
                  </code>
                </p>
              )}
            </div>
          )}

          {plate.validation.warnings.length > 0 && (
            <ul className="space-y-1 text-[11px] text-muted">
              {plate.validation.warnings.map((w, i) => (
                <li key={i}>• {w}</li>
              ))}
            </ul>
          )}

          <p className="text-[10px] text-muted italic border-t border-[var(--border-subtle)] pt-2">
            {plate.validation.disclaimer}
          </p>
        </div>

        {/* Alternative OCR Candidates & OpenCV Scoring Breakdown */}
        <div className="elevated-card rounded-xl p-4 space-y-3">
          <div className="text-sm font-semibold">
            Tesseract OCR Candidates & Localization Metrics
          </div>
          {plate.ocr_candidates.length > 0 ? (
            <div className="space-y-1.5">
              {plate.ocr_candidates.slice(0, 4).map((cand, i) => (
                <div
                  key={`${cand.variant_name}-${cand.psm}-${i}`}
                  className="flex items-center justify-between text-xs px-2.5 py-1.5 rounded-lg bg-slate-950/50 border border-[var(--border-subtle)]"
                >
                  <div className="flex items-center gap-2">
                    <code className="font-mono font-bold text-slate-100">
                      {cand.normalized_text}
                    </code>
                    <span className="text-[10px] text-muted">
                      {cand.variant_name} · PSM {cand.psm}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    {cand.is_indian_format_match && (
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-400">
                        Format OK
                      </span>
                    )}
                    <span className="font-mono text-muted">
                      {cand.confidence.toFixed(1)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-rose-400">
              {plate.error_message || "No readable OCR candidates produced."}
            </p>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px]">
            {Object.entries(plate.score_breakdown).map(([key, val]) => (
              <div
                key={key}
                className="rounded-lg bg-slate-950/40 px-2 py-1.5 border border-[var(--border-subtle)]"
              >
                <div className="text-muted capitalize truncate">
                  {key.replace(/_/g, " ")}
                </div>
                <div className="font-mono font-semibold text-emerald-400">
                  {(val * 100).toFixed(0)}%
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
