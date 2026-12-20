"use client";

import React from "react";
import {
  AlertTriangle,
  Cpu,
  Database,
  Eye,
  FileText,
  Layers,
  ShieldCheck,
} from "lucide-react";

export function AboutView() {
  return (
    <div className="space-y-6">
      <div className="surface-card rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2 text-emerald-400 text-xs font-bold uppercase tracking-wider">
          <FileText className="w-4 h-4" />
          Academic & Engineering Documentation
        </div>
        <h2 className="text-2xl font-bold tracking-tight">
          BharatANPR — Automated Number Plate Detection & Recognition System
        </h2>
        <p className="text-sm text-muted leading-relaxed">
          An end-to-end computer vision and optical character recognition
          system designed primarily for Indian vehicle registration plates
          (HSRP private white, commercial yellow, EV green, two-line two-wheeler
          plates, and Bharat BH-series), combining a fine-tuned YOLO11n plate
          detector (optimized via ONNX Runtime CPUExecutionProvider) with
          classical OpenCV contour comparison, 7-variant adaptive image
          preprocessing, and Tesseract 5 LSTM OCR.
        </p>
      </div>

      {/* Problem & Methodology */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="surface-card rounded-2xl p-5 space-y-3">
          <div className="flex items-center gap-2 font-semibold">
            <Eye className="w-4 h-4 text-sky-400" />
            Computer Vision Methodology
          </div>
          <ol className="space-y-2 text-xs text-muted list-decimal list-inside leading-relaxed">
            <li>
              <strong className="text-[var(--text-primary)]">EXIF & Quality Diagnostics:</strong>{" "}
              Applies EXIF orientation transposition, aspect-ratio resize, and
              computes brightness, contrast std, and Laplacian focus variance.
            </li>
            <li>
              <strong className="text-[var(--text-primary)]">Adaptive Preprocessing:</strong>{" "}
              Conditionally applies CLAHE contrast boosting in dark/low-contrast
              scenes and bilateral/Gaussian denoising.
            </li>
            <li>
              <strong className="text-[var(--text-primary)]">Primary Fine-Tuned YOLO11n (512px ONNX):</strong>{" "}
              Single-class plate detector fine-tuned on curated real vehicle &amp;
              multi-plate images (`keremberke`), running horizontal seam-guarded
              tiling on wide traffic scenes plus taillight/bodywork filtering.
            </li>
            <li>
              <strong className="text-[var(--text-primary)]">OpenCV Contour Baseline (Comparison):</strong>{" "}
              Retains Blackhat/Tophat + Sobel-X + Auto-Canny + `approxPolyDP`
              contour localization for side-by-side educational comparison.
            </li>
            <li>
              <strong className="text-[var(--text-primary)]">Controlled Crop &amp; Safe Rectification:</strong>{" "}
              Preserves unclipped full-resolution plate crops with controlled
              padding and gentle non-stretched 4-point perspective warp.
            </li>
          </ol>
        </div>

        <div className="surface-card rounded-2xl p-5 space-y-3">
          <div className="flex items-center gap-2 font-semibold">
            <Cpu className="w-4 h-4 text-emerald-400" />
            Tesseract LSTM OCR & Indian Pattern Validation
          </div>
          <ul className="space-y-2 text-xs text-muted leading-relaxed">
            <li>
              • <strong className="text-[var(--text-primary)]">7+ Variant OCR &amp; Consensus Ranking:</strong>{" "}
              Evaluates original grayscale, CLAHE enhanced, bilateral filtered,
              Otsu/adaptive thresholds, lightly sharpened, morphologically cleaned,
              and frame-cleaned images across `--oem 1` PSM 7, 8, 13 (plus 6/11
              and two-line row stitching).
            </li>
            <li>
              • <strong className="text-[var(--text-primary)]">Uncertainty Transparency:</strong>{" "}
              Flags confusable pairs (`O/0`, `I/1`, `S/5`, `B/8`, `Z/2`) at
              expected letter/digit positions without silently altering raw
              OCR text.
            </li>
            <li>
              • <strong className="text-[var(--text-primary)]">Supported Indian Patterns:</strong>{" "}
              Standard State/UT (`SS DD LL DDDD`), Bharat Series (`YY BH DDDD LL`),
              Legacy State (`SS DD DDDD`), and Diplomatic plates.
            </li>
            <li>
              • <strong className="text-[var(--text-primary)]">Privacy by Design:</strong>{" "}
              Images remain strictly in memory (`STORE_UPLOADS=false`), plate
              strings are never logged (`LOG_PLATE_TEXT=false`), and no RTO/owner
              databases are queried.
            </li>
          </ul>
        </div>
      </div>

      {/* Dataset Info & Tech Stack */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="surface-card rounded-2xl p-5 space-y-3">
          <div className="flex items-center gap-2 font-semibold">
            <Database className="w-4 h-4 text-sky-400" />
            Datasets & Licensing
          </div>
          <div className="space-y-2.5 text-xs text-muted">
            <div className="elevated-card rounded-xl p-3">
              <div className="font-semibold text-[var(--text-primary)]">
                0. Training Corpus (`keremberke/license-plate-object-detection`)
              </div>
              <p className="mt-1">
                8,823 CC BY 4.0 multi-vehicle/bike COCO-annotated images across train/valid/test
                (`thundarstrom/indian-license-plate-detection` was audited first and confirmed empty: 0 image/label files uploaded).
                882 real test images remained strictly held out.
              </p>
            </div>
            <div className="elevated-card rounded-xl p-3">
              <div className="font-semibold text-[var(--text-primary)]">
                1. DataCluster Labs Indian Number Plates Dataset (Sample)
              </div>
              <p className="mt-1">
                47 real-world HD Indian vehicle images (52 annotated Pascal VOC
                bounding boxes; 25 with text ground truth). License: CC BY-NC-ND
                4.0 (academic/non-commercial evaluation).
              </p>
            </div>
            <div className="elevated-card rounded-xl p-3">
              <div className="font-semibold text-[var(--text-primary)]">
                2. Indian Number Plate OCR Dataset (zenitsu09/indian-number-plate)
              </div>
              <p className="mt-1">
                1,709 cropped Indian license plate examples with ground-truth
                registration strings on Hugging Face (deduplicated to 200 unique
                plates for OCR benchmarking).
              </p>
            </div>
            <div className="elevated-card rounded-xl p-3">
              <div className="font-semibold text-[var(--text-primary)]">
                3. Controlled Synthetic Test Fixtures (14 Scenes)
              </div>
              <p className="mt-1">
                14 deterministic fixtures covering white HSRP, yellow commercial,
                EV green, BH series, 8°/14° angled plates, low-light, distant,
                blurred, crowded 3-car traffic, two-line, and no-plate taillight controls.
              </p>
            </div>
          </div>
        </div>

        <div className="surface-card rounded-2xl p-5 space-y-3">
          <div className="flex items-center gap-2 font-semibold">
            <Layers className="w-4 h-4 text-emerald-400" />
            Limitations & Future Improvements
          </div>
          <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-3 text-xs text-amber-200/90 space-y-1.5">
            <div className="flex items-center gap-1.5 font-semibold text-amber-400">
              <AlertTriangle className="w-3.5 h-3.5" />
              Known Limitations of Contour-Based Detection
            </div>
            <p>
              • Classical OpenCV contour & Sobel heuristics can produce false
              positives on dense vehicle radiator grilles, shop signage, or
              bumper stickers with similar aspect ratios.
            </p>
            <p>
              • Extreme motion blur, heavy mud occlusion, steep oblique camera
              angles (&gt;35°), or stylized non-HSRP decorative fonts reduce both
              contour recall and Tesseract accuracy.
            </p>
          </div>
          <div className="elevated-card rounded-xl p-3 text-xs text-muted space-y-1">
            <div className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
              Future Roadmap (Modular Architecture Ready)
            </div>
            <p>
              • Plug in an optional quantized YOLOv8n/ONNX detector via{" "}
              <code className="font-mono">BasePlateDetector</code> for cluttered
              multi-vehicle street scenes.
            </p>
            <p>
              • Add fine-tuned CRNN/PARSeq recognizer alongside Tesseract for
              two-line and regional font plates.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
