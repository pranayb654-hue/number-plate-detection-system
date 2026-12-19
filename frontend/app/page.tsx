"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  FolderKanban,
  Layers,
  ScanLine,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { AppShell, type NavTab } from "@/components/AppShell";
import { DetectionStudio } from "@/components/DetectionStudio";
import { ProcessingWorkspace } from "@/components/ProcessingWorkspace";
import { BatchProcessor } from "@/components/BatchProcessor";
import { AnalyticsView } from "@/components/AnalyticsView";
import { AboutView } from "@/components/AboutView";
import {
  fetchEvaluationReport,
  fetchHealth,
  fetchSessionStats,
  resetSessionStats,
} from "@/services/api";
import type {
  DetectResponse,
  EvaluationReport,
  HealthStatus,
  SessionStats,
} from "@/lib/types";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<NavTab>("home");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [stats, setStats] = useState<SessionStats | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [sharedFile, setSharedFile] = useState<File | null>(null);
  const [latestDetectResult, setLatestDetectResult] =
    useState<DetectResponse | null>(null);

  const loadTelemetry = useCallback(async () => {
    try {
      const [h, s, ev] = await Promise.all([
        fetchHealth().catch(() => null),
        fetchSessionStats().catch(() => null),
        fetchEvaluationReport().catch(() => null),
      ]);
      if (h) setHealth(h);
      if (s) setStats(s);
      if (ev) setEvaluation(ev);
    } catch {
      // Handled per-call
    }
  }, []);

  useEffect(() => {
    void loadTelemetry();
  }, [loadTelemetry]);

  const handleResetStats = async () => {
    try {
      const fresh = await resetSessionStats();
      setStats(fresh);
    } catch {
      // Ignore if offline
    }
  };

  const realDetMetrics =
    evaluation?.real_world_vehicle_detection?.detection_metrics;
  const realOcrMetrics = evaluation?.real_world_cropped_ocr?.ocr_metrics;

  return (
    <AppShell
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
    >
      {activeTab === "home" && (
        <div className="space-y-6">
          {/* Hero Section */}
          <div className="surface-card rounded-2xl p-6 sm:p-8 relative overflow-hidden">
            <div className="max-w-3xl space-y-4">
              <div className="inline-flex items-center gap-2 text-xs px-3 py-1 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 font-semibold">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Live OpenCV Contour Localization + Tesseract 5 LSTM OCR
              </div>
              <h2 className="text-2xl sm:text-4xl font-extrabold tracking-tight leading-tight">
                Automated Number Plate Detection & Recognition for Indian Vehicles
              </h2>
              <p className="text-sm sm:text-base text-muted leading-relaxed">
                Upload any vehicle photograph to run multi-cue OpenCV contour
                detection, 4-point perspective correction, adaptive noise
                reduction & thresholding, Tesseract LSTM character extraction,
                and Indian RTO/BH format validation in real time.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-2">
                <button
                  type="button"
                  onClick={() => setActiveTab("detect")}
                  className="inline-flex items-center gap-2 px-6 py-3.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-sm shadow-lg shadow-emerald-950/50 transition"
                >
                  <Upload className="w-4 h-4" />
                  Upload Vehicle Image
                  <ArrowRight className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab("workspace")}
                  className="inline-flex items-center gap-2 px-5 py-3.5 rounded-xl elevated-card hover:border-sky-500/50 font-semibold text-sm transition"
                >
                  <Layers className="w-4 h-4 text-sky-400" />
                  Explore CV Workspace
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab("batch")}
                  className="inline-flex items-center gap-2 px-5 py-3.5 rounded-xl elevated-card hover:border-emerald-500/50 font-semibold text-sm transition"
                >
                  <FolderKanban className="w-4 h-4 text-emerald-400" />
                  Batch Processing
                </button>
              </div>
            </div>
          </div>

          {/* Live Session KPI Row (Strictly Actual Session Data) */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
                Current Session Runtime Metrics
              </h3>
              <span className="text-[11px] text-muted flex items-center gap-1">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                In-memory session · No fabricated analytics
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="surface-card rounded-2xl p-5 space-y-1">
                <div className="text-xs text-muted flex items-center justify-between">
                  <span>Images Processed (Session)</span>
                  <Activity className="w-4 h-4 text-sky-400" />
                </div>
                <div className="text-3xl font-mono font-bold">
                  {stats?.images_processed ?? 0}
                </div>
                <div className="text-[11px] text-muted">
                  Zero permanent image retention
                </div>
              </div>

              <div className="surface-card rounded-2xl p-5 space-y-1">
                <div className="text-xs text-muted flex items-center justify-between">
                  <span>Plates Detected</span>
                  <ScanLine className="w-4 h-4 text-emerald-400" />
                </div>
                <div className="text-3xl font-mono font-bold text-emerald-400">
                  {stats?.plates_detected ?? 0}
                </div>
                <div className="text-[11px] text-muted">
                  OpenCV multi-cue localization
                </div>
              </div>

              <div className="surface-card rounded-2xl p-5 space-y-1">
                <div className="text-xs text-muted flex items-center justify-between">
                  <span>Successful OCR Extractions</span>
                  <Cpu className="w-4 h-4 text-sky-400" />
                </div>
                <div className="text-3xl font-mono font-bold">
                  {stats?.successful_ocr_extractions ?? 0}
                </div>
                <div className="text-[11px] text-muted">
                  {stats?.uncertain_ocr_extractions ?? 0} uncertain ·{" "}
                  {stats?.ocr_failure_count ?? 0} failed
                </div>
              </div>

              <div className="surface-card rounded-2xl p-5 space-y-1">
                <div className="text-xs text-muted flex items-center justify-between">
                  <span>Average Processing Time</span>
                  <BarChart3 className="w-4 h-4 text-amber-400" />
                </div>
                <div className="text-3xl font-mono font-bold">
                  {(stats?.average_processing_time_ms ?? 0).toFixed(0)}
                  <span className="text-sm font-normal text-muted ml-1">ms</span>
                </div>
                <div className="text-[11px] text-muted">
                  Preprocess + Contour + Tesseract
                </div>
              </div>
            </div>
          </div>

          {/* Defined Evaluation Set Benchmark Card (Only when Ground Truth Exists) */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 surface-card rounded-2xl p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="font-bold text-base flex items-center gap-2">
                  <Database className="w-4 h-4 text-sky-400" />
                  Ground-Truth Benchmark Summary
                </h3>
                <button
                  type="button"
                  onClick={() => setActiveTab("analytics")}
                  className="text-xs text-sky-400 hover:underline font-medium"
                >
                  View Full Report →
                </button>
              </div>

              {evaluation?.available && realDetMetrics ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                  <div className="elevated-card rounded-xl p-4 space-y-1.5">
                    <div className="text-emerald-400 font-semibold uppercase text-[11px]">
                      Real-World HD Vehicle Detection
                    </div>
                    <p className="text-muted">
                      DataCluster Labs Sample (47 mobile photos, 52 VOC boxes)
                    </p>
                    <div className="text-2xl font-mono font-bold pt-1">
                      {(realDetMetrics.detection_success_rate * 100).toFixed(1)}%
                    </div>
                    <div className="text-muted">
                      Detection success rate (IoU ≥ 0.5) · Mean IoU{" "}
                      <span className="font-mono text-[var(--text-primary)]">
                        {realDetMetrics.mean_iou.toFixed(3)}
                      </span>
                    </div>
                  </div>

                  <div className="elevated-card rounded-xl p-4 space-y-1.5">
                    <div className="text-sky-400 font-semibold uppercase text-[11px]">
                      Real-World Indian Plate OCR
                    </div>
                    <p className="text-muted">
                      zenitsu09/indian-number-plate (
                      {realOcrMetrics?.evaluated_samples ?? 0} unique crops)
                    </p>
                    <div className="text-2xl font-mono font-bold pt-1">
                      {((realOcrMetrics?.character_accuracy ?? 0) * 100).toFixed(1)}%
                    </div>
                    <div className="text-muted">
                      Character accuracy · Exact match{" "}
                      <span className="font-mono text-[var(--text-primary)]">
                        {((realOcrMetrics?.exact_match_accuracy ?? 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                </div>
              ) : (
                <p className="text-sm text-muted">
                  Evaluation report loading or not yet generated from ground-truth
                  datasets.
                </p>
              )}
            </div>

            {/* Pipeline Flow Card */}
            <div className="lg:col-span-5 surface-card rounded-2xl p-6 space-y-3">
              <h3 className="font-bold text-base">
                End-to-End Computer Vision Pipeline
              </h3>
              <ol className="space-y-2 text-xs text-muted">
                {[
                  "1. Safe Decoding & EXIF Orientation Correction",
                  "2. Quality Assessment (Brightness, Contrast, Blur)",
                  "3. Multi-Cue OpenCV Localization (Sobel-X + Blackhat + Canny)",
                  "4. Candidate Filtering & 4-Point Perspective Warp",
                  "5. Multi-Variant Tesseract LSTM OCR & Scoring",
                  "6. Indian State / BH Validation & Uncertainty Flagging",
                ].map((step) => (
                  <li
                    key={step}
                    className="elevated-card rounded-lg px-3 py-2 font-medium text-[var(--text-primary)]"
                  >
                    {step}
                  </li>
                ))}
              </ol>
            </div>
          </div>
        </div>
      )}

      {activeTab === "detect" && (
        <DetectionStudio
          onImageShared={(f) => setSharedFile(f)}
          onDetectionCompleted={(res) => {
            setLatestDetectResult(res);
            void loadTelemetry();
          }}
        />
      )}

      {activeTab === "workspace" && (
        <ProcessingWorkspace
          sharedFile={sharedFile}
          latestDetectResult={latestDetectResult}
        />
      )}

      {activeTab === "batch" && (
        <BatchProcessor onBatchCompleted={() => void loadTelemetry()} />
      )}

      {activeTab === "analytics" && (
        <AnalyticsView
          stats={stats}
          evaluation={evaluation}
          onRefreshStats={() => void loadTelemetry()}
          onResetStats={() => void handleResetStats()}
        />
      )}

      {activeTab === "about" && <AboutView />}
    </AppShell>
  );
}
