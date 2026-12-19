"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BarChart3, CheckCircle2, Database, RefreshCw } from "lucide-react";
import type { EvaluationReport, SessionStats } from "@/lib/types";

interface AnalyticsViewProps {
  stats: SessionStats | null;
  evaluation: EvaluationReport | null;
  onRefreshStats: () => void;
  onResetStats: () => void;
}

const OUTCOME_COLORS = ["#10b981", "#f59e0b", "#ef4444", "#64748b"];

export function AnalyticsView({
  stats,
  evaluation,
  onRefreshStats,
  onResetStats,
}: AnalyticsViewProps) {
  const outcomeData = stats
    ? [
        { name: "Detected & OCR OK", value: stats.successful_ocr_extractions },
        { name: "OCR Uncertain", value: stats.uncertain_ocr_extractions },
        { name: "OCR Failed", value: stats.ocr_failure_count },
        { name: "No Plate Detected", value: stats.no_plate_detected_count },
      ].filter((d) => d.value > 0)
    : [];

  const realDet = evaluation?.real_world_vehicle_detection;
  const realOcr = evaluation?.real_world_cropped_ocr;
  const synEval = evaluation?.synthetic_test_fixtures;

  return (
    <div className="space-y-6">
      {/* Live Session Telemetry */}
      <div className="surface-card rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold tracking-tight flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-emerald-400" />
              Live Session Telemetry (Actual Runtime Records)
            </h2>
            <p className="text-xs text-muted mt-0.5">
              Reflects images processed in this active backend session only.
              No accuracy score is computed without ground-truth labels.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRefreshStats}
              className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg elevated-card hover:border-sky-500/50 transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </button>
            <button
              type="button"
              onClick={onResetStats}
              className="text-xs px-3 py-1.5 rounded-lg elevated-card hover:border-rose-500/50 transition"
            >
              Reset Session
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
          {[
            { label: "Images Processed", val: stats?.images_processed ?? 0 },
            { label: "Plates Detected", val: stats?.plates_detected ?? 0 },
            { label: "OCR Succeeded", val: stats?.successful_ocr_extractions ?? 0 },
            {
              label: "OCR Uncertain / Failed",
              val:
                (stats?.uncertain_ocr_extractions ?? 0) +
                (stats?.ocr_failure_count ?? 0),
            },
            {
              label: "Avg Latency",
              val: `${(stats?.average_processing_time_ms ?? 0).toFixed(1)} ms`,
            },
          ].map((kpi) => (
            <div key={kpi.label} className="elevated-card rounded-xl p-4">
              <div className="text-xs text-muted">{kpi.label}</div>
              <div className="text-2xl font-mono font-bold mt-1">{kpi.val}</div>
            </div>
          ))}
        </div>

        {stats && stats.images_processed > 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            {/* Outcome Pie */}
            <div className="elevated-card rounded-xl p-4">
              <div className="text-xs font-semibold mb-3">
                Detection Outcomes Breakdown
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={outcomeData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={75}
                      isAnimationActive={false}
                      label
                    >
                      {outcomeData.map((entry, idx) => (
                        <Cell
                          key={entry.name}
                          fill={OUTCOME_COLORS[idx % OUTCOME_COLORS.length]}
                        />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* OCR Confidence Distribution */}
            <div className="elevated-card rounded-xl p-4">
              <div className="text-xs font-semibold mb-3">
                OCR Confidence Distribution
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stats.confidence_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="range" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#38bdf8" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Latency Trend */}
            <div className="elevated-card rounded-xl p-4">
              <div className="text-xs font-semibold mb-3">
                Recent Request Processing Time (ms)
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={stats.recent_latency_ms}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="index" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <YAxis tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <Tooltip />
                    <Line
                      type="monotone"
                      dataKey="latency_ms"
                      stroke="#10b981"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        ) : (
          <div className="rounded-xl elevated-card p-6 text-center text-sm text-muted">
            No images processed in the current session yet. Upload an image in
            Detection Studio or Batch Processing to populate live session charts.
          </div>
        )}
      </div>

      {/* Ground-Truth Evaluation Report (Strictly Separated) */}
      <div className="surface-card rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-lg font-bold flex items-center gap-2">
              <Database className="w-5 h-5 text-sky-400" />
              Ground-Truth Benchmark Evaluation
            </h3>
            <p className="text-xs text-muted mt-0.5">
              Measured strictly against annotated ground-truth labels. Real-world
              public Indian vehicle datasets are separated from synthetic test fixtures.
            </p>
          </div>
        </div>

        {!evaluation?.available ? (
          <div className="elevated-card rounded-xl p-5 text-sm text-muted">
            {evaluation?.message || "Evaluation report not generated yet."}
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Real-world Vehicle Detection */}
            {realDet?.available && realDet.detection_metrics && (
              <div className="elevated-card rounded-xl p-4 space-y-3 border-t-2 border-t-emerald-500">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase text-emerald-400">
                    Real-World Vehicle Detection
                  </span>
                  <span className="text-[11px] font-mono text-muted">
                    {realDet.total_images_evaluated} HD images
                  </span>
                </div>
                <p className="text-xs font-medium">{realDet.dataset_name}</p>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <span className="text-muted">Precision:</span>{" "}
                    <strong className="font-mono">
                      {(realDet.detection_metrics.precision * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">Recall:</span>{" "}
                    <strong className="font-mono">
                      {(realDet.detection_metrics.recall * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">F1 Score:</span>{" "}
                    <strong className="font-mono">
                      {(realDet.detection_metrics.f1_score * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">Mean IoU:</span>{" "}
                    <strong className="font-mono">
                      {realDet.detection_metrics.mean_iou.toFixed(3)}
                    </strong>
                  </div>
                  <div className="col-span-2">
                    <span className="text-muted">Image Detection Success Rate (IoU≥0.5):</span>{" "}
                    <strong className="font-mono text-emerald-400">
                      {(realDet.detection_metrics.detection_success_rate * 100).toFixed(1)}%
                    </strong>
                  </div>
                </div>
              </div>
            )}

            {/* Real-world Cropped OCR */}
            {realOcr?.available && realOcr.ocr_metrics && (
              <div className="elevated-card rounded-xl p-4 space-y-3 border-t-2 border-t-sky-500">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase text-sky-400">
                    Real-World Indian Plate OCR
                  </span>
                  <span className="text-[11px] font-mono text-muted">
                    {realOcr.ocr_metrics.evaluated_samples} crops
                  </span>
                </div>
                <p className="text-xs font-medium">{realOcr.dataset_name}</p>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <span className="text-muted">Exact Match:</span>{" "}
                    <strong className="font-mono">
                      {(realOcr.ocr_metrics.exact_match_accuracy * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">Char Accuracy:</span>{" "}
                    <strong className="font-mono text-sky-400">
                      {(realOcr.ocr_metrics.character_accuracy * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">CER:</span>{" "}
                    <strong className="font-mono">
                      {(realOcr.ocr_metrics.character_error_rate * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">Avg OCR Time:</span>{" "}
                    <strong className="font-mono">
                      {realOcr.average_ocr_time_ms} ms
                    </strong>
                  </div>
                </div>
              </div>
            )}

            {/* Synthetic Test Fixtures */}
            {synEval?.available && synEval.detection_metrics && (
              <div className="elevated-card rounded-xl p-4 space-y-3 border-t-2 border-t-amber-500">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase text-amber-400">
                    Synthetic Fixtures (Regression)
                  </span>
                  <span className="text-[11px] font-mono text-muted">
                    {synEval.total_images_evaluated} scenes
                  </span>
                </div>
                <p className="text-xs font-medium">
                  {synEval.dataset_name} — reported separately from real-world data
                </p>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <span className="text-muted">Det F1:</span>{" "}
                    <strong className="font-mono">
                      {(synEval.detection_metrics.f1_score * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">Mean IoU:</span>{" "}
                    <strong className="font-mono">
                      {synEval.detection_metrics.mean_iou.toFixed(3)}
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">OCR Exact:</span>{" "}
                    <strong className="font-mono text-amber-400">
                      {((synEval.ocr_end_to_end_metrics?.exact_match_accuracy ?? 0) * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted">Char Acc:</span>{" "}
                    <strong className="font-mono">
                      {((synEval.ocr_end_to_end_metrics?.character_accuracy ?? 0) * 100).toFixed(1)}%
                    </strong>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
