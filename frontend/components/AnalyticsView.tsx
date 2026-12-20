"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BarChart3, Database, GitCompare, RefreshCw } from "lucide-react";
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
  const detComp = evaluation?.detector_comparison;
  const dcYolo = detComp?.datacluster_47_yolo;
  const dcOcv = detComp?.datacluster_47_opencv;
  const held882 = detComp?.real_world_held_out_test_882;
  const reg103026 = evaluation?.regression_multi_vehicle_103026;

  const dcComparisonChart =
    dcYolo && dcOcv
      ? [
          {
            metric: "Precision %",
            OpenCV: Number((dcOcv.precision * 100).toFixed(1)),
            YOLO11n: Number((dcYolo.precision * 100).toFixed(1)),
          },
          {
            metric: "Recall %",
            OpenCV: Number((dcOcv.recall * 100).toFixed(1)),
            YOLO11n: Number((dcYolo.recall * 100).toFixed(1)),
          },
          {
            metric: "F1 Score %",
            OpenCV: Number((dcOcv.f1_score * 100).toFixed(1)),
            YOLO11n: Number((dcYolo.f1_score * 100).toFixed(1)),
          },
          {
            metric: "Mean IoU %",
            OpenCV: Number((dcOcv.mean_iou * 100).toFixed(1)),
            YOLO11n: Number((dcYolo.mean_iou * 100).toFixed(1)),
          },
        ]
      : [];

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
                  {synEval.dataset_name} — strictly separated from real-world benchmarks
                </p>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <span className="text-muted">YOLO Det F1:</span>{" "}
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

      {/* Computer Vision Detection Comparison (OpenCV vs Fine-Tuned YOLO11n) */}
      {evaluation?.available && detComp && (
        <div className="surface-card rounded-2xl p-6 space-y-5 border border-emerald-500/20">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-lg font-bold flex items-center gap-2">
                <GitCompare className="w-5 h-5 text-emerald-400" />
                Computer Vision Detection Comparison
              </h3>
              <p className="text-xs text-muted mt-0.5">
                Quantitative benchmark comparing Classical OpenCV Contour Heuristics against
                Fine-Tuned YOLO11n (512px ONNX Runtime CPU) on real annotated test datasets.
              </p>
            </div>
            <span className="text-[11px] font-mono px-2.5 py-1 rounded-lg elevated-card text-emerald-300">
              {evaluation.methodology?.detector}
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Held-Out 882 Real Test Set + DataCluster 47 Side-by-Side Table */}
            <div className="lg:col-span-7 space-y-4">
              {held882 && (
                <div className="elevated-card rounded-xl p-4 space-y-2.5 border-l-4 border-l-emerald-500">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase text-emerald-400">
                      Held-Out Real Test Set (keremberke · {held882.images_evaluated} images)
                    </span>
                    <span className="text-[11px] font-mono text-muted">
                      ONNX 512px · {held882.avg_detection_latency_ms} ms/img
                    </span>
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 text-xs pt-1">
                    {[
                      { k: "Precision", v: `${(held882.precision * 100).toFixed(1)}%` },
                      { k: "Recall", v: `${(held882.recall * 100).toFixed(1)}%` },
                      { k: "F1-Score", v: `${(held882.f1_score * 100).toFixed(1)}%` },
                      { k: "mAP@0.5", v: `${((held882.mAP50 ?? 0) * 100).toFixed(1)}%` },
                      { k: "mAP@.5:.95", v: `${((held882.mAP50_95 ?? 0) * 100).toFixed(1)}%` },
                      { k: "Mean IoU", v: held882.mean_iou.toFixed(3) },
                    ].map((m) => (
                      <div key={m.k} className="rounded-lg bg-slate-950/50 p-2 border border-[var(--border-subtle)]">
                        <div className="text-[10px] text-muted">{m.k}</div>
                        <div className="font-mono font-bold text-emerald-300">{m.v}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {dcYolo && dcOcv && (
                <div className="elevated-card rounded-xl p-4 overflow-x-auto">
                  <div className="text-xs font-semibold mb-2.5">
                    Real Indian Dataset Comparison (DataCluster Labs · 47 HD Photos, 52 Annotated Boxes)
                  </div>
                  <table className="w-full text-xs">
                    <thead className="text-muted border-b border-[var(--border-subtle)]">
                      <tr>
                        <th className="text-left py-2">Detector Method</th>
                        <th className="text-right py-2">Precision</th>
                        <th className="text-right py-2">Recall</th>
                        <th className="text-right py-2">F1 Score</th>
                        <th className="text-right py-2">Mean IoU</th>
                        <th className="text-right py-2">False Positives</th>
                        <th className="text-right py-2">Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
                      <tr>
                        <td className="py-2 font-sans font-semibold text-amber-300">OpenCV Contour Baseline</td>
                        <td className="text-right py-2">{(dcOcv.precision * 100).toFixed(1)}%</td>
                        <td className="text-right py-2">{(dcOcv.recall * 100).toFixed(1)}%</td>
                        <td className="text-right py-2">{(dcOcv.f1_score * 100).toFixed(1)}%</td>
                        <td className="text-right py-2">{dcOcv.mean_iou.toFixed(3)}</td>
                        <td className="text-right py-2 text-rose-400">{dcOcv.false_positives}</td>
                        <td className="text-right py-2">{detComp.datacluster_47_opencv_ms ?? "—"} ms</td>
                      </tr>
                      <tr>
                        <td className="py-2 font-sans font-semibold text-emerald-400">Fine-Tuned YOLO11n ONNX</td>
                        <td className="text-right py-2 text-emerald-300">{(dcYolo.precision * 100).toFixed(1)}%</td>
                        <td className="text-right py-2">{(dcYolo.recall * 100).toFixed(1)}%</td>
                        <td className="text-right py-2 text-emerald-300">{(dcYolo.f1_score * 100).toFixed(1)}%</td>
                        <td className="text-right py-2">{dcYolo.mean_iou.toFixed(3)}</td>
                        <td className="text-right py-2 text-emerald-300">{dcYolo.false_positives}</td>
                        <td className="text-right py-2">{detComp.datacluster_47_yolo_ms ?? "—"} ms</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Chart Comparison */}
            <div className="lg:col-span-5 elevated-card rounded-xl p-4 flex flex-col justify-between">
              <div className="text-xs font-semibold mb-2">
                OpenCV Contour vs. YOLO11n ONNX (DataCluster Indian Real Set)
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={dcComparisonChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="metric" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="OpenCV" fill="#f59e0b" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="YOLO11n" fill="#10b981" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              {reg103026?.available && reg103026.results && (
                <div className="mt-3 pt-3 border-t border-[var(--border-subtle)] text-[11px] text-muted space-y-1">
                  <div className="font-semibold text-[var(--text-primary)]">
                    Multi-Vehicle Regression ({reg103026.image})
                  </div>
                  <p>
                    • OpenCV Contour: {reg103026.results.opencv_contour?.num_detections ?? 0} detections (includes taillight/window false positives)
                  </p>
                  <p className="text-emerald-300">
                    • Fine-Tuned YOLO11n: {reg103026.results.yolo_plate?.num_detections ?? 0} detections (center, left &amp; foreground plates only; zero taillight/bodywork FPs)
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
