"use client";

import { useCallback, useEffect, useState } from "react";
import type { BatchDetectResponse, DetectResponse, SessionStats } from "@/lib/types";
import { resetSessionStats } from "@/services/api";

const STORAGE_KEY = "bharat_anpr_session_records_v1";

interface SessionRecord {
  status: string;
  plates: number;
  latency_ms: number;
  confidences: number[];
}

const EMPTY_STATS: SessionStats = {
  images_processed: 0,
  plates_detected: 0,
  successful_ocr_extractions: 0,
  uncertain_ocr_extractions: 0,
  ocr_failure_count: 0,
  no_plate_detected_count: 0,
  invalid_upload_count: 0,
  average_processing_time_ms: 0,
  outcome_breakdown: {
    detected: 0,
    detected_ocr_uncertain: 0,
    ocr_failed: 0,
    no_plate_detected: 0,
  },
  confidence_distribution: [
    { range: "0-25%", count: 0 },
    { range: "25-50%", count: 0 },
    { range: "50-75%", count: 0 },
    { range: "75-90%", count: 0 },
    { range: "90-100%", count: 0 },
  ],
  recent_latency_ms: [],
  privacy_notice:
    "Uploaded images are processed strictly in memory and never stored permanently. Recognized plate text is not persisted or logged.",
};

function computeStatsFromRecords(records: SessionRecord[]): SessionStats {
  if (records.length === 0) return EMPTY_STATS;

  let platesDetected = 0;
  let success = 0;
  let uncertain = 0;
  let ocrFailed = 0;
  let noPlate = 0;
  let totalMs = 0;

  const buckets = [
    { range: "0-25%", count: 0 },
    { range: "25-50%", count: 0 },
    { range: "50-75%", count: 0 },
    { range: "75-90%", count: 0 },
    { range: "90-100%", count: 0 },
  ];

  const recentLatency = records.slice(-30).map((r, i) => ({
    index: Math.max(1, records.length - 30) + i,
    latency_ms: Math.round(r.latency_ms * 100) / 100,
    plates: r.plates,
    status: r.status,
  }));

  for (const r of records) {
    platesDetected += r.plates;
    totalMs += r.latency_ms;
    if (r.status === "detected") success += 1;
    else if (r.status === "detected_ocr_uncertain") uncertain += 1;
    else if (r.status === "ocr_failed") ocrFailed += 1;
    else if (r.status === "no_plate_detected") noPlate += 1;

    for (const c of r.confidences) {
      if (c < 25) buckets[0].count += 1;
      else if (c < 50) buckets[1].count += 1;
      else if (c < 75) buckets[2].count += 1;
      else if (c < 90) buckets[3].count += 1;
      else buckets[4].count += 1;
    }
  }

  return {
    images_processed: records.length,
    plates_detected: platesDetected,
    successful_ocr_extractions: success,
    uncertain_ocr_extractions: uncertain,
    ocr_failure_count: ocrFailed,
    no_plate_detected_count: noPlate,
    invalid_upload_count: 0,
    average_processing_time_ms: Math.round((totalMs / records.length) * 100) / 100,
    outcome_breakdown: {
      detected: success,
      detected_ocr_uncertain: uncertain,
      ocr_failed: ocrFailed,
      no_plate_detected: noPlate,
    },
    confidence_distribution: buckets,
    recent_latency_ms: recentLatency,
    privacy_notice: EMPTY_STATS.privacy_notice,
  };
}

export function useSessionTelemetry() {
  const [records, setRecords] = useState<SessionRecord[]>([]);

  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) setRecords(parsed);
      }
    } catch {
      // Ignore storage access failures
    }
  }, []);

  const persist = useCallback((next: SessionRecord[]) => {
    setRecords(next);
    try {
      window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage quota failures
    }
  }, []);

  const recordDetect = useCallback(
    (res: DetectResponse) => {
      setRecords((prev) => {
        const next = [
          ...prev,
          {
            status: res.detection_status,
            plates: res.num_plates_detected,
            latency_ms: res.processing_time_ms,
            confidences: res.plates
              .map((p) => p.ocr_confidence)
              .filter((c) => c > 0),
          },
        ];
        try {
          window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        } catch {
          // Ignore
        }
        return next;
      });
    },
    []
  );

  const recordBatch = useCallback((res: BatchDetectResponse) => {
    setRecords((prev) => {
      const additions: SessionRecord[] = res.items
        .filter((item) => item.detection_status !== "invalid_image")
        .map((item) => ({
          status: item.detection_status,
          plates: item.num_plates_detected,
          latency_ms: item.processing_time_ms,
          confidences: item.plates
            .map((p) => p.ocr_confidence)
            .filter((c) => c > 0),
        }));
      const next = [...prev, ...additions];
      try {
        window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore
      }
      return next;
    });
  }, []);

  const resetAll = useCallback(async () => {
    persist([]);
    try {
      await resetSessionStats();
    } catch {
      // Ignore offline error
    }
  }, [persist]);

  const stats = computeStatsFromRecords(records);

  return { stats, recordDetect, recordBatch, resetAll };
}
