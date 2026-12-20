# BharatANPR Ground-Truth Evaluation & Verification Report

All numbers below come directly from verified runs of `backend/training/train_yolo.py`, `backend/evaluation/verify_post_training.py`, and `backend/evaluation/evaluate.py` (`data/processed/evaluation_report.json`).

---

## 1. YOLO11n Training & Empirical 512px vs. 640px Validation Selection

- **Base Weights:** `yolo11n.pt` (2,597,051 parameters, fine-tuned single-class `license_plate`)
- **Training Setup:** 12 epochs, `imgsz=512`, `batch=16`, `AdamW` (`cos_lr=True`), `mosaic=1.0`, `close_mosaic=3`, CPU Ryzen 5 5600H (`2,270.32 s`)
- **Deployed ONNX Weights:** `backend/weights/plate_detector.onnx` (`10.1 MB`, opset 17, `CPUExecutionProvider`)
- **Leakage Audit (`curated_train` 520, `curated_valid` 160, `held_out_test` 882, `datacluster` 47):** `0` stem overlaps and `0` exact MD5 overlaps across splits (`2` train-vs-valid, `5` train-vs-test, `3` valid-vs-test perceptual `dHash <= 2` near-matches inherent to the upstream dataset).

| Runtime & Resolution (`valid` 160 images) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch `512px` | 92.19% | 75.64% | 0.8310 | 0.8715 | 0.5211 | 0.7982 | 68.16 ms |
| **ONNX Runtime `512px` (Selected)** | **91.75%** | **76.07%** | **0.8318** | **0.8694** | **0.5183** | **0.7966** | **41.28 ms** |
| PyTorch `640px` | 89.66% | 77.78% | 0.8330 | 0.8670 | 0.5030 | 0.7850 | 69.94 ms |
| ONNX Runtime `640px` | 89.16% | 77.35% | 0.8284 | 0.8674 | 0.5020 | 0.7853 | 65.18 ms |

- **PyTorch vs. ONNX Parity (`512px`):** Exact count match `96.25%`, Mean PT-vs-ONNX IoU `0.9769`, Mean bbox diff `0.193 px`, Mean conf diff `0.0116`, `0` class mismatches.
- **Filter Ablation on `valid` (`plate_geometry.py` tuned):** Raw YOLO `Precision 91.75% / F1 0.8318` vs. Filtered `Precision 92.63% / F1 0.8302` (`2` FPs suppressed, `2` edge cases suppressed).

---

## 2. Held-Out Real-World Test Performance (Locked ONNX `512px`, `conf=0.32`)

### A. `keremberke/test` (`882` real images, `902` plates)
- **Precision:** `93.17%` (`TP=832`, `FP=61`)
- **Recall:** `92.24%` (`FN=70`)
- **F1-Score:** `0.9270` (`92.70%`)
- **mAP@0.5:** `0.9665` (`96.65%`) | **mAP@0.5:0.95:** `0.6379` (`63.79%`)
- **Mean IoU:** `0.8200` | **Image Detection Success Rate:** `93.65%`
- **Detection Latency:** `40.98 ms` avg (`51.40 ms` P95) on CPU

### B. `DataCluster Labs Indian HD Sample` (`47` photos, `52` boxes) — OpenCV vs. YOLO11n

| Detector Method | Precision | Recall | F1-Score | Mean IoU | False Positives | Avg End-to-End Latency |
|---|---:|---:|---:|---:|---:|---:|
| OpenCV Contour Heuristic | 13.29% | 40.38% | 0.2000 | 0.7682 | 137 | 450.94 ms |
| **Fine-Tuned YOLO11n ONNX** | **55.56%** | **38.46%** | **0.4545** | **0.7861** | **16** | 2431.50 ms *(incl. OCR)* |

> *Honest Failure Analysis:* `DataCluster` smartphone captures include `90°`-rotated sideways two-wheeler plates (`image_0008.jpg`, `image_0013.jpg`) and rear-window bumper decals (`image_0010.jpg`) not matching standard upright horizontal plates. YOLO11n eliminated **88.3%** of OpenCV false positives (`16` vs. `137`).

---

## 3. Multi-Vehicle Regression Test (`Screenshot 2026-12-20 103026.png`, `601x308 px`)

| Detector Method | Detections | True Plates Localized | Taillight/Roof FPs | Notes & Extracted OCR |
|---|---:|---:|---:|---|
| OpenCV Contour Baseline | 6 | 1 (clipped) | 5 | False hits on right/center taillights & rear windshields; missed foreground car `MH 04 GD 9996` |
| **Fine-Tuned YOLO11n ONNX (Tiled NMS)** | **3** | **3 (100% of visible main plates)** | **0** | `#1 [161,162,207,184]` brown cab (`72.3% det`, uncertain `SESH` due to 22px height); `#2 [85,176,112,192]` left Swift (`40.9% det`, uncertain `RESBOI` at 16px height); `#3 [365,177,471,212]` foreground silver cab (`64.7% det`, `MH04GOS895`, `76.2% raw score`, alt `MH04GO5895`, YELLOW review flagged) |

---

## 4. Tesseract 5 LSTM OCR Benchmark (`--oem 1`)

- **Real Cropped Indian Plates (`zenitsu09`, `100` crops):** Exact Match `21.0%`, Character Accuracy `63.88%`, CER `0.3612`, OCR Failure Rate `0.0%`, Uncertain Flagged Rate `84.0%`, Avg OCR Time `2187.34 ms`.
- **Real GT Crops (`DataCluster`, `25` text-GT boxes):** Exact Match `12.0%` (`3/25`), Character Accuracy `55.84%`, CER `0.4416`.
- **Controlled Synthetic Test Fixtures (`14` scenes, separated from real metrics):** YOLO Detection `Precision 100.0%`, `Recall 93.33%`, `F1 0.9655` (`14/15` plates, `0` FPs incl. hard taillight negative); End-to-End OCR Exact Match `64.29%`, Character Accuracy `86.33%`, CER `0.1367` (`GT Crops Exact 73.33%`, `Char Acc 91.28%`).

## 5. Known System Limitations

1. Extreme sideways (`90°`) mobile photos of two-wheeler plates fall outside horizontal plate training aspect ratios.
2. Small pixelated plates (`< 24 px` character height, e.g., distant web screenshots or hollow stamped embossed outlines) trigger genuine `O/0` and `9/S` Tesseract confusion; BharatANPR transparently marks these as **YELLOW — Plate detected, OCR uncertain** rather than hallucinating output.
3. Regional cursive/decorative custom fonts and heavy motion blur require specialized CRNN/STR recognizers beyond classical Tesseract 5 LSTM.
