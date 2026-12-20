# BharatANPR — Automated Indian Number Plate Detection & Recognition System

A full-stack computer vision and optical character recognition (ANPR) web platform combining a **fine-tuned YOLO11n single-class plate detector (ONNX Runtime CPU)**, an **OpenCV contour comparison baseline**, **7-variant adaptive image preprocessing**, and **Tesseract 5 LSTM OCR** built on **Python, FastAPI, OpenCV, NumPy, ONNX Runtime, Next.js, React, TypeScript, Tailwind CSS, Lucide Icons, and Recharts**.

- **Live Production Website & API:** https://bharat-anpr-system.vercel.app
- **Production Health Check:** https://bharat-anpr-system.vercel.app/health
- **GitHub Repository:** https://github.com/pranayb654-hue/number-plate-detection-system

> **Deployment Architecture:** Both the Next.js frontend and the Dockerized FastAPI + ONNX Runtime + OpenCV + Tesseract 5 container (`backend/Dockerfile.vercel`) deploy via **Vercel Services** under one HTTPS origin (`vercel.json`) with `plate_detector.onnx` (`10.1 MB`) packaged cleanly in the container image. A standalone `render.yaml` + `backend/Dockerfile` blueprint is also included for independent Render Docker hosting.

---

## Key Upgrades & Engineering Capabilities

- **Fine-Tuned YOLO11n ONNX Primary Detector (`backend/detection/yolo_detector.py`):**
  - Fine-tuned on curated `keremberke/license-plate-object-detection` (`CC BY 4.0`) + procedural Indian multi-vehicle scenes (`520 train` / `160 pure-real valid` / `882 held-out real test`).
  - Empirically selected `512px` ONNX Runtime CPU inference (`40.98 ms` avg latency, **`93.17% Precision`, `92.24% Recall`, `92.70% F1`, `96.65% mAP@0.5`**, `0.820 Mean IoU` on the held-out `882`-image test set).
  - Horizontal `56%`-width overlapping landscape tiling with `8 px` internal seam-clipping guard catches multi-vehicle and distant plates (`Screenshot 2026-12-20 103026.png`: 3 genuine plates, 0 taillight/bodywork FPs).
  - Modular `BasePlateDetector` retains **OpenCV Multi-Cue Contour Localization (`opencv_contour`)** for side-by-side live comparison.
- **Non-Clipping Crop & 7-Variant OCR Preprocessing (`backend/preprocessing/pipeline.py`):**
  - Preserves tight localization boxes alongside controlled proportional-padded original crops (`original_crop_image`) and safe non-stretched 4-point perspective warp.
  - Generates all 7 named variants (`original_grayscale`, `clahe_enhanced`, `bilateral_filtered`, `otsu_threshold`, `adaptive_threshold`, `lightly_sharpened`, `morphologically_cleaned`) plus anti-aliased frame/footer cleaning.
- **Tesseract 5 LSTM OCR & Indian Pattern Validation (`backend/ocr/`, `backend/validation/`):**
  - Evaluates `--oem 1` across `PSM 7, 8, 13` (and `6, 11` with ink-valley row stitching for compact two-line plates), ranking candidates by raw confidence, Indian format match, plausibility, and multi-variant consensus.
  - Surfaces **GREEN / YELLOW / RED** traffic-light reliability badges, highlights confusable pairs (`O/0`, `I/1`, `S/5`, `B/8`, `Z/2`) without silent mutation, and clearly marks Tesseract scores as uncalibrated.

---

## Project Structure

```text
number-plate-detection-system/
├── backend/
│   ├── api/                 # FastAPI routes (/health, /api/detect, /api/detect/compare, /api/detect/batch, /api/preprocess, /api/ocr)
│   ├── detection/           # YOLOPlateDetector (ONNX), OpenCVContourPlateDetector, shared plate_geometry.py & registry
│   ├── evaluation/          # prepare_datasets.py, verify_post_training.py, evaluate.py & metrics.py
│   ├── models/              # Pydantic response schemas
│   ├── ocr/                 # Tesseract 5 LSTM multi-variant recognizer
│   ├── preprocessing/       # EXIF correction, quality diagnostics & 7 OCR variants
│   ├── services/            # In-memory pipeline orchestration & session telemetry
│   ├── tests/               # Pytest automated suite + run_local_e2e.py
│   ├── training/            # prepare_curated_dataset.py & train_yolo.py
│   ├── validation/          # Indian State/UT & Bharat BH pattern validator
│   └── weights/             # Production plate_detector.onnx (10.1 MB) & yolo_config.json
├── frontend/                # Next.js 15 App Router UI + Playwright e2e_verify.mjs
├── data/                    # Manifests, evaluation_report.json & synthetic/regression test fixtures
└── docs/                    # ARCHITECTURE.md, EVALUATION_REPORT.md & screenshots/
```

---

## Running & Testing Locally

```bash
# 1. Backend
cd d:\projects\number-plate-detection-system
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 2. Frontend
cd frontend
npm install && npm run build && npm run start

# 3. Verification
pytest -v backend/tests/test_anpr.py
python backend/tests/run_local_e2e.py
```
