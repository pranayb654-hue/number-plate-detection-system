# BharatANPR — Automated Indian Number Plate Detection & Recognition System

A full-stack computer vision and optical character recognition (ANPR) web platform built from scratch using **Python, FastAPI, OpenCV, NumPy, Tesseract OCR, Next.js, React, TypeScript, Tailwind CSS, Lucide Icons, and Recharts**.

- **Live Production Website & API:** https://bharat-anpr-system.vercel.app
- **Production Health Check:** https://bharat-anpr-system.vercel.app/health
- **GitHub Repository:** https://github.com/pranayb654-hue/number-plate-detection-system

> **Deployment Note:** Both the Next.js frontend and the Dockerized FastAPI + OpenCV + Tesseract 5.5.0 backend are deployed online via **Vercel Services (Container Runtime)** using `vercel.json` + `backend/Dockerfile.vercel` so both services share one HTTPS origin with zero CORS/proxy mismatch. A standalone `render.yaml` + `backend/Dockerfile` blueprint is also included for independent Render Docker deployment.

Designed primarily for Indian vehicle registration formats (standard State/UT HSRP, commercial yellow, EV green, two-line plates, and Bharat `BH` series), while preserving complete transparency on OCR confidence, ambiguous character detection (`O/0`, `I/1`, `S/5`, `B/8`, `Z/2`), and classical contour-detection limitations.

---

## Key Capabilities

- **Adaptive Preprocessing Pipeline (`backend/preprocessing/pipeline.py`):**
  - Safe image decoding & EXIF orientation transposition (`PIL.ImageOps.exif_transpose`)
  - Aspect-ratio-preserving resizing and scene quality diagnostics (brightness, contrast std, Laplacian sharpness)
  - Conditional CLAHE contrast enhancement, Gaussian/Bilateral denoising, Auto-Canny edge detection, Otsu & adaptive Gaussian thresholding, morphological open/close, and contour extraction
- **Multi-Cue OpenCV Contour Localization (`backend/detection/contour_detector.py`):**
  - Combines Morphological Blackhat/Tophat + Sobel-X character stroke energy, Auto-Canny + `approxPolyDP` 4-point quadrilateral approximation, and adaptive rectangular contour extraction
  - Filters & ranks candidates by aspect ratio, rectangularity, edge density, vertical stroke density, contrast, and character-component count
  - Supports multi-plate images, IoU + containment NMS, and 4-point homography perspective warp (`cv2.warpPerspective`)
  - Modular `BasePlateDetector` architecture ready for optional learned detectors
- **Tesseract 5 LSTM OCR & Indian Format Validation (`backend/ocr/`, `backend/validation/`):**
  - Evaluates multiple plate preprocessing variants (`clahe_sharpened`, `otsu_binary`, `adaptive_binary`, `grayscale_upscaled`, `morph_cleaned`) across targeted PSM modes (`7`, `6`, `8`, `11`)
  - Extracts raw/normalized text, word/character confidences, and alternative candidates
  - Validates documented Indian State/UT (`SS DD LL DDDD`) and Bharat (`YY BH DDDD LL`) patterns without querying RTO/owner databases and without silently overwriting uncertain characters
- **Modern Full-Stack SaaS Dashboard (`frontend/`):**
  - **Home Dashboard:** Live session KPIs, ground-truth benchmark summary, and pipeline diagram
  - **Plate Detection & OCR Studio:** Drag & drop / browse (`JPG`, `JPEG`, `PNG`, `WEBP`), sample synthetic fixtures, original vs annotated visualization, per-plate crops/threshold previews, HSRP badge with copy/edit/confirm/reset, and JSON/image downloads
  - **Image Processing Workspace:** Interactive before/after split comparison slider + 10-stage pipeline gallery + adaptive quality telemetry
  - **Batch Processing:** Multi-file upload (up to 20 images) with CSV and JSON export
  - **Analytics & Evaluation:** Live session telemetry charts (Recharts) separated cleanly from ground-truth dataset benchmarks
  - **About Project:** Architecture, methodology, dataset licenses, and limitations

---

## Project Structure

```text
number-plate-detection-system/
├── backend/
│   ├── api/                 # FastAPI routes (/health, /api/detect, /api/detect/batch, /api/preprocess, /api/ocr, /api/session/stats)
│   ├── detection/           # BasePlateDetector interface, OpenCV contour detector & registry
│   ├── evaluation/          # Dataset preparation, IoU/Precision/Recall/CER metrics & evaluator
│   ├── models/              # Pydantic response schemas
│   ├── ocr/                 # Tesseract 5 LSTM multi-variant recognizer
│   ├── preprocessing/       # EXIF, quality diagnostics, OpenCV preprocessing & plate variants
│   ├── services/            # In-memory orchestration & thread-safe session telemetry
│   ├── tests/               # Pytest automated test suite
│   ├── validation/          # Indian number plate pattern validator & confusion analyzer
│   ├── config.py
│   ├── Dockerfile           # Production container with Tesseract OCR + OpenCV libs
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── app/                 # Next.js App Router layout, styles, main page
│   ├── components/          # AppShell, DetectionStudio, PlateBadge, ProcessingWorkspace, BatchProcessor, AnalyticsView, AboutView
│   ├── hooks/               # Theme hook
│   ├── lib/                 # TypeScript API contracts
│   ├── services/            # Typed FastAPI client
│   ├── tests/               # Playwright E2E test suite
│   └── public/samples/      # Clearly labeled synthetic test fixtures
├── data/
│   ├── raw/                 # Public dataset downloads (see data/DATASET.md)
│   ├── processed/           # evaluation_report.json
│   ├── test/                # Deduplicated OCR crops & synthetic test fixtures
│   ├── annotations/         # Standardized JSON manifests
│   └── DATASET.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EVALUATION_REPORT.md
│   └── screenshots/
├── notebooks/
│   └── anpr_pipeline_exploration.ipynb
├── render.yaml
├── vercel.json
└── .env.example
```

---

## Running Locally

### Prerequisites
- **Python 3.11+**
- **Node.js 20+** and `npm`
- **Tesseract OCR (`tesseract` + `eng` language data)** installed on your system:
  - **Windows:** Install from UB-Mannheim Tesseract releases (or set `TESSERACT_CMD` in `.env`)
  - **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr tesseract-ocr-eng`
  - **macOS:** `brew install tesseract`

### 1. Backend Setup (FastAPI + OpenCV + Tesseract)
```bash
cd number-plate-detection-system
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Verify backend health at `http://127.0.0.1:8000/health` (must report `"tesseract_available": true`).

### 2. Frontend Setup (Next.js)
```bash
cd frontend
npm install
# Create .env.local if backend runs on a non-default URL:
# NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
npm run dev
```
Open `http://127.0.0.1:3000`.

---

## Automated Testing & Evaluation

```bash
# 1. Backend Pytest suite (API health, EXIF, validation, multi-plate detection, OCR, batch, invalid uploads)
pytest -v backend/tests/test_anpr.py

# 2. Ground-truth evaluation (DataCluster Labs + Zenitsu09 + separated synthetic fixtures)
python backend/evaluation/evaluate.py

# 3. Frontend Playwright E2E suite (with backend on :8000 and frontend on :3000)
cd frontend && npx playwright test
```

---

## Privacy & Ethical Scope

- Uploaded images are processed strictly in memory (`STORE_UPLOADS=false`) and never permanently persisted.
- Extracted plate text is never written to server logs (`LOG_PLATE_TEXT=false`).
- Format validation checks documented Indian registration patterns only and never connects to RTO, vehicle owner, or law-enforcement databases.
