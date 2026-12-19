# Dataset Collection and Preparation Documentation

This document records all publicly accessible datasets and controlled synthetic test fixtures inspected and prepared for the **BharatANPR** Automated Number Plate Detection and Recognition System.

---

## 1. Real-World Full-Vehicle Detection & OCR Dataset

- **Dataset Name:** Indian Number Plates Dataset (Sample)
- **Dataset Source:** DataCluster Labs (Hugging Face)
- **Download URL:** https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset
- **Companion GitHub Mirror:** https://github.com/datacluster-labs/Indian-Licence-Plate-Image-Dataset
- **License:** **CC BY-NC-ND 4.0** (Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International) — free for academic and non-commercial evaluation with attribution; commercial use or derivative redistribution is not permitted.
- **Number of Images:** 47 full-vehicle HD mobile photographs (1080p–4K resolution, portrait and landscape orientations with EXIF tags).
- **Available Annotations:** 52 Pascal VOC `.xml` bounding box annotations (`<bndbox>` coordinates `xmin`, `ymin`, `xmax`, `ymax` plus `rotation` attribute).
- **Ground-Truth Information:**
  - All 47 images have annotated plate bounding boxes (`52` boxes total, including multi-plate scenes such as `image_0028.jpg`).
  - `25` annotated bounding boxes (`image_0028.xml` – `image_0047.xml`) also include the `number_plate_text` ground-truth attribute.
- **Conditions Covered:** Diverse urban/rural Indian scenes, two-wheelers, four-wheelers, commercial vehicles, daylight/dusk/shadow lighting, varying angles and camera distances.

---

## 2. Real-World Cropped Plate OCR Benchmark Dataset

- **Dataset Name:** Indian Number Plate Dataset (`zenitsu09/indian-number-plate`)
- **Dataset Source:** Hugging Face Hub
- **Download URL:** https://huggingface.co/datasets/zenitsu09/indian-number-plate
- **License:** Publicly accessible on Hugging Face (research/educational benchmark evaluation; compiled from Roboflow Indian license plate splits).
- **Number of Images:** 1,709 raw parquet records (`5.92 MB`); deduplicated to **200 unique cropped Indian license plates** (`>= 60×20 px`) in `data/test/zenitsu09_crops/` after removing augmented duplicates.
- **Available Annotations:** `plate_text`, `source`, `orig_filename`, `xmin`, `ymin`, `xmax`, `ymax`.
- **Ground-Truth Information:** Every record includes the ground-truth registration string `plate_text` (e.g., `MH01DE2780`, `MH03AR5549`, `MH12FU1014`).
- **Role in Evaluation:** Isolates Tesseract LSTM OCR + preprocessing accuracy on real-world cropped Indian plates independently from full-scene localization.

---

## 3. Controlled Synthetic Test Fixtures (Regression Suite)

- **Location:** `data/test/synthetic/` and `data/annotations/synthetic_manifest.json`
- **Source:** Generated deterministically via Pillow & NumPy (`backend/evaluation/prepare_datasets.py`).
- **Number of Images:** 9 synthetic vehicle scenes covering:
  1. Standard White Private HSRP (`MH12DE1433`)
  2. Commercial Yellow Plate (`DL1PA9021`)
  3. Electric Vehicle Green Plate (`KA05MJ4821`)
  4. Bharat (BH) Series Plate (`22BH4512AB`)
  5. Perspective-Tilted Plate (`TN09CK7734`, `7.5°` rotation)
  6. Low-Light Night Capture (`GJ01HR8850`)
  7. Two-Line Two-Wheeler Plate (`AP39BM6412`)
  8. Multi-Plate Dual-Vehicle Scene (`HR26DK8337` + `UP16AB9104`)
  9. Negative Control Fixture (Landscape scene with no vehicle or plate)
- **Important Reporting Policy:** Synthetic fixture metrics are strictly separated from real-world evaluation results and are never presented as real-world performance.

---

## 4. Folder Layout

```text
data/
├── raw/                  # Downloaded public archives (Datacluster sample, Zenitsu09 parquet)
├── processed/            # Evaluation reports (evaluation_report.json)
├── test/
│   ├── zenitsu09_crops/  # Deduplicated real cropped Indian plates for OCR eval
│   └── synthetic/        # Deterministic synthetic regression scenes
└── annotations/          # Standardized JSON manifests for evaluation
```
