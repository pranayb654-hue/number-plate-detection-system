# Evaluation Report — BharatANPR System

All evaluations below were executed directly against ground-truth annotated datasets using the implemented OpenCV contour localization and Tesseract 5 LSTM OCR pipeline (`backend/evaluation/evaluate.py`). Real-world benchmark metrics and controlled synthetic test fixture metrics are strictly separated.

---

## 1. Real-World Full-Vehicle Detection (`DataCluster Labs Sample`)

- **Dataset:** `Dataclusterlabspvtltd/indian-number-plates-dataset` (47 HD mobile vehicle photos, 52 Pascal VOC bounding boxes, 25 boxes with `number_plate_text` ground truth)
- **License:** CC BY-NC-ND 4.0
- **IoU Threshold:** `0.50`
- **Results:**
  - **Images Evaluated:** `47` (`0` decoding failures)
  - **True Positives / False Positives / False Negatives:** `21 / 67 / 31`
  - **Precision:** `23.86%` (`0.2386`)
  - **Recall:** `40.38%` (`0.4038`)
  - **F1 Score:** `30.00%` (`0.3000`)
  - **Mean IoU (matched detections):** `0.7682`
  - **Image-Level Detection Success Rate (`>= 1 TP at IoU >= 0.50`):** `44.68%` (`21 / 47` images)
  - **Average Processing Latency:** `1814.52 ms`
- **End-to-End OCR (on matched detections with ground-truth text, `n = 8`):**
  - **Exact String Accuracy:** `25.00%` (`2 / 8`)
  - **Character Accuracy:** `57.69%` (`CER = 42.31%`)
- **OCR on Ground-Truth Bounding Box Crops (`n = 25`):**
  - **Exact String Accuracy:** `16.00%` (`4 / 25`)
  - **Character Accuracy:** `38.53%` (`CER = 61.47%`)

---

## 2. Real-World Cropped Indian Plate OCR (`zenitsu09/indian-number-plate`)

- **Dataset:** Hugging Face `zenitsu09/indian-number-plate` (`100` deduplicated cropped Indian plates)
- **Results:**
  - **Evaluated Samples:** `100`
  - **Exact Match Accuracy:** `12.00%` (`12 / 100`)
  - **Character Accuracy:** `54.73%` (`CER = 45.27%`)
  - **Word Error Rate:** `88.00%` (`0.8800`)
  - **Average OCR Latency:** `1695.95 ms`
- **Observed Error Patterns:**
  - Frequent visual ambiguities on compressed low-res crops: `0` vs `O`, `1` vs `I`, `5` vs `S`, `8` vs `B`, `D` vs `0`.
  - Two-line plates, oblique skew, and `IND` blue-strip artifacts account for the majority of multi-character errors.

---

## 3. Controlled Synthetic Test Fixtures (Separated Regression Suite)

> **Note:** Synthetic test fixtures verify deterministic pipeline behavior across plate color variants, skew, night illumination, two-line layouts, multi-plate scenes, and negative controls. They are **not** real-world accuracy metrics.

- **Images Evaluated:** `9` synthetic scenes (`0` failed decodes)
- **Detection Metrics (`IoU >= 0.50`):**
  - **True Positives / False Positives / False Negatives:** `8 / 2 / 1`
  - **Precision:** `80.00%` | **Recall:** `88.89%` | **F1 Score:** `84.21%`
  - **Mean IoU:** `0.8814`
  - **Detection Success Rate (on scenes with plates):** `87.50%`
- **End-to-End OCR (`n = 8` matched):**
  - **Exact Match Accuracy:** `75.00%` (`6 / 8`)
  - **Character Accuracy:** `86.08%` (`CER = 13.92%`)
- **OCR on Ground-Truth Crops (`n = 9`):**
  - **Exact Match Accuracy:** `77.78%` (`7 / 9`)
  - **Character Accuracy:** `94.38%` (`CER = 5.62%`)

---

## 4. Documented Limitations of Classical Contour-Based ANPR

1. **Cluttered Scenes & Background Edges:** Radiator grilles, headlight housings, windshields, and roadside signage with high-contrast vertical edges can trigger false-positive rectangular contours (`67` FP across 47 HD real-world scenes).
2. **Extreme Perspectives & Low Resolution:** Classical `approxPolyDP` and Sobel-X closing degrade when plates are heavily skewed (`>35°`), partially occluded, motion-blurred, or tiny (`<40px` wide).
3. **General-Purpose OCR Domain Shift:** Tesseract 5 LSTM is trained on document typography rather than Indian embossed HSRP fonts, non-standard decorative fonts, or two-line plates, leading to `O/0`, `I/1`, `S/5`, and `B/8` errors — motivating the system's explicit uncertainty highlighting and human-in-the-loop edit workflow.
