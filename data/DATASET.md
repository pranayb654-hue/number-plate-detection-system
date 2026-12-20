# Dataset Collection and Preparation Documentation

This document records all publicly accessible datasets, audits, and controlled synthetic test fixtures inspected and prepared for the **BharatANPR** Automated Number Plate Detection and Recognition System.

---

## 0. Inspected Reference Repo (`thundarstrom/indian-license-plate-detection`) & Training Corpus

### Audit of Requested Dataset URL
- **Dataset:** `thundarstrom/indian-license-plate-detection` (`https://huggingface.co/datasets/thundarstrom/indian-license-plate-detection`)
- **License:** CC BY 4.0
- **Audit Finding:** Direct Hugging Face repository API inspection showed `usedStorage: 0` containing only `.gitattributes`, `README.md`, and `data.yaml` with **zero uploaded image or YOLO label files**. Therefore, it could not be used for training or evaluation.

### Sourced Open Training Corpus
- **Dataset Name:** `keremberke/license-plate-object-detection`
- **Source:** Hugging Face (`https://huggingface.co/datasets/keremberke/license-plate-object-detection`)
- **License:** **CC BY 4.0** (publicly accessible without gating)
- **Raw Counts:** `8,823` annotated vehicle images (`6,176` train / `1,765` valid / `882` test; includes multi-plate traffic scenes and two-wheeler/motorcycle plates).
- **Curated CPU Fine-Tuning Split (`data/datasets/plate_yolo_curated/`):**
  - **Train (`520` images):** Stratified selection of `420` real images (`all 166` multi-plate scenes, `130` small plates, `70` compact/two-line plates, `54` medium plates) plus `100` procedural Indian multi-car & taillight/chrome hard-negative augmentation scenes.
  - **Validation (`160` images):** `100% pure real` images from `keremberke/valid` (`all 42` multi-plate, `50` small, `35` two-line, `33` medium). Used for threshold tuning, `512px` vs. `640px` ONNX selection, and filter ablation.
  - **Held-Out Test (`882` images):** 100% isolated `keremberke/test` split (`902` ground-truth plate boxes) — zero overlap by stem or MD5 with `train`/`valid`.

---

## 1. Real-World Full-Vehicle Detection & OCR Dataset

- **Dataset Name:** Indian Number Plates Dataset (Sample)
- **Dataset Source:** DataCluster Labs (`Dataclusterlabspvtltd/indian-number-plates-dataset`)
- **License:** **CC BY-NC-ND 4.0**
- **Number of Images:** `47` full-vehicle HD mobile photos (`52` Pascal VOC bounding boxes; `25` with `number_plate_text` ground truth). Kept 100% held out for final evaluation.
- **Note on Annotations:** Several smartphone captures (`image_0008.jpg`, `image_0013.jpg`) contain `90°`-rotated sideways plates in pixel space and street images (`image_0010.jpg`) annotate one primary target plate despite background vehicle text/logos.

---

## 2. Real-World Cropped Plate OCR Benchmark Dataset

- **Dataset Name:** `zenitsu09/indian-number-plate` (`https://huggingface.co/datasets/zenitsu09/indian-number-plate`)
- **Number of Images:** `1,709` raw records deduplicated to `200` unique Indian plate crops (`100` evaluated in JSON benchmark).

---

## 3. Controlled Synthetic Test Fixtures (Regression Suite)

- **Location:** `data/test/synthetic/` and `data/annotations/synthetic_manifest.json`
- **Scenes (`14` deterministic fixtures, strictly separated from real-world benchmarks):**
  1. `syn_01_hsrp_white_mh12de1433.jpg` — Standard HSRP White (`MH12DE1433`)
  2. `syn_02_commercial_yellow_dl1pa9021.jpg` — Commercial Yellow (`DL1PA9021`)
  3. `syn_03_ev_green_ka05mj4821.jpg` — EV Green (`KA05MJ4821`)
  4. `syn_04_bh_series_22bh4512ab.jpg` — Bharat BH Series (`22BH4512AB`)
  5. `syn_05_tilted_perspective_tn09ck7734.jpg` — Angled 7.5° Perspective (`TN09CK7734`)
  6. `syn_06_low_light_gj01hr8850.jpg` — Low-Light Night Capture (`GJ01HR8850`)
  7. `syn_07_two_line_bike_ap39bm6412.jpg` — Two-Line Two-Wheeler (`AP39BM6412`)
  8. `syn_08_multi_plate_scene.jpg` — Dual-Vehicle Multi-Plate (`HR26DK8337`, `UP16AB9104`)
  9. `syn_09_negative_no_plate.jpg` — No-Plate Landscape Negative Control
  10. `syn_10_distant_pb10xy3421.jpg` — Distant Small Vehicle (`PB10XY3421`)
  11. `syn_11_blurred_kl07cd5519.jpg` — Motion-Blurred Uncertain OCR Control (`KL07CD5519`)
  12. `syn_12_crowded_traffic_3plates.jpg` — Crowded 3-Vehicle Scene with Taillights/Chrome (`MH02AB1122`, `KA01CD3344`, `TN07EF5566`)
  13. `syn_13_angled_14deg_rj14uv9012.jpg` — Steep 14° Angled Plate (`RJ14UV9012`)
  14. `syn_14_no_plate_bumper_taillights.jpg` — Hard Negative Control (Rear Bumper, Chrome Bar & Red Taillights Only)
