from __future__ import annotations

import io
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.validation.indian_plates import normalize_plate_text


DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
TEST_DIR = DATA_DIR / "test"
ANN_DIR = DATA_DIR / "annotations"


def prepare_datacluster_manifest() -> Dict[str, Any]:
    """Parse DataCluster Labs Indian Number Plates Sample Pascal VOC XML annotations."""
    dc_dir = RAW_DIR / "datacluster_sample"
    img_dir = dc_dir / "images"
    xml_dir = dc_dir / "annotations"

    records: List[Dict[str, Any]] = []
    if not xml_dir.exists() or not img_dir.exists():
        return {"available": False, "records": []}

    for xml_path in sorted(xml_dir.glob("*.xml")):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
        img_path = img_dir / filename
        if not img_path.exists():
            continue

        width = int(float(root.findtext("size/width") or 0))
        height = int(float(root.findtext("size/height") or 0))
        objects: List[Dict[str, Any]] = []

        for obj in root.findall("object"):
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = float(bnd.findtext("xmin") or 0)
            ymin = float(bnd.findtext("ymin") or 0)
            xmax = float(bnd.findtext("xmax") or 0)
            ymax = float(bnd.findtext("ymax") or 0)

            plate_text = ""
            rotation = 0.0
            for attr in obj.findall("attributes/attribute"):
                aname = (attr.findtext("name") or "").strip()
                aval = (attr.findtext("value") or "").strip()
                if aname == "number_plate_text":
                    plate_text = normalize_plate_text(aval)
                elif aname == "rotation":
                    try:
                        rotation = float(aval)
                    except ValueError:
                        rotation = 0.0

            objects.append(
                {
                    "label": obj.findtext("name") or "number_plate",
                    "bbox": [round(xmin, 2), round(ymin, 2), round(xmax, 2), round(ymax, 2)],
                    "plate_text": plate_text,
                    "rotation": rotation,
                }
            )

        records.append(
            {
                "id": xml_path.stem,
                "image_path": str(img_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "width": width,
                "height": height,
                "objects": objects,
            }
        )

    out_path = ANN_DIR / "datacluster_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_name": "Datacluster Labs Indian Number Plates Dataset (Sample)",
        "source": "Hugging Face (Dataclusterlabspvtltd/indian-number-plates-dataset)",
        "url": "https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset",
        "license": "CC BY-NC-ND 4.0",
        "total_images": len(records),
        "total_boxes": sum(len(r["objects"]) for r in records),
        "boxes_with_text_gt": sum(1 for r in records for o in r["objects"] if o["plate_text"]),
        "records": records,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def prepare_zenitsu09_eval_subset(max_unique: int = 200) -> Dict[str, Any]:
    """
    Extract deduplicated real cropped Indian license plate images + plate_text ground truth
    from zenitsu09/indian-number-plate parquet for OCR accuracy benchmarking.
    """
    pq_path = RAW_DIR / "zenitsu09" / "train.parquet"
    if not pq_path.exists():
        return {"available": False, "records": []}

    out_img_dir = TEST_DIR / "zenitsu09_crops"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(pq_path)
    seen_plates = set()
    records: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        gt_text = normalize_plate_text(str(row.get("plate_text", "")))
        if not gt_text or len(gt_text) < 6 or gt_text in seen_plates:
            continue

        img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else None
        if not img_bytes:
            continue

        with Image.open(io.BytesIO(img_bytes)) as im:
            w, h = im.size
            # Skip ultra-tiny unreadable thumbnails below 20px height
            if h < 20 or w < 60:
                continue
            rgb = im.convert("RGB")
            out_name = f"crop_{len(records) + 1:04d}_{gt_text}.png"
            out_file = out_img_dir / out_name
            rgb.save(out_file)

        seen_plates.add(gt_text)
        records.append(
            {
                "id": f"zenitsu_{idx}",
                "image_path": str(out_file.relative_to(BASE_DIR)).replace("\\", "/"),
                "plate_text": gt_text,
                "width": w,
                "height": h,
                "source_split": str(row.get("source", "")),
            }
        )
        if len(records) >= max_unique:
            break

    manifest_path = ANN_DIR / "zenitsu09_ocr_manifest.json"
    payload = {
        "dataset_name": "Indian Number Plate OCR Crops (zenitsu09/indian-number-plate)",
        "source": "Hugging Face (zenitsu09/indian-number-plate)",
        "url": "https://huggingface.co/datasets/zenitsu09/indian-number-plate",
        "raw_rows": int(len(df)),
        "deduplicated_eval_samples": len(records),
        "notes": "Contains cropped Indian license plate images with ground-truth registration strings (deduplicated across Roboflow augmentations).",
        "records": records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\seguisb.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_synthetic_plate_on_vehicle(
    canvas: Image.Image,
    plate_text: str,
    center_xy: tuple[int, int],
    plate_size: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    two_line: bool = False,
    angle_deg: float = 0.0,
) -> List[int]:
    pw, ph = plate_size
    plate = Image.new("RGBA", (pw, ph), (*bg_color, 255))
    draw = ImageDraw.Draw(plate)

    # Plate outer border + IND blue strip on left (HSRP style)
    draw.rectangle([2, 2, pw - 3, ph - 3], outline=(30, 35, 45, 255), width=3)
    ind_w = max(18, int(pw * 0.085))
    draw.rectangle([5, 5, ind_w, ph - 6], fill=(24, 72, 168, 255))
    small_font = _load_bold_font(max(9, int(ph * 0.17)))
    draw.text((7, int(ph * 0.52)), "IND", fill=(235, 240, 250, 255), font=small_font)

    text_area_x = ind_w + 8
    text_area_w = pw - text_area_x - 8

    if two_line and len(plate_text) >= 8:
        split_at = 4
        line1 = plate_text[:split_at]
        line2 = plate_text[split_at:]
        font = _load_bold_font(int(ph * 0.36))
        for row_idx, line in enumerate((line1, line2)):
            bbox = draw.textbbox((0, 0), line, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = text_area_x + max(0, (text_area_w - tw) // 2)
            ty = int(ph * (0.10 if row_idx == 0 else 0.54))
            draw.text((tx, ty), line, fill=(*text_color, 255), font=font)
    else:
        font = _load_bold_font(int(ph * 0.56))
        bbox = draw.textbbox((0, 0), plate_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        while tw > text_area_w - 6 and getattr(font, "size", 20) > 14:
            font = _load_bold_font(font.size - 2)
            bbox = draw.textbbox((0, 0), plate_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = text_area_x + max(0, (text_area_w - tw) // 2)
        ty = max(4, (ph - th) // 2 - int(ph * 0.08))
        draw.text((tx, ty), plate_text, fill=(*text_color, 255), font=font)

    if abs(angle_deg) > 0.1:
        plate = plate.rotate(angle_deg, expand=True, resample=Image.Resampling.BICUBIC)

    rw, rh = plate.size
    x1 = center_xy[0] - rw // 2
    y1 = center_xy[1] - rh // 2
    canvas.paste(plate, (x1, y1), plate)
    return [x1, y1, x1 + rw, y1 + rh]


def _draw_car_scene(width: int = 960, height: int = 640, body_color=(62, 72, 88), dark_scene: bool = False) -> Image.Image:
    bg = (28, 32, 38) if dark_scene else (142, 152, 164)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Road & horizon
    road_col = (34, 36, 40) if dark_scene else (78, 82, 88)
    draw.rectangle([0, int(height * 0.52), width, height], fill=road_col)
    # Vehicle body silhouette
    bx1, by1, bx2, by2 = int(width * 0.14), int(height * 0.24), int(width * 0.86), int(height * 0.82)
    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=36, fill=body_color, outline=(25, 28, 34), width=4)
    # Windshield
    draw.polygon(
        [
            (int(width * 0.24), int(height * 0.26)),
            (int(width * 0.76), int(height * 0.26)),
            (int(width * 0.81), int(height * 0.44)),
            (int(width * 0.19), int(height * 0.44)),
        ],
        fill=(32, 42, 56),
    )
    # Bumper & grille
    draw.rounded_rectangle(
        [int(width * 0.26), int(height * 0.52), int(width * 0.74), int(height * 0.64)],
        radius=12,
        fill=(30, 32, 36),
    )
    # Headlights
    hl_col = (248, 240, 210) if dark_scene else (215, 224, 232)
    draw.rounded_rectangle([int(width * 0.17), int(height * 0.50), int(width * 0.25), int(height * 0.59)], radius=8, fill=hl_col)
    draw.rounded_rectangle([int(width * 0.75), int(height * 0.50), int(width * 0.83), int(height * 0.59)], radius=8, fill=hl_col)
    return img


def prepare_synthetic_test_fixtures() -> Dict[str, Any]:
    """
    Generate clearly labeled synthetic test fixtures for controlled regression testing
    (HSRP white, commercial yellow, EV green, Bharat BH series, tilted, low-light, multi-plate, negative).
    """
    syn_dir = TEST_DIR / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "filename": "syn_01_hsrp_white_mh12de1433.jpg",
            "scenario": "Standard White Private HSRP",
            "plates": [("MH12DE1433", (480, 445), (310, 74), (242, 244, 247), (18, 20, 24), False, 0.0)],
            "dark": False,
            "noise": 0,
            "body": (74, 92, 118),
        },
        {
            "filename": "syn_02_commercial_yellow_dl1pa9021.jpg",
            "scenario": "Commercial Yellow Plate",
            "plates": [("DL1PA9021", (480, 445), (305, 72), (246, 201, 42), (18, 20, 24), False, 0.0)],
            "dark": False,
            "noise": 4,
            "body": (136, 138, 144),
        },
        {
            "filename": "syn_03_ev_green_ka05mj4821.jpg",
            "scenario": "Electric Vehicle Green Plate",
            "plates": [("KA05MJ4821", (480, 445), (310, 74), (28, 138, 72), (245, 248, 246), False, 0.0)],
            "dark": False,
            "noise": 3,
            "body": (210, 214, 220),
        },
        {
            "filename": "syn_04_bh_series_22bh4512ab.jpg",
            "scenario": "Bharat (BH) Series Plate",
            "plates": [("22BH4512AB", (480, 445), (315, 74), (242, 244, 247), (18, 20, 24), False, 0.0)],
            "dark": False,
            "noise": 3,
            "body": (92, 46, 52),
        },
        {
            "filename": "syn_05_tilted_perspective_tn09ck7734.jpg",
            "scenario": "Tilted Perspective Plate (8 deg)",
            "plates": [("TN09CK7734", (485, 445), (315, 76), (242, 244, 247), (18, 20, 24), False, 7.5)],
            "dark": False,
            "noise": 5,
            "body": (65, 76, 86),
        },
        {
            "filename": "syn_06_low_light_gj01hr8850.jpg",
            "scenario": "Low-Light Night Capture",
            "plates": [("GJ01HR8850", (480, 445), (305, 74), (222, 226, 232), (20, 22, 26), False, 0.0)],
            "dark": True,
            "noise": 9,
            "body": (36, 40, 48),
        },
        {
            "filename": "syn_07_two_line_bike_ap39bm6412.jpg",
            "scenario": "Two-Line Two-Wheeler Plate",
            "plates": [("AP39BM6412", (480, 445), (210, 122), (242, 244, 247), (18, 20, 24), True, 0.0)],
            "dark": False,
            "noise": 3,
            "body": (54, 62, 74),
        },
        {
            "filename": "syn_08_multi_plate_scene.jpg",
            "scenario": "Multi-Plate Dual-Vehicle Scene",
            "plates": [
                ("HR26DK8337", (270, 420), (260, 64), (242, 244, 247), (18, 20, 24), False, 0.0),
                ("UP16AB9104", (690, 420), (260, 64), (246, 201, 42), (18, 20, 24), False, 0.0),
            ],
            "dark": False,
            "noise": 3,
            "body": (88, 96, 108),
        },
        {
            "filename": "syn_09_negative_no_plate.jpg",
            "scenario": "Negative Fixture (No License Plate)",
            "plates": [],
            "dark": False,
            "noise": 4,
            "body": (92, 118, 86),
        },
        {
            "filename": "syn_10_distant_pb10xy3421.jpg",
            "scenario": "Distant Small Vehicle Plate",
            "plates": [("PB10XY3421", (480, 420), (145, 34), (242, 244, 247), (18, 20, 24), False, 0.0)],
            "dark": False,
            "noise": 4,
            "body": (76, 86, 102),
            "scene_kind": "distant",
        },
        {
            "filename": "syn_11_blurred_kl07cd5519.jpg",
            "scenario": "Motion-Blurred Plate (Uncertain OCR Control)",
            "plates": [("KL07CD5519", (480, 445), (275, 66), (242, 244, 247), (22, 24, 28), False, 0.0)],
            "dark": False,
            "noise": 5,
            "blur_k": 5,
            "body": (94, 72, 64),
        },
        {
            "filename": "syn_12_crowded_traffic_3plates.jpg",
            "scenario": "Crowded 3-Vehicle Traffic Scene (White + Yellow + EV)",
            "plates": [
                ("MH02AB1122", (180, 425), (175, 42), (242, 244, 247), (18, 20, 24), False, 0.0),
                ("KA01CD3344", (480, 420), (185, 44), (246, 201, 42), (18, 20, 24), False, 0.0),
                ("TN07EF5566", (785, 430), (180, 43), (28, 138, 72), (245, 248, 246), False, 0.0),
            ],
            "dark": False,
            "noise": 4,
            "body": (88, 96, 108),
            "scene_kind": "crowded3",
        },
        {
            "filename": "syn_13_angled_14deg_rj14uv9012.jpg",
            "scenario": "Steep Angled Perspective Plate (14 deg)",
            "plates": [("RJ14UV9012", (480, 445), (305, 72), (242, 244, 247), (18, 20, 24), False, 14.0)],
            "dark": False,
            "noise": 4,
            "body": (60, 68, 82),
        },
        {
            "filename": "syn_14_no_plate_bumper_taillights.jpg",
            "scenario": "Negative Hard Control (Bumper, Chrome Trim & Red Taillights)",
            "plates": [],
            "dark": False,
            "noise": 4,
            "body": (118, 122, 128),
            "scene_kind": "hard_negative_car",
        },
    ]

    records: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)

    for spec in specs:
        sk = spec.get("scene_kind")
        if spec["filename"] == "syn_08_multi_plate_scene.jpg":
            img = Image.new("RGB", (960, 640), (140, 148, 158))
            d = ImageDraw.Draw(img)
            d.rectangle([0, 320, 960, 640], fill=(75, 79, 85))
            d.rounded_rectangle([60, 180, 460, 510], radius=24, fill=(70, 82, 102), outline=(24, 26, 30), width=3)
            d.rounded_rectangle([490, 180, 890, 510], radius=24, fill=(112, 86, 74), outline=(24, 26, 30), width=3)
        elif sk == "crowded3":
            img = Image.new("RGB", (960, 640), (138, 146, 156))
            d = ImageDraw.Draw(img)
            d.rectangle([0, 300, 960, 640], fill=(72, 76, 82))
            for cx1, cx2, col in ((35, 325, (72, 84, 104)), (340, 625, (112, 88, 72)), (640, 930, (66, 94, 78))):
                d.rounded_rectangle([cx1, 210, cx2, 505], radius=20, fill=col, outline=(24, 26, 30), width=3)
                d.rectangle([cx1 + 14, 340, cx1 + 58, 385], fill=(188, 28, 32))
                d.rectangle([cx2 - 58, 340, cx2 - 14, 385], fill=(188, 28, 32))
                d.rectangle([cx1 + 78, 355, cx2 - 78, 372], fill=(210, 214, 220))
        elif sk == "distant":
            img = Image.new("RGB", (960, 640), (156, 166, 178))
            d = ImageDraw.Draw(img)
            d.rectangle([0, 280, 960, 640], fill=(82, 86, 90))
            d.rounded_rectangle([300, 260, 660, 480], radius=18, fill=spec["body"], outline=(24, 26, 30), width=3)
            d.rectangle([330, 285, 630, 350], fill=(32, 42, 54))
        elif sk == "hard_negative_car":
            img = _draw_car_scene(body_color=spec["body"], dark_scene=False)
            d = ImageDraw.Draw(img)
            # Add bright red taillights & chrome bar explicitly with ZERO plate
            d.rectangle([165, 325, 285, 385], fill=(195, 24, 32))
            d.rectangle([675, 325, 795, 385], fill=(195, 24, 32))
            d.rectangle([340, 345, 620, 368], fill=(224, 228, 232))
        elif spec["filename"] == "syn_09_negative_no_plate.jpg":
            img = Image.new("RGB", (960, 640), (150, 180, 210))
            d = ImageDraw.Draw(img)
            d.rectangle([0, 380, 960, 640], fill=(82, 110, 74))
            d.ellipse([700, 70, 810, 180], fill=(248, 224, 130))
        else:
            img = _draw_car_scene(body_color=spec["body"], dark_scene=spec["dark"])

        objs: List[Dict[str, Any]] = []
        for ptext, center, size, bg_c, txt_c, two_line, ang in spec["plates"]:
            bbox = _draw_synthetic_plate_on_vehicle(img, ptext, center, size, bg_c, txt_c, two_line=two_line, angle_deg=ang)
            objs.append({"label": "number_plate", "bbox": bbox, "plate_text": ptext})

        arr = np.array(img, dtype=np.int16)
        if spec["dark"]:
            arr = (arr * 0.62).astype(np.int16)
        if spec["noise"] > 0:
            noise = rng.normal(0, spec["noise"], arr.shape).astype(np.int16)
            arr = arr + noise
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        if spec.get("blur_k"):
            k = int(spec["blur_k"])
            arr = cv2.GaussianBlur(arr, (k, k), sigmaX=1.6)

        out_path = syn_dir / spec["filename"]
        Image.fromarray(arr).save(out_path, quality=92)
        records.append(
            {
                "id": Path(spec["filename"]).stem,
                "scenario": spec["scenario"],
                "synthetic": True,
                "image_path": str(out_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "width": 960,
                "height": 640,
                "objects": objs,
            }
        )

    # Mirror challenging samples cleanly to frontend/public/samples so UI buttons can load them directly
    pub_samples = BASE_DIR / "frontend" / "public" / "samples"
    if pub_samples.exists():
        for rec in records:
            shutil.copy2(BASE_DIR / rec["image_path"], pub_samples / Path(rec["image_path"]).name)

    manifest_path = ANN_DIR / "synthetic_manifest.json"
    payload = {
        "dataset_name": "Controlled Synthetic Indian Plate Test Fixtures",
        "source": "Generated locally via Pillow/NumPy for deterministic unit & E2E testing",
        "synthetic": True,
        "notes": "Synthetic fixtures are strictly separated from real-world evaluation metrics.",
        "total_images": len(records),
        "records": records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    dc = prepare_datacluster_manifest()
    zn = prepare_zenitsu09_eval_subset(max_unique=200)
    syn = prepare_synthetic_test_fixtures()
    print(f"DataCluster manifest: {dc.get('total_images', 0)} images, {dc.get('total_boxes', 0)} boxes, {dc.get('boxes_with_text_gt', 0)} with text GT")
    print(f"Zenitsu09 OCR subset: {zn.get('deduplicated_eval_samples', 0)} deduplicated crops")
    print(f"Synthetic fixtures: {syn.get('total_images', 0)} scenes")


if __name__ == "__main__":
    main()
