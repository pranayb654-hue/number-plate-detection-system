from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List

import yaml


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_KEREM_DIR = BASE_DIR / "data" / "raw" / "keremberke_lp"
OUT_YOLO_DIR = BASE_DIR / "data" / "datasets" / "plate_yolo"


def convert_coco_split_to_yolo(zip_path: Path, split_name: str, out_root: Path) -> Dict[str, int]:
    img_out = out_root / split_name / "images"
    lbl_out = out_root / split_name / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        ann_name = next((n for n in names if n.endswith("_annotations.coco.json")), None)
        if not ann_name:
            raise FileNotFoundError(f"COCO annotation JSON not found inside {zip_path}")

        coco = json.loads(zf.read(ann_name).decode("utf-8"))
        prefix = ann_name.rsplit("/", 1)[0] + "/" if "/" in ann_name else ""

        id_to_img = {im["id"]: im for im in coco.get("images", [])}
        anns_by_img: Dict[int, List[dict]] = {im_id: [] for im_id in id_to_img}
        for ann in coco.get("annotations", []):
            im_id = ann.get("image_id")
            if im_id in anns_by_img:
                anns_by_img[im_id].append(ann)

        written_images = 0
        written_boxes = 0
        multi_plate_images = 0

        for im_id, im_meta in id_to_img.items():
            fname = im_meta["file_name"]
            w = float(im_meta.get("width", 0) or 0)
            h = float(im_meta.get("height", 0) or 0)
            if w <= 1 or h <= 1:
                continue

            src_member = prefix + fname if (prefix + fname) in names else fname
            if src_member not in names:
                continue

            safe_stem = Path(fname).stem
            ext = Path(fname).suffix.lower() or ".jpg"
            dst_img = img_out / f"{safe_stem}{ext}"
            dst_lbl = lbl_out / f"{safe_stem}.txt"

            with zf.open(src_member) as src_f, dst_img.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f)

            lines: List[str] = []
            for ann in anns_by_img.get(im_id, []):
                bbox = ann.get("bbox", [])
                if len(bbox) != 4:
                    continue
                bx, by, bw, bh = [float(v) for v in bbox]
                if bw <= 1.0 or bh <= 1.0:
                    continue
                cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
                cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
                nw = max(0.001, min(1.0, bw / w))
                nh = max(0.001, min(1.0, bh / h))
                lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            written_images += 1
            written_boxes += len(lines)
            if len(lines) >= 2:
                multi_plate_images += 1

    return {
        "images": written_images,
        "boxes": written_boxes,
        "multi_plate_images": multi_plate_images,
    }


def main() -> None:
    if OUT_YOLO_DIR.exists():
        shutil.rmtree(OUT_YOLO_DIR)
    OUT_YOLO_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in ("train", "valid", "test"):
        zpath = RAW_KEREM_DIR / f"{split}.zip"
        if not zpath.exists():
            raise FileNotFoundError(f"Missing dataset split zip: {zpath}")
        stats = convert_coco_split_to_yolo(zpath, split, OUT_YOLO_DIR)
        summary[split] = stats
        print(f"[{split}] {stats}")

    data_yaml = {
        "path": str(OUT_YOLO_DIR.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["license_plate"],
    }
    (OUT_YOLO_DIR / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (OUT_YOLO_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Prepared YOLO dataset at:", OUT_YOLO_DIR)


if __name__ == "__main__":
    main()
