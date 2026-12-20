from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent.parent.parent
SRC_YOLO_DIR = BASE_DIR / "data" / "datasets" / "plate_yolo"
CURATED_DIR = BASE_DIR / "data" / "datasets" / "plate_yolo_curated"

RNG = random.Random(20261220)
NP_RNG = np.random.default_rng(20261220)

INDIAN_STATE_CODES = [
    "MH", "DL", "KA", "TN", "AP", "TS", "GJ", "RJ", "UP", "HR",
    "WB", "KL", "MP", "PB", "OD", "CG", "JH", "BR", "GA", "UK",
]


def _load_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _random_indian_plate_text(rng: random.Random) -> Tuple[str, str]:
    st = rng.choice(INDIAN_STATE_CODES)
    rto = f"{rng.randint(1, 79):02d}"
    letters = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=rng.choice([1, 2, 2])))
    nums = f"{rng.randint(100, 9999):04d}"
    if rng.random() < 0.14:
        yr = f"{rng.randint(21, 26):02d}"
        line1 = f"{yr} BH"
        line2 = f"{nums} {letters[:2]}"
        return f"{line1} {line2}", f"{line1}\n{line2}"
    full = f"{st} {rto} {letters} {nums}"
    two = f"{st} {rto}\n{letters} {nums}"
    return full, two


def _parse_label_file(label_path: Path) -> List[Tuple[float, float, float, float]]:
    boxes: List[Tuple[float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = map(float, parts[:5])
        if w > 0.004 and h > 0.004:
            boxes.append((xc, yc, w, h))
    return boxes


def _inspect_real_split(split: str) -> List[Dict]:
    img_dir = SRC_YOLO_DIR / split / "images"
    lbl_dir = SRC_YOLO_DIR / split / "labels"
    entries: List[Dict] = []

    img_map: Dict[str, Path] = {}
    for entry in os.scandir(img_dir):
        if entry.is_file():
            img_map[Path(entry.name).stem] = Path(entry.path)

    for lbl_entry in sorted(os.scandir(lbl_dir), key=lambda e: e.name):
        if not lbl_entry.name.endswith(".txt"):
            continue
        stem = Path(lbl_entry.name).stem
        img_path = img_map.get(stem)
        if img_path is None:
            continue
        boxes = _parse_label_file(Path(lbl_entry.path))
        if not boxes:
            continue
        ars = [w / max(h, 1e-6) for _, _, w, h in boxes]
        ws = [w for _, _, w, _ in boxes]
        hs = [h for _, _, _, h in boxes]
        entries.append(
            {
                "stem": stem,
                "img_path": img_path,
                "lbl_path": Path(lbl_entry.path),
                "num_boxes": len(boxes),
                "min_w": min(ws),
                "max_w": max(ws),
                "min_h": min(hs),
                "min_ar": min(ars),
                "is_multi": len(boxes) >= 2,
                "has_two_line": any(0.6 <= ar < 2.25 for ar in ars),
                "has_small": min(ws) < 0.14 or min(hs) < 0.08,
                "is_medium": 0.14 <= min(ws) < 0.35,
            }
        )
    return entries


def _stratified_select(entries: List[Dict], targets: Dict[str, int], take_all_multi: bool = True) -> Tuple[List[Dict], Dict[str, int]]:
    picked: Dict[str, Dict] = {}
    counts: Dict[str, int] = Counter()

    multi = [e for e in entries if e["is_multi"]]
    RNG.shuffle(multi)
    limit_multi = len(multi) if take_all_multi else min(len(multi), targets.get("multi", len(multi)))
    for e in multi[:limit_multi]:
        picked[e["stem"]] = e
        counts["multi"] += 1

    buckets = [
        ("small", [e for e in entries if e["has_small"] and e["stem"] not in picked]),
        ("two_line", [e for e in entries if e["has_two_line"] and e["stem"] not in picked]),
        ("medium", [e for e in entries if e["is_medium"] and e["stem"] not in picked]),
        ("other", [e for e in entries if e["stem"] not in picked]),
    ]
    for name, pool in buckets:
        RNG.shuffle(pool)
        quota = targets.get(name, 0)
        taken = 0
        for e in pool:
            if taken >= quota:
                break
            if e["stem"] not in picked:
                picked[e["stem"]] = e
                counts[name] += 1
                taken += 1

    return list(picked.values()), dict(counts)


def _copy_and_resize_real(items: List[Dict], dst_split: str, max_dim: int = 800) -> int:
    dst_img_dir = CURATED_DIR / dst_split / "images"
    dst_lbl_dir = CURATED_DIR / dst_split / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for item in items:
        im = cv2.imread(str(item["img_path"]))
        if im is None:
            continue
        h, w = im.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            im = cv2.resize(im, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        out_img = dst_img_dir / f"real_{item['stem']}.jpg"
        cv2.imwrite(str(out_img), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.copy2(item["lbl_path"], dst_lbl_dir / f"real_{item['stem']}.txt")
        written += 1
    return written


def _render_indian_plate_patch(style: str, two_line: bool, text_single: str, text_two: str) -> np.ndarray:
    if style == "yellow":
        bg, fg = (22, 195, 245), (18, 22, 26)
    elif style == "green_ev":
        bg, fg = (52, 125, 28), (242, 246, 242)
    elif style == "black_taxi":
        bg, fg = (26, 28, 30), (28, 205, 242)
    else:
        bg, fg = (242, 244, 246), (18, 20, 24)

    pw, ph = (190, 108) if two_line else (276, 62)
    pil_img = Image.new("RGB", (pw, ph), (bg[2], bg[1], bg[0]))
    draw = ImageDraw.Draw(pil_img)

    # Plate metallic bevel + IND blue strip on HSRP white/yellow plates
    draw.rectangle([1, 1, pw - 2, ph - 2], outline=(55, 60, 68), width=2)
    text_x0 = 14
    if style in ("white", "yellow"):
        strip_w = max(14, int(pw * 0.085))
        draw.rectangle([3, 3, strip_w, ph - 4], fill=(24, 68, 172))
        text_x0 = strip_w + 8

    if two_line:
        fnt = _load_font(33)
        lines = text_two.split("\n")
        draw.text((text_x0, 10), lines[0], fill=(fg[2], fg[1], fg[0]), font=fnt)
        draw.text((text_x0, 56), lines[1], fill=(fg[2], fg[1], fg[0]), font=fnt)
    else:
        fnt = _load_font(34)
        draw.text((text_x0, 13), text_single, fill=(fg[2], fg[1], fg[0]), font=fnt)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _draw_vehicle_with_distractors(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    vw: int,
    vh: int,
    body_bgr: Tuple[int, int, int],
    plate_bgr: np.ndarray | None,
    plate_scale_w: float,
    rng: random.Random,
) -> Tuple[float, float, float, float] | None:
    H, W = canvas.shape[:2]
    x2, y2 = min(W - 1, x1 + vw), min(H - 1, y1 + vh)
    if x2 - x1 < 60 or y2 - y1 < 50:
        return None

    # Car silhouette + cabin roof + rear window + bumper + chrome bar + red taillights (realistic distractors!)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), body_bgr, -1)
    win_y1 = y1 + int(vh * 0.08)
    win_y2 = y1 + int(vh * 0.36)
    cv2.rectangle(canvas, (x1 + int(vw * 0.14), win_y1), (x2 - int(vw * 0.14), win_y2), (38, 42, 48), -1)

    # Taillights (red/amber distractors on left and right)
    tl_y1, tl_y2 = y1 + int(vh * 0.40), y1 + int(vh * 0.56)
    tl_w = max(14, int(vw * 0.14))
    cv2.rectangle(canvas, (x1 + 6, tl_y1), (x1 + 6 + tl_w, tl_y2), (24, 32, 188), -1)
    cv2.rectangle(canvas, (x2 - 6 - tl_w, tl_y1), (x2 - 6, tl_y2), (24, 32, 188), -1)
    cv2.rectangle(canvas, (x1 + 6, tl_y1 + 4), (x1 + 6 + tl_w // 2, tl_y1 + (tl_y2 - tl_y1) // 2), (185, 210, 235), -1)
    cv2.rectangle(canvas, (x2 - 6 - tl_w // 2, tl_y1 + 4), (x2 - 6, tl_y1 + (tl_y2 - tl_y1) // 2), (185, 210, 235), -1)

    # Chrome trim / grille slat / bumper (classic OpenCV false-positive bait!)
    chrome_y = y1 + int(vh * 0.46)
    cv2.rectangle(canvas, (x1 + int(vw * 0.25), chrome_y), (x2 - int(vw * 0.25), chrome_y + max(5, vh // 18)), (215, 218, 222), -1)
    bmp_y = y1 + int(vh * 0.78)
    cv2.rectangle(canvas, (x1, bmp_y), (x2, y2), (34, 36, 40), -1)
    # Cab roof/bumper decal text distractor on some vehicles (must NOT be labeled as plate!)
    if rng.random() < 0.45:
        cv2.putText(canvas, "CAB TAXI", (x1 + int(vw * 0.25), y1 + int(vh * 0.16)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)

    if plate_bgr is None:
        return None

    ph0, pw0 = plate_bgr.shape[:2]
    target_pw = max(36, int(vw * plate_scale_w))
    target_ph = max(14, int(round(target_pw * (ph0 / pw0))))
    if target_pw >= vw * 0.85 or target_ph >= vh * 0.42:
        return None

    px = x1 + (vw - target_pw) // 2 + rng.randint(-max(2, vw // 24), max(2, vw // 24))
    py = y1 + int(vh * rng.uniform(0.54, 0.68))
    px = max(2, min(W - target_pw - 2, px))
    py = max(2, min(H - target_ph - 2, py))

    # Optional mild perspective skew / tilt
    resized = cv2.resize(plate_bgr, (target_pw, target_ph), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.65:
        dx = rng.randint(-max(2, target_pw // 18), max(2, target_pw // 18))
        dy = rng.randint(-max(1, target_ph // 12), max(1, target_ph // 12))
        src = np.float32([[0, 0], [target_pw, 0], [target_pw, target_ph], [0, target_ph]])
        dst = np.float32([
            [max(0, dx), max(0, dy)],
            [target_pw - max(0, -dx), max(0, -dy)],
            [target_pw - max(0, dx), target_ph - max(0, dy)],
            [max(0, -dx), target_ph - max(0, -dy)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(resized, M, (target_pw, target_ph), borderMode=cv2.BORDER_REPLICATE)
    else:
        warped = resized

    canvas[py : py + target_ph, px : px + target_pw] = warped
    xc = (px + target_pw * 0.5) / W
    yc = (py + target_ph * 0.5) / H
    nw = target_pw / W
    nh = target_ph / H
    return (xc, yc, nw, nh)


def _generate_indian_domain_scenes(num_pos: int = 120, num_neg: int = 24) -> int:
    dst_img_dir = CURATED_DIR / "train" / "images"
    dst_lbl_dir = CURATED_DIR / "train" / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    car_colors = [
        (178, 182, 186),  # silver cab
        (58, 66, 84),     # brown/Bronze cab
        (46, 52, 62),     # charcoal
        (220, 224, 228),  # pearl white
        (42, 178, 212),   # kaali-peeli yellow top
        (124, 72, 48),    # slate blue
        (36, 44, 140),    # dark red
    ]
    styles = ["yellow", "white", "yellow", "white", "green_ev", "black_taxi"]

    created = 0
    for idx in range(num_pos + num_neg):
        is_neg = idx >= num_pos
        W, H = RNG.choice([(768, 432), (800, 480), (640, 360), (720, 480)])
        # Asphalt road + horizon background gradient + texture
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        sky_h = int(H * RNG.uniform(0.18, 0.34))
        canvas[:sky_h] = RNG.choice([(145, 138, 128), (95, 92, 88), (42, 44, 48)])
        canvas[sky_h:] = RNG.choice([(74, 76, 78), (58, 60, 62), (40, 42, 46)])
        noise = NP_RNG.integers(-14, 15, size=(H, W, 3), dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        boxes: List[Tuple[float, float, float, float]] = []
        n_cars = RNG.randint(2, 4)
        # Left-to-right non-overlapping / lightly overlapping vehicles at varied depth
        slot_w = W // n_cars
        for c_idx in range(n_cars):
            vw = int(slot_w * RNG.uniform(0.72, 0.96))
            vh = int(vw * RNG.uniform(0.66, 0.88))
            x1 = max(4, min(W - vw - 4, c_idx * slot_w + RNG.randint(4, max(6, slot_w - vw))))
            y1 = max(sky_h - 10, min(H - vh - 6, int(H * RNG.uniform(0.22, 0.44))))
            color = RNG.choice(car_colors)

            if is_neg:
                plate_patch = None
            else:
                two_line = RNG.random() < 0.25
                style = RNG.choice(styles)
                s_txt, t_txt = _random_indian_plate_text(RNG)
                plate_patch = _render_indian_plate_patch(style, two_line, s_txt, t_txt)

            box = _draw_vehicle_with_distractors(
                canvas=canvas,
                x1=x1,
                y1=y1,
                vw=vw,
                vh=vh,
                body_bgr=color,
                plate_bgr=plate_patch,
                plate_scale_w=RNG.uniform(0.22, 0.36),
                rng=RNG,
            )
            if box is not None:
                boxes.append(box)

        # Realistic lighting / blur / JPEG degradation on a subset
        mode = idx % 5
        if mode == 1:  # low-light
            canvas = np.clip(canvas.astype(np.float32) * RNG.uniform(0.45, 0.65), 0, 255).astype(np.uint8)
        elif mode == 2:  # mild motion/focus softness
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.85)
        elif mode == 3:  # high-contrast sunlight
            canvas = np.clip(canvas.astype(np.float32) * 1.15 + 12, 0, 255).astype(np.uint8)

        stem = f"in_synth_{'neg_' if is_neg else ''}{idx:04d}"
        cv2.imwrite(str(dst_img_dir / f"{stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, RNG.choice([68, 78, 88, 92])])
        lbl_lines = [f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}" for xc, yc, nw, nh in boxes]
        (dst_lbl_dir / f"{stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")
        created += 1

    return created


def main() -> None:
    if CURATED_DIR.exists():
        shutil.rmtree(CURATED_DIR)

    train_entries = _inspect_real_split("train")
    valid_entries = _inspect_real_split("valid")

    train_real, train_counts = _stratified_select(
        train_entries,
        targets={"multi": len(train_entries), "small": 130, "two_line": 70, "medium": 54, "other": 0},
        take_all_multi=True,
    )
    valid_real, valid_counts = _stratified_select(
        valid_entries,
        targets={"multi": len(valid_entries), "small": 50, "two_line": 35, "medium": 33, "other": 0},
        take_all_multi=True,
    )

    n_train_real = _copy_and_resize_real(train_real, "train", max_dim=800)
    n_valid_real = _copy_and_resize_real(valid_real, "valid", max_dim=800)
    n_train_synth = _generate_indian_domain_scenes(num_pos=84, num_neg=16)

    data_yaml = CURATED_DIR / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {CURATED_DIR.resolve().as_posix()}",
                "train: train/images",
                "val: valid/images",
                f"test: {(SRC_YOLO_DIR / 'test' / 'images').resolve().as_posix()}",
                "nc: 1",
                "names:",
                "- license_plate",
            ]
        ),
        encoding="utf-8",
    )

    summary = {
        "train_real_images": n_train_real,
        "train_real_buckets": train_counts,
        "train_indian_synthetic_and_negatives": n_train_synth,
        "train_total_images": n_train_real + n_train_synth,
        "valid_pure_real_images": n_valid_real,
        "valid_real_buckets": valid_counts,
        "held_out_test_real_images": len(list((SRC_YOLO_DIR / "test" / "images").glob("*"))),
        "held_out_datacluster_indian_images": 47,
        "data_yaml": str(data_yaml),
    }
    (CURATED_DIR / "curated_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
