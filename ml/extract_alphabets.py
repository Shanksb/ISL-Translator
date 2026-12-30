"""Extract canonical 128-dim landmarks for ISL alphabets (A-Z).

Supports two input modes:
  1. images: folder structure data/raw/alphabets/<LABEL>/*.jpg|png|webp
  2. csv:    pre-extracted Kaggle landmark CSV (auto-detects label column and 63/126 coord cols)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import COORDS_PER_HAND, FEATURE_DIM, NUM_LANDMARKS, PROCESSED_DIR, RAW_ALPHABETS_DIR
from ml.landmarks import create_hand_landmarker, extract_from_task_result, normalize_two_hands

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def extract_from_images(input_dir: Path, max_per_class: int | None = None, max_side: int = 768) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import cv2

    class_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"No class folders found in {input_dir}")

    labels = [d.name for d in class_dirs]
    features: list[np.ndarray] = []
    targets: list[int] = []
    seen_hashes: set[str] = set()
    total_dupes = 0

    landmarker, mp = create_hand_landmarker(mode="IMAGE", num_hands=2, min_confidence=0.35)
    try:
        for class_idx, class_dir in enumerate(class_dirs):
            img_files = sorted([p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
            if max_per_class:
                img_files = img_files[:max_per_class]

            kept = 0
            dupes = 0
            for img_path in img_files:
                raw_bytes = img_path.read_bytes()
                digest = hashlib.md5(raw_bytes).hexdigest()
                if digest in seen_hashes:
                    dupes += 1
                    total_dupes += 1
                    continue
                seen_hashes.add(digest)

                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue

                h, w = bgr.shape[:2]
                if max(h, w) > max_side:
                    scale = max_side / max(h, w)
                    bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = landmarker.detect(mp_img)
                vec = extract_from_task_result(results)
                if vec[-2] == 0.0 and vec[-1] == 0.0:
                    continue
                features.append(vec)
                targets.append(class_idx)
                kept += 1

            print(
                f"[{class_idx + 1:2d}/{len(class_dirs)}] {class_dir.name}: "
                f"kept {kept}/{len(img_files) - dupes} unique (skipped {dupes} dupes)"
            )
    finally:
        landmarker.close()

    if total_dupes:
        print(f"Total exact duplicate images skipped: {total_dupes}")

    if not features:
        raise RuntimeError("No hand landmarks detected in any image!")

    return np.stack(features).astype(np.float32), np.array(targets, dtype=np.int64), labels


def extract_from_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    label_col = None
    for candidate in ("label", "Label", "class", "Class", "target", "sign"):
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[0]

    coord_cols = [c for c in df.columns if c != label_col]
    n_coords = len(coord_cols)
    if n_coords not in (COORDS_PER_HAND, COORDS_PER_HAND * 2):
        raise ValueError(
            f"Expected {COORDS_PER_HAND} (1 hand) or {COORDS_PER_HAND * 2} (2 hands) "
            f"coordinate columns in CSV, found {n_coords}."
        )

    labels = sorted(df[label_col].astype(str).unique().tolist())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    raw_vals = df[coord_cols].to_numpy(dtype=np.float32)
    features = np.zeros((len(df), FEATURE_DIM), dtype=np.float32)

    for i, row in enumerate(raw_vals):
        if n_coords == COORDS_PER_HAND:
            hand = row.reshape(NUM_LANDMARKS, 3)
            left = hand if np.any(hand != 0) else None
            right = None
        else:
            lh = row[:COORDS_PER_HAND].reshape(NUM_LANDMARKS, 3)
            rh = row[COORDS_PER_HAND:].reshape(NUM_LANDMARKS, 3)
            left = lh if np.any(lh != 0) else None
            right = rh if np.any(rh != 0) else None
        features[i] = normalize_two_hands(left, right)

    targets = df[label_col].astype(str).map(label_to_idx).to_numpy(dtype=np.int64)
    print(f"Loaded {len(features)} samples across {len(labels)} classes from {csv_path.name}")
    return features, targets, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ISL alphabet landmarks to .npz")
    parser.add_argument("--mode", choices=("images", "csv"), default="images")
    parser.add_argument("--input", type=Path, default=RAW_ALPHABETS_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "alphabets.npz")
    parser.add_argument("--max-per-class", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "images":
        X, y, labels = extract_from_images(args.input, max_per_class=args.max_per_class)
    else:
        X, y, labels = extract_from_csv(args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X=X, y=y, labels=np.array(labels))
    print(f"\nSaved {X.shape} landmarks to {args.output}")


if __name__ == "__main__":
    main()
