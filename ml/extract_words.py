"""Extract canonical (SEQUENCE_LENGTH, 128) landmark sequences for dynamic ISL words.

Expects videos arranged as:
    data/raw/words/<WordName>/*.mp4|.mov|.avi|.webm

No synthetic augmentation happens here! Saving ONLY real extracted sequences guarantees
that train/val/test splits in `train_words.py` never leak copies of the same video.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import PROCESSED_DIR, RAW_WORDS_DIR, SEQUENCE_LENGTH
from ml.landmarks import create_hand_landmarker, extract_from_task_result, resample_sequence

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}


def extract_video_sequence(
    video_path: Path,
    landmarker,
    mp,
    target_len: int = SEQUENCE_LENGTH,
    ts_offset_ms: int = 0,
) -> tuple[np.ndarray | None, int]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, ts_offset_ms

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_ms = max(1, int(round(1000.0 / fps)))
    ts_ms = ts_offset_ms

    frames: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect_for_video(mp_img, ts_ms)
        ts_ms += step_ms
        vec = extract_from_task_result(results)
        if vec[-2] != 0.0 or vec[-1] != 0.0:
            frames.append(vec)
    cap.release()

    if len(frames) < 5:
        return None, ts_ms + step_ms

    return resample_sequence(np.stack(frames), target_len=target_len), ts_ms + step_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ISL word video sequences to .npz")
    parser.add_argument("--input", type=Path, default=RAW_WORDS_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "words.npz")
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--min-videos", type=int, default=2, help="Skip classes with fewer valid videos")
    args = parser.parse_args()

    class_dirs = sorted([d for d in args.input.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"No word folders found in {args.input}")

    if args.max_classes:
        class_dirs = class_dirs[: args.max_classes]

    sequences: list[np.ndarray] = []
    targets: list[int] = []
    kept_labels: list[str] = []

    landmarker, mp = create_hand_landmarker(mode="VIDEO", num_hands=2, min_confidence=0.35)
    ts_cursor = 0
    try:
        for class_dir in class_dirs:
            video_files = sorted([p for p in class_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS])
            class_seqs: list[np.ndarray] = []
            for vpath in video_files:
                seq, ts_cursor = extract_video_sequence(
                    vpath, landmarker, mp, target_len=args.sequence_length, ts_offset_ms=ts_cursor
                )
                if seq is not None:
                    class_seqs.append(seq)

            if len(class_seqs) < args.min_videos:
                print(f"[SKIP] {class_dir.name}: only {len(class_seqs)} valid videos (< {args.min_videos})")
                continue

            class_idx = len(kept_labels)
            kept_labels.append(class_dir.name)
            sequences.extend(class_seqs)
            targets.extend([class_idx] * len(class_seqs))
            print(f"[OK]   {class_dir.name}: kept {len(class_seqs)}/{len(video_files)} videos")
    finally:
        landmarker.close()

    if not sequences:
        raise RuntimeError("No valid word sequences extracted!")

    X = np.stack(sequences).astype(np.float32)
    y = np.array(targets, dtype=np.int64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X=X, y=y, labels=np.array(kept_labels))
    print(f"\nSaved {X.shape} sequences across {len(kept_labels)} classes to {args.output}")


if __name__ == "__main__":
    main()
