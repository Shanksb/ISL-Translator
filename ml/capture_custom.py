"""Optional webcam collector to capture custom ISL alphabet or word landmark samples.

Appends new samples cleanly to `data/processed/custom_alphabets.npz` or
`data/processed/custom_words.npz` so you can combine them with public datasets
or quickly train a personal demo model.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import PROCESSED_DIR, SEQUENCE_LENGTH
from ml.landmarks import create_hand_landmarker, extract_from_task_result, resample_sequence


def append_to_npz(path: Path, new_X: np.ndarray, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data = np.load(path, allow_pickle=True)
        X = data["X"]
        y = data["y"]
        labels = [str(l) for l in data["labels"].tolist()]
    else:
        X = None
        y = np.array([], dtype=np.int64)
        labels = []

    if label in labels:
        class_idx = labels.index(label)
    else:
        class_idx = len(labels)
        labels.append(label)

    new_y = np.full(len(new_X), class_idx, dtype=np.int64)
    X_out = new_X.astype(np.float32) if X is None else np.concatenate([X, new_X.astype(np.float32)], axis=0)
    y_out = np.concatenate([y, new_y], axis=0)

    np.savez_compressed(path, X=X_out, y=y_out, labels=np.array(labels))
    print(f"Saved +{len(new_X)} samples for '{label}' -> {path} (total: {len(X_out)} across {len(labels)} classes)")


def capture_alphabets(label: str, count: int, out_path: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(0)
    landmarker, mp = create_hand_landmarker(mode="VIDEO", num_hands=2, min_confidence=0.35)

    samples: list[np.ndarray] = []
    recording = False
    ts_ms = 0

    print(f"Hold sign '{label}'. Press SPACE to start/pause recording, Q to quit & save.")
    try:
        while cap.isOpened() and len(samples) < count:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect_for_video(mp_img, ts_ms)
            ts_ms += 33

            display = cv2.flip(frame, 1)
            vec = extract_from_task_result(results)
            has_hand = vec[-2] != 0.0 or vec[-1] != 0.0

            if recording and has_hand:
                samples.append(vec)

            hands_count = int(vec[-2] + vec[-1])
            status = f"REC {len(samples)}/{count}" if recording else f"PAUSED {len(samples)}/{count} (SPACE)"
            cv2.putText(display, f"{label} | {hands_count}H | {status}", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2)
            cv2.imshow("ISL Capture - Alphabet", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()

    if samples:
        append_to_npz(out_path, np.stack(samples), label)


def capture_words(label: str, count: int, out_path: Path, seq_len: int = SEQUENCE_LENGTH) -> None:
    import cv2

    cap = cv2.VideoCapture(0)
    landmarker, mp = create_hand_landmarker(mode="VIDEO", num_hands=2, min_confidence=0.35)

    clips: list[np.ndarray] = []
    ts_ms = 0
    print(f"Recording {count} clips for word '{label}'. Press SPACE for each clip, Q to quit & save.")
    try:
        while cap.isOpened() and len(clips) < count:
            ok, frame = cap.read()
            if not ok:
                break
            display = cv2.flip(frame, 1)
            cv2.putText(
                display,
                f"{label} | Clips {len(clips)}/{count} (SPACE to record)",
                (15, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 180),
                2,
            )
            cv2.imshow("ISL Capture - Word", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != ord(" "):
                continue

            start = time.time()
            while time.time() - start < 0.8:
                ok, frame = cap.read()
                if not ok:
                    break
                d = cv2.flip(frame, 1)
                cv2.putText(d, "GET READY...", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 3)
                cv2.imshow("ISL Capture - Word", d)
                cv2.waitKey(1)

            frames: list[np.ndarray] = []
            for _ in range(seq_len):
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = landmarker.detect_for_video(mp_img, ts_ms)
                ts_ms += 33
                vec = extract_from_task_result(results)
                if vec[-2] != 0.0 or vec[-1] != 0.0:
                    frames.append(vec)
                d = cv2.flip(frame, 1)
                cv2.putText(
                    d,
                    f"RECORDING {len(frames)}/{seq_len}",
                    (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 80, 255),
                    3,
                )
                cv2.imshow("ISL Capture - Word", d)
                cv2.waitKey(1)

            if len(frames) >= 5:
                clips.append(resample_sequence(np.stack(frames), target_len=seq_len))
                print(f"Captured clip {len(clips)}/{count}")
            else:
                print("Skipped clip (too few hand frames detected)")
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()

    if clips:
        append_to_npz(out_path, np.stack(clips), label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture custom ISL landmark samples via webcam")
    parser.add_argument("--task", choices=("alphabet", "word"), required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    if args.task == "alphabet":
        capture_alphabets(args.label, args.samples, PROCESSED_DIR / "custom_alphabets.npz")
    else:
        capture_words(args.label, args.samples, PROCESSED_DIR / "custom_words.npz")


if __name__ == "__main__":
    main()
