"""Canonical two-hand landmark normalization + MediaPipe Tasks HandLandmarker helper.

Why midpoint-relative + scale-normalized?
Indian Sign Language (ISL) uses BOTH hands for most alphabets (A-Z) and many words.
Normalizing each hand around its *own* wrist destroys the relative position between
the two hands. Instead:
  - When BOTH hands are present: translate relative to the midpoint of both wrists,
    and scale by the average palm size (wrist -> middle finger MCP).
  - When ONE hand is present: translate relative to that hand's wrist,
    and scale by its palm size.
  - Append [left_present, right_present] flags so models explicitly distinguish
    one-handed vs two-handed signs.

Uses `mediapipe.tasks.vision.HandLandmarker` (compatible with MediaPipe 1.x+),
matching the exact same model used in the browser frontend!
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from ml.config import COORDS_PER_HAND, FEATURE_DIM, NUM_LANDMARKS, PROJECT_ROOT, SEQUENCE_LENGTH

EPS = 1e-6
TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
TASK_MODEL_PATH = PROJECT_ROOT / "ml" / "assets" / "hand_landmarker.task"


def ensure_hand_landmarker_model() -> Path:
    """Download MediaPipe's official hand_landmarker.task model once if missing."""
    if TASK_MODEL_PATH.exists():
        return TASK_MODEL_PATH
    TASK_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe HandLandmarker model to {TASK_MODEL_PATH} ...")
    urllib.request.urlretrieve(TASK_MODEL_URL, TASK_MODEL_PATH)
    return TASK_MODEL_PATH


def create_hand_landmarker(
    mode: str = "IMAGE",
    num_hands: int = 2,
    min_confidence: float = 0.35,
):
    """Create a MediaPipe Tasks HandLandmarker (`IMAGE` or `VIDEO` mode)."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = ensure_hand_landmarker_model()
    running_mode = (
        vision.RunningMode.VIDEO if mode.upper() == "VIDEO" else vision.RunningMode.IMAGE
    )
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=running_mode,
        num_hands=num_hands,
        min_hand_detection_confidence=min_confidence,
        min_hand_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
    )
    return vision.HandLandmarker.create_from_options(options), mp


def _palm_size(hand: np.ndarray) -> float:
    """Euclidean distance from wrist (0) to middle finger MCP (9)."""
    return float(np.linalg.norm(hand[9] - hand[0]))


def normalize_two_hands(
    left: np.ndarray | None,
    right: np.ndarray | None,
) -> np.ndarray:
    """Normalize left and right (21, 3) landmark arrays into a 128-dim float32 vector."""
    left_arr = np.asarray(left, dtype=np.float32) if left is not None else None
    right_arr = np.asarray(right, dtype=np.float32) if right is not None else None

    left_present = left_arr is not None and left_arr.shape == (NUM_LANDMARKS, 3)
    right_present = right_arr is not None and right_arr.shape == (NUM_LANDMARKS, 3)

    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    if not left_present and not right_present:
        return out

    if left_present and right_present:
        anchor = 0.5 * (left_arr[0] + right_arr[0])
        scale = 0.5 * (_palm_size(left_arr) + _palm_size(right_arr))
    elif left_present:
        anchor = left_arr[0]
        scale = _palm_size(left_arr)
    else:
        assert right_arr is not None
        anchor = right_arr[0]
        scale = _palm_size(right_arr)

    if scale < EPS:
        scale = 1.0

    if left_present:
        out[:COORDS_PER_HAND] = ((left_arr - anchor) / scale).reshape(-1)
        out[COORDS_PER_HAND * 2] = 1.0

    if right_present:
        out[COORDS_PER_HAND : COORDS_PER_HAND * 2] = ((right_arr - anchor) / scale).reshape(-1)
        out[COORDS_PER_HAND * 2 + 1] = 1.0

    return out


def extract_from_task_result(result) -> np.ndarray:
    """Convert MediaPipe Tasks `HandLandmarkerResult` into a canonical 128-dim vector."""
    left = None
    right = None

    hand_landmarks_list = getattr(result, "hand_landmarks", None) or []
    handedness_list = getattr(result, "handedness", None) or []

    for idx, hand_lms in enumerate(hand_landmarks_list):
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
        label = ""
        if idx < len(handedness_list) and handedness_list[idx]:
            label = handedness_list[idx][0].category_name or ""

        if label == "Left":
            if left is None:
                left = coords
            elif right is None:
                right = coords
        elif label == "Right":
            if right is None:
                right = coords
            elif left is None:
                left = coords
        elif left is None:
            left = coords
        elif right is None:
            right = coords

    return normalize_two_hands(left, right)


def resample_sequence(frames: np.ndarray, target_len: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Resample a (T, D) landmark sequence to exactly (target_len, D)."""
    frames = np.asarray(frames, dtype=np.float32)
    t = frames.shape[0]
    if t == 0:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    if t == target_len:
        return frames
    if t == 1:
        return np.repeat(frames, target_len, axis=0)

    indices = np.linspace(0, t - 1, target_len)
    lo = np.floor(indices).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    alpha = (indices - lo)[:, None].astype(np.float32)
    return (1.0 - alpha) * frames[lo] + alpha * frames[hi]
