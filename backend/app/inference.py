"""Inference service for ISL Translator (gracefully handles missing checkpoints)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from backend.app.model_defs import AlphabetMLP, WordBiGRU
from backend.app.schemas import ModelStatus, PredictionCandidate, PredictResponse

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_SEQ_LEN = 30
FEATURE_DIM = 128


def _resample(frames: np.ndarray, target_len: int) -> np.ndarray:
    t = frames.shape[0]
    if t == target_len:
        return frames
    if t == 1:
        return np.repeat(frames, target_len, axis=0)
    indices = np.linspace(0, t - 1, target_len)
    lo = np.floor(indices).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    alpha = (indices - lo)[:, None].astype(np.float32)
    return (1.0 - alpha) * frames[lo] + alpha * frames[hi]


class ISLInferenceService:
    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.alphabet_model: AlphabetMLP | None = None
        self.alphabet_labels: list[str] = []
        self.alphabet_metrics: dict | None = None

        self.word_model: WordBiGRU | None = None
        self.word_labels: list[str] = []
        self.word_metrics: dict | None = None
        self.word_seq_len: int = DEFAULT_SEQ_LEN

        self.reload()

    def reload(self) -> None:
        self._load_alphabet()
        self._load_word()

    def _read_json(self, path: Path) -> dict | list | None:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _load_alphabet(self) -> None:
        model_path = self.models_dir / "alphabet_mlp.pt"
        labels = self._read_json(self.models_dir / "alphabet_labels.json")
        self.alphabet_metrics = self._read_json(self.models_dir / "alphabet_metrics.json")  # type: ignore[assignment]

        if not model_path.exists() or not isinstance(labels, list) or not labels:
            self.alphabet_model = None
            self.alphabet_labels = []
            return

        ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
        model = AlphabetMLP(
            input_dim=int(ckpt.get("input_dim", FEATURE_DIM)),
            num_classes=int(ckpt.get("num_classes", len(labels))),
        ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        self.alphabet_model = model
        self.alphabet_labels = [str(l) for l in labels]

    def _load_word(self) -> None:
        model_path = self.models_dir / "word_bigru.pt"
        labels = self._read_json(self.models_dir / "word_labels.json")
        self.word_metrics = self._read_json(self.models_dir / "word_metrics.json")  # type: ignore[assignment]

        if not model_path.exists() or not isinstance(labels, list) or not labels:
            self.word_model = None
            self.word_labels = []
            return

        ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
        model = WordBiGRU(
            input_dim=int(ckpt.get("input_dim", FEATURE_DIM)),
            num_classes=int(ckpt.get("num_classes", len(labels))),
        ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        self.word_model = model
        self.word_labels = [str(l) for l in labels]
        self.word_seq_len = int(ckpt.get("sequence_length", DEFAULT_SEQ_LEN))

    def status(self) -> tuple[ModelStatus, ModelStatus]:
        alpha = ModelStatus(
            ready=self.alphabet_model is not None,
            num_classes=len(self.alphabet_labels),
            labels=self.alphabet_labels,
            metrics=self.alphabet_metrics,
        )
        word = ModelStatus(
            ready=self.word_model is not None,
            num_classes=len(self.word_labels),
            labels=self.word_labels,
            metrics=self.word_metrics,
        )
        return alpha, word

    def predict_alphabet(self, landmarks: list[float], top_k: int = 3) -> PredictResponse:
        if self.alphabet_model is None:
            return PredictResponse(
                mode="alphabet",
                model_ready=False,
                message="Alphabet model not trained yet. Run ml/train_alphabets.py and restart/reload backend.",
            )

        arr = np.asarray(landmarks, dtype=np.float32)
        if arr.shape != (FEATURE_DIM,):
            return PredictResponse(
                mode="alphabet",
                model_ready=True,
                message=f"Expected {FEATURE_DIM} features, received {arr.shape}.",
            )

        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.alphabet_model(tensor), dim=1)[0]
            k = min(top_k, len(self.alphabet_labels))
            values, indices = torch.topk(probs, k=k)

        candidates = [
            PredictionCandidate(label=self.alphabet_labels[int(idx)], confidence=round(float(val), 4))
            for val, idx in zip(values.cpu(), indices.cpu())
        ]
        return PredictResponse(
            mode="alphabet",
            model_ready=True,
            label=candidates[0].label,
            confidence=candidates[0].confidence,
            top_k=candidates,
        )

    def predict_word(self, sequence: list[list[float]], top_k: int = 3) -> PredictResponse:
        if self.word_model is None:
            return PredictResponse(
                mode="word",
                model_ready=False,
                message="Word model not trained yet. Run ml/train_words.py and restart/reload backend.",
            )

        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
            return PredictResponse(
                mode="word",
                model_ready=True,
                message=f"Expected sequence of shape (T, {FEATURE_DIM}), received {arr.shape}.",
            )

        resampled = _resample(arr, self.word_seq_len)
        tensor = torch.from_numpy(resampled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.word_model(tensor), dim=1)[0]
            k = min(top_k, len(self.word_labels))
            values, indices = torch.topk(probs, k=k)

        candidates = [
            PredictionCandidate(label=self.word_labels[int(idx)], confidence=round(float(val), 4))
            for val, idx in zip(values.cpu(), indices.cpu())
        ]
        return PredictResponse(
            mode="word",
            model_ready=True,
            label=candidates[0].label,
            confidence=candidates[0].confidence,
            top_k=candidates,
        )
