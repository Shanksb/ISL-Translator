from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FEATURE_DIM = 128


class PredictionCandidate(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class AlphabetPredictRequest(BaseModel):
    landmarks: list[float] = Field(..., min_length=FEATURE_DIM, max_length=FEATURE_DIM)


class WordPredictRequest(BaseModel):
    sequence: list[list[float]] = Field(..., min_length=5, max_length=120)


class PredictResponse(BaseModel):
    mode: Literal["alphabet", "word"]
    model_ready: bool
    label: str | None = None
    confidence: float = 0.0
    top_k: list[PredictionCandidate] = Field(default_factory=list)
    message: str | None = None


class ModelStatus(BaseModel):
    ready: bool
    num_classes: int = 0
    labels: list[str] = Field(default_factory=list)
    metrics: dict | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str
    alphabet_model: ModelStatus
    word_model: ModelStatus


class SuggestResponse(BaseModel):
    prefix: str
    suggestions: list[str]
