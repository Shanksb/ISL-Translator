from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.app.inference import ISLInferenceService
from backend.app.schemas import (
    AlphabetPredictRequest,
    HealthResponse,
    PredictResponse,
    SuggestResponse,
    WordPredictRequest,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORDS_JSON_PATH = PROJECT_ROOT / "frontend" / "public" / "words.json"

service: ISLInferenceService | None = None
dictionary: list[str] = []


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service, dictionary
    service = ISLInferenceService()
    if WORDS_JSON_PATH.exists():
        try:
            loaded = json.loads(WORDS_JSON_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                dictionary = [str(w).lower() for w in loaded]
        except Exception:
            dictionary = []
    yield


app = FastAPI(
    title="ISL Translator API",
    description="Real-time Indian Sign Language (ISL) landmark inference API for alphabets and dynamic words.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_service() -> ISLInferenceService:
    global service
    if service is None:
        service = ISLInferenceService()
    return service


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = _get_service()
    alpha_status, word_status = svc.status()
    return HealthResponse(
        status="ok",
        device=str(svc.device),
        alphabet_model=alpha_status,
        word_model=word_status,
    )


@app.post("/api/models/reload", response_model=HealthResponse)
def reload_models() -> HealthResponse:
    svc = _get_service()
    svc.reload()
    alpha_status, word_status = svc.status()
    return HealthResponse(
        status="ok",
        device=str(svc.device),
        alphabet_model=alpha_status,
        word_model=word_status,
    )


@app.get("/api/labels")
def get_labels() -> dict[str, list[str]]:
    svc = _get_service()
    return {
        "alphabets": svc.alphabet_labels,
        "words": svc.word_labels,
    }


@app.post("/api/predict/alphabet", response_model=PredictResponse)
def predict_alphabet(payload: AlphabetPredictRequest) -> PredictResponse:
    return _get_service().predict_alphabet(payload.landmarks)


@app.post("/api/predict/word", response_model=PredictResponse)
def predict_word(payload: WordPredictRequest) -> PredictResponse:
    return _get_service().predict_word(payload.sequence)


@app.get("/api/suggest", response_model=SuggestResponse)
def suggest(prefix: str = Query(..., min_length=1, max_length=40), limit: int = Query(5, ge=1, le=20)) -> SuggestResponse:
    clean = prefix.strip().lower()
    matches = [w for w in dictionary if w.startswith(clean)][:limit]
    return SuggestResponse(prefix=clean, suggestions=matches)
