# SignSpeak v2 — Indian Sign Language (ISL) Translator

A clean, rebuilt platform for real-time **Indian Sign Language** recognition covering both **two-handed static alphabets (A–Z)** and **dynamic words/phrases**.

## Architecture

- **Frontend (`frontend/`)** — React + TypeScript + Vite + Tailwind CSS + in-browser `@mediapipe/tasks-vision` (`HandLandmarker`). Webcam frames stay local; only normalized 128-dim landmark vectors leave the browser.
- **Backend (`backend/`)** — FastAPI + PyTorch inference API with graceful fallback when models are not trained yet, plus offline dictionary autocomplete.
- **ML Pipeline (`ml/`)** — Canonical midpoint-relative two-hand normalization, public dataset extractors (Kaggle ISL alphabets & AI4Bharat INCLUDE words), optional webcam collector, and leak-free PyTorch training scripts (`AlphabetMLP` and `WordBiGRU`).
- **Legacy Archive (`legacy/`)** — Original experiments, old models, videos, and Flask templates safely archived (gitignored).

```text
ISL translator/
├── backend/
│   ├── app/            # FastAPI routes, schemas, shared PyTorch architectures, inference
│   ├── models/         # Saved .pt checkpoints + labels.json + metrics.json
│   └── requirements.txt
├── data/
│   ├── raw/            # Downloaded public datasets (gitignored)
│   ├── processed/      # Extracted compact .npz landmarks (gitignored)
│   └── README.md       # Dataset download & preparation guide
├── frontend/           # React + Vite + Tailwind + MediaPipe JS
├── ml/                 # Landmark extraction, capture, and training scripts
└── legacy/             # Archived v1 files (ignored by git)
```

---

## Quick Start

### 1. Python Environment (ML + Backend)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
# Optional, for dataset extraction & training:
pip install -r ml/requirements.txt
```

### 2. Prepare Datasets & Train Models

See [data/README.md](data/README.md) for dataset links and folder layouts.

```bash
# Alphabets (A–Z)
python ml/extract_alphabets.py --mode images --input data/raw/alphabets --output data/processed/alphabets.npz
python ml/train_alphabets.py --data data/processed/alphabets.npz

# Dynamic Words (e.g., subset of AI4Bharat INCLUDE)
python ml/extract_words.py --input data/raw/words --output data/processed/words.npz --max-classes 30
python ml/train_words.py --data data/processed/words.npz
```

Models are saved directly into `backend/models/` with proper train/val/test evaluation metrics (zero augmentation leakage).

### 3. Run Backend (FastAPI)

```bash
uvicorn backend.app.main:app --reload --port 8000
```

API health check: `http://127.0.0.1:8000/api/health`

### 4. Run Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.
