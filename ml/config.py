from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_ALPHABETS_DIR = DATA_DIR / "raw" / "alphabets"
RAW_WORDS_DIR = DATA_DIR / "raw" / "words"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"

# Canonical two-hand landmark representation:
# - Left hand:  21 landmarks * 3 (x, y, z) = 63
# - Right hand: 21 landmarks * 3 (x, y, z) = 63
# - Presence flags: [left_present, right_present] = 2
# Total feature dimension per frame = 128
NUM_LANDMARKS = 21
COORDS_PER_HAND = NUM_LANDMARKS * 3
FEATURE_DIM = COORDS_PER_HAND * 2 + 2

# Dynamic word sequence length (frames resampled evenly)
SEQUENCE_LENGTH = 30

# Model artifact paths
ALPHABET_MODEL_PATH = MODELS_DIR / "alphabet_mlp.pt"
ALPHABET_LABELS_PATH = MODELS_DIR / "alphabet_labels.json"
ALPHABET_METRICS_PATH = MODELS_DIR / "alphabet_metrics.json"

WORD_MODEL_PATH = MODELS_DIR / "word_bigru.pt"
WORD_LABELS_PATH = MODELS_DIR / "word_labels.json"
WORD_METRICS_PATH = MODELS_DIR / "word_metrics.json"
