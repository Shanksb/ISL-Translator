# Datasets for ISL Translator

This project uses **compact two-hand MediaPipe landmarks** instead of raw RGB frames. Raw images/videos stay inside `data/raw/` (gitignored) and are converted into small `.npz` arrays inside `data/processed/`.

---

## 1. ISL Alphabets (A–Z)

Recommended public datasets on Kaggle:

- **Option A — Image dataset (recommended for exact feature parity):**
  Search Kaggle for **"Indian Sign Language Alphabet Dataset A-Z"** (e.g., 1,000+ images per letter across multiple lighting conditions and signers).
  Place the extracted folders under:
  ```text
  data/raw/alphabets/
  ├── A/
  │   ├── img_001.jpg
  │   └── ...
  ├── B/
  ...
  └── Z/
  ```
  Then run:
  ```bash
  python ml/extract_alphabets.py --mode images --input data/raw/alphabets --output data/processed/alphabets.npz
  ```

- **Option B — Pre-extracted CSV landmarks:**
  Search Kaggle for **"Indian Sign Language Hand Landmarks Dataset"**.
  Run:
  ```bash
  python ml/extract_alphabets.py --mode csv --input data/raw/isl_landmarks.csv --output data/processed/alphabets.npz
  ```

---

## 2. ISL Words / Phrases (Dynamic Signs)

Recommended public dataset:

- **AI4Bharat INCLUDE** (263 word categories, 4,200+ videos by multiple signers)
  - Zenodo (raw videos): https://zenodo.org/records/4010759
  - Hugging Face (metadata & splits): https://huggingface.co/datasets/ai4bharat/INCLUDE
  - Kaggle mirrors: search **"INCLUDE Indian Sign Language"**

You do **not** need all 56 GB at once! Start with a subset of useful everyday categories (e.g., Greetings, Pronouns, Adjectives, Food, Places) placed under:
```text
data/raw/words/
├── Hello/
│   ├── video_01.mov
│   ├── video_02.mov
│   └── ...
├── Thank_You/
│   ├── video_01.mp4
│   └── ...
└── ...
```
Then run:
```bash
python ml/extract_words.py --input data/raw/words --output data/processed/words.npz --max-classes 30
```

> **Tip:** To avoid overfitting, make sure each word has multiple real videos (ideally 5+ across different signers/takes). Data augmentation happens **only on the training split** inside `ml/train_words.py`.

---

## 3. Optional Custom Webcam Samples

To record extra samples of yourself for any alphabet or word (great for fine-tuning or adding custom words):

```bash
# Static alphabet sign
python ml/capture_custom.py --task alphabet --label A --samples 150

# Dynamic word sign (30-frame clips)
python ml/capture_custom.py --task word --label Hello --samples 20
```
