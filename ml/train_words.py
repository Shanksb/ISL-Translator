"""Train the dynamic ISL Word classifier (WordBiGRU) on landmark sequences.

Key fixes vs legacy pipeline:
  - Splits real videos into train/val/test BEFORE any augmentation (fixes data leakage).
  - Applies online spatial jitter, scale jitter, and random frame dropout only during training.
  - Uses Bidirectional GRU + attention pooling so timing variations are handled naturally.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.model_defs import WordBiGRU
from ml.config import (
    COORDS_PER_HAND,
    FEATURE_DIM,
    MODELS_DIR,
    PROCESSED_DIR,
    SEQUENCE_LENGTH,
    WORD_LABELS_PATH,
    WORD_METRICS_PATH,
    WORD_MODEL_PATH,
)


def augment_sequence_batch(
    x: torch.Tensor,
    noise_std: float = 0.02,
    scale_jitter: float = 0.1,
    frame_drop_prob: float = 0.08,
) -> torch.Tensor:
    """Apply online sequence augmentation on the training batch ONLY."""
    b, t, _ = x.shape
    coords = x[:, :, : COORDS_PER_HAND * 2]
    flags = x[:, :, COORDS_PER_HAND * 2 :]

    scales = 1.0 + (torch.rand(b, 1, 1, device=x.device) * 2 - 1) * scale_jitter
    noise = torch.randn_like(coords) * noise_std

    lh_mask = flags[:, :, 0:1].repeat(1, 1, COORDS_PER_HAND)
    rh_mask = flags[:, :, 1:2].repeat(1, 1, COORDS_PER_HAND)
    mask = torch.cat([lh_mask, rh_mask], dim=2)

    aug_coords = (coords * scales + noise) * mask
    aug = torch.cat([aug_coords, flags], dim=2)

    # Random frame dropout to simulate brief MediaPipe misses
    if frame_drop_prob > 0:
        keep = (torch.rand(b, t, 1, device=x.device) > frame_drop_prob).float()
        aug = aug * keep

    return aug


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch WordBiGRU on ISL word sequences")
    parser.add_argument("--data", type=Path, default=PROCESSED_DIR / "words.npz")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset not found at {args.data}. Run ml/extract_words.py first (see data/README.md)."
        )

    raw = np.load(args.data, allow_pickle=True)
    X = raw["X"].astype(np.float32)
    y = raw["y"].astype(np.int64)
    labels = [str(l) for l in raw["labels"].tolist()]

    # Only stratify when every class has enough samples
    counts = np.bincount(y, minlength=len(labels))
    can_stratify = counts.min() >= 3

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y if can_stratify else None,
        random_state=args.seed,
    )
    can_stratify_temp = np.bincount(y_temp, minlength=len(labels)).min() >= 2
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp if can_stratify_temp else None,
        random_state=args.seed,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training WordBiGRU on {device} | train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, classes={len(labels)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_X = torch.from_numpy(X_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)
    test_X = torch.from_numpy(X_test).to(device)

    seq_len = int(X.shape[1]) if X.ndim == 3 else SEQUENCE_LENGTH
    model = WordBiGRU(input_dim=FEATURE_DIM, num_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            bx = augment_sequence_batch(bx)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(val_X).argmax(dim=1)
            val_acc = (val_preds == val_y).float().mean().item()

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 15 == 0 or epoch == args.epochs:
            avg_loss = total_loss / len(X_train)
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | val_acc={val_acc*100:.2f}% | best={best_val_acc*100:.2f}%")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(test_X).argmax(dim=1).cpu().numpy()

    test_acc = float(accuracy_score(y_test, test_preds))
    report = classification_report(
        y_test,
        test_preds,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    print(f"\nHeld-out Test Accuracy: {test_acc*100:.2f}%")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": FEATURE_DIM,
            "num_classes": len(labels),
            "sequence_length": seq_len,
        },
        WORD_MODEL_PATH,
    )
    WORD_LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    WORD_METRICS_PATH.write_text(
        json.dumps(
            {
                "task": "word",
                "num_classes": len(labels),
                "sequence_length": seq_len,
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "test_samples": len(X_test),
                "best_val_acc": round(best_val_acc, 4),
                "test_acc": round(test_acc, 4),
                "macro_f1": round(report["macro avg"]["f1-score"], 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved model -> {WORD_MODEL_PATH}")
    print(f"Saved labels -> {WORD_LABELS_PATH}")
    print(f"Saved metrics -> {WORD_METRICS_PATH}")


if __name__ == "__main__":
    main()
