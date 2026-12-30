"""Train the ISL Alphabet classifier (AlphabetMLP) on extracted landmarks.

Key fixes vs legacy pipeline:
  - Proper stratified train/val/test split BEFORE any augmentation (zero leakage).
  - Compact landmark inputs (128-dim) instead of 224x224 RGB pixels.
  - Trains in seconds on CPU.
  - Saves weights, class labels, and evaluation metrics to `backend/models/`.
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

from backend.app.model_defs import AlphabetMLP
from ml.config import (
    ALPHABET_LABELS_PATH,
    ALPHABET_METRICS_PATH,
    ALPHABET_MODEL_PATH,
    COORDS_PER_HAND,
    FEATURE_DIM,
    MODELS_DIR,
    PROCESSED_DIR,
)


def augment_batch(x: torch.Tensor, noise_std: float = 0.02, scale_jitter: float = 0.08) -> torch.Tensor:
    """Apply label-preserving noise & scale jitter to coordinate slots ONLY (not presence flags)."""
    coords = x[:, : COORDS_PER_HAND * 2]
    flags = x[:, COORDS_PER_HAND * 2 :]

    # Random isotropic scale per sample
    scales = 1.0 + (torch.rand(x.size(0), 1, device=x.device) * 2 - 1) * scale_jitter
    noise = torch.randn_like(coords) * noise_std

    # Keep missing hand slots at zero
    lh_mask = flags[:, 0:1].repeat(1, COORDS_PER_HAND)
    rh_mask = flags[:, 1:2].repeat(1, COORDS_PER_HAND)
    mask = torch.cat([lh_mask, rh_mask], dim=1)

    aug_coords = (coords * scales + noise) * mask
    return torch.cat([aug_coords, flags], dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch AlphabetMLP on ISL landmarks")
    parser.add_argument("--data", type=Path, default=PROCESSED_DIR / "alphabets.npz")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset not found at {args.data}. Run ml/extract_alphabets.py first (see data/README.md)."
        )

    raw = np.load(args.data, allow_pickle=True)
    X = raw["X"].astype(np.float32)
    y = raw["y"].astype(np.int64)
    labels = [str(l) for l in raw["labels"].tolist()]

    # Stratified split: 70% train / 15% val / 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=args.seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=args.seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training AlphabetMLP on {device} | train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, classes={len(labels)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_X = torch.from_numpy(X_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)
    test_X = torch.from_numpy(X_test).to(device)

    model = AlphabetMLP(input_dim=FEATURE_DIM, num_classes=len(labels)).to(device)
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
            bx = augment_batch(bx)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_X)
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == val_y).float().mean().item()

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            avg_loss = total_loss / len(X_train)
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | val_acc={val_acc*100:.2f}% | best={best_val_acc*100:.2f}%")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(test_X).argmax(dim=1).cpu().numpy()

    test_acc = float(accuracy_score(y_test, test_preds))
    report = classification_report(y_test, test_preds, target_names=labels, output_dict=True, zero_division=0)
    print(f"\nHeld-out Test Accuracy: {test_acc*100:.2f}%")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": FEATURE_DIM,
            "num_classes": len(labels),
        },
        ALPHABET_MODEL_PATH,
    )
    ALPHABET_LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    ALPHABET_METRICS_PATH.write_text(
        json.dumps(
            {
                "task": "alphabet",
                "num_classes": len(labels),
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
    print(f"Saved model -> {ALPHABET_MODEL_PATH}")
    print(f"Saved labels -> {ALPHABET_LABELS_PATH}")
    print(f"Saved metrics -> {ALPHABET_METRICS_PATH}")


if __name__ == "__main__":
    main()
