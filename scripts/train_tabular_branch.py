"""Train the tabular branch (MLP) on synthetic tabular features.

To avoid data leakage, train/val/test splits are pre-defined in CSV files
and the scaler (if used) is fitted only on the training split.

Saves the best checkpoint, training curves, confusion matrix, and metrics JSON.
"""

import os
import sys
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    DATA_DIR, TABULAR_PATH, FIGURE_DIR, CHECKPOINT_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED, NUM_CLASSES, TABULAR_DIM,
)
from src.models import TabularBranch
from src.datasets import TabularDataset
from src.utils import (
    set_seed, compute_metrics, save_metrics_json,
    plot_training_curves, plot_confusion_matrix,
)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ---- Load data (no data leakage: splits are pre-defined) ----
    print("[1/3] Loading tabular data ...")
    df = pd.read_csv(TABULAR_PATH)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X_all = df[feature_cols].values.astype(np.float32)
    y_all = df["label"].values.astype(np.int64)

    splits = {}
    for split in ["train", "val", "test"]:
        split_df = pd.read_csv(os.path.join(DATA_DIR, f"{split}.csv"))
        idx = [df[df["sample_id"] == sid].index[0] for sid in split_df["sample_id"]]
        splits[split] = idx
    print(f"  Train: {len(splits['train'])}  Val: {len(splits['val'])}  Test: {len(splits['test'])}")

    train_ds = TabularDataset(X_all[splits["train"]], y_all[splits["train"]])
    val_ds = TabularDataset(X_all[splits["val"]], y_all[splits["val"]])
    test_ds = TabularDataset(X_all[splits["test"]], y_all[splits["test"]])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ---- Shape check ----
    sample_X, sample_y = next(iter(train_loader))
    print(f"  Tabular batch shape : {sample_X.shape}")
    print(f"  Label batch shape   : {sample_y.shape}")

    # ---- Model ----
    print(f"\n[2/3] Training tabular branch (MLP) for {EPOCHS} epochs ...")
    model = TabularBranch(
        input_dim=TABULAR_DIM, hidden_dims=(64, 32), num_classes=NUM_CLASSES,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_acc = 0.0
    best_weights = None
    train_losses, val_accs = [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for X, y in tqdm(train_loader, desc=f"  Epoch {epoch+1}/{EPOCHS} [train]"):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X.size(0)
        train_losses.append(total_loss / len(train_ds))

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X, y in val_loader:
                logits = model(X.to(device))
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_labels.extend(y.tolist())
        metrics = compute_metrics(all_labels, all_preds)
        val_accs.append(metrics["accuracy"])
        print(f"    val acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}")

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "tabular_branch.pt")
    torch.save(best_weights, ckpt_path)
    print(f"  [OK] Best checkpoint saved to {ckpt_path}  (val_acc={best_acc:.4f})")

    # ---- Test evaluation ----
    print(f"\n[3/3] Evaluating on test set ...")
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X.to(device))
            test_preds.extend(logits.argmax(dim=1).cpu().tolist())
            test_labels.extend(y.tolist())
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"  Test  acc={test_metrics['accuracy']:.4f}  precision={test_metrics['precision']:.4f}  "
          f"recall={test_metrics['recall']:.4f}  f1={test_metrics['f1']:.4f}")

    # ---- Save outputs ----
    save_metrics_json(test_metrics, os.path.join(CHECKPOINT_DIR, "metrics_tabular_branch.json"))
    plot_training_curves(train_losses, val_accs,
                         os.path.join(FIGURE_DIR, "tabular_branch_curves.png"))
    plot_confusion_matrix(test_labels, test_preds,
                          os.path.join(FIGURE_DIR, "tabular_branch_cm.png"))
    print("  [OK] Tabular branch training complete.\n")


if __name__ == "__main__":
    main()
