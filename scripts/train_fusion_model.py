"""Train the late-fusion classifier combining image embeddings and tabular features.

The fusion model takes pre-extracted image embeddings (from extract_features.py)
and tabular features, concatenates them, and feeds through an MLP for final
binary classification.

This is a GENERIC late-fusion approach (concatenation -> MLP). It does not
implement Mixed-Input Stacking, joint normalisation tricks, or any other
patent-specific fusion strategy.
"""

import os
import sys
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    DATA_DIR, FIGURE_DIR, CHECKPOINT_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED, NUM_CLASSES,
)
from src.fusion import FusionClassifier
from src.utils import (
    set_seed, compute_metrics, save_metrics_json,
    plot_training_curves, plot_confusion_matrix,
)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ---- Load image embeddings ----
    print("[1/3] Loading pre-extracted features ...")
    emb_path = os.path.join(DATA_DIR, "image_embeddings.csv")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"Run extract_features.py first. Missing: {emb_path}")
    emb_df = pd.read_csv(emb_path)
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    image_emb_dim = len(emb_cols)
    emb_df = emb_df.set_index("sample_id")

    # ---- Load tabular features ----
    tab_df = pd.read_csv(os.path.join(DATA_DIR, "synthetic_tabular.csv"))
    tab_feat_cols = [c for c in tab_df.columns if c.startswith("feature_")]
    tabular_dim = len(tab_feat_cols)
    tab_df = tab_df.set_index("sample_id")

    # ---- Align by sample_id ----
    common_ids = sorted(set(emb_df.index) & set(tab_df.index))
    print(f"  Aligned samples: {len(common_ids)}")

    X_img = emb_df.loc[common_ids][emb_cols].values.astype(np.float32)
    X_tab = tab_df.loc[common_ids][tab_feat_cols].values.astype(np.float32)
    y_all = tab_df.loc[common_ids]["label"].values.astype(np.int64)

    # ---- Use same pre-defined splits (no data leakage) ----
    def get_split_indices(split_name):
        split_df = pd.read_csv(os.path.join(DATA_DIR, f"{split_name}.csv"))
        sid_list = list(split_df["sample_id"])
        return [common_ids.index(sid) for sid in sid_list if sid in common_ids]

    train_idx = get_split_indices("train")
    val_idx = get_split_indices("val")
    test_idx = get_split_indices("test")
    print(f"  Train: {len(train_idx)}  Val: {len(val_idx)}  Test: {len(test_idx)}")

    train_ds = TensorDataset(
        torch.tensor(X_img[train_idx]), torch.tensor(X_tab[train_idx]),
        torch.tensor(y_all[train_idx]))
    val_ds = TensorDataset(
        torch.tensor(X_img[val_idx]), torch.tensor(X_tab[val_idx]),
        torch.tensor(y_all[val_idx]))
    test_ds = TensorDataset(
        torch.tensor(X_img[test_idx]), torch.tensor(X_tab[test_idx]),
        torch.tensor(y_all[test_idx]))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ---- Shape check ----
    s_img, s_tab, s_label = next(iter(train_loader))
    print(f"  Image embedding shape : {s_img.shape}  (expected [B, {image_emb_dim}])")
    print(f"  Tabular feature shape : {s_tab.shape}  (expected [B, {tabular_dim}])")
    print(f"  Label shape           : {s_label.shape}")

    # ---- Fusion model ----
    print(f"\n[2/3] Training fusion classifier for {EPOCHS} epochs ...")
    model = FusionClassifier(
        image_emb_dim=image_emb_dim,
        tabular_emb_dim=tabular_dim,
        hidden_dims=(128, 64),
        num_classes=NUM_CLASSES,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_acc = 0.0
    best_weights = None
    train_losses, val_accs = [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for x_img, x_tab, y in tqdm(train_loader, desc=f"  Epoch {epoch+1}/{EPOCHS} [train]"):
            x_img, x_tab, y = x_img.to(device), x_tab.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_img, x_tab), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x_img.size(0)
        train_losses.append(total_loss / len(train_ds))

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x_img, x_tab, y in val_loader:
                logits = model(x_img.to(device), x_tab.to(device))
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_labels.extend(y.tolist())
        metrics = compute_metrics(all_labels, all_preds)
        val_accs.append(metrics["accuracy"])
        print(f"    val acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}")

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "fusion_model.pt")
    torch.save(best_weights, ckpt_path)
    print(f"  [OK] Best checkpoint saved to {ckpt_path}  (val_acc={best_acc:.4f})")

    # ---- Test evaluation ----
    print(f"\n[3/3] Evaluating on test set ...")
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for x_img, x_tab, y in test_loader:
            logits = model(x_img.to(device), x_tab.to(device))
            test_preds.extend(logits.argmax(dim=1).cpu().tolist())
            test_labels.extend(y.tolist())
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"  Test  acc={test_metrics['accuracy']:.4f}  precision={test_metrics['precision']:.4f}  "
          f"recall={test_metrics['recall']:.4f}  f1={test_metrics['f1']:.4f}")

    # ---- Logits shape check ----
    with torch.no_grad():
        sample_logits = model(s_img.to(device), s_tab.to(device))
        print(f"  Fusion logits shape : {sample_logits.shape}  (expected [B, {NUM_CLASSES}])")

    # ---- Save outputs ----
    save_metrics_json(test_metrics, os.path.join(CHECKPOINT_DIR, "metrics_fusion_model.json"))
    plot_training_curves(train_losses, val_accs,
                         os.path.join(FIGURE_DIR, "fusion_curves.png"))
    plot_confusion_matrix(test_labels, test_preds,
                          os.path.join(FIGURE_DIR, "fusion_cm.png"))
    print("  [OK] Fusion model training complete.\n")


if __name__ == "__main__":
    main()
