"""Train the image branch (ResNet18) on synthetic images.

Saves the best checkpoint, training curves, confusion matrix, and metrics JSON.
"""

import os
import sys
import copy
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    DATA_DIR, IMAGE_DIR, FIGURE_DIR, CHECKPOINT_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED, NUM_CLASSES,
)
from src.models import ImageBranch
from src.datasets import ImageDataset
from src.utils import (
    set_seed, compute_metrics, save_metrics_json,
    plot_training_curves, plot_confusion_matrix,
)


def get_transform(train: bool = True):
    t_list = [transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor()]
    t_list.append(transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225]))
    if train:
        t_list.insert(2, transforms.RandomHorizontalFlip())
        t_list.insert(3, transforms.ColorJitter(brightness=0.2, contrast=0.2))
    return transforms.Compose(t_list)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ---- Data ----
    print("[1/3] Loading data ...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"  Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    train_ds = ImageDataset(train_df, IMAGE_DIR, transform=get_transform(True))
    val_ds = ImageDataset(val_df, IMAGE_DIR, transform=get_transform(False))
    test_ds = ImageDataset(test_df, IMAGE_DIR, transform=get_transform(False))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ---- Shape check ----
    sample_img, sample_label = next(iter(train_loader))
    print(f"  Image batch shape : {sample_img.shape}")
    print(f"  Label batch shape : {sample_label.shape}")

    # ---- Model ----
    print(f"\n[2/3] Training image branch (ResNet18) for {EPOCHS} epochs ...")
    model = ImageBranch(num_classes=NUM_CLASSES, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_acc = 0.0
    best_weights = None
    train_losses, val_accs = [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"  Epoch {epoch+1}/{EPOCHS} [train]"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
        train_losses.append(total_loss / len(train_ds))

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                logits = model(imgs.to(device))
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_labels.extend(labels.tolist())
        metrics = compute_metrics(all_labels, all_preds)
        val_accs.append(metrics["accuracy"])
        print(f"    val acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}  loss={train_losses[-1]:.4f}")

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "image_branch.pt")
    torch.save(best_weights, ckpt_path)
    print(f"  [OK] Best checkpoint saved to {ckpt_path}  (val_acc={best_acc:.4f})")

    # ---- Test evaluation ----
    print(f"\n[3/3] Evaluating on test set ...")
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            logits = model(imgs.to(device))
            test_preds.extend(logits.argmax(dim=1).cpu().tolist())
            test_labels.extend(labels.tolist())
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"  Test  acc={test_metrics['accuracy']:.4f}  precision={test_metrics['precision']:.4f}  "
          f"recall={test_metrics['recall']:.4f}  f1={test_metrics['f1']:.4f}")

    # ---- Embedding shape check ----
    with torch.no_grad():
        sample_emb = model.extract_features(sample_img.to(device))
        print(f"  Image embedding shape : {sample_emb.shape}")

    # ---- Save outputs ----
    save_metrics_json(test_metrics, os.path.join(CHECKPOINT_DIR, "metrics_image_branch.json"))
    plot_training_curves(train_losses, val_accs,
                         os.path.join(FIGURE_DIR, "image_branch_curves.png"))
    plot_confusion_matrix(test_labels, test_preds,
                          os.path.join(FIGURE_DIR, "image_branch_cm.png"))
    print("  [OK] Image branch training complete.\n")


if __name__ == "__main__":
    main()
