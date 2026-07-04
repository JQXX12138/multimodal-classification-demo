"""Generate synthetic data for the multimodal classification demo.

Creates:
  1.  Synthetic images (224x224 RGB PNGs) with class-correlated visual patterns.
  2.  Synthetic tabular CSV with numeric features and binary labels.
  3.  Train / val / test split CSVs with no overlapping sample_ids.

All data is purely synthetic — no real medical or personal information is used.
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    DATA_DIR, IMAGE_DIR, TABULAR_PATH, OUTPUT_DIR,
    NUM_SAMPLES, IMAGE_SIZE, TABULAR_DIM,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED,
)
from src.utils import set_seed


def _draw_image(label: int, rng: np.random.RandomState) -> np.ndarray:
    """Draw a single synthetic 224x224 RGB image.

    Class 0 -> cool-coloured circles (blue / green).
    Class 1 -> warm-coloured rectangles / triangles (red / orange).
    """
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for i in range(IMAGE_SIZE):
        val = int(30 + 20 * i / IMAGE_SIZE)
        img[i, :] = [val, val, val + 10]

    palette = {
        0: [(180, 80, 40), (200, 120, 30), (100, 140, 60), (60, 100, 120)],
        1: [(40, 80, 200), (30, 100, 220), (50, 50, 180), (30, 60, 210)],
    }
    colors = palette[label]
    num_shapes = rng.randint(3, 8)

    for _ in range(num_shapes):
        color = colors[rng.randint(len(colors))]
        cx, cy = rng.randint(20, IMAGE_SIZE - 20), rng.randint(20, IMAGE_SIZE - 20)
        size = rng.randint(20, 70)
        if label == 0:
            cv2.circle(img, (cx, cy), size, color, -1)
            if rng.rand() > 0.5:
                cv2.circle(img, (cx + rng.randint(-10, 10), cy + rng.randint(-10, 10)),
                           size // 2, tuple(max(0, c - 40) for c in color), -1)
        else:
            pts = np.array([
                [cx - size, cy - size // 2], [cx + size, cy - size // 2],
                [cx + size // 2, cy + size], [cx - size // 2, cy + size],
            ], dtype=np.int32)
            cv2.fillPoly(img, [pts if rng.rand() > 0.5 else pts[:3]], color)

    noise = rng.randint(0, 25, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    return img


def generate_synthetic_tabular(n_samples: int, n_features: int,
                               rng: np.random.RandomState) -> pd.DataFrame:
    """Generate synthetic tabular features with class-conditional distributions."""
    labels = rng.randint(0, 2, size=n_samples)
    data = {}
    for i in range(n_features):
        col = np.zeros(n_samples)
        for cls_val in [0, 1]:
            mask = labels == cls_val
            n_cls = mask.sum()
            col[mask] = rng.normal(-0.3 if cls_val == 0 else 0.7, 1.0, size=n_cls)
        data[f"feature_{i}"] = col
    df = pd.DataFrame(data)
    df.insert(0, "label", labels)
    return df


def _validate_data(df_tab, splits):
    """Run data-integrity checks and print a summary."""
    print("\n" + "=" * 60)
    print("  Dataset Validation")
    print("=" * 60)

    # 1. Tabular CSV row count
    assert len(df_tab) == NUM_SAMPLES, f"Expected {NUM_SAMPLES} rows, got {len(df_tab)}"
    print(f"  [OK] Tabular CSV rows: {len(df_tab)}")

    # 2. Image file count
    img_files = set(os.listdir(IMAGE_DIR))
    png_count = sum(1 for f in img_files if f.endswith(".png"))
    assert png_count == NUM_SAMPLES, f"Expected {NUM_SAMPLES} images, got {png_count}"
    print(f"  [OK] Generated images: {png_count}")

    # 3. Every image_id has a corresponding file
    missing_imgs = [sid for sid in df_tab["sample_id"]
                    if f"{sid}.png" not in img_files]
    assert len(missing_imgs) == 0, f"Missing images: {missing_imgs[:5]}"
    print(f"  [OK] All sample_ids have matching image files")

    # 4. Label validity
    assert df_tab["label"].isin([0, 1]).all(), "Invalid labels found"
    label_dist = df_tab["label"].value_counts().sort_index().to_dict()
    print(f"  [OK] Label distribution: {label_dist}")

    # 5. No missing values in tabular features
    feat_cols = [c for c in df_tab.columns if c.startswith("feature_")]
    n_missing = df_tab[feat_cols].isnull().sum().sum()
    assert n_missing == 0, f"Found {n_missing} missing values"
    print(f"  [OK] Missing values: {n_missing}")

    # 6. Split sizes
    total_split = 0
    for name, idx in splits.items():
        print(f"  [OK] {name}: {len(idx)} samples")
        total_split += len(idx)
    assert total_split == NUM_SAMPLES, f"Split sum {total_split} != {NUM_SAMPLES}"
    print(f"  [OK] Split sum matches total: {total_split}")

    # 7. No duplicate sample_ids across splits
    all_ids = []
    for _, idx in splits.items():
        all_ids.extend(df_tab.iloc[idx]["sample_id"].tolist())
    assert len(all_ids) == len(set(all_ids)), "Duplicate sample_ids across splits!"
    print(f"  [OK] No duplicate sample_ids across splits")

    # 8. No overlap between splits
    s_train = set(df_tab.iloc[splits["train"]]["sample_id"])
    s_val = set(df_tab.iloc[splits["val"]]["sample_id"])
    s_test = set(df_tab.iloc[splits["test"]]["sample_id"])
    assert s_train.isdisjoint(s_val), "Train/val overlap!"
    assert s_train.isdisjoint(s_test), "Train/test overlap!"
    assert s_val.isdisjoint(s_test), "Val/test overlap!"
    print(f"  [OK] Splits are disjoint")

    print("=" * 60)
    print(f"  Dataset Summary:")
    print(f"    Total samples : {NUM_SAMPLES}")
    print(f"    Train         : {len(splits['train'])}")
    print(f"    Val           : {len(splits['val'])}")
    print(f"    Test          : {len(splits['test'])}")
    print(f"    Tabular dim   : {TABULAR_DIM}")
    print(f"    Image size    : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"    Classes       : 2")
    print(f"    Missing values: 0")
    print(f"    Duplicate IDs : 0")
    print("=" * 60)


def main():
    set_seed(SEED)
    rng = np.random.RandomState(SEED)

    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- Tabular data ----
    print("[1/4] Generating synthetic tabular data ...")
    df_tab = generate_synthetic_tabular(NUM_SAMPLES, TABULAR_DIM, rng)
    df_tab.insert(0, "sample_id", [f"sample_{i:04d}" for i in range(NUM_SAMPLES)])
    cols = ["sample_id", "label"] + [c for c in df_tab.columns if c.startswith("feature_")]
    df_tab = df_tab[cols]
    df_tab.to_csv(TABULAR_PATH, index=False)
    print(f"  [OK] Saved {len(df_tab)} rows to {TABULAR_PATH}")

    # ---- Images ----
    print(f"\n[2/4] Generating {NUM_SAMPLES} synthetic images ...")
    for i in range(NUM_SAMPLES):
        label = int(df_tab.iloc[i]["label"])
        img = _draw_image(label, rng)
        cv2.imwrite(os.path.join(IMAGE_DIR, f"sample_{i:04d}.png"), img)
    print(f"  [OK] Generated {NUM_SAMPLES} synthetic images")

    # ---- Train / val / test splits ----
    print(f"\n[3/4] Creating train / val / test splits ...")
    indices = np.arange(NUM_SAMPLES)
    rng.shuffle(indices)
    n_train = int(NUM_SAMPLES * TRAIN_RATIO)
    n_val = int(NUM_SAMPLES * VAL_RATIO)

    splits = {
        "train": indices[:n_train],
        "val": indices[n_train:n_train + n_val],
        "test": indices[n_train + n_val:],
    }
    for split_name, idx in splits.items():
        sub = df_tab.iloc[idx][["sample_id", "label"]]
        sub.to_csv(os.path.join(DATA_DIR, f"{split_name}.csv"), index=False)
        print(f"  [OK] {split_name}.csv: {len(sub)} samples")

    # ---- Validation ----
    print(f"\n[4/4] Running data validation ...")
    _validate_data(df_tab, splits)

    print("\n  [OK] Synthetic data generation complete.\n")


if __name__ == "__main__":
    main()
