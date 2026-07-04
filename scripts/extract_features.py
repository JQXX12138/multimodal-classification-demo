"""Extract image embeddings from the trained image branch.

Reads all synthetic images, runs them through the ResNet18 backbone (before
the classification head), and saves a CSV of 512-dim embedding vectors.
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import DATA_DIR, IMAGE_DIR, CHECKPOINT_DIR, SEED
from src.models import ImageBranch
from src.utils import set_seed


def get_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[1/2] Loading trained image branch ...")
    ckpt_path = os.path.join(CHECKPOINT_DIR, "image_branch.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Run train_image_branch.py first. Missing: {ckpt_path}")
    model = ImageBranch(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    print(f"  [OK] Loaded checkpoint from {ckpt_path}")

    transform = get_transform()

    # Collect all sample_ids from train/val/test splits
    all_samples = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(DATA_DIR, f"{split}.csv"))
        all_samples.extend(zip(df["sample_id"], df["label"]))
    print(f"  [OK] Found {len(all_samples)} samples across all splits")

    print(f"\n[2/2] Extracting image embeddings ...")
    embeddings, sample_ids, labels_out = [], [], []

    for sample_id, label in tqdm(all_samples, desc="  Extracting"):
        fname = sample_id if sample_id.endswith(".png") else sample_id + ".png"
        img = cv2.imread(os.path.join(IMAGE_DIR, fname))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model.extract_features(tensor).squeeze(0).cpu().numpy()
        embeddings.append(emb)
        sample_ids.append(sample_id)
        labels_out.append(label)

    arr = np.stack(embeddings, axis=0)
    cols = [f"emb_{i}" for i in range(arr.shape[1])]
    df_out = pd.DataFrame(arr, columns=cols)
    df_out.insert(0, "label", labels_out)
    df_out.insert(0, "sample_id", sample_ids)

    out_path = os.path.join(DATA_DIR, "image_embeddings.csv")
    df_out.to_csv(out_path, index=False)
    print(f"  [OK] Saved {len(df_out)} embeddings ({arr.shape[1]}-dim) to {out_path}")
    print(f"  [OK] Embedding shape: {arr.shape}")
    print("  [OK] Feature extraction complete.\n")


if __name__ == "__main__":
    main()
