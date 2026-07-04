"""PyTorch Dataset classes for image, tabular, and multimodal data."""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ImageDataset(Dataset):
    """Loads images from a directory.  Expects a DataFrame with columns [sample_id, label]."""

    def __init__(self, df: pd.DataFrame, image_dir: str, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = row["sample_id"]
        if not fname.endswith((".png", ".jpg", ".jpeg")):
            fname = fname + ".png"
        path = os.path.join(self.image_dir, fname)
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return img, label


class TabularDataset(Dataset):
    """Wraps a numeric feature matrix and labels."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
