"""End-to-end inference demo.

Given a single sample (image + tabular row), runs through:
  1. Image branch -> image embedding (512-dim)
  2. Fusion model -> binary prediction

Usage:
  python inference.py --image_path data/sample_images/sample_0001.png \
      --tabular "0.5,0.2,-0.3,1.0,0.0,-0.5,0.8,0.1"
"""

import os
import sys
import argparse
import cv2
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import CHECKPOINT_DIR
from src.models import ImageBranch
from src.fusion import FusionClassifier


def load_models(device):
    """Load the trained image branch and fusion model."""
    img_ckpt = os.path.join(CHECKPOINT_DIR, "image_branch.pt")
    fusion_ckpt = os.path.join(CHECKPOINT_DIR, "fusion_model.pt")

    for ckpt in [img_ckpt, fusion_ckpt]:
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"Missing {ckpt} — run the training pipeline first.")

    img_model = ImageBranch(num_classes=2, pretrained=False).to(device)
    img_model.load_state_dict(torch.load(img_ckpt, map_location=device, weights_only=True))
    img_model.eval()

    fusion_model = FusionClassifier(
        image_emb_dim=512, tabular_emb_dim=8, hidden_dims=(128, 64), num_classes=2,
    ).to(device)
    fusion_model.load_state_dict(torch.load(fusion_ckpt, map_location=device, weights_only=True))
    fusion_model.eval()

    print(f"  [OK] Loaded image branch from {img_ckpt}")
    print(f"  [OK] Loaded fusion model from {fusion_ckpt}")
    return img_model, fusion_model


def preprocess_image(image_path: str, device):
    """Load and preprocess a single image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(img).unsqueeze(0).to(device)
    print(f"  [OK] Image preprocessed: shape={tensor.shape}")
    return tensor


def main():
    parser = argparse.ArgumentParser(description="Multimodal classification inference")
    parser.add_argument("--image_path", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--tabular", type=str, required=True,
                        help="Comma-separated tabular features (8 values)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    img_model, fusion_model = load_models(device)

    # ---- Image embedding ----
    print("\n[Step 1/3] Extracting image embedding ...")
    img_tensor = preprocess_image(args.image_path, device)
    with torch.no_grad():
        img_emb = img_model.extract_features(img_tensor)
    print(f"  [OK] Image embedding shape: {img_emb.shape}")

    # ---- Tabular features ----
    print("\n[Step 2/3] Loading tabular features ...")
    tab_values = [float(x.strip()) for x in args.tabular.split(",")]
    if len(tab_values) != 8:
        raise ValueError(f"Expected 8 tabular features, got {len(tab_values)}")
    tab_tensor = torch.tensor([tab_values], dtype=torch.float32).to(device)
    print(f"  [OK] Tabular features: {tab_values}")

    # ---- Fusion prediction ----
    print("\n[Step 3/3] Running fusion prediction ...")
    with torch.no_grad():
        logits = fusion_model(img_emb, tab_tensor)
        prob = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1).item()
        confidence = prob[0, pred].item()

    label_names = {0: "Negative", 1: "Positive"}
    print(f"\n{'='*50}")
    print(f"  [OK] Prediction : {label_names[pred]}  (class {pred})")
    print(f"  [OK] Confidence  : {confidence:.4f}")
    print(f"  [OK] Probabilities : Negative={prob[0,0]:.4f}  Positive={prob[0,1]:.4f}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
