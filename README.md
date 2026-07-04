# Multimodal Classification Demo

A **generic multimodal classification pipeline** demonstrating how to combine **image features** (CNN embeddings) with **tabular features** (numeric data) for binary classification.

> **This is a simplified, desensitized technical demo** built with public frameworks (PyTorch, scikit-learn, OpenCV).  
> It uses **100% synthetic data** and contains **no private medical images, clinical records, patent documents,
> or production model parameters.**

---

## Pipeline Overview

![Pipeline](docs/pipeline.png)

```
Synthetic Image ---> ResNet18 Backbone ---> 512-dim Embedding ---+
                                                                 |
                                                                 +---> Concatenate ---> MLP ---> Binary Prediction
                                                                 |
Synthetic Tabular ---> MLP Encoder ------------------------------+
```

---

## Project Structure

```
multimodal-classification-demo/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   └── config.py                  # Global configuration & hyperparameters
├── data/                          # Generated data (gitignored)
│   ├── sample_images/             # 300 synthetic 224x224 PNG images
│   ├── synthetic_tabular.csv      # 300 rows x 8 numeric features
│   ├── train.csv / val.csv / test.csv
│   └── image_embeddings.csv       # Extracted 512-dim vectors
├── scripts/
│   ├── generate_synthetic_data.py # Step 1: Create all synthetic data
│   ├── train_image_branch.py      # Step 2: Train ResNet18
│   ├── extract_features.py        # Step 3: Extract image embeddings
│   ├── train_tabular_branch.py    # Step 4: Train MLP on tabular data
│   ├── train_fusion_model.py      # Step 5: Train late-fusion classifier
│   ├── inference.py               # Step 6: End-to-end inference
│   └── generate_pipeline_diagram.py
├── src/
│   ├── datasets.py                # PyTorch Dataset classes
│   ├── models.py                  # ImageBranch (ResNet18) & TabularBranch (MLP)
│   ├── fusion.py                  # Late-fusion classifier
│   └── utils.py                   # Metrics, plotting, seeding, I/O
├── outputs/
│   ├── figures/                   # Training curves & confusion matrices
│   └── checkpoints/               # Model weights & metrics JSON
└── docs/
    └── pipeline.png               # Pipeline flowchart
```

---

## Technical Stack

| Component | Library |
|-----------|---------|
| Image model | PyTorch + torchvision (ResNet18, pretrained on ImageNet) |
| Tabular model | PyTorch (3-layer MLP) |
| Fusion | PyTorch (late fusion via concatenation + 3-layer MLP) |
| Image I/O | OpenCV |
| Data handling | pandas, numpy |
| Evaluation | scikit-learn |
| Visualization | matplotlib |

---

## Data

All data is **100% synthetic**:

| Data | Generation | Details |
|------|-----------|---------|
| Images | OpenCV drawing primitives | 224x224 RGB, class-correlated colors & shapes |
| Tabular | Gaussian sampling | 8 numeric features with class-conditional distributions |
| Labels | Random (balanced) | Binary 0/1 |

**No real patient data, medical images, or clinical records are included.**

---

## Quick Start

### Prerequisites

- Python 3.9+
- PyTorch 1.12+ with torchvision

### Installation

```bash
git clone <repo-url>
cd multimodal-classification-demo
pip install -r requirements.txt
```

### Run the full pipeline

```bash
# Step 1: Generate synthetic data
python scripts/generate_synthetic_data.py

# Step 2: Train image branch (ResNet18)
python scripts/train_image_branch.py

# Step 3: Extract image embeddings
python scripts/extract_features.py

# Step 4: Train tabular branch (MLP)
python scripts/train_tabular_branch.py

# Step 5: Train fusion model
python scripts/train_fusion_model.py

# Step 6: Run inference
python scripts/inference.py \
  --image_path data/sample_images/sample_0001.png \
  --tabular "0.5,0.2,-0.3,1.0,0.0,-0.5,0.8,0.1"
```

### Generate pipeline diagram

```bash
python scripts/generate_pipeline_diagram.py
```

### Expected output

Each script prints `[OK]` status messages and key metrics:

```
[1/3] Loading data ...
  Train: 210  Val: 45  Test: 45
  Image batch shape : torch.Size([8, 3, 224, 224])
  Label batch shape : torch.Size([8])

[2/3] Training image branch (ResNet18) for 10 epochs ...
  Epoch 1/10 [train]: ...
    val acc=0.9556  f1=0.9524  loss=0.2341
  [OK] Best checkpoint saved to outputs/checkpoints/image_branch.pt

[3/3] Evaluating on test set ...
  Test  acc=0.9333  precision=0.9000  recall=0.9474  f1=0.9231
  [OK] Metrics saved to outputs/checkpoints/metrics_image_branch.json
```

---

## Evaluation

After training, check `outputs/checkpoints/` for JSON metric files and `outputs/figures/` for plots:

| Output | Content |
|--------|---------|
| `metrics_image_branch.json` | Accuracy, precision, recall, F1 |
| `metrics_tabular_branch.json` | Accuracy, precision, recall, F1 |
| `metrics_fusion_model.json` | Accuracy, precision, recall, F1 |
| `*_cm.png` | Confusion matrices |
| `*_curves.png` | Training loss & validation accuracy curves |

> **Note on metrics:** Because the dataset is fully synthetic and generated with
> controllable visual and statistical patterns, the reported metrics are only used to
> verify pipeline correctness rather than represent real-world performance. High scores
> on synthetic data are expected and do not indicate overfitting or task simplicity
> — they simply confirm the pipeline is end-to-end functional.

---

## Data Leakage Prevention

- **Pre-defined splits**: `train.csv` / `val.csv` / `test.csv` are created once and reused across all steps.
- **No cross-split contamination**: sample_ids are verified to have zero overlap between splits.
- **Test set isolation**: the test set is used exactly once for final evaluation, never during model selection.
- **Reproducible splits**: fixed random seed ensures consistent splits across runs.

---

## Reproducibility

Fixed random seeds are set across `random`, `numpy`, `torch`, and `cuda`:

```python
from src.utils import set_seed
set_seed(42)
```

All hyperparameters are centralized in `configs/config.py`:

```python
SEED = 42
IMAGE_SIZE = 224
TABULAR_DIM = 8
NUM_CLASSES = 2
BATCH_SIZE = 8
EPOCHS = 10
```

---

## Anonymization Strategy

This repository is a **simplified technical demo**. It does **not** contain:

- Private medical images or clinical data
- Patent documents or confidential algorithms
- Production model weights or parameters
- Domain-specific threshold or rule-based strategies
- Real experimental results

| Original Research Project | Public Demo |
|---|---|
| Domain-specific image and clinical features | Synthetic image features and synthetic tabular features |
| Medical prediction task | Generic binary classification |
| Patent-related fusion strategy | Generic late fusion classifier |
| Segmentation-based feature extraction | CNN-based image embedding (ResNet18) |
| Private medical/clinical data | 100% synthetic OpenCV images and Gaussian-sampled tabular data |

---

## Author

Chen Boxuan
GitHub: [JQXX12138](https://github.com/JQXX12138)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
