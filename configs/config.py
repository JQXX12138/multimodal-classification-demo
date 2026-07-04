"""Global configuration for the multimodal classification demo."""

import os

# ---- Reproducibility ----
SEED = 42
IMAGE_SIZE = 224
TABULAR_DIM = 8
NUM_CLASSES = 2
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-4

# ---- Paths ----
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "sample_images")
TABULAR_PATH = os.path.join(DATA_DIR, "synthetic_tabular.csv")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

# ---- Synthetic data ----
NUM_SAMPLES = 300
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---- Device ----
DEVICE = "cuda"  # falls back to cpu if cuda unavailable
