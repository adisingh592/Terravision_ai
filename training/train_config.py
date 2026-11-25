"""
train_config.py
TerraVision AI - Training Configuration & Hyperparameters

Configures:
- Training epochs and batch size
- Learning rates and Adam optimizer decay parameters
- Loss weighting (Lambda L1)
- Automatic Mixed Precision (AMP)
- File system paths for checkpoints, outputs, and logging
"""

import os
import sys
import torch

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.config import (
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    IMAGE_SIZE,
    LAMBDA_L1,
    LEARNING_RATE,
    BETA1,
    BETA2,
    get_device
)

# -------------------------------------------------------------------------
# Training Hyperparameters
# -------------------------------------------------------------------------
BATCH_SIZE = 4                  # Optimal batch size for 6GB NVIDIA RTX 3050 Laptop GPU
NUM_EPOCHS = 100                # Target number of training epochs
NUM_WORKERS = 0                 # 0 subprocesses recommended on Windows to avoid IPC issues
SAMPLE_INTERVAL = 5             # Save visual progress comparison every N epochs
CHECKPOINT_INTERVAL = 10        # Save periodic model checkpoint every N epochs

# Optimizers
LR_G = LEARNING_RATE            # 0.0002
LR_D = LEARNING_RATE            # 0.0002

# Hardware & Acceleration
DEVICE = get_device()
USE_AMP = torch.cuda.is_available()  # Automatic Mixed Precision for speed and reduced VRAM

# -------------------------------------------------------------------------
# Directories & File Paths
# -------------------------------------------------------------------------
TRAIN_MAPS_DIR = os.path.join(PROJECT_ROOT, "dataset", "train", "maps")
TRAIN_SATS_DIR = os.path.join(PROJECT_ROOT, "dataset", "train", "satellites")
VAL_MAPS_DIR = os.path.join(PROJECT_ROOT, "dataset", "validation", "maps")
VAL_SATS_DIR = os.path.join(PROJECT_ROOT, "dataset", "validation", "satellites")
TEST_MAPS_DIR = os.path.join(PROJECT_ROOT, "dataset", "test", "maps")
TEST_SATS_DIR = os.path.join(PROJECT_ROOT, "dataset", "test", "satellites")

CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "outputs", "training_samples")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "training_plots")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
HISTORY_CSV_PATH = os.path.join(LOGS_DIR, "training_history.csv")

# Ensure required directories exist
for folder in [CHECKPOINTS_DIR, SAMPLES_DIR, PLOTS_DIR, LOGS_DIR]:
    os.makedirs(folder, exist_ok=True)


def print_training_config():
    """Prints a structured summary of training parameters."""
    print("=" * 65)
    print("        TerraVision AI - Training Configuration")
    print("=" * 65)
    print(f"  - Device                 : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  - GPU Model              : {torch.cuda.get_device_name(0)}")
        print(f"  - GPU VRAM Available     : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        print(f"  - Mixed Precision (AMP)  : {'Enabled' if USE_AMP else 'Disabled'}")
    print(f"  - Image Resolution       : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  - Batch Size             : {BATCH_SIZE}")
    print(f"  - Target Epochs          : {NUM_EPOCHS}")
    print(f"  - Generator LR           : {LR_G}")
    print(f"  - Discriminator LR       : {LR_D}")
    print(f"  - Adam Betas             : ({BETA1}, {BETA2})")
    print(f"  - L1 Loss Weight (λ)     : {LAMBDA_L1}")
    print(f"  - Visual Sample Interval : Every {SAMPLE_INTERVAL} epochs")
    print(f"  - Checkpoint Interval    : Every {CHECKPOINT_INTERVAL} epochs")
    print(f"  - Checkpoints Directory  : {CHECKPOINTS_DIR}")
    print(f"  - History CSV Log        : {HISTORY_CSV_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    print_training_config()
