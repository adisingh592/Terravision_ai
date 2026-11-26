"""
train_config.py
TerraVision AI - Training Configuration & Hyperparameters

Configures:
- Training epochs, batch size, and reproducible random seed
- Learning rates and Adam optimizer decay parameters
- Loss weighting (Lambda L1)
- Automatic Mixed Precision (AMP)
- File system paths for experiments, checkpoints, outputs, and logging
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
RANDOM_SEED = 42                # Fixed seed for reproducibility

# Optimizers
LR_G = LEARNING_RATE            # 0.0002
LR_D = LEARNING_RATE            # 0.0002

# Hardware & Acceleration
DEVICE = get_device()
USE_AMP = torch.cuda.is_available()  # Automatic Mixed Precision for speed and reduced VRAM

# Default Experiment Name
DEFAULT_EXPERIMENT = "baseline"

# -------------------------------------------------------------------------
# Directories & File Paths
# -------------------------------------------------------------------------
DATASET_ROOT = os.environ.get("TERRAVISION_DATASET_ROOT", os.path.join(PROJECT_ROOT, "dataset"))
if not os.path.isabs(DATASET_ROOT):
    DATASET_ROOT = os.path.join(PROJECT_ROOT, DATASET_ROOT)

TRAIN_MAPS_DIR = os.path.join(DATASET_ROOT, "train", "maps")
TRAIN_SATS_DIR = os.path.join(DATASET_ROOT, "train", "satellites")
VAL_MAPS_DIR = os.path.join(DATASET_ROOT, "validation", "maps")
VAL_SATS_DIR = os.path.join(DATASET_ROOT, "validation", "satellites")
TEST_MAPS_DIR = os.path.join(DATASET_ROOT, "test", "maps")
TEST_SATS_DIR = os.path.join(DATASET_ROOT, "test", "satellites")

CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
EXPERIMENTS_CHECKPOINTS_DIR = os.path.join(CHECKPOINTS_DIR, "experiments")

SAMPLES_DIR = os.path.join(PROJECT_ROOT, "outputs", "training_samples")
EXPERIMENTS_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "experiments")
EVALUATION_DIR = os.path.join(PROJECT_ROOT, "outputs", "evaluation")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "training_plots")

LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
HISTORY_CSV_PATH = os.path.join(LOGS_DIR, "training_history.csv")

# Ensure required directories exist
for folder in [
    CHECKPOINTS_DIR,
    EXPERIMENTS_CHECKPOINTS_DIR,
    SAMPLES_DIR,
    EXPERIMENTS_OUTPUT_DIR,
    EVALUATION_DIR,
    PLOTS_DIR,
    LOGS_DIR,
]:
    os.makedirs(folder, exist_ok=True)


def get_experiment_paths(experiment_name=DEFAULT_EXPERIMENT):
    """Returns isolated checkpoint, sample output, and log paths for an experiment."""
    cp_dir = os.path.join(EXPERIMENTS_CHECKPOINTS_DIR, experiment_name)
    out_dir = os.path.join(EXPERIMENTS_OUTPUT_DIR, experiment_name)
    os.makedirs(cp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    return {
        "checkpoints_dir": cp_dir,
        "samples_dir": out_dir,
        "config_json": os.path.join(cp_dir, "config.json"),
        "experiment_csv": os.path.join(cp_dir, "training_history.csv"),
        "eval_json": os.path.join(cp_dir, "evaluation_results.json"),
    }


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
    print(f"  - Random Seed            : {RANDOM_SEED}")
    print(f"  - Generator LR           : {LR_G}")
    print(f"  - Discriminator LR       : {LR_D}")
    print(f"  - Adam Betas             : ({BETA1}, {BETA2})")
    print(f"  - L1 Loss Weight (λ)     : {LAMBDA_L1}")
    print(f"  - Visual Sample Interval : Every {SAMPLE_INTERVAL} epochs")
    print(f"  - Checkpoint Interval    : Every {CHECKPOINT_INTERVAL} epochs")
    print(f"  - Baseline Checkpoints   : {os.path.join(EXPERIMENTS_CHECKPOINTS_DIR, DEFAULT_EXPERIMENT)}")
    print(f"  - Baseline Samples       : {os.path.join(EXPERIMENTS_OUTPUT_DIR, DEFAULT_EXPERIMENT)}")
    print(f"  - History CSV Log        : {HISTORY_CSV_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    print_training_config()
