"""
config.py
TerraVision AI - Model Architecture Configuration

Centralized configuration for the Pix2Pix Generative Adversarial Network:
- Input & Output channel configurations
- U-Net Generator parameters
- PatchGAN Discriminator parameters
- Hyperparameters (Learning Rate, Adam Betas, L1 Loss Weight)
- Hardware device selection (CUDA GPU with automatic CPU fallback)
"""

import torch

# -------------------------------------------------------------------------
# 1. Dataset & Image Configuration
# -------------------------------------------------------------------------
# The schematic map has 3 channels (RGB)
INPUT_CHANNELS = 3

# The generated satellite image has 3 channels (RGB)
OUTPUT_CHANNELS = 3

# Standard image resolution for Pix2Pix training and inference
IMAGE_SIZE = 256

# -------------------------------------------------------------------------
# 2. Model Architecture Configuration
# -------------------------------------------------------------------------
# Architecture types
GENERATOR_TYPE = "unet_256"
DISCRIMINATOR_TYPE = "patchgan_70x70"

# Base number of filters in the first convolutional layer
# Generator filters: 64 -> 128 -> 256 -> 512 -> 512 -> 512 -> 512 -> 512
NGF = 64  # Number of Generator Filters

# Discriminator filters: 64 -> 128 -> 256 -> 512
NDF = 64  # Number of Discriminator Filters

# Dropout rate used in the bottleneck/decoder layers of U-Net to prevent overfitting
DROPOUT_RATE = 0.5

# LeakyReLU negative slope used throughout the Discriminator and Encoder
LEAKY_RELU_SLOPE = 0.2

# -------------------------------------------------------------------------
# 3. Training & Loss Hyperparameters (Pix2Pix Standards)
# -------------------------------------------------------------------------
# Weight for L1 reconstruction loss: Total Generator Loss = Adv_Loss + LAMBDA_L1 * L1_Loss
# Setting LAMBDA_L1 = 100.0 encourages realistic structure and sharp edges
LAMBDA_L1 = 100.0

# Adam optimizer hyperparameters (as specified in Isola et al., CVPR 2017)
LEARNING_RATE = 0.0002
BETA1 = 0.5
BETA2 = 0.999

# -------------------------------------------------------------------------
# 4. Hardware Device Selection
# -------------------------------------------------------------------------
def get_device(force_cpu=False):
    """
    Selects the computation device.
    Uses CUDA GPU when available; falls back to CPU gracefully otherwise.
    """
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

# Default active device
DEVICE = get_device()

# -------------------------------------------------------------------------
# 5. Configuration Summary Helper
# -------------------------------------------------------------------------
def print_config():
    """Prints a clean summary of the active model configuration."""
    print("=" * 60)
    print("      TerraVision AI - Model Configuration Summary")
    print("=" * 60)
    print(f"  - Input Channels       : {INPUT_CHANNELS} (Schematic Map RGB)")
    print(f"  - Output Channels      : {OUTPUT_CHANNELS} (Satellite Imagery RGB)")
    print(f"  - Image Resolution     : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  - Generator Model      : {GENERATOR_TYPE} (U-Net with Skip Connections)")
    print(f"  - Discriminator Model  : {DISCRIMINATOR_TYPE} (70x70 PatchGAN)")
    print(f"  - Generator Base Filters: {NGF}")
    print(f"  - Discriminator Filters: {NDF}")
    print(f"  - L1 Loss Weight (λ)   : {LAMBDA_L1}")
    print(f"  - Learning Rate        : {LEARNING_RATE}")
    print(f"  - Adam Betas           : ({BETA1}, {BETA2})")
    print(f"  - Target Device        : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  - GPU Name             : {torch.cuda.get_device_name(0)}")
        print(f"  - GPU Total Memory     : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print("=" * 60)

if __name__ == "__main__":
    print_config()
