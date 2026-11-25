"""
model_summary.py
TerraVision AI - Model Architecture Summary & Parameter Counter

Displays:
- Layer breakdown of U-Net Generator and PatchGAN Discriminator
- Total and Trainable Parameter Counts
- Tensor Input and Output Shapes
- Target Hardware Device
"""

import sys
import os
import torch

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.config import (
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    IMAGE_SIZE,
    NGF,
    NDF,
    DEVICE,
    GENERATOR_TYPE,
    DISCRIMINATOR_TYPE
)
from models.generator import build_generator
from models.discriminator import build_discriminator

def count_parameters(model):
    """Returns total parameters and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def print_model_summary():
    print("=" * 70)
    print("        TerraVision AI - Deep Learning Model Summary")
    print("=" * 70)
    print(f"Active Device               : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU Hardware                : {torch.cuda.get_device_name(0)}")
        print(f"Dedicated VRAM              : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print(f"Standard Input Resolution   : {IMAGE_SIZE} x {IMAGE_SIZE} x {INPUT_CHANNELS} (RGB)")
    print(f"Standard Output Resolution  : {IMAGE_SIZE} x {IMAGE_SIZE} x {OUTPUT_CHANNELS} (RGB)")
    print("-" * 70)

    # 1. Generator Summary
    print("\n[1] GENERATOR: U-Net (Pix2Pix Architecture)")
    print(f"  Model Type                : {GENERATOR_TYPE}")
    print(f"  Input Tensor Shape        : [Batch, {INPUT_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}] (Schematic Map)")
    print(f"  Output Tensor Shape       : [Batch, {OUTPUT_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}] (Satellite Image)")
    print(f"  Base Filter Channels (ngf): {NGF}")
    
    gen = build_generator(in_channels=INPUT_CHANNELS, out_channels=OUTPUT_CHANNELS, ngf=NGF, device=DEVICE)
    gen_total, gen_trainable = count_parameters(gen)
    print(f"  Total Parameters          : {gen_total:,}")
    print(f"  Trainable Parameters      : {gen_trainable:,}")

    print("\n  Encoder Stages (Downsampling):")
    print(f"    - e1 : Conv(3 -> 64, k4, s2, p1)       -> Spatial: [128, 128]")
    print(f"    - e2 : Conv(64 -> 128, k4, s2, p1)+BN   -> Spatial: [64, 64]")
    print(f"    - e3 : Conv(128 -> 256, k4, s2, p1)+BN  -> Spatial: [32, 32]")
    print(f"    - e4 : Conv(256 -> 512, k4, s2, p1)+BN  -> Spatial: [16, 16]")
    print(f"    - e5 : Conv(512 -> 512, k4, s2, p1)+BN  -> Spatial: [8, 8]")
    print(f"    - e6 : Conv(512 -> 512, k4, s2, p1)+BN  -> Spatial: [4, 4]")
    print(f"    - e7 : Conv(512 -> 512, k4, s2, p1)+BN  -> Spatial: [2, 2]")
    print(f"    - e8 : Conv(512 -> 512, k4, s2, p1)     -> Spatial: [1, 1] (Bottleneck)")

    print("\n  Decoder Stages (Upsampling + Skip Connections):")
    print(f"    - d1 : Deconv(512 -> 512)+Drop + Skip(e7:512)   -> Cat: 1024 -> Spatial: [2, 2]")
    print(f"    - d2 : Deconv(1024 -> 512)+Drop + Skip(e6:512)  -> Cat: 1024 -> Spatial: [4, 4]")
    print(f"    - d3 : Deconv(1024 -> 512)+Drop + Skip(e5:512)  -> Cat: 1024 -> Spatial: [8, 8]")
    print(f"    - d4 : Deconv(1024 -> 512) + Skip(e4:512)       -> Cat: 1024 -> Spatial: [16, 16]")
    print(f"    - d5 : Deconv(1024 -> 256) + Skip(e3:256)       -> Cat: 512  -> Spatial: [32, 32]")
    print(f"    - d6 : Deconv(512 -> 128) + Skip(e2:128)        -> Cat: 256  -> Spatial: [64, 64]")
    print(f"    - d7 : Deconv(256 -> 64) + Skip(e1:64)          -> Cat: 128  -> Spatial: [128, 128]")
    print(f"    - Out: Deconv(128 -> 3, k4, s2, p1) + Tanh()    -> Final: 3  -> Spatial: [256, 256]")

    # 2. Discriminator Summary
    print("\n" + "-" * 70)
    print("\n[2] DISCRIMINATOR: 70x70 PatchGAN")
    print(f"  Model Type                : {DISCRIMINATOR_TYPE}")
    print(f"  Input Map Tensor Shape    : [Batch, {INPUT_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}]")
    print(f"  Candidate Satellite Shape : [Batch, {OUTPUT_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}]")
    print(f"  Combined Channel Input    : [Batch, {INPUT_CHANNELS + OUTPUT_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}]")
    print(f"  Output Patch Grid Shape   : [Batch, 1, 30, 30] (Receptive Field: 70x70 pixels)")
    print(f"  Base Filter Channels (ndf): {NDF}")

    disc = build_discriminator(in_channels=INPUT_CHANNELS + OUTPUT_CHANNELS, ndf=NDF, device=DEVICE)
    disc_total, disc_trainable = count_parameters(disc)
    print(f"  Total Parameters          : {disc_total:,}")
    print(f"  Trainable Parameters      : {disc_trainable:,}")

    print("\n  Discriminator Layer Stages:")
    print(f"    - Layer 1: Conv(6 -> 64, k4, s2, p1) + LeakyReLU      -> Spatial: [128, 128]")
    print(f"    - Layer 2: Conv(64 -> 128, k4, s2, p1) + BN + LeakyReLU -> Spatial: [64, 64]")
    print(f"    - Layer 3: Conv(128 -> 256, k4, s2, p1) + BN + LeakyReLU-> Spatial: [32, 32]")
    print(f"    - Layer 4: Conv(256 -> 512, k4, s1, p1) + BN + LeakyReLU-> Spatial: [31, 31]")
    print(f"    - Layer 5: Conv(512 -> 1, k4, s1, p1) (Raw Logits)     -> Spatial: [30, 30]")

    # 3. Overall Totals
    print("\n" + "=" * 70)
    print(f"TOTAL SYSTEM PARAMETERS     : {gen_total + disc_total:,}")
    print(f"TOTAL TRAINABLE PARAMETERS  : {gen_trainable + disc_trainable:,}")
    print("=" * 70)

if __name__ == "__main__":
    print_model_summary()
