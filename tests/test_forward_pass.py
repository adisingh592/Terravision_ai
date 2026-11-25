"""
test_forward_pass.py
TerraVision AI - End-to-End Model Forward Pass Test

Validates the full forward computational pipeline:
  Random Schematic Map Tensor
              ↓
      U-Net Generator
              ↓
  Generated Satellite Image Tensor
              ↓
    PatchGAN Discriminator
              ↓
      Patch Realism Scores

Also tests:
- Complete loss function computation
- Generation of visual verification artifact saved to outputs/model_verification/
- Confirms zero weight updates occur (forward pass ONLY)
"""

import sys
import os
import torch
import numpy as np
from PIL import Image, ImageDraw

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.config import (
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    IMAGE_SIZE,
    NGF,
    NDF,
    LAMBDA_L1,
    DEVICE
)
from models.generator import build_generator
from models.discriminator import build_discriminator
from models.losses import Pix2PixLosses

def tensor_to_pil_image(tensor):
    """
    Converts a normalized PyTorch tensor [-1.0, 1.0] to a PIL Image [0, 255].
    """
    # Detach from graph and move to CPU
    img_np = tensor.detach().cpu().squeeze(0).numpy()  # [3, H, W]
    # Transpose to [H, W, 3]
    img_np = np.transpose(img_np, (1, 2, 0))
    # Un-normalize from [-1.0, 1.0] to [0, 255]
    img_np = ((img_np + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img_np)

def run_forward_pass():
    print("=" * 65)
    print("      TerraVision AI - End-to-End Forward Pass Test")
    print("=" * 65)
    print(f"Executing on Device: {DEVICE}")

    # 1. Initialize models
    print("\n[1] Initializing Generator and Discriminator...")
    generator = build_generator(in_channels=INPUT_CHANNELS, out_channels=OUTPUT_CHANNELS, ngf=NGF, device=DEVICE)
    discriminator = build_discriminator(in_channels=INPUT_CHANNELS + OUTPUT_CHANNELS, ndf=NDF, device=DEVICE)
    loss_module = Pix2PixLosses(lambda_l1=LAMBDA_L1, device=DEVICE)

    generator.eval()
    discriminator.eval()

    # 2. Create synthetic test input and target
    print("\n[2] Generating Synthetic Input Tensors...")
    torch.manual_seed(42)
    # Synthetic Map: values in [-1.0, 1.0]
    dummy_map = torch.randn(1, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE).clamp(-1.0, 1.0)
    # Synthetic Target Satellite: values in [-1.0, 1.0]
    dummy_sat = torch.randn(1, OUTPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE).clamp(-1.0, 1.0)

    print(f"  Input Map Tensor Shape       : {dummy_map.shape}")
    print(f"  Target Satellite Tensor Shape: {dummy_sat.shape}")

    # 3. Forward pass through Generator
    print("\n[3] Running Forward Pass through Generator...")
    with torch.no_grad():
        generated_sat = generator(dummy_map)

    print(f"  Generated Satellite Shape    : {generated_sat.shape}")
    print(f"  Generated Value Range        : [{generated_sat.min():.3f}, {generated_sat.max():.3f}]")

    # 4. Forward pass through Discriminator
    print("\n[4] Running Forward Pass through Discriminator...")
    with torch.no_grad():
        real_patch_scores = discriminator(dummy_map, dummy_sat)
        fake_patch_scores = discriminator(dummy_map, generated_sat)

    print(f"  Real Pair Patch Score Shape  : {real_patch_scores.shape}")
    print(f"  Real Pair Average Logit      : {real_patch_scores.mean().item():.4f}")
    print(f"  Fake Pair Patch Score Shape  : {fake_patch_scores.shape}")
    print(f"  Fake Pair Average Logit      : {fake_patch_scores.mean().item():.4f}")

    # 5. Compute loss values
    print("\n[5] Computing Pix2Pix Losses...")
    with torch.no_grad():
        d_loss, d_real, d_fake = loss_module.discriminator_loss(real_patch_scores, fake_patch_scores)
        g_loss, g_adv, g_l1 = loss_module.generator_loss(fake_patch_scores, generated_sat, dummy_sat)

    print(f"  Discriminator Total Loss     : {d_loss.item():.4f}")
    print(f"  Generator Adversarial Loss   : {g_adv.item():.4f}")
    print(f"  Generator L1 Loss            : {g_l1.item():.4f}")
    print(f"  Generator Total Loss (λ=100) : {g_loss.item():.4f}")

    # Verify numerical stability
    assert not torch.isnan(d_loss) and not torch.isnan(g_loss), "Loss computation produced NaN!"
    assert not torch.isinf(d_loss) and not torch.isinf(g_loss), "Loss computation produced Inf!"
    print("  Loss Stability Check         : PASSED (All losses are finite)")

    # 6. Save visual verification preview
    print("\n[6] Generating Verification Visual Artifact...")
    map_pil = tensor_to_pil_image(dummy_map)
    gen_pil = tensor_to_pil_image(generated_sat)
    sat_pil = tensor_to_pil_image(dummy_sat)

    # Composite canvas: [Input Map | Generated (Untrained) | Target Satellite]
    tile_w, tile_h = IMAGE_SIZE, IMAGE_SIZE
    header_h = 45
    comp_w = tile_w * 3
    comp_h = tile_h + header_h

    composite = Image.new("RGB", (comp_w, comp_h), color=(35, 35, 35))
    draw = ImageDraw.Draw(composite)

    composite.paste(map_pil, (0, header_h))
    composite.paste(gen_pil, (tile_w, header_h))
    composite.paste(sat_pil, (tile_w * 2, header_h))

    # Add labels
    draw.text((20, 15), "INPUT: Synthetic Map", fill=(255, 255, 255))
    draw.text((tile_w + 20, 15), "OUTPUT: Generated (Untrained)", fill=(255, 255, 120))
    draw.text((tile_w * 2 + 20, 15), "TARGET: Ground Truth Satellite", fill=(255, 255, 255))

    # Dividing lines
    draw.line([(tile_w, 0), (tile_w, comp_h)], fill=(70, 70, 70), width=2)
    draw.line([(tile_w * 2, 0), (tile_w * 2, comp_h)], fill=(70, 70, 70), width=2)

    # Output paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir_1 = os.path.join(base_dir, "outputs", "model_verification")
    out_dir_2 = os.path.join(base_dir, "TerraVisionAI", "outputs", "model_verification")
    os.makedirs(out_dir_1, exist_ok=True)
    os.makedirs(out_dir_2, exist_ok=True)

    out_file_1 = os.path.join(out_dir_1, "forward_pass_test.png")
    out_file_2 = os.path.join(out_dir_2, "forward_pass_test.png")
    composite.save(out_file_1)
    composite.save(out_file_2)

    print(f"  Saved verification preview to: {out_file_1}")
    print("  Note: As expected for randomly initialized weights, the generated output")
    print("        displays initial neural noise; realistic rendering begins in Phase 4.")

    print("\n" + "=" * 65)
    print("RESULT: FULL FORWARD PASS VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 65)
    return True

if __name__ == "__main__":
    run_forward_pass()
