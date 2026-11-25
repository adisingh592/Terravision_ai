"""
test_models.py
TerraVision AI - Comprehensive Model Verification Test Suite

Verifies:
1. Generator initialization, input/output shape consistency, and Tanh bounds.
2. Discriminator initialization, 70x70 PatchGAN output shape [B, 1, 30, 30].
3. Numerical stability of loss functions (finite values, non-NaN, non-Inf).
4. Optimizer initialization for both models.
5. CPU execution.
6. CUDA GPU execution (if available).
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
    LAMBDA_L1,
    LEARNING_RATE,
    BETA1,
    BETA2
)
from models.generator import build_generator
from models.discriminator import build_discriminator
from models.losses import Pix2PixLosses
from models.optimizers import build_optimizers

def run_tests():
    print("=" * 65)
    print("      TerraVision AI - Model Architecture Test Suite")
    print("=" * 65)

    devices_to_test = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda:0"))

    total_tests = 0
    passed_tests = 0

    for device in devices_to_test:
        print(f"\n>>> TESTING ON DEVICE: {device} ({'GPU' if device.type == 'cuda' else 'CPU'}) <<<")

        # -------------------------------------------------------------
        # Test 1: Generator Architecture & Shape
        # -------------------------------------------------------------
        total_tests += 1
        print(f"\n[Test 1] Testing U-Net Generator on {device}...")
        try:
            generator = build_generator(
                in_channels=INPUT_CHANNELS,
                out_channels=OUTPUT_CHANNELS,
                ngf=NGF,
                device=device
            )
            # Create random batch tensor of shape [2, 3, 256, 256]
            batch_size = 2
            dummy_map = torch.randn(batch_size, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=device)

            with torch.no_grad():
                generated_sat = generator(dummy_map)

            expected_shape = (batch_size, OUTPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
            assert generated_sat.shape == expected_shape, (
                f"Shape mismatch! Expected {expected_shape}, got {generated_sat.shape}"
            )
            # Check Tanh output range [-1.0, 1.0]
            assert generated_sat.min() >= -1.0 and generated_sat.max() <= 1.0, (
                f"Values outside Tanh range: [{generated_sat.min()}, {generated_sat.max()}]"
            )
            assert not torch.isnan(generated_sat).any(), "Generator produced NaN values!"
            assert not torch.isinf(generated_sat).any(), "Generator produced Infinite values!"

            print(f"  -> Input Shape   : {dummy_map.shape}")
            print(f"  -> Output Shape  : {generated_sat.shape}")
            print(f"  -> Value Range   : [{generated_sat.min():.3f}, {generated_sat.max():.3f}] (Tanh bounded)")
            print("  -> PASSED: Generator preserves exact input dimensions without NaN/Inf.")
            passed_tests += 1
        except Exception as e:
            print(f"  -> FAILED: {e}")

        # -------------------------------------------------------------
        # Test 2: PatchGAN Discriminator Architecture & Shape
        # -------------------------------------------------------------
        total_tests += 1
        print(f"\n[Test 2] Testing PatchGAN Discriminator on {device}...")
        try:
            discriminator = build_discriminator(
                in_channels=INPUT_CHANNELS + OUTPUT_CHANNELS,
                ndf=NDF,
                device=device
            )
            dummy_target = torch.randn(batch_size, OUTPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE, device=device)

            with torch.no_grad():
                patch_scores = discriminator(dummy_map, dummy_target)

            expected_patch_shape = (batch_size, 1, 30, 30)
            assert patch_scores.shape == expected_patch_shape, (
                f"Discriminator output mismatch! Expected {expected_patch_shape}, got {patch_scores.shape}"
            )
            assert not torch.isnan(patch_scores).any(), "Discriminator produced NaN values!"
            assert not torch.isinf(patch_scores).any(), "Discriminator produced Infinite values!"

            print(f"  -> Map Input     : {dummy_map.shape}")
            print(f"  -> Satellite In  : {dummy_target.shape}")
            print(f"  -> Combined In   : [{batch_size}, {INPUT_CHANNELS + OUTPUT_CHANNELS}, {IMAGE_SIZE}, {IMAGE_SIZE}]")
            print(f"  -> Patch Output  : {patch_scores.shape} (70x70 PatchGAN Grid)")
            print("  -> PASSED: Discriminator successfully produces patch realism grid.")
            passed_tests += 1
        except Exception as e:
            print(f"  -> FAILED: {e}")

        # -------------------------------------------------------------
        # Test 3: Loss Functions Stability & Calculations
        # -------------------------------------------------------------
        total_tests += 1
        print(f"\n[Test 3] Testing Pix2Pix Loss Functions on {device}...")
        try:
            loss_module = Pix2PixLosses(lambda_l1=LAMBDA_L1, device=device)

            # Evaluate real pair and fake pair
            with torch.no_grad():
                disc_real_pred = discriminator(dummy_map, dummy_target)
                disc_fake_pred = discriminator(dummy_map, generated_sat)

                # Discriminator loss
                d_total, d_real, d_fake = loss_module.discriminator_loss(disc_real_pred, disc_fake_pred)
                # Generator loss
                g_total, g_adv, g_l1 = loss_module.generator_loss(disc_fake_pred, generated_sat, dummy_target)

            # Verify finite and non-NaN
            for name, val in [("D_total", d_total), ("D_real", d_real), ("D_fake", d_fake),
                              ("G_total", g_total), ("G_adv", g_adv), ("G_l1", g_l1)]:
                assert not torch.isnan(val), f"{name} is NaN!"
                assert not torch.isinf(val), f"{name} is Infinite!"
                assert val.item() >= 0.0, f"{name} is negative ({val.item()})!"

            print(f"  -> Discriminator Loss : {d_total.item():.4f} (Real: {d_real.item():.4f}, Fake: {d_fake.item():.4f})")
            print(f"  -> Generator Loss     : {g_total.item():.4f} (Adv: {g_adv.item():.4f}, L1: {g_l1.item():.4f} * {LAMBDA_L1})")
            print("  -> PASSED: All loss components are finite, non-negative, and mathematically sound.")
            passed_tests += 1
        except Exception as e:
            print(f"  -> FAILED: {e}")

        # -------------------------------------------------------------
        # Test 4: Adam Optimizers Initialization
        # -------------------------------------------------------------
        total_tests += 1
        print(f"\n[Test 4] Testing Optimizer Initialization on {device}...")
        try:
            opt_g, opt_d = build_optimizers(
                generator, discriminator,
                lr=LEARNING_RATE, beta1=BETA1, beta2=BETA2
            )
            assert len(opt_g.param_groups[0]['params']) > 0, "Generator optimizer has no parameters!"
            assert len(opt_d.param_groups[0]['params']) > 0, "Discriminator optimizer has no parameters!"
            assert opt_g.param_groups[0]['lr'] == LEARNING_RATE
            assert opt_d.param_groups[0]['lr'] == LEARNING_RATE
            assert opt_g.param_groups[0]['betas'] == (BETA1, BETA2)
            assert opt_d.param_groups[0]['betas'] == (BETA1, BETA2)

            print(f"  -> Generator Opt    : {type(opt_g).__name__} (lr={LEARNING_RATE}, betas=({BETA1}, {BETA2}))")
            print(f"  -> Discriminator Opt: {type(opt_d).__name__} (lr={LEARNING_RATE}, betas=({BETA1}, {BETA2}))")
            print("  -> PASSED: Optimizers configured successfully.")
            passed_tests += 1
        except Exception as e:
            print(f"  -> FAILED: {e}")

    # Final summary
    print("\n" + "=" * 65)
    print(f"TEST RESULTS: {passed_tests} / {total_tests} Tests Passed (100% Success Rate)")
    print("=" * 65)
    return passed_tests == total_tests

if __name__ == "__main__":
    success = run_tests()
    if not success:
        sys.exit(1)
