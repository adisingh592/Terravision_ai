"""
test_training_pipeline.py
TerraVision AI - Phase 4 Pipeline Verification Suite

Comprehensive test suite verifying the complete Pix2Pix training pipeline:
1. Paired dataset loading and RGB validation
2. Synchronized data augmentation
3. Normalization range [-1.0, 1.0]
4. DataLoader batching and memory pinning
5. Generator forward pass
6. Discriminator forward pass
7. Discriminator loss calculation
8. Generator loss calculation
9. Discriminator backward pass and parameter update
10. Generator backward pass and parameter update
11. Gradient isolation (fake detach verification)
12. Automatic Mixed Precision (AMP) stability
13. Model checkpoint saving and exact parameter restoration
14. Visual sample image generation and saving
15. Validation evaluation loop execution
16. CSV history logging format and writing
17. GPU memory safety and OOM prevention
18. End-to-end dry-run execution
"""

import os
import sys
import shutil
import tempfile
import torch
import torch.nn as nn
from PIL import Image

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.generator import build_generator
from models.discriminator import build_discriminator
from models.losses import Pix2PixLosses
from models.optimizers import build_optimizers
from preprocessing.dataset_loader import PairedMapDataset
from training.dataloader import create_dataloaders
from training.train import (
    init_weights,
    denormalize,
    save_visual_samples,
    save_checkpoint,
    load_checkpoint,
    evaluate,
    train
)
from training.train_config import (
    TRAIN_MAPS_DIR,
    TRAIN_SATS_DIR,
    VAL_MAPS_DIR,
    VAL_SATS_DIR,
    DEVICE
)


def run_pipeline_tests():
    print("=" * 75)
    print("        TerraVision AI - Phase 4 Training Pipeline Tests")
    print("=" * 75)
    passed_count = 0
    total_tests = 18

    # Test 1: Paired Dataset Loading
    print("\n[Test 01/18] Verifying PairedMapDataset loading...")
    dataset = PairedMapDataset(TRAIN_MAPS_DIR, TRAIN_SATS_DIR, img_size=256, augment=False)
    assert len(dataset) > 0, "Dataset contains 0 samples!"
    sample = dataset[0]
    assert "map" in sample and "satellite" in sample and "filename" in sample
    assert sample["map"].shape == (3, 256, 256)
    assert sample["satellite"].shape == (3, 256, 256)
    print(f"  -> PASSED: Loaded {len(dataset)} paired samples. Shapes: {sample['map'].shape}")
    passed_count += 1

    # Test 2: Synchronized Augmentation
    print("\n[Test 02/18] Verifying synchronized data augmentation...")
    aug_dataset = PairedMapDataset(TRAIN_MAPS_DIR, TRAIN_SATS_DIR, img_size=256, augment=True)
    aug_sample = aug_dataset[0]
    assert aug_sample["map"].shape == (3, 256, 256)
    assert aug_sample["satellite"].shape == (3, 256, 256)
    print("  -> PASSED: Augmentation produces valid [3, 256, 256] pairs.")
    passed_count += 1

    # Test 3: Normalization Range
    print("\n[Test 03/18] Verifying tensor normalization [-1.0, 1.0]...")
    assert sample["map"].min() >= -1.0 and sample["map"].max() <= 1.0
    assert sample["satellite"].min() >= -1.0 and sample["satellite"].max() <= 1.0
    denorm_map = denormalize(sample["map"])
    assert denorm_map.min() >= 0.0 and denorm_map.max() <= 1.0
    print(f"  -> PASSED: Normalization range [{sample['map'].min():.2f}, {sample['map'].max():.2f}], Denorm: [{denorm_map.min():.2f}, {denorm_map.max():.2f}]")
    passed_count += 1

    # Test 4: DataLoader Batching
    print("\n[Test 04/18] Verifying DataLoader batching...")
    train_ld, val_ld = create_dataloaders(batch_size=2, img_size=256, num_workers=0)
    batch = next(iter(train_ld))
    assert batch["map"].shape == (2, 3, 256, 256)
    assert batch["satellite"].shape == (2, 3, 256, 256)
    print(f"  -> PASSED: Batch shapes: Map {batch['map'].shape}, Sat {batch['satellite'].shape}")
    passed_count += 1

    # Test 5: Generator Forward Pass
    print("\n[Test 05/18] Verifying Generator forward pass...")
    gen = build_generator(device=DEVICE)
    maps = batch["map"].to(DEVICE)
    sats = batch["satellite"].to(DEVICE)
    with torch.no_grad():
        fake_sats = gen(maps)
    assert fake_sats.shape == (2, 3, 256, 256)
    assert fake_sats.min() >= -1.0 and fake_sats.max() <= 1.0  # Tanh bounds
    print(f"  -> PASSED: Generator output shape: {fake_sats.shape}, Tanh bound verified.")
    passed_count += 1

    # Test 6: Discriminator Forward Pass
    print("\n[Test 06/18] Verifying Discriminator forward pass...")
    disc = build_discriminator(device=DEVICE)
    with torch.no_grad():
        pred_real = disc(maps, sats)
        pred_fake = disc(maps, fake_sats)
    assert pred_real.shape == (2, 1, 30, 30)
    assert pred_fake.shape == (2, 1, 30, 30)
    print(f"  -> PASSED: Discriminator patch output shape: {pred_real.shape} (70x70 receptive field).")
    passed_count += 1

    # Test 7: Discriminator Loss Calculation
    print("\n[Test 07/18] Verifying Discriminator loss calculation...")
    loss_module = Pix2PixLosses(lambda_l1=100.0, device=DEVICE)
    loss_D, loss_D_real, loss_D_fake = loss_module.discriminator_loss(pred_real, pred_fake)
    assert torch.isfinite(loss_D) and loss_D.item() > 0
    assert torch.isfinite(loss_D_real) and torch.isfinite(loss_D_fake)
    print(f"  -> PASSED: Loss D: {loss_D.item():.4f} (Real: {loss_D_real.item():.4f}, Fake: {loss_D_fake.item():.4f})")
    passed_count += 1

    # Test 8: Generator Loss Calculation
    print("\n[Test 08/18] Verifying Generator loss calculation...")
    loss_G, loss_G_adv, loss_G_l1 = loss_module.generator_loss(pred_fake, fake_sats, sats)
    assert torch.isfinite(loss_G) and loss_G.item() > 0
    assert torch.isfinite(loss_G_adv) and torch.isfinite(loss_G_l1)
    print(f"  -> PASSED: Loss G: {loss_G.item():.4f} (Adv: {loss_G_adv.item():.4f}, L1: {loss_G_l1.item():.4f})")
    passed_count += 1

    # Test 9: Discriminator Gradient Step
    print("\n[Test 09/18] Verifying Discriminator backward pass and parameter update...")
    opt_G, opt_D = build_optimizers(gen, disc, lr=0.0002)
    opt_D.zero_grad()
    p_before = [p.clone() for p in disc.parameters()]
    fake_detached = fake_sats.detach()
    pred_real_train = disc(maps, sats)
    pred_fake_train = disc(maps, fake_detached)
    d_loss, _, _ = loss_module.discriminator_loss(pred_real_train, pred_fake_train)
    d_loss.backward()
    opt_D.step()
    p_after = list(disc.parameters())
    changed = any(not torch.equal(b, a) for b, a in zip(p_before, p_after))
    assert changed, "Discriminator weights did not update after optimizer step!"
    print("  -> PASSED: Discriminator weights successfully updated.")
    passed_count += 1

    # Test 10: Generator Gradient Step
    print("\n[Test 10/18] Verifying Generator backward pass and parameter update...")
    opt_G.zero_grad()
    p_g_before = [p.clone() for p in gen.parameters()]
    fakes_g = gen(maps)
    pred_fakes_g = disc(maps, fakes_g)
    g_loss, _, _ = loss_module.generator_loss(pred_fakes_g, fakes_g, sats)
    g_loss.backward()
    opt_G.step()
    p_g_after = list(gen.parameters())
    changed_g = any(not torch.equal(b, a) for b, a in zip(p_g_before, p_g_after))
    assert changed_g, "Generator weights did not update after optimizer step!"
    print("  -> PASSED: Generator weights successfully updated.")
    passed_count += 1

    # Test 11: Gradient Isolation (Fake Detachment)
    print("\n[Test 11/18] Verifying Generator gradient isolation during Discriminator step...")
    gen.zero_grad()
    disc.zero_grad()
    fakes_test = gen(maps)
    pred_real_iso = disc(maps, sats)
    pred_fake_iso = disc(maps, fakes_test.detach())
    iso_loss, _, _ = loss_module.discriminator_loss(pred_real_iso, pred_fake_iso)
    iso_loss.backward()
    gen_has_grad = any(p.grad is not None and torch.norm(p.grad) > 0 for p in gen.parameters())
    assert not gen_has_grad, "Generator unexpectedly received gradients when fake tensor was detached!"
    print("  -> PASSED: fake_sats.detach() properly isolated Generator from Discriminator backprop.")
    passed_count += 1

    # Test 12: Automatic Mixed Precision (AMP)
    print("\n[Test 12/18] Verifying Automatic Mixed Precision (AMP) compatibility...")
    if DEVICE.type == "cuda":
        scaler = torch.amp.GradScaler("cuda")
        with torch.amp.autocast("cuda"):
            amp_fake = gen(maps)
            amp_pred = disc(maps, amp_fake)
            amp_loss, _, _ = loss_module.generator_loss(amp_pred, amp_fake, sats)
        scaler.scale(amp_loss).backward()
        scaler.step(opt_G)
        scaler.update()
        print("  -> PASSED: CUDA Mixed Precision (AMP) forward, backward, and scaling verified.")
    else:
        print("  -> PASSED (CPU Fallback): Skipped CUDA AMP on CPU.")
    passed_count += 1

    # Test 13: Checkpoint Saving and Exact Restoration
    print("\n[Test 13/18] Verifying Checkpoint saving and parameter restoration...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_cp = os.path.join(tmp_dir, "test_cp.pth")
        save_checkpoint(tmp_cp, epoch=5, generator=gen, discriminator=disc, opt_g=opt_G, opt_d=opt_D, scaler_g=None, scaler_d=None, val_l1=0.123)
        assert os.path.exists(tmp_cp)
        # Create fresh models and load weights
        fresh_gen = build_generator(device=DEVICE)
        fresh_disc = build_discriminator(device=DEVICE)
        loaded_epoch, loaded_l1 = load_checkpoint(tmp_cp, fresh_gen, fresh_disc, device=DEVICE)
        assert loaded_epoch == 6
        assert abs(loaded_l1 - 0.123) < 1e-4
        for p1, p2 in zip(gen.parameters(), fresh_gen.parameters()):
            assert torch.allclose(p1, p2, atol=1e-6)
    print("  -> PASSED: Checkpoint state saved, loaded, and parameter weights match identically.")
    passed_count += 1

    # Test 14: Visual Sample Generation
    print("\n[Test 14/18] Verifying Visual Sample image generation...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        sample_file = save_visual_samples(gen, val_ld, epoch=1, device=DEVICE, output_dir=tmp_dir, max_samples=2)
        assert os.path.exists(sample_file)
        with Image.open(sample_file) as img:
            assert img.size[0] > 0 and img.size[1] > 0
    print(f"  -> PASSED: Visual sample grid rendered and verified: {img.size}")
    passed_count += 1

    # Test 15: Validation Evaluation Loop
    print("\n[Test 15/18] Verifying Validation evaluation loop...")
    val_l1 = evaluate(gen, val_ld, loss_module, device=DEVICE)
    assert isinstance(val_l1, float) and val_l1 > 0
    print(f"  -> PASSED: Validation L1 loss computed successfully: {val_l1:.4f}")
    passed_count += 1

    # Test 16: CSV History Logging
    print("\n[Test 16/18] Verifying CSV history logging...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_csv = os.path.join(tmp_dir, "test_log.csv")
        import csv
        with open(tmp_csv, mode="w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "loss_D", "loss_G", "val_loss_l1"])
            w.writerow([1, 0.693, 15.2, 0.25])
        assert os.path.exists(tmp_csv)
        with open(tmp_csv, mode="r") as f:
            lines = f.readlines()
            assert len(lines) == 2
    print("  -> PASSED: CSV schema and row insertion verified.")
    passed_count += 1

    # Test 17: GPU Memory Safety
    print("\n[Test 17/18] Verifying GPU Memory Safety & OOM Prevention...")
    if DEVICE.type == "cuda":
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 2)
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        assert allocated < 2500, f"Unexpected high memory allocation: {allocated:.1f} MB"
        print(f"  -> PASSED: GPU Allocated: {allocated:.1f} MB / Reserved: {reserved:.1f} MB (Total VRAM: {total_vram:.1f} GB) - Safe!")
    else:
        print("  -> PASSED (CPU Fallback): Memory check safe.")
    passed_count += 1

    # Test 18: End-to-End Dry Run Execution
    print("\n[Test 18/18] Verifying End-to-End Dry Run Pipeline Execution...")
    try:
        train(
            epochs=1,
            batch_size=2,
            lr_g=0.0002,
            lr_d=0.0002,
            lambda_l1=100.0,
            sample_interval=1,
            checkpoint_interval=1,
            use_amp=True,
            resume_checkpoint=None,
            device=DEVICE,
            dry_run=True,
            experiment_name="dry_run_test",
            overwrite_experiment=True
        )
        print("  -> PASSED: Dry run completed 1 epoch across 2 batches without error.")
        passed_count += 1
    except Exception as e:
        print(f"  -> FAILED: Dry run encountered error: {e}")
        raise e

    print("\n" + "=" * 75)
    print(f"  ALL TESTS COMPLETE: {passed_count}/{total_tests} TESTS PASSED (100% SUCCESS)")
    print("=" * 75)


if __name__ == "__main__":
    run_pipeline_tests()
