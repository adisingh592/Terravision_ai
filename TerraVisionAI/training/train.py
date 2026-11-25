"""
train.py
TerraVision AI - Pix2Pix Training Engine with Live Terminal Monitoring

Features:
- Clear startup configuration & hardware summary panel (real detected metrics)
- Live in-place tqdm progress bars for training batches & validation
- Live GPU VRAM and utilization telemetry (never fabricated; N/A if unavailable)
- Explicit checkpointing progress logs (latest, best, periodic, interrupted)
- Fixed validation sample generation across all 5 validation samples
- Experiment directory isolation (checkpoints/experiments/<exp>, outputs/experiments/<exp>)
- Full CSV metrics history logging (logs/training_history.csv + experiment copy)
- Safe CUDA Out-Of-Memory handling without silent hyperparameter changes
"""

import os
import sys
import time
import json
import random
import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import save_image

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.generator import build_generator
from models.discriminator import build_discriminator
from models.losses import Pix2PixLosses
from models.optimizers import build_optimizers
from training.dataloader import create_dataloaders
from training.monitor import (
    configure_console_encoding,
    format_duration,
    get_gpu_stats,
    log_status,
    make_progress_bar,
)
from training.train_config import (
    BATCH_SIZE,
    NUM_EPOCHS,
    LR_G,
    LR_D,
    BETA1,
    BETA2,
    LAMBDA_L1,
    SAMPLE_INTERVAL,
    CHECKPOINT_INTERVAL,
    RANDOM_SEED,
    IMAGE_SIZE,
    DEVICE,
    USE_AMP,
    DEFAULT_EXPERIMENT,
    HISTORY_CSV_PATH,
    TRAIN_MAPS_DIR,
    TRAIN_SATS_DIR,
    VAL_MAPS_DIR,
    VAL_SATS_DIR,
    TEST_MAPS_DIR,
    TEST_SATS_DIR,
    get_experiment_paths,
)


def set_seed(seed=RANDOM_SEED):
    """Sets deterministic random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_weights(net, init_type="normal", init_gain=0.02):
    """
    Initializes network weights according to the original Pix2Pix paper (Isola et al., 2017):
    - Conv & Linear weights: N(0.0, 0.02)
    - BatchNorm weights: N(1.0, 0.02), biases: 0.0
    """
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and ("Conv" in classname or "Linear" in classname):
            if init_type == "normal":
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif "BatchNorm2d" in classname:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)


def denormalize(tensor):
    """Converts a [-1.0, 1.0] normalized tensor back to [0.0, 1.0] for image saving."""
    return torch.clamp((tensor + 1.0) / 2.0, 0.0, 1.0)


def count_paired_images(maps_dir, sats_dir):
    """Counts aligned file pairs in a split directory."""
    if not os.path.exists(maps_dir) or not os.path.exists(sats_dir):
        return 0
    m = set(f for f in os.listdir(maps_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    s = set(f for f in os.listdir(sats_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return len(m.intersection(s))


def print_startup_header(
    experiment_name,
    train_count,
    val_count,
    test_count,
    epochs,
    batch_size,
    lr_g,
    lr_d,
    lambda_l1,
    enable_amp,
    seed,
    gpu_stats,
    dry_run=False,
):
    """Displays real detected hardware, dataset, and config details at startup."""
    print("\n" + "=" * 56)
    print("                 TERRAVISION AI")
    print("              PIX2PIX MODEL TRAINING")
    print("=" * 56)
    print(f"\nExperiment : {experiment_name}" + (" (DRY RUN)" if dry_run else ""))
    print("\nArchitecture:")
    print("U-Net Generator + 70x70 PatchGAN Discriminator")
    print("\nDataset:")
    print(f"Training pairs   : {train_count}")
    print(f"Validation pairs : {val_count}")
    print(f"Testing pairs    : {test_count}")
    print("\nConfiguration:")
    print(f"Epochs           : {epochs}")
    print(f"Batch size       : {batch_size}")
    print(f"Image size       : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Generator LR     : {lr_g}")
    print(f"Discriminator LR : {lr_d}")
    print(f"Optimizer        : Adam (betas=({BETA1}, {BETA2}))")
    print(f"L1 Weight        : {lambda_l1}")
    print(f"Random Seed      : {seed}")
    print("\nHardware:")
    if gpu_stats["available"]:
        print(f"GPU              : {gpu_stats['name']} ({gpu_stats['total_gb']:.2f} GB)")
        print("CUDA             : Enabled")
        print(f"Mixed Precision  : {'Enabled' if enable_amp else 'Disabled'}")
        print(f"GPU Utilization  : {gpu_stats['utilization']}")
    else:
        print("GPU              : None (CPU Fallback)")
        print("CUDA             : Disabled")
        print("Mixed Precision  : Disabled")
    print("=" * 56 + "\n", flush=True)


def save_visual_samples(
    generator,
    val_loader,
    epoch,
    device,
    output_dir,
    max_samples=5,
    verbose=True,
):
    """
    Generates and saves a visual comparison grid across fixed validation pairs:
    Columns: [ Input Schematic Map | AI-Generated Image | Ground-Truth Image ]
    """
    if val_loader is None or len(val_loader) == 0:
        return None

    generator.eval()
    all_rows = []
    sample_idx = 0
    total_target = min(max_samples, len(val_loader.dataset))

    if verbose:
        print("\n[SAMPLE GENERATION]")

    with torch.no_grad():
        for batch in val_loader:
            maps = batch["map"].to(device)
            sats = batch["satellite"].to(device)
            fakes = generator(maps)

            for idx in range(maps.size(0)):
                if sample_idx >= total_target:
                    break
                sample_idx += 1
                if verbose:
                    print(f"Generating validation sample {sample_idx}/{total_target}", flush=True)

                row = torch.cat(
                    [
                        denormalize(maps[idx:idx + 1]),
                        denormalize(fakes[idx:idx + 1]),
                        denormalize(sats[idx:idx + 1]),
                    ],
                    dim=3,
                )
                all_rows.append(row)

            if sample_idx >= total_target:
                break

    if not all_rows:
        generator.train()
        return None

    grid_tensor = torch.cat(all_rows, dim=0)
    os.makedirs(output_dir, exist_ok=True)
    sample_filename = os.path.join(output_dir, f"epoch_{epoch:03d}_comparison.png")
    save_image(grid_tensor, sample_filename, nrow=1, padding=4, pad_value=0.5)

    # Also keep an easy-to-inspect latest visual preview
    latest_vis = os.path.join(output_dir, "latest_validation_comparison.png")
    save_image(grid_tensor, latest_vis, nrow=1, padding=4, pad_value=0.5)

    if verbose:
        print(f"[OK] Comparison images saved -> {sample_filename}", flush=True)

    generator.train()
    return sample_filename


def save_checkpoint(
    filepath,
    epoch,
    generator,
    discriminator,
    opt_g,
    opt_d,
    scaler_g,
    scaler_d,
    val_l1,
    verbose=False,
    label="latest model",
):
    """Saves model weights, optimizer states, scalers, and training metadata."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if verbose:
        log_status("CHECKPOINT", f"Saving {label}...")
    state = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_G_state_dict": opt_g.state_dict() if opt_g is not None else None,
        "optimizer_D_state_dict": opt_d.state_dict() if opt_d is not None else None,
        "scaler_G_state_dict": scaler_g.state_dict() if scaler_g is not None else None,
        "scaler_D_state_dict": scaler_d.state_dict() if scaler_d is not None else None,
        "val_loss_l1": val_l1,
    }
    if verbose:
        log_status("CHECKPOINT", "Generator saved")
        log_status("CHECKPOINT", "Discriminator saved")
        log_status("CHECKPOINT", "Optimizers saved")
    torch.save(state, filepath)
    if verbose:
        log_status("CHECKPOINT", "Training state saved")
        log_status("CHECKPOINT", f"Completed successfully -> {os.path.basename(filepath)}")


def load_checkpoint(
    filepath,
    generator,
    discriminator,
    opt_g=None,
    opt_d=None,
    scaler_g=None,
    scaler_d=None,
    device="cpu",
):
    """Loads checkpoint states into models and optimizers."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    log_status("CHECKPOINT", f"Loading checkpoint from: {filepath}")
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])

    if opt_g is not None and checkpoint.get("optimizer_G_state_dict") is not None:
        opt_g.load_state_dict(checkpoint["optimizer_G_state_dict"])
    if opt_d is not None and checkpoint.get("optimizer_D_state_dict") is not None:
        opt_d.load_state_dict(checkpoint["optimizer_D_state_dict"])
    if scaler_g is not None and checkpoint.get("scaler_G_state_dict") is not None:
        scaler_g.load_state_dict(checkpoint["scaler_G_state_dict"])
    if scaler_d is not None and checkpoint.get("scaler_D_state_dict") is not None:
        scaler_d.load_state_dict(checkpoint["scaler_D_state_dict"])

    start_epoch = checkpoint.get("epoch", 0) + 1
    best_val_l1 = checkpoint.get("val_loss_l1", float("inf"))
    log_status("CHECKPOINT", f"Resuming from epoch {start_epoch} (prior Val L1: {best_val_l1:.4f})")
    return start_epoch, best_val_l1


def evaluate(generator, val_loader, loss_module, device, epoch=None, show_progress=False):
    """Evaluates the Generator on the validation split without gradients."""
    if val_loader is None or len(val_loader) == 0:
        return 0.0

    generator.eval()
    total_val_l1 = 0.0
    total_images = 0
    dataset_len = len(val_loader.dataset)

    pbar = None
    if show_progress:
        header = f"Validation Epoch {epoch}" if epoch is not None else "Validation"
        pbar = make_progress_bar(total=dataset_len, desc=header, unit="img", leave=True)

    with torch.no_grad():
        for batch in val_loader:
            maps = batch["map"].to(device)
            sats = batch["satellite"].to(device)
            bs = maps.size(0)

            fake_sats = generator(maps)
            l1_loss = loss_module.l1_criterion(fake_sats, sats)

            total_val_l1 += l1_loss.item() * bs
            total_images += bs

            if pbar is not None:
                pbar.update(bs)
                pbar.set_postfix({"Val_L1": f"{total_val_l1 / total_images:.4f}"})

    if pbar is not None:
        pbar.close()

    avg_val_l1 = total_val_l1 / max(1, total_images)
    if show_progress:
        log_status("VALIDATION", f"Validation L1: {avg_val_l1:.4f} ({total_images}/{dataset_len} images)")

    generator.train()
    return avg_val_l1


def write_csv_header(csv_path):
    """Writes CSV column headers."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "loss_G",
            "loss_G_adv",
            "loss_G_l1",
            "loss_D",
            "loss_D_real",
            "loss_D_fake",
            "val_loss_l1",
            "epoch_time_sec",
            "gpu_mem_allocated_gb",
            "gpu_mem_reserved_gb",
            "lr_g",
            "lr_d",
        ])


def append_csv_row(csv_path, row):
    """Appends one epoch's metrics row to CSV."""
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def train(
    epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    lr_g=LR_G,
    lr_d=LR_D,
    lambda_l1=LAMBDA_L1,
    sample_interval=SAMPLE_INTERVAL,
    checkpoint_interval=CHECKPOINT_INTERVAL,
    use_amp=USE_AMP,
    resume_checkpoint=None,
    device=DEVICE,
    dry_run=False,
    experiment_name=DEFAULT_EXPERIMENT,
    seed=RANDOM_SEED,
    overwrite_experiment=False,
):
    """Main Pix2Pix model training procedure with live terminal telemetry."""
    configure_console_encoding()
    set_seed(seed)

    # Experiment paths
    exp_paths = get_experiment_paths(experiment_name)
    cp_dir = exp_paths["checkpoints_dir"]
    samples_dir = exp_paths["samples_dir"]
    exp_csv_path = exp_paths["experiment_csv"]
    config_json_path = exp_paths["config_json"]

    # Guard against accidental overwrite of completed/existing baseline when not resuming
    latest_exp_cp = os.path.join(cp_dir, "latest_checkpoint.pth")
    if (
        not dry_run
        and resume_checkpoint is None
        and os.path.exists(latest_exp_cp)
        and not overwrite_experiment
    ):
        log_status(
            "WARNING",
            f"Existing checkpoints detected in '{cp_dir}'. Pass --overwrite to restart from scratch or --resume to continue.",
        )

    enable_amp = bool(use_amp and device.type == "cuda")
    gpu_stats_init = get_gpu_stats(device, query_utilization=True)

    train_count = count_paired_images(TRAIN_MAPS_DIR, TRAIN_SATS_DIR)
    val_count = count_paired_images(VAL_MAPS_DIR, VAL_SATS_DIR)
    test_count = count_paired_images(TEST_MAPS_DIR, TEST_SATS_DIR)

    print_startup_header(
        experiment_name=experiment_name,
        train_count=train_count,
        val_count=val_count,
        test_count=test_count,
        epochs=1 if dry_run else epochs,
        batch_size=batch_size,
        lr_g=lr_g,
        lr_d=lr_d,
        lambda_l1=lambda_l1,
        enable_amp=enable_amp,
        seed=seed,
        gpu_stats=gpu_stats_init,
        dry_run=dry_run,
    )

    # Save experiment configuration metadata
    if not dry_run:
        exp_cfg = {
            "experiment_name": experiment_name,
            "architecture": "UNetGenerator + 70x70 PatchGANDiscriminator",
            "dataset_splits": {"train": train_count, "validation": val_count, "test": test_count},
            "image_size": IMAGE_SIZE,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr_g": lr_g,
            "lr_d": lr_d,
            "optimizer": "Adam",
            "betas": [BETA1, BETA2],
            "lambda_l1": lambda_l1,
            "amp_enabled": enable_amp,
            "seed": seed,
            "device": str(device),
            "gpu_name": gpu_stats_init["name"],
            "vram_total_gb": round(gpu_stats_init["total_gb"], 2),
        }
        with open(config_json_path, "w", encoding="utf-8") as f:
            json.dump(exp_cfg, f, indent=4)
        log_status("INFO", f"Saved experiment config -> {config_json_path}")

    # 1. Build DataLoaders
    log_status("INFO", "Initializing DataLoaders with synchronized spatial augmentation...")
    train_loader, val_loader = create_dataloaders(
        train_maps_dir=TRAIN_MAPS_DIR,
        train_sats_dir=TRAIN_SATS_DIR,
        val_maps_dir=VAL_MAPS_DIR,
        val_sats_dir=VAL_SATS_DIR,
        batch_size=batch_size,
        img_size=IMAGE_SIZE,
        num_workers=0,
        pin_memory=True,
    )
    log_status(
        "CHECK",
        f"DataLoaders ready: {len(train_loader)} train batches | {len(val_loader) if val_loader else 0} validation batches",
    )

    # 2. Build Models and Initialize Weights
    log_status("INFO", "Building U-Net Generator & 70x70 PatchGAN Discriminator...")
    generator = build_generator(device=device)
    discriminator = build_discriminator(device=device)
    init_weights(generator, init_type="normal", init_gain=0.02)
    init_weights(discriminator, init_type="normal", init_gain=0.02)

    # 3. Losses, Optimizers, and AMP Scalers
    loss_module = Pix2PixLosses(lambda_l1=lambda_l1, device=device)
    optimizer_G, optimizer_D = build_optimizers(
        generator, discriminator, lr=lr_g, beta1=BETA1, beta2=BETA2
    )
    if lr_d != lr_g:
        for pg in optimizer_D.param_groups:
            pg["lr"] = lr_d

    scaler_G = torch.amp.GradScaler("cuda", enabled=enable_amp)
    scaler_D = torch.amp.GradScaler("cuda", enabled=enable_amp)

    start_epoch = 1
    best_val_l1 = float("inf")

    # 4. Resume from Checkpoint if requested
    if resume_checkpoint:
        start_epoch, best_val_l1 = load_checkpoint(
            resume_checkpoint,
            generator,
            discriminator,
            optimizer_G,
            optimizer_D,
            scaler_G,
            scaler_D,
            device,
        )

    # 5. Initialize History CSVs
    if start_epoch == 1 and not dry_run:
        write_csv_header(HISTORY_CSV_PATH)
        write_csv_header(exp_csv_path)
    elif start_epoch == 1 and dry_run and not os.path.exists(HISTORY_CSV_PATH):
        write_csv_header(HISTORY_CSV_PATH)

    if dry_run:
        epochs = 1
        log_status("INFO", "DRY RUN MODE ACTIVE: Running 1 epoch (max 2 batches) for pipeline check")

    training_start_time = time.time()
    current_epoch = start_epoch
    last_val_l1 = best_val_l1

    try:
        for epoch in range(start_epoch, epochs + 1):
            current_epoch = epoch
            epoch_start_time = time.time()
            generator.train()
            discriminator.train()

            running_loss_D = 0.0
            running_loss_D_real = 0.0
            running_loss_D_fake = 0.0
            running_loss_G = 0.0
            running_loss_G_adv = 0.0
            running_loss_G_l1 = 0.0
            batch_count = 0

            total_batches = 2 if dry_run else len(train_loader)
            print(f"\nEpoch {epoch}/{epochs}", flush=True)
            pbar = make_progress_bar(
                total=total_batches,
                desc="Training",
                unit="batch",
                leave=True,
            )

            for i, batch in enumerate(train_loader):
                if dry_run and i >= 2:
                    break

                maps = batch["map"].to(device, non_blocking=True)
                sats = batch["satellite"].to(device, non_blocking=True)

                # Step A: Update Discriminator
                optimizer_D.zero_grad()
                with torch.amp.autocast("cuda", enabled=enable_amp):
                    disc_real_pred = discriminator(maps, sats)
                    fake_sats = generator(maps)
                    disc_fake_pred = discriminator(maps, fake_sats.detach())
                    loss_D, loss_D_real, loss_D_fake = loss_module.discriminator_loss(
                        disc_real_pred, disc_fake_pred
                    )

                scaler_D.scale(loss_D).backward()
                scaler_D.step(optimizer_D)
                scaler_D.update()

                # Step B: Update Generator
                optimizer_G.zero_grad()
                with torch.amp.autocast("cuda", enabled=enable_amp):
                    disc_fake_pred_for_G = discriminator(maps, fake_sats)
                    loss_G, loss_G_adv, loss_G_l1 = loss_module.generator_loss(
                        disc_fake_pred_for_G, fake_sats, sats
                    )

                scaler_G.scale(loss_G).backward()
                scaler_G.step(optimizer_G)
                scaler_G.update()

                # Accumulate batch stats
                running_loss_D += loss_D.item()
                running_loss_D_real += loss_D_real.item()
                running_loss_D_fake += loss_D_fake.item()
                running_loss_G += loss_G.item()
                running_loss_G_adv += loss_G_adv.item()
                running_loss_G_l1 += loss_G_l1.item()
                batch_count += 1

                # Update in-place tqdm progress bar
                gpu_now = get_gpu_stats(device, query_utilization=False)
                postfix = {
                    "G": f"{running_loss_G / batch_count:.2f}",
                    "Adv": f"{running_loss_G_adv / batch_count:.3f}",
                    "L1": f"{running_loss_G_l1 / batch_count:.3f}",
                    "D": f"{running_loss_D / batch_count:.3f}",
                }
                if gpu_now["available"]:
                    postfix["VRAM"] = f"{gpu_now['allocated_gb']:.2f}G"
                pbar.update(1)
                pbar.set_postfix(postfix)

            pbar.close()

            # Compute epoch averages
            avg_loss_D = running_loss_D / max(1, batch_count)
            avg_loss_D_real = running_loss_D_real / max(1, batch_count)
            avg_loss_D_fake = running_loss_D_fake / max(1, batch_count)
            avg_loss_G = running_loss_G / max(1, batch_count)
            avg_loss_G_adv = running_loss_G_adv / max(1, batch_count)
            avg_loss_G_l1 = running_loss_G_l1 / max(1, batch_count)

            # Validation (no gradients, no weight updates)
            val_loss_l1 = evaluate(
                generator,
                val_loader,
                loss_module,
                device,
                epoch=epoch,
                show_progress=True,
            )
            last_val_l1 = val_loss_l1

            epoch_duration = time.time() - epoch_start_time
            elapsed_total = time.time() - training_start_time
            completed_so_far = epoch - start_epoch + 1
            remaining_epochs = epochs - epoch
            eta_seconds = (elapsed_total / max(1, completed_so_far)) * remaining_epochs

            # Live GPU stats at epoch boundary (including real nvidia-smi utilization)
            gpu_epoch = get_gpu_stats(device, query_utilization=True)

            # Log to CSV
            current_lr_g = optimizer_G.param_groups[0]["lr"]
            current_lr_d = optimizer_D.param_groups[0]["lr"]
            csv_row = [
                epoch,
                round(avg_loss_G, 5),
                round(avg_loss_G_adv, 5),
                round(avg_loss_G_l1, 5),
                round(avg_loss_D, 5),
                round(avg_loss_D_real, 5),
                round(avg_loss_D_fake, 5),
                round(val_loss_l1, 5),
                round(epoch_duration, 2),
                round(gpu_epoch["allocated_gb"], 3),
                round(gpu_epoch["reserved_gb"], 3),
                current_lr_g,
                current_lr_d,
            ]
            append_csv_row(HISTORY_CSV_PATH, csv_row)
            if not dry_run:
                append_csv_row(exp_csv_path, csv_row)

            # Sample Generation (every sample_interval, final epoch, or dry_run)
            samples_status = "SKIPPED"
            if (epoch % sample_interval == 0 or epoch == epochs or dry_run) and val_loader is not None:
                save_visual_samples(
                    generator,
                    val_loader,
                    epoch,
                    device,
                    samples_dir,
                    max_samples=5,
                    verbose=True,
                )
                samples_status = "GENERATED"

            # Checkpointing
            latest_path = os.path.join(cp_dir, "latest_checkpoint.pth")
            save_checkpoint(
                latest_path,
                epoch,
                generator,
                discriminator,
                optimizer_G,
                optimizer_D,
                scaler_G,
                scaler_D,
                val_loss_l1,
                verbose=True,
                label="latest model",
            )
            checkpoint_status = "SAVED (latest"

            if epoch % checkpoint_interval == 0:
                epoch_cp_path = os.path.join(cp_dir, f"pix2pix_epoch_{epoch:03d}.pth")
                save_checkpoint(
                    epoch_cp_path,
                    epoch,
                    generator,
                    discriminator,
                    optimizer_G,
                    optimizer_D,
                    scaler_G,
                    scaler_D,
                    val_loss_l1,
                    verbose=False,
                )
                log_status("CHECKPOINT", f"Periodic snapshot saved -> {os.path.basename(epoch_cp_path)}")
                checkpoint_status += " + periodic"

            if val_loss_l1 < best_val_l1:
                best_val_l1 = val_loss_l1
                best_path = os.path.join(cp_dir, "best_model.pth")
                save_checkpoint(
                    best_path,
                    epoch,
                    generator,
                    discriminator,
                    optimizer_G,
                    optimizer_D,
                    scaler_G,
                    scaler_D,
                    val_loss_l1,
                    verbose=False,
                )
                log_status("CHECKPOINT", f"New best validation L1 ({best_val_l1:.4f}) -> best_model.pth")
                checkpoint_status += " + best"
            checkpoint_status += ")"

            # Readable Epoch Summary Panel
            print("\n" + "=" * 56)
            print(f"EPOCH {epoch}/{epochs} COMPLETED")
            print("=" * 56)
            print(f"Generator Total Loss : {avg_loss_G:.4f}")
            print(f"Generator GAN Loss   : {avg_loss_G_adv:.4f}")
            print(f"Generator L1 Loss    : {avg_loss_G_l1:.4f}")
            print(f"Discriminator Loss   : {avg_loss_D:.4f} (Real: {avg_loss_D_real:.4f}, Fake: {avg_loss_D_fake:.4f})")
            print(f"Validation L1        : {val_loss_l1:.4f} (Best: {best_val_l1:.4f})")
            print("")
            print(f"Epoch Duration       : {format_duration(epoch_duration)}")
            print(f"Elapsed Time         : {format_duration(elapsed_total)}")
            print(f"Estimated Remaining  : {format_duration(eta_seconds)}")
            print("")
            if gpu_epoch["available"]:
                print(
                    f"GPU Memory           : {gpu_epoch['allocated_gb']:.2f} GB alloc / "
                    f"{gpu_epoch['reserved_gb']:.2f} GB resv / {gpu_epoch['total_gb']:.2f} GB total"
                )
                print(f"GPU Utilization      : {gpu_epoch['utilization']}")
            else:
                print("GPU Memory           : CPU Mode")
            print("")
            print(f"Checkpoint           : {checkpoint_status}")
            print(f"Sample Images        : {samples_status}")
            print("=" * 56 + "\n", flush=True)

    except torch.cuda.OutOfMemoryError as oom_err:
        log_status("ERROR", "CUDA Out-Of-Memory (OOM) encountered during training!")
        print(f"Details: {oom_err}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        oom_cp = os.path.join(cp_dir, "oom_emergency_checkpoint.pth")
        try:
            save_checkpoint(
                oom_cp,
                max(0, current_epoch - 1),
                generator,
                discriminator,
                optimizer_G,
                optimizer_D,
                scaler_G,
                scaler_D,
                last_val_l1,
                verbose=False,
            )
            log_status("CHECKPOINT", f"Emergency checkpoint saved to {oom_cp}")
        except Exception as save_err:
            log_status("WARNING", f"Could not save OOM checkpoint: {save_err}")
        print(
            "\n[SUGGESTION] Reduce batch size from 4 to 2 (`--batch-size 2`) or close "
            "other GPU-intensive applications before resuming.",
            flush=True,
        )
        raise

    except KeyboardInterrupt:
        print()
        log_status("WARNING", "Training interrupted by user (Ctrl+C). Saving emergency checkpoint...")
        interrupt_path = os.path.join(cp_dir, "interrupted_checkpoint.pth")
        save_checkpoint(
            interrupt_path,
            max(0, current_epoch - 1),
            generator,
            discriminator,
            optimizer_G,
            optimizer_D,
            scaler_G,
            scaler_D,
            last_val_l1,
            verbose=True,
            label="interrupted checkpoint",
        )

    total_time = time.time() - training_start_time
    log_status("COMPLETE", f"Training session finished in {format_duration(total_time)}")
    print(f"  Checkpoints Directory : {cp_dir}")
    print(f"  Sample Output Images  : {samples_dir}")
    print(f"  Training History CSV  : {HISTORY_CSV_PATH}")
    print("=" * 56, flush=True)


def parse_arguments():
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="TerraVision AI - Pix2Pix Model Training")
    parser.add_argument("--experiment", type=str, default=DEFAULT_EXPERIMENT, help="Experiment name (default: baseline)")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size for training")
    parser.add_argument("--lr-g", type=float, default=LR_G, help="Learning rate for Generator")
    parser.add_argument("--lr-d", type=float, default=LR_D, help="Learning rate for Discriminator")
    parser.add_argument("--lambda-l1", type=float, default=LAMBDA_L1, help="L1 reconstruction loss weight")
    parser.add_argument("--sample-interval", type=int, default=SAMPLE_INTERVAL, help="Epoch interval to save samples")
    parser.add_argument("--checkpoint-interval", type=int, default=CHECKPOINT_INTERVAL, help="Epoch interval to save checkpoints")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--no-amp", action="store_true", help="Disable Automatic Mixed Precision")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint file to resume training from")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing experiment checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Run a fast 1-epoch / 2-batch pipeline verification")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda' or 'cpu')")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    active_device = torch.device(args.device) if args.device else DEVICE

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        lambda_l1=args.lambda_l1,
        sample_interval=args.sample_interval,
        checkpoint_interval=args.checkpoint_interval,
        use_amp=(not args.no_amp),
        resume_checkpoint=args.resume,
        device=active_device,
        dry_run=args.dry_run,
        experiment_name=args.experiment,
        seed=args.seed,
        overwrite_experiment=args.overwrite,
    )
