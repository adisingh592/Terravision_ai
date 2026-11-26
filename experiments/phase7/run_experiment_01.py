"""
run_experiment_01.py
TerraVision AI - Phase 7 Controlled Experiment 01

Hypothesis:
  Increasing the L1 reconstruction weight (lambda_l1) from 100.0 to 200.0
  strengthens pixel/spatial layout fidelity (roads, intersections, buildings)
  and reduces high-frequency PatchGAN checkerboard artifacts on the 40-image
  training set without altering model architecture.

All outputs, checkpoints, and logs are isolated under:
  experiments/phase7/experiment_01/
Baseline checkpoints and logs remain completely untouched.
"""

import os
import sys
import time
import json
import csv
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
from training.train import (
    set_seed,
    init_weights,
    evaluate,
    save_visual_samples,
    save_checkpoint,
    write_csv_header,
    append_csv_row,
)
from training.train_config import (
    BATCH_SIZE,
    NUM_EPOCHS,
    LR_G,
    LR_D,
    BETA1,
    BETA2,
    IMAGE_SIZE,
    SAMPLE_INTERVAL,
    CHECKPOINT_INTERVAL,
    RANDOM_SEED,
    DEVICE,
    USE_AMP,
    TRAIN_MAPS_DIR,
    TRAIN_SATS_DIR,
    VAL_MAPS_DIR,
    VAL_SATS_DIR,
)


def main():
    configure_console_encoding()
    set_seed(RANDOM_SEED)

    exp_root = os.path.join(PROJECT_ROOT, "experiments", "phase7", "experiment_01")
    cp_dir = os.path.join(exp_root, "checkpoints")
    samples_dir = os.path.join(exp_root, "samples")
    csv_path = os.path.join(exp_root, "training_history.csv")
    cfg_path = os.path.join(exp_root, "config.json")
    os.makedirs(cp_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)

    exp_lambda_l1 = 200.0
    enable_amp = bool(USE_AMP and DEVICE.type == "cuda")
    gpu_stats = get_gpu_stats(DEVICE, query_utilization=True)

    print("\n" + "=" * 66)
    print("[PHASE 7] Experiment 01")
    print("[HYPOTHESIS] Increasing L1 reconstruction weight (100.0 -> 200.0)")
    print("             improves structural layout preservation & reduces noise.")
    print("[BASELINE]   L1 weight = 100.0 | Epochs = 100 | Batch = 4 | LR = 0.0002")
    print(f"[EXPERIMENT] L1 weight = {exp_lambda_l1} | Epochs = {NUM_EPOCHS} | Batch = {BATCH_SIZE} | LR = {LR_G}")
    print("[ESTIMATE]   Expected duration ~4-5 minutes on RTX 3050")
    if gpu_stats["available"]:
        print(f"[GPU]        {gpu_stats['name']} ({gpu_stats['total_gb']:.2f} GB, AMP={'Enabled' if enable_amp else 'Disabled'})")
    else:
        print("[GPU]        CPU Fallback")
    print("=" * 66 + "\n", flush=True)

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": "phase7_experiment_01",
                "hypothesis": "Increase lambda_l1 from 100.0 to 200.0 to improve layout fidelity and reduce checkerboard noise.",
                "baseline_lambda_l1": 100.0,
                "lambda_l1": exp_lambda_l1,
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr_g": LR_G,
                "lr_d": LR_D,
                "betas": [BETA1, BETA2],
                "image_size": IMAGE_SIZE,
                "amp_enabled": enable_amp,
                "seed": RANDOM_SEED,
                "device": str(DEVICE),
            },
            f,
            indent=4,
        )

    print("[PHASE 7] Dataset verification", flush=True)
    train_loader, val_loader = create_dataloaders(
        train_maps_dir=TRAIN_MAPS_DIR,
        train_sats_dir=TRAIN_SATS_DIR,
        val_maps_dir=VAL_MAPS_DIR,
        val_sats_dir=VAL_SATS_DIR,
        batch_size=BATCH_SIZE,
        img_size=IMAGE_SIZE,
        num_workers=0,
        pin_memory=True,
    )

    print("[PHASE 7] Experiment configuration", flush=True)
    generator = build_generator(device=DEVICE)
    discriminator = build_discriminator(device=DEVICE)
    init_weights(generator, init_type="normal", init_gain=0.02)
    init_weights(discriminator, init_type="normal", init_gain=0.02)

    loss_module = Pix2PixLosses(lambda_l1=exp_lambda_l1, device=DEVICE)
    optimizer_G, optimizer_D = build_optimizers(generator, discriminator, lr=LR_G, beta1=BETA1, beta2=BETA2)
    scaler_G = torch.amp.GradScaler("cuda", enabled=enable_amp)
    scaler_D = torch.amp.GradScaler("cuda", enabled=enable_amp)

    write_csv_header(csv_path)
    best_val_l1 = float("inf")
    best_epoch = 0
    start_time = time.time()

    print("[PHASE 7] Training started", flush=True)
    for epoch in range(1, NUM_EPOCHS + 1):
        ep_start = time.time()
        generator.train()
        discriminator.train()

        run_d = run_dr = run_df = run_g = run_ga = run_gl1 = 0.0
        batches = 0

        print(f"\nEpoch {epoch}/{NUM_EPOCHS}", flush=True)
        pbar = make_progress_bar(total=len(train_loader), desc="Training", unit="batch", leave=True)

        for batch in train_loader:
            maps = batch["map"].to(DEVICE, non_blocking=True)
            sats = batch["satellite"].to(DEVICE, non_blocking=True)

            optimizer_D.zero_grad()
            with torch.amp.autocast("cuda", enabled=enable_amp):
                d_real = discriminator(maps, sats)
                fake_sats = generator(maps)
                d_fake = discriminator(maps, fake_sats.detach())
                loss_D, loss_Dr, loss_Df = loss_module.discriminator_loss(d_real, d_fake)
            scaler_D.scale(loss_D).backward()
            scaler_D.step(optimizer_D)
            scaler_D.update()

            optimizer_G.zero_grad()
            with torch.amp.autocast("cuda", enabled=enable_amp):
                d_fake_g = discriminator(maps, fake_sats)
                loss_G, loss_Ga, loss_Gl1 = loss_module.generator_loss(d_fake_g, fake_sats, sats)
            scaler_G.scale(loss_G).backward()
            scaler_G.step(optimizer_G)
            scaler_G.update()

            run_d += loss_D.item()
            run_dr += loss_Dr.item()
            run_df += loss_Df.item()
            run_g += loss_G.item()
            run_ga += loss_Ga.item()
            run_gl1 += loss_Gl1.item()
            batches += 1

            gpu_now = get_gpu_stats(DEVICE, query_utilization=False)
            pbar.update(1)
            pbar.set_postfix({
                "Loss_G": f"{run_g / batches:.2f}",
                "L1": f"{run_gl1 / batches:.3f}",
                "D": f"{run_d / batches:.3f}",
                "VRAM": f"{gpu_now['allocated_gb']:.2f}G" if gpu_now["available"] else "CPU",
            })
        pbar.close()

        avg_d = run_d / batches
        avg_dr = run_dr / batches
        avg_df = run_df / batches
        avg_g = run_g / batches
        avg_ga = run_ga / batches
        avg_gl1 = run_gl1 / batches

        val_l1 = evaluate(generator, val_loader, loss_module, DEVICE, epoch=epoch, show_progress=True)
        ep_dur = time.time() - ep_start
        elapsed = time.time() - start_time
        eta = (elapsed / epoch) * (NUM_EPOCHS - epoch)
        gpu_ep = get_gpu_stats(DEVICE, query_utilization=False)

        append_csv_row(
            csv_path,
            [
                epoch,
                round(avg_g, 5),
                round(avg_ga, 5),
                round(avg_gl1, 5),
                round(avg_d, 5),
                round(avg_dr, 5),
                round(avg_df, 5),
                round(val_l1, 5),
                round(ep_dur, 2),
                round(gpu_ep["allocated_gb"], 3),
                round(gpu_ep["reserved_gb"], 3),
                LR_G,
                LR_D,
            ],
        )

        if epoch % SAMPLE_INTERVAL == 0 or epoch == NUM_EPOCHS:
            save_visual_samples(generator, val_loader, epoch, DEVICE, samples_dir, max_samples=5, verbose=False)

        latest_cp = os.path.join(cp_dir, "latest_checkpoint.pth")
        save_checkpoint(latest_cp, epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_l1)

        if epoch % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(
                os.path.join(cp_dir, f"pix2pix_epoch_{epoch:03d}.pth"),
                epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_l1
            )

        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            best_epoch = epoch
            save_checkpoint(
                os.path.join(cp_dir, "best_model.pth"),
                epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_l1
            )
            log_status("CHECKPOINT", f"New best Val L1: {best_val_l1:.4f} @ Epoch {best_epoch}")

        print(
            f"Summary Ep {epoch}/{NUM_EPOCHS} | Loss_G: {avg_g:.3f} (L1: {avg_gl1:.4f}) | "
            f"Loss_D: {avg_d:.4f} | Val_L1: {val_l1:.4f} (Best: {best_val_l1:.4f} @ Ep {best_epoch}) | "
            f"VRAM: {gpu_ep['allocated_gb']:.2f}/{gpu_ep['total_gb']:.2f}G | "
            f"Elapsed: {format_duration(elapsed)} | ETA: {format_duration(eta)}",
            flush=True,
        )

    total_dur = time.time() - start_time
    print(f"\n[PHASE 7] Experiment 01 Training Complete in {format_duration(total_dur)}", flush=True)
    print(f"[PHASE 7] Best Checkpoint: {os.path.join(cp_dir, 'best_model.pth')} (Epoch {best_epoch}, Val L1={best_val_l1:.4f})", flush=True)


if __name__ == "__main__":
    main()
