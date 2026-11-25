"""
train.py
TerraVision AI - Complete Pix2Pix Training Pipeline

Features:
- Full Pix2Pix conditional GAN training loop (Generator & Discriminator)
- Mixed Precision (AMP) support for NVIDIA GPU memory optimization
- Validation evaluation loop
- Visual sample progress generation (Map | Generated | Ground Truth)
- Multi-tier checkpointing (Periodic, Latest, Best, and Interrupted)
- Training resume capability
- Detailed CSV logging for loss history tracking
- Safe CLI argument parsing with --dry-run mode for pipeline verification
"""

import os
import sys
import time
import argparse
import csv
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
    DEVICE,
    USE_AMP,
    CHECKPOINTS_DIR,
    SAMPLES_DIR,
    HISTORY_CSV_PATH,
    TRAIN_MAPS_DIR,
    TRAIN_SATS_DIR,
    VAL_MAPS_DIR,
    VAL_SATS_DIR
)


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


def save_visual_samples(generator, val_loader, epoch, device, output_dir, max_samples=4):
    """
    Generates and saves a visual comparison grid:
    Columns: [ Input Schematic Map | Generated Satellite | Ground-Truth Satellite ]
    """
    generator.eval()
    with torch.no_grad():
        batch = next(iter(val_loader))
        maps = batch["map"].to(device)
        sats = batch["satellite"].to(device)

        # Generate predictions
        fakes = generator(maps)

        # Take up to max_samples
        n = min(len(maps), max_samples)
        maps_vis = denormalize(maps[:n])
        fakes_vis = denormalize(fakes[:n])
        sats_vis = denormalize(sats[:n])

        # Horizontally concatenate [Map, Fake, Real] for each sample
        # maps_vis: [N, 3, H, W] -> concatenated along width (dim=3): [N, 3, H, 3*W]
        rows = torch.cat([maps_vis, fakes_vis, sats_vis], dim=3)

        sample_filename = os.path.join(output_dir, f"epoch_{epoch:03d}_comparison.png")
        # Save as a vertical stack of rows
        save_image(rows, sample_filename, nrow=1, padding=4, pad_value=0.5)

    generator.train()
    return sample_filename


def save_checkpoint(filepath, epoch, generator, discriminator, opt_g, opt_d, scaler_g, scaler_d, val_l1):
    """Saves model weights, optimizer states, scalers, and training metadata."""
    state = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_G_state_dict": opt_g.state_dict(),
        "optimizer_D_state_dict": opt_d.state_dict(),
        "scaler_G_state_dict": scaler_g.state_dict() if scaler_g else None,
        "scaler_D_state_dict": scaler_d.state_dict() if scaler_d else None,
        "val_loss_l1": val_l1
    }
    torch.save(state, filepath)


def load_checkpoint(filepath, generator, discriminator, opt_g=None, opt_d=None, scaler_g=None, scaler_d=None, device="cpu"):
    """Loads checkpoint states into models and optimizers."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    print(f"Loading checkpoint from: {filepath}")
    checkpoint = torch.load(filepath, map_location=device)

    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])

    if opt_g is not None and "optimizer_G_state_dict" in checkpoint:
        opt_g.load_state_dict(checkpoint["optimizer_G_state_dict"])
    if opt_d is not None and "optimizer_D_state_dict" in checkpoint:
        opt_d.load_state_dict(checkpoint["optimizer_D_state_dict"])
    if scaler_g is not None and checkpoint.get("scaler_G_state_dict") is not None:
        scaler_g.load_state_dict(checkpoint["scaler_G_state_dict"])
    if scaler_d is not None and checkpoint.get("scaler_D_state_dict") is not None:
        scaler_d.load_state_dict(checkpoint["scaler_D_state_dict"])

    start_epoch = checkpoint.get("epoch", 0) + 1
    best_val_l1 = checkpoint.get("val_loss_l1", float("inf"))
    print(f"Successfully loaded checkpoint (Resuming at epoch {start_epoch})")
    return start_epoch, best_val_l1


def evaluate(generator, val_loader, loss_module, device):
    """Evaluates the Generator on the validation split."""
    if val_loader is None or len(val_loader) == 0:
        return 0.0

    generator.eval()
    total_val_l1 = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            maps = batch["map"].to(device)
            sats = batch["satellite"].to(device)

            fake_sats = generator(maps)
            l1_loss = loss_module.l1_criterion(fake_sats, sats)

            total_val_l1 += l1_loss.item()
            num_batches += 1

    generator.train()
    return total_val_l1 / max(1, num_batches)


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
    dry_run=False
):
    """
    Main Pix2Pix model training procedure.
    """
    print("\n" + "=" * 70)
    print("           TerraVision AI - Pix2Pix Training Engine")
    print("=" * 70)
    print(f"  Target Device       : {device}")
    print(f"  Total Epochs        : {epochs} {'(DRY RUN - 1 Epoch)' if dry_run else ''}")
    print(f"  Batch Size          : {batch_size}")
    print(f"  Generator LR        : {lr_g}")
    print(f"  Discriminator LR    : {lr_d}")
    print(f"  Lambda L1 (λ)       : {lambda_l1}")
    print(f"  Mixed Precision     : {'Enabled' if (use_amp and device.type == 'cuda') else 'Disabled'}")
    print("=" * 70)

    # 1. Build DataLoaders
    train_loader, val_loader = create_dataloaders(
        train_maps_dir=TRAIN_MAPS_DIR,
        train_sats_dir=TRAIN_SATS_DIR,
        val_maps_dir=VAL_MAPS_DIR,
        val_sats_dir=VAL_SATS_DIR,
        batch_size=batch_size,
        img_size=256,
        num_workers=0,
        pin_memory=True
    )
    print(f"[Data] Training batches: {len(train_loader)} | Validation batches: {len(val_loader) if val_loader else 0}")

    # 2. Build Models and Initialize Weights
    generator = build_generator(device=device)
    discriminator = build_discriminator(device=device)

    init_weights(generator, init_type="normal", init_gain=0.02)
    init_weights(discriminator, init_type="normal", init_gain=0.02)

    # 3. Losses and Optimizers
    loss_module = Pix2PixLosses(lambda_l1=lambda_l1, device=device)
    optimizer_G, optimizer_D = build_optimizers(
        generator, discriminator, lr=lr_g, beta1=BETA1, beta2=BETA2
    )

    # 4. Mixed Precision Scalers
    enable_amp = use_amp and device.type == "cuda"
    scaler_G = torch.amp.GradScaler("cuda", enabled=enable_amp)
    scaler_D = torch.amp.GradScaler("cuda", enabled=enable_amp)

    start_epoch = 1
    best_val_l1 = float("inf")

    # 5. Resume from Checkpoint if requested
    if resume_checkpoint:
        start_epoch, best_val_l1 = load_checkpoint(
            resume_checkpoint, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, device
        )

    # 6. Initialize History CSV if starting fresh
    if start_epoch == 1 and not os.path.exists(HISTORY_CSV_PATH):
        with open(HISTORY_CSV_PATH, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "loss_D", "loss_D_real", "loss_D_fake",
                "loss_G", "loss_G_adv", "loss_G_l1", "val_loss_l1", "epoch_time_sec"
            ])

    # 7. Training Loop
    if dry_run:
        epochs = 1
        print("\n>>> DRY RUN MODE ACTIVE: Verifying 1 epoch with 2 batches max <<<\n")

    try:
        for epoch in range(start_epoch, epochs + 1):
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

            for i, batch in enumerate(train_loader):
                if dry_run and i >= 2:
                    break

                maps = batch["map"].to(device, non_blocking=True)
                sats = batch["satellite"].to(device, non_blocking=True)

                # -------------------------------------------------------------
                # Step A: Update Discriminator
                # Maximize log(D(x, y)) + log(1 - D(x, G(x)))
                # -------------------------------------------------------------
                optimizer_D.zero_grad()

                with torch.amp.autocast("cuda", enabled=enable_amp):
                    # Real pairs: [Map, Satellite]
                    disc_real_pred = discriminator(maps, sats)

                    # Fake pairs: [Map, Fake Satellite]
                    fake_sats = generator(maps)
                    # Detach fake_sats so gradients don't flow to Generator when updating D
                    disc_fake_pred = discriminator(maps, fake_sats.detach())

                    # Discriminator loss
                    loss_D, loss_D_real, loss_D_fake = loss_module.discriminator_loss(
                        disc_real_pred, disc_fake_pred
                    )

                scaler_D.scale(loss_D).backward()
                scaler_D.step(optimizer_D)
                scaler_D.update()

                # -------------------------------------------------------------
                # Step B: Update Generator
                # Maximize log(D(x, G(x))) + LAMBDA_L1 * || y - G(x) ||_1
                # -------------------------------------------------------------
                optimizer_G.zero_grad()

                with torch.amp.autocast("cuda", enabled=enable_amp):
                    # Generator wants Discriminator to classify fake pairs as real
                    disc_fake_pred_for_G = discriminator(maps, fake_sats)

                    # Generator loss = Adversarial + λ * L1
                    loss_G, loss_G_adv, loss_G_l1 = loss_module.generator_loss(
                        disc_fake_pred_for_G, fake_sats, sats
                    )

                scaler_G.scale(loss_G).backward()
                scaler_G.step(optimizer_G)
                scaler_G.update()

                # Accumulate statistics
                running_loss_D += loss_D.item()
                running_loss_D_real += loss_D_real.item()
                running_loss_D_fake += loss_D_fake.item()
                running_loss_G += loss_G.item()
                running_loss_G_adv += loss_G_adv.item()
                running_loss_G_l1 += loss_G_l1.item()
                batch_count += 1

            # Epoch summary averages
            avg_loss_D = running_loss_D / max(1, batch_count)
            avg_loss_D_real = running_loss_D_real / max(1, batch_count)
            avg_loss_D_fake = running_loss_D_fake / max(1, batch_count)
            avg_loss_G = running_loss_G / max(1, batch_count)
            avg_loss_G_adv = running_loss_G_adv / max(1, batch_count)
            avg_loss_G_l1 = running_loss_G_l1 / max(1, batch_count)

            # Validation
            val_loss_l1 = evaluate(generator, val_loader, loss_module, device)
            epoch_duration = time.time() - epoch_start_time

            # Print epoch status
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] "
                f"Time: {epoch_duration:.1f}s | "
                f"Loss_D: {avg_loss_D:.4f} (Real: {avg_loss_D_real:.3f}, Fake: {avg_loss_D_fake:.3f}) | "
                f"Loss_G: {avg_loss_G:.4f} (Adv: {avg_loss_G_adv:.3f}, L1: {avg_loss_G_l1:.4f}) | "
                f"Val_L1: {val_loss_l1:.4f}"
            )

            # Log to CSV
            with open(HISTORY_CSV_PATH, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    round(avg_loss_D, 5),
                    round(avg_loss_D_real, 5),
                    round(avg_loss_D_fake, 5),
                    round(avg_loss_G, 5),
                    round(avg_loss_G_adv, 5),
                    round(avg_loss_G_l1, 5),
                    round(val_loss_l1, 5),
                    round(epoch_duration, 2)
                ])

            # Generate visual sample comparison
            if (epoch % sample_interval == 0 or epoch == epochs or dry_run) and val_loader is not None:
                sample_file = save_visual_samples(generator, val_loader, epoch, device, SAMPLES_DIR)
                print(f"  [Visual Sample] Saved: {sample_file}")

            # Checkpoint saving
            latest_path = os.path.join(CHECKPOINTS_DIR, "latest_checkpoint.pth")
            save_checkpoint(latest_path, epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_loss_l1)

            # Periodic checkpoint
            if epoch % checkpoint_interval == 0:
                epoch_cp_path = os.path.join(CHECKPOINTS_DIR, f"pix2pix_epoch_{epoch:03d}.pth")
                save_checkpoint(epoch_cp_path, epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_loss_l1)
                print(f"  [Checkpoint] Saved periodic: {epoch_cp_path}")

            # Best model tracking (lowest validation L1 loss)
            if val_loss_l1 < best_val_l1:
                best_val_l1 = val_loss_l1
                best_path = os.path.join(CHECKPOINTS_DIR, "best_model.pth")
                save_checkpoint(best_path, epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_loss_l1)
                print(f"  [Best Model] New best Val L1: {best_val_l1:.4f} -> Saved {best_path}")

    except KeyboardInterrupt:
        print("\n[Interrupt] Training manually halted by user! Saving emergency checkpoint...")
        interrupt_path = os.path.join(CHECKPOINTS_DIR, "interrupted_checkpoint.pth")
        save_checkpoint(interrupt_path, epoch, generator, discriminator, optimizer_G, optimizer_D, scaler_G, scaler_D, val_loss_l1)
        print(f"[Interrupt] Safely saved: {interrupt_path}")

    print("\n" + "=" * 70)
    print("      TerraVision AI - Training Session Complete / Ready")
    print("=" * 70)
    print(f"  Checkpoints Directory : {CHECKPOINTS_DIR}")
    print(f"  Sample Output Images  : {SAMPLES_DIR}")
    print(f"  Training History CSV  : {HISTORY_CSV_PATH}")
    print("=" * 70)


def parse_arguments():
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="TerraVision AI - Pix2Pix Model Training")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size for training")
    parser.add_argument("--lr-g", type=float, default=LR_G, help="Learning rate for Generator")
    parser.add_argument("--lr-d", type=float, default=LR_D, help="Learning rate for Discriminator")
    parser.add_argument("--lambda-l1", type=float, default=LAMBDA_L1, help="L1 reconstruction loss weight")
    parser.add_argument("--sample-interval", type=int, default=SAMPLE_INTERVAL, help="Epoch interval to save samples")
    parser.add_argument("--checkpoint-interval", type=int, default=CHECKPOINT_INTERVAL, help="Epoch interval to save checkpoints")
    parser.add_argument("--no-amp", action="store_true", help="Disable Automatic Mixed Precision")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint file to resume training from")
    parser.add_argument("--dry-run", action="store_true", help="Run a fast 1-epoch / 2-batch pipeline verification")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda' or 'cpu')")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    if args.device:
        active_device = torch.device(args.device)
    else:
        active_device = DEVICE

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
        dry_run=args.dry_run
    )
