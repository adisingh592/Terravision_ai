"""
plot_training_history.py
TerraVision AI - Training Metrics Visualizer

Reads logs/training_history.csv and generates clear diagnostic charts in outputs/training_plots/:
1. Generator Total Loss & Discriminator Loss
2. Generator Adversarial Loss & L1 Reconstruction Loss
3. Training L1 vs Validation L1 Loss
4. Epoch Duration & GPU Memory Usage

Displays step-by-step plotting progress in the terminal.
"""

import os
import sys
import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.monitor import configure_console_encoding, log_status, make_progress_bar
from training.train_config import HISTORY_CSV_PATH, PLOTS_DIR


def plot_metrics(csv_path=HISTORY_CSV_PATH, output_dir=PLOTS_DIR):
    """Parses the training CSV and generates training & validation diagnostic graphs."""
    configure_console_encoding()
    log_status("INFO", f"Reading training history from: {csv_path}")

    if not os.path.exists(csv_path):
        log_status("WARNING", f"Training history CSV not found at: {csv_path}")
        return None

    epochs = []
    loss_G = []
    loss_G_adv = []
    loss_G_l1 = []
    loss_D = []
    loss_D_real = []
    loss_D_fake = []
    val_loss_l1 = []
    epoch_times = []
    gpu_mem = []

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                epochs.append(int(row["epoch"]))
                loss_G.append(float(row["loss_G"]))
                loss_G_adv.append(float(row["loss_G_adv"]))
                loss_G_l1.append(float(row["loss_G_l1"]))
                loss_D.append(float(row["loss_D"]))
                loss_D_real.append(float(row["loss_D_real"]))
                loss_D_fake.append(float(row["loss_D_fake"]))
                val_loss_l1.append(float(row["val_loss_l1"]))
                epoch_times.append(float(row["epoch_time_sec"]))
                gpu_mem.append(float(row.get("gpu_mem_allocated_gb", 0.0)))
            except (ValueError, KeyError):
                continue

    if len(epochs) == 0:
        log_status("WARNING", "No training records found yet in history CSV.")
        return None

    log_status("CHECK", f"Loaded {len(epochs)} epoch record(s) (Epochs {epochs[0]}..{epochs[-1]})")
    os.makedirs(output_dir, exist_ok=True)

    pbar = make_progress_bar(total=3, desc="Plotting", unit="chart", leave=True)

    # Chart 1: 4-panel overview dashboard (outputs/training_plots/training_curves.png)
    out_overview = os.path.join(output_dir, "training_curves.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TerraVision AI - Pix2Pix Training & Validation Curves", fontsize=15, fontweight="bold")

    axes[0, 0].plot(epochs, loss_G, label="Generator Total Loss", color="#1f77b4", linewidth=2)
    axes[0, 0].plot(epochs, loss_D, label="Discriminator Loss", color="#d62728", linewidth=2)
    axes[0, 0].set_title("Generator Total Loss vs Discriminator Loss", fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, loss_G_adv, label="Generator Adversarial Loss", color="#ff7f0e", linewidth=1.8)
    axes[0, 1].plot(epochs, loss_D_real, label="Discriminator Real Loss", color="#2ca02c", linestyle="--", alpha=0.8)
    axes[0, 1].plot(epochs, loss_D_fake, label="Discriminator Fake Loss", color="#e377c2", linestyle="--", alpha=0.8)
    axes[0, 1].set_title("Adversarial GAN Dynamics", fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("BCE Loss")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, loss_G_l1, label="Train L1 Loss", color="#9467bd", linewidth=2)
    axes[1, 0].plot(epochs, val_loss_l1, label="Validation L1 Loss", color="#8c564b", linewidth=2, linestyle="-.")
    axes[1, 0].set_title("Reconstruction Fidelity (Train L1 vs Validation L1)", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("L1 Loss (MAE in [-1, 1])")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].legend()

    axes[1, 1].bar(epochs, epoch_times, color="#17becf", alpha=0.75, label="Epoch Time (s)")
    axes[1, 1].set_title("Training Speed (Seconds per Epoch)", fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Duration (s)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig(out_overview, dpi=200)
    plt.close(fig)
    pbar.update(1)

    # Chart 2: Individual L1 Reconstruction & Best Epoch Marker
    out_l1 = os.path.join(output_dir, "l1_train_vs_val.png")
    best_idx = min(range(len(val_loss_l1)), key=lambda i: val_loss_l1[i])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, loss_G_l1, label="Train L1", color="#6a3d9a", linewidth=2)
    ax.plot(epochs, val_loss_l1, label="Validation L1", color="#e66101", linewidth=2)
    ax.scatter([epochs[best_idx]], [val_loss_l1[best_idx]], color="#d62728", zorder=5,
               label=f"Best Val L1: {val_loss_l1[best_idx]:.4f} (Epoch {epochs[best_idx]})")
    ax.set_title("TerraVision AI - L1 Reconstruction Convergence", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("L1 Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_l1, dpi=200)
    plt.close(fig)
    pbar.update(1)

    # Chart 3: GPU Memory & Epoch Time Profile
    out_sys = os.path.join(output_dir, "gpu_and_throughput.png")
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(epochs, epoch_times, color="#1f77b4", label="Epoch Time (s)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Epoch Time (s)", color="#1f77b4")
    ax1.grid(True, linestyle="--", alpha=0.5)
    if any(m > 0 for m in gpu_mem):
        ax2 = ax1.twinx()
        ax2.plot(epochs, gpu_mem, color="#2ca02c", linestyle="--", label="VRAM Allocated (GB)")
        ax2.set_ylabel("VRAM Allocated (GB)", color="#2ca02c")
    plt.title("TerraVision AI - Throughput & GPU Memory Profile", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_sys, dpi=200)
    plt.close(fig)
    pbar.update(1)
    pbar.close()

    log_status("COMPLETE", f"Saved training plots -> {output_dir}")
    return out_overview


def parse_args():
    parser = argparse.ArgumentParser(description="TerraVision AI - Plot Training History")
    parser.add_argument("--csv", default=HISTORY_CSV_PATH, help="Path to training_history.csv")
    parser.add_argument("--output-dir", default=PLOTS_DIR, help="Output directory for plot PNGs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_metrics(csv_path=args.csv, output_dir=args.output_dir)
