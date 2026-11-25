"""
plot_training_history.py
TerraVision AI - Training Metrics Visualizer

Reads logs/training_history.csv and generates comprehensive metric plots:
1. Generator vs Discriminator Total Loss
2. Discriminator Real vs Fake Adversarial Loss
3. Generator Adversarial vs L1 Reconstruction Loss
4. Validation L1 Loss (Generalization Progress)
5. Epoch Duration / Throughput (Seconds per Epoch)

Saves output plot to outputs/training_plots/training_curves.png.
"""

import os
import sys
import csv
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.train_config import HISTORY_CSV_PATH, PLOTS_DIR


def plot_metrics(csv_path=HISTORY_CSV_PATH, output_dir=PLOTS_DIR):
    """
    Parses the training CSV and creates a 4-panel training diagnostics chart.
    """
    if not os.path.exists(csv_path):
        print(f"Warning: Training history CSV not found at: {csv_path}")
        return None

    # Read CSV data
    epochs = []
    loss_D = []
    loss_D_real = []
    loss_D_fake = []
    loss_G = []
    loss_G_adv = []
    loss_G_l1 = []
    val_loss_l1 = []
    epoch_times = []

    with open(csv_path, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                epochs.append(int(row["epoch"]))
                loss_D.append(float(row["loss_D"]))
                loss_D_real.append(float(row["loss_D_real"]))
                loss_D_fake.append(float(row["loss_D_fake"]))
                loss_G.append(float(row["loss_G"]))
                loss_G_adv.append(float(row["loss_G_adv"]))
                loss_G_l1.append(float(row["loss_G_l1"]))
                val_loss_l1.append(float(row["val_loss_l1"]))
                epoch_times.append(float(row["epoch_time_sec"]))
            except (ValueError, KeyError) as e:
                continue

    if len(epochs) == 0:
        print("Notice: No training records found yet in history CSV.")
        return None

    os.makedirs(output_dir, exist_ok=True)
    out_image = os.path.join(output_dir, "training_curves.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TerraVision AI - Pix2Pix Training & Validation Metrics", fontsize=16, fontweight="bold")

    # Panel 1: Total Loss G vs Loss D
    axes[0, 0].plot(epochs, loss_G, label="Generator Loss (Total)", color="#1f77b4", linewidth=2)
    axes[0, 0].plot(epochs, loss_D, label="Discriminator Loss", color="#d62728", linewidth=2)
    axes[0, 0].set_title("Total Generator vs Discriminator Loss", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True, linestyle="--", alpha=0.6)
    axes[0, 0].legend()

    # Panel 2: Discriminator Breakdown (Real vs Fake)
    axes[0, 1].plot(epochs, loss_D_real, label="Loss D (Real)", color="#2ca02c", linestyle="--")
    axes[0, 1].plot(epochs, loss_D_fake, label="Loss D (Fake)", color="#ff7f0e", linestyle="--")
    axes[0, 1].plot(epochs, loss_D, label="Loss D (Avg)", color="#d62728", linewidth=2)
    axes[0, 1].set_title("Discriminator Components (Real vs Fake)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("BCE Loss")
    axes[0, 1].grid(True, linestyle="--", alpha=0.6)
    axes[0, 1].legend()

    # Panel 3: Reconstruction L1 Loss (Train vs Val)
    axes[1, 0].plot(epochs, loss_G_l1, label="Train L1 Loss", color="#9467bd", linewidth=2)
    axes[1, 0].plot(epochs, val_loss_l1, label="Validation L1 Loss", color="#8c564b", linewidth=2, linestyle="-.")
    axes[1, 0].set_title("L1 Reconstruction Loss (Fidelity to Satellite)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("L1 Loss (MAE)")
    axes[1, 0].grid(True, linestyle="--", alpha=0.6)
    axes[1, 0].legend()

    # Panel 4: Training Duration per Epoch
    axes[1, 1].bar(epochs, epoch_times, color="#17becf", alpha=0.7, edgecolor="#0e717b")
    axes[1, 1].set_title("Epoch Execution Time (Throughput)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Time (seconds)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(out_image, dpi=200)
    plt.close()

    print(f"[Plotting] Training curves successfully saved to: {out_image}")
    return out_image


if __name__ == "__main__":
    plot_metrics()
