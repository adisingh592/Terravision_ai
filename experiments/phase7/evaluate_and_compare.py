"""
evaluate_and_compare.py
TerraVision AI - Phase 7 Step 4 & Step 5 Evaluation and Visual Comparison

Evaluates both Baseline and Experiment 01 on the exact same held-out test set
(dataset/test/), computes PSNR, SSIM, and MAE with exact differences, and
creates a 4-column comparison grid:
  1. Input schematic
  2. Ground-truth satellite image
  3. Baseline output
  4. Experiment 01 output
Saved to: experiments/phase7/comparisons/baseline_vs_exp01.png
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.config import INPUT_CHANNELS, OUTPUT_CHANNELS, IMAGE_SIZE, NGF, get_device
from models.generator import build_generator
from preprocessing.dataset_loader import PairedMapDataset
from evaluation.evaluate import tensor_to_uint8_hwc
from training.train_config import TEST_MAPS_DIR, TEST_SATS_DIR


def load_gen(ckpt_path, device):
    gen = build_generator(INPUT_CHANNELS, OUTPUT_CHANNELS, NGF, device=device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    gen.load_state_dict(ckpt["generator_state_dict"])
    gen.eval()
    return gen, ckpt.get("epoch", "?"), ckpt.get("val_loss_l1", None)


def evaluate_model(gen, dataset, device):
    metrics = []
    outputs = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            fname = sample["filename"]
            map_t = sample["map"].unsqueeze(0).to(device)
            sat_t = sample["satellite"]
            gen_t = gen(map_t).squeeze(0)

            map_np = tensor_to_uint8_hwc(sample["map"])
            sat_np = tensor_to_uint8_hwc(sat_t)
            gen_np = tensor_to_uint8_hwc(gen_t)

            psnr_v = float(peak_signal_noise_ratio(sat_np, gen_np, data_range=1.0))
            ssim_v = float(structural_similarity(sat_np, gen_np, channel_axis=-1, data_range=1.0))
            mae_v = float(np.mean(np.abs(sat_np - gen_np)))

            metrics.append({"filename": fname, "psnr_db": psnr_v, "ssim": ssim_v, "mae": mae_v})
            outputs.append((fname, map_np, sat_np, gen_np, psnr_v, ssim_v, mae_v))

    mean_psnr = float(np.mean([m["psnr_db"] for m in metrics]))
    mean_ssim = float(np.mean([m["ssim"] for m in metrics]))
    mean_mae = float(np.mean([m["mae"] for m in metrics]))
    return {
        "mean_psnr_db": round(mean_psnr, 4),
        "mean_ssim": round(mean_ssim, 4),
        "mean_mae": round(mean_mae, 4),
        "per_image": metrics,
        "outputs": outputs,
    }


def main():
    print("[PHASE 7] Evaluation", flush=True)
    device = get_device()
    dataset = PairedMapDataset(TEST_MAPS_DIR, TEST_SATS_DIR, img_size=IMAGE_SIZE, augment=False)

    base_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "best_model.pth")
    exp_ckpt = os.path.join(PROJECT_ROOT, "experiments", "phase7", "experiment_01", "checkpoints", "best_model.pth")

    base_gen, base_ep, base_val = load_gen(base_ckpt, device)
    exp_gen, exp_ep, exp_val = load_gen(exp_ckpt, device)

    base_res = evaluate_model(base_gen, dataset, device)
    exp_res = evaluate_model(exp_gen, dataset, device)

    diff_psnr = round(exp_res["mean_psnr_db"] - base_res["mean_psnr_db"], 4)
    diff_ssim = round(exp_res["mean_ssim"] - base_res["mean_ssim"], 4)
    diff_mae = round(exp_res["mean_mae"] - base_res["mean_mae"], 4)

    print("\n" + "=" * 68)
    print("  QUANTITATIVE COMPARISON (5 Held-Out Test Images)")
    print("=" * 68)
    print(f"  Baseline      : Epoch {base_ep}, Val L1={base_val:.4f}")
    print(f"  Experiment 01 : Epoch {exp_ep}, Val L1={exp_val:.4f}")
    print("-" * 68)
    print(f"  {'Metric':<10} | {'Baseline':>12} | {'Experiment 01':>14} | {'Difference':>14}")
    print("-" * 68)
    print(f"  {'PSNR (dB)':<10} | {base_res['mean_psnr_db']:>12.4f} | {exp_res['mean_psnr_db']:>14.4f} | {diff_psnr:>+14.4f}")
    print(f"  {'SSIM':<10} | {base_res['mean_ssim']:>12.4f} | {exp_res['mean_ssim']:>14.4f} | {diff_ssim:>+14.4f}")
    print(f"  {'MAE':<10} | {base_res['mean_mae']:>12.4f} | {exp_res['mean_mae']:>14.4f} | {diff_mae:>+14.4f}")
    print("=" * 68 + "\n", flush=True)

    # Save JSON evaluation
    eval_dir = os.path.join(PROJECT_ROOT, "experiments", "phase7", "evaluation")
    comp_dir = os.path.join(PROJECT_ROOT, "experiments", "phase7", "comparisons")
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(comp_dir, exist_ok=True)

    payload = {
        "baseline": {
            "checkpoint": base_ckpt,
            "epoch": base_ep,
            "val_loss_l1": round(float(base_val), 4),
            "mean_psnr_db": base_res["mean_psnr_db"],
            "mean_ssim": base_res["mean_ssim"],
            "mean_mae": base_res["mean_mae"],
            "per_image": base_res["per_image"],
        },
        "experiment_01": {
            "checkpoint": exp_ckpt,
            "epoch": exp_ep,
            "val_loss_l1": round(float(exp_val), 4),
            "mean_psnr_db": exp_res["mean_psnr_db"],
            "mean_ssim": exp_res["mean_ssim"],
            "mean_mae": exp_res["mean_mae"],
            "per_image": exp_res["per_image"],
        },
        "difference_exp_minus_base": {
            "psnr_db": diff_psnr,
            "ssim": diff_ssim,
            "mae": diff_mae,
        },
    }
    eval_json = os.path.join(eval_dir, "comparison_metrics.json")
    with open(eval_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    # Visual comparison grid
    print("[PHASE 7] Visual comparison", flush=True)
    n = len(dataset)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    titles = [
        "1. Input Schematic",
        "2. Ground-Truth Satellite",
        f"3. Baseline (Ep {base_ep}, L1=100)",
        f"4. Experiment 01 (Ep {exp_ep}, L1=200)",
    ]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=11, fontweight="bold", pad=10)

    for r in range(n):
        fname, map_np, sat_np, b_np, b_p, b_s, b_m = base_res["outputs"][r]
        _, _, _, e_np, e_p, e_s, e_m = exp_res["outputs"][r]

        axes[r, 0].imshow(map_np)
        axes[r, 0].set_ylabel(fname, fontsize=11, fontweight="bold")
        axes[r, 1].imshow(sat_np)
        axes[r, 2].imshow(b_np)
        axes[r, 2].set_xlabel(f"PSNR {b_p:.2f} | SSIM {b_s:.3f} | MAE {b_m:.3f}", fontsize=9)
        axes[r, 3].imshow(e_np)
        axes[r, 3].set_xlabel(f"PSNR {e_p:.2f} | SSIM {e_s:.3f} | MAE {e_m:.3f}", fontsize=9)
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle(
        f"Phase 7 Visual Comparison — Baseline vs Experiment 01\n"
        f"Baseline (PSNR {base_res['mean_psnr_db']:.2f} dB, SSIM {base_res['mean_ssim']:.4f}, MAE {base_res['mean_mae']:.4f})  vs  "
        f"Exp 01 (PSNR {exp_res['mean_psnr_db']:.2f} dB, SSIM {exp_res['mean_ssim']:.4f}, MAE {exp_res['mean_mae']:.4f})",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    comp_img = os.path.join(comp_dir, "baseline_vs_exp01.png")
    plt.savefig(comp_img, dpi=200)
    plt.close(fig)
    print(f"[CHECK] Visual comparison saved -> {comp_img}", flush=True)


if __name__ == "__main__":
    main()
