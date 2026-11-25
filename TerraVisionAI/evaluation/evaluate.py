"""
evaluate.py
TerraVision AI - Quantitative & Visual Test Set Evaluation

Evaluates a trained Pix2Pix Generator on the held-out test split (dataset/test/):
- Computes real pixel-space metrics in [0.0, 1.0]:
  * PSNR (Peak Signal-to-Noise Ratio, dB)
  * SSIM (Structural Similarity Index Measure)
  * MAE  (Mean Absolute Error)
- Notes sample-size limitation regarding FID (n=5 test images is too small for reliable FID).
- Renders visual comparison panel: outputs/evaluation/test_comparison.png
  showing [Input Schematic Map | AI-Generated Satellite-Style Image | Ground-Truth Image].
- Saves quantitative metrics JSON into the experiment folder.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.config import INPUT_CHANNELS, OUTPUT_CHANNELS, IMAGE_SIZE, NGF, get_device
from models.generator import build_generator
from preprocessing.dataset_loader import PairedMapDataset
from training.monitor import configure_console_encoding, log_status, make_progress_bar
from training.train_config import TEST_MAPS_DIR, TEST_SATS_DIR, EVALUATION_DIR, get_experiment_paths

DEFAULT_CHECKPOINT = os.path.join(
    PROJECT_ROOT, "checkpoints", "experiments", "baseline", "best_model.pth"
)


def tensor_to_uint8_hwc(tensor):
    """Converts [-1, 1] CHW tensor to [0, 1] float32 HWC numpy array."""
    arr = torch.clamp((tensor.detach().cpu() + 1.0) / 2.0, 0.0, 1.0)
    return arr.permute(1, 2, 0).numpy().astype(np.float32)


def evaluate_test_set(
    checkpoint_path=DEFAULT_CHECKPOINT,
    experiment_name="baseline",
    test_maps_dir=TEST_MAPS_DIR,
    test_sats_dir=TEST_SATS_DIR,
    output_dir=EVALUATION_DIR,
    device=None,
):
    """Evaluates trained Generator on the held-out test set and creates visual comparisons."""
    configure_console_encoding()
    if device is None:
        device = get_device()

    print("\n" + "=" * 50)
    print("TERRAVISION AI - MODEL EVALUATION")
    print("=" * 50)

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Load test dataset (no augmentation)
    test_dataset = PairedMapDataset(
        maps_dir=test_maps_dir,
        satellites_dir=test_sats_dir,
        img_size=IMAGE_SIZE,
        augment=False,
    )
    total_test = len(test_dataset)
    print(f"\nCheckpoint  : {checkpoint_path}")
    print(f"Device      : {'CUDA (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else 'CPU'}")
    print(f"Test Images : {total_test}\n", flush=True)

    # Load Generator only
    generator = build_generator(
        in_channels=INPUT_CHANNELS,
        out_channels=OUTPUT_CHANNELS,
        ngf=NGF,
        device=device,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["generator_state_dict"] if isinstance(checkpoint, dict) and "generator_state_dict" in checkpoint else checkpoint
    ckpt_epoch = checkpoint.get("epoch", "unknown") if isinstance(checkpoint, dict) else "unknown"
    ckpt_val_l1 = checkpoint.get("val_loss_l1", None) if isinstance(checkpoint, dict) else None
    generator.load_state_dict(state_dict)
    generator.eval()

    per_image_metrics = []
    visual_triplets = []

    pbar = make_progress_bar(total=total_test, desc="Evaluating", unit="img", leave=True)
    with torch.no_grad():
        for idx in range(total_test):
            sample = test_dataset[idx]
            fname = sample["filename"]
            map_t = sample["map"].unsqueeze(0).to(device)
            sat_t = sample["satellite"]

            gen_t = generator(map_t).squeeze(0)

            map_np = tensor_to_uint8_hwc(sample["map"])
            gen_np = tensor_to_uint8_hwc(gen_t)
            sat_np = tensor_to_uint8_hwc(sat_t)

            psnr_val = float(peak_signal_noise_ratio(sat_np, gen_np, data_range=1.0))
            ssim_val = float(structural_similarity(sat_np, gen_np, channel_axis=-1, data_range=1.0))
            mae_val = float(np.mean(np.abs(sat_np - gen_np)))

            per_image_metrics.append({
                "filename": fname,
                "psnr_db": round(psnr_val, 4),
                "ssim": round(ssim_val, 4),
                "mae": round(mae_val, 4),
            })
            visual_triplets.append((fname, map_np, gen_np, sat_np, psnr_val, ssim_val, mae_val))

            pbar.update(1)
            pbar.set_postfix({"PSNR": f"{psnr_val:.2f}", "SSIM": f"{ssim_val:.3f}"})

    pbar.close()

    mean_psnr = float(np.mean([m["psnr_db"] for m in per_image_metrics]))
    mean_ssim = float(np.mean([m["ssim"] for m in per_image_metrics]))
    mean_mae = float(np.mean([m["mae"] for m in per_image_metrics]))

    print("\nResults (Averaged across 5 Held-Out Test Pairs):")
    print(f"  PSNR : {mean_psnr:.2f} dB")
    print(f"  SSIM : {mean_ssim:.4f}")
    print(f"  MAE  : {mean_mae:.4f}  (normalized [0, 1] pixel range)")
    print("  FID  : Not computed (n=5 test images is statistically insufficient for reliable FID)")
    print("\nPer-Image Breakdown:")
    for m in per_image_metrics:
        print(f"  - {m['filename']:<10} | PSNR: {m['psnr_db']:6.2f} dB | SSIM: {m['ssim']:.4f} | MAE: {m['mae']:.4f}")

    # Create Visual Evaluation Figure (outputs/evaluation/test_comparison.png)
    os.makedirs(output_dir, exist_ok=True)
    comparison_path = os.path.join(output_dir, "test_comparison.png")

    fig, axes = plt.subplots(total_test, 3, figsize=(12, 4 * total_test))
    if total_test == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Input Schematic Map",
        "AI-Generated Satellite-Style Image",
        "Ground-Truth Image",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=12, fontweight="bold", pad=10)

    for r_idx, (fname, map_np, gen_np, sat_np, p_val, s_val, mae_v) in enumerate(visual_triplets):
        axes[r_idx, 0].imshow(map_np)
        axes[r_idx, 0].set_ylabel(f"{fname}", fontsize=11, fontweight="bold")
        axes[r_idx, 1].imshow(gen_np)
        axes[r_idx, 1].set_xlabel(f"PSNR: {p_val:.2f} dB | SSIM: {s_val:.3f} | MAE: {mae_v:.3f}", fontsize=9)
        axes[r_idx, 2].imshow(sat_np)
        for c_idx in range(3):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        f"TerraVision AI - Held-Out Test Set Evaluation ({experiment_name}, Epoch {ckpt_epoch})\n"
        f"Mean PSNR: {mean_psnr:.2f} dB | Mean SSIM: {mean_ssim:.4f} | Mean MAE: {mean_mae:.4f}",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(comparison_path, dpi=200)
    plt.close(fig)

    log_status("EVALUATION", f"Visual comparison saved -> {comparison_path}")

    # Save JSON summary in experiment directory
    exp_paths = get_experiment_paths(experiment_name)
    eval_payload = {
        "experiment": experiment_name,
        "checkpoint": checkpoint_path,
        "checkpoint_epoch": ckpt_epoch,
        "checkpoint_val_l1": ckpt_val_l1,
        "test_image_count": total_test,
        "mean_psnr_db": round(mean_psnr, 4),
        "mean_ssim": round(mean_ssim, 4),
        "mean_mae": round(mean_mae, 4),
        "fid_note": "Omitted: FID requires large sample sizes (typically >= 2048) and is unreliable on n=5 test images.",
        "per_image": per_image_metrics,
        "comparison_image": comparison_path,
    }
    with open(exp_paths["eval_json"], "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=4)

    # Also store a copy in outputs/evaluation/
    eval_json_copy = os.path.join(output_dir, f"{experiment_name}_evaluation_results.json")
    with open(eval_json_copy, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=4)

    log_status("COMPLETE", f"Evaluation completed. Results saved -> {exp_paths['eval_json']}")
    print("=" * 50 + "\n", flush=True)
    return eval_payload


def parse_args():
    parser = argparse.ArgumentParser(description="TerraVision AI - Test Set Evaluation")
    parser.add_argument("--checkpoint", "-c", default=DEFAULT_CHECKPOINT, help="Checkpoint path")
    parser.add_argument("--experiment", default="baseline", help="Experiment name")
    parser.add_argument("--device", default=None, help="Device ('cuda' or 'cpu')")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dev = torch.device(args.device) if args.device else get_device()
    evaluate_test_set(
        checkpoint_path=args.checkpoint,
        experiment_name=args.experiment,
        device=dev,
    )
