"""
audit_baseline.py
TerraVision AI - Phase 7 Step 1 Baseline Audit Script

Verifies baseline checkpoint, dataset splits, training history CSV,
evaluation metrics, and inference pipeline before Phase 7 experimentation.
"""

import os
import sys
import csv
import json
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.generator import build_generator
from models.discriminator import build_discriminator
from training.train_config import (
    TRAIN_MAPS_DIR,
    TRAIN_SATS_DIR,
    VAL_MAPS_DIR,
    VAL_SATS_DIR,
    TEST_MAPS_DIR,
    TEST_SATS_DIR,
    HISTORY_CSV_PATH,
)


def count_pairs(maps_dir, sats_dir):
    m = set(f for f in os.listdir(maps_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    s = set(f for f in os.listdir(sats_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return len(m.intersection(s))


def main():
    print("[PHASE 7] Initializing", flush=True)
    print("[PHASE 7] Starting project audit", flush=True)

    # 1. Baseline checkpoint
    ckpt_path = os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "best_model.pth")
    assert os.path.isfile(ckpt_path), f"Baseline checkpoint missing: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_epoch = ckpt.get("epoch")
    ckpt_val_l1 = ckpt.get("val_loss_l1")
    print(f"[CHECK] Baseline checkpoint .......... OK (Epoch {ckpt_epoch}, Val L1={ckpt_val_l1:.4f})", flush=True)

    # 2. Baseline config
    cfg_path = os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    print(f"[CHECK] Baseline configuration ....... OK (Epochs={cfg['epochs']}, BS={cfg['batch_size']}, L1={cfg['lambda_l1']}, LR={cfg['lr_g']})", flush=True)

    # 3. Dataset configuration
    n_train = count_pairs(TRAIN_MAPS_DIR, TRAIN_SATS_DIR)
    n_val = count_pairs(VAL_MAPS_DIR, VAL_SATS_DIR)
    n_test = count_pairs(TEST_MAPS_DIR, TEST_SATS_DIR)
    print(f"[CHECK] Dataset configuration ........ OK (Train={n_train}, Val={n_val}, Test={n_test})", flush=True)

    # 4. Training curves & CSV
    with open(HISTORY_CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    val_vals = [float(r["val_loss_l1"]) for r in rows]
    train_l1s = [float(r["loss_G_l1"]) for r in rows]
    d_losses = [float(r["loss_D"]) for r in rows]
    min_val = min(val_vals)
    min_val_ep = int(rows[val_vals.index(min_val)]["epoch"])
    max_val = max(val_vals)
    max_val_ep = int(rows[val_vals.index(max_val)]["epoch"])
    print(
        f"[CHECK] Training curves .............. OK ({len(rows)} epochs; Best Val L1={min_val:.4f} @ Ep {min_val_ep}, Max Val L1={max_val:.4f} @ Ep {max_val_ep})",
        flush=True,
    )

    # 5. Test metrics
    eval_path = os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "evaluation_results.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        ev = json.load(f)
    print(
        f"[CHECK] Test metrics ................. OK (PSNR={ev['mean_psnr_db']:.2f} dB, SSIM={ev['mean_ssim']:.4f}, MAE={ev['mean_mae']:.4f})",
        flush=True,
    )

    # 6. Model & Inference pipeline
    gen = build_generator()
    disc = build_discriminator()
    gen.load_state_dict(ckpt["generator_state_dict"])
    disc.load_state_dict(ckpt["discriminator_state_dict"])
    g_params = sum(p.numel() for p in gen.parameters())
    d_params = sum(p.numel() for p in disc.parameters())
    print(f"[CHECK] Inference pipeline ........... OK (G={g_params:,}, D={d_params:,} params)", flush=True)

    # 7. Existing generated samples & comparison
    comp_path = os.path.join(PROJECT_ROOT, "outputs", "evaluation", "test_comparison.png")
    curves_path = os.path.join(PROJECT_ROOT, "outputs", "training_plots", "training_curves.png")
    assert os.path.isfile(comp_path) and os.path.isfile(curves_path)
    print("[CHECK] Existing generated samples ... OK (test_comparison.png & training_curves.png verified)", flush=True)

    # Summary JSON for downstream Phase 7 reporting
    os.makedirs(os.path.join(PROJECT_ROOT, "experiments", "phase7", "baseline"), exist_ok=True)
    summary = {
        "checkpoint_path": ckpt_path,
        "checkpoint_epoch": ckpt_epoch,
        "checkpoint_val_l1": round(float(ckpt_val_l1), 4),
        "dataset": {"train": n_train, "val": n_val, "test": n_test},
        "training_history": {
            "epochs": len(rows),
            "initial_train_l1": round(train_l1s[0], 4),
            "final_train_l1": round(train_l1s[-1], 4),
            "min_val_l1": round(min_val, 4),
            "min_val_epoch": min_val_ep,
            "max_val_l1": round(max_val, 4),
            "max_val_epoch": max_val_ep,
            "final_val_l1": round(val_vals[-1], 4),
            "final_loss_d": round(d_losses[-1], 4),
        },
        "test_metrics": {
            "psnr_db": ev["mean_psnr_db"],
            "ssim": ev["mean_ssim"],
            "mae": ev["mean_mae"],
            "per_image": ev["per_image"],
        },
    }
    out_json = os.path.join(PROJECT_ROOT, "experiments", "phase7", "baseline", "baseline_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"[PHASE 7] Analysis complete -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
