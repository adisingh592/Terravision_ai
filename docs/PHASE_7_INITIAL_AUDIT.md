# TerraVision AI – Phase 7 Initial Audit & Weakness Analysis

**Date**: November 26, 2026  
**Baseline Reference**: `checkpoints/experiments/baseline/best_model.pth` (Epoch 73)

---

## 1. Verified Baseline Performance

All baseline artifacts and metrics were directly verified by `experiments/phase7/audit_baseline.py`:

| Item | Verified Value |
| :--- | :--- |
| **Architecture** | U-Net Generator (`54,414,019` params) + 70×70 PatchGAN Discriminator (`2,768,705` params) |
| **Dataset Splits** | `40` train / `5` validation / `5` test (`256 × 256` RGB, aligned) |
| **Training Config** | `100` epochs, `batch_size=4`, `lr=0.0002`, `Adam(0.5, 0.999)`, `lambda_l1=100.0`, `AMP=True`, `seed=42` |
| **Best Validation L1** | **`0.2292`** at **Epoch 73** (Range across 100 epochs: `0.2292` – `1.1649`) |
| **Test PSNR (5 images)** | **`15.57 dB`** (`14.77 – 16.63 dB`) |
| **Test SSIM (5 images)** | **`0.1674`** (`0.0921 – 0.2646`) |
| **Test MAE (`[0, 1]`)** | **`0.1315`** (`0.1175 – 0.1455`) |

---

## 2. Identified Weaknesses (Ranked by Importance)

Based on direct visual inspection of `outputs/evaluation/test_comparison.png` and `outputs/training_plots/training_curves.png`:

1. **Rank 1 — High-Frequency Checkerboard / Noisy Surface Artifacts & Low SSIM (`0.1674`)**:
   - Uniform surfaces (e.g., `18.jpg` grey industrial yard, `16.jpg` open shoreline) show noticeable grid/checkerboard noise and coarse foliage textures.
   - *Cause*: On a small 40-image training set, adversarial PatchGAN gradients (`lambda_l1=100.0`) push the Generator toward synthesizing noisy high-frequency patterns that fool local 70×70 patches at the expense of pixel/structural smoothness and SSIM.
2. **Rank 2 — Color & Land-Cover Misclassification in Sparse Regions**:
   - In `16.jpg`, the pale-cream shoreline/water area is rendered as dark textured green vegetation instead of smooth water, because sparse schematic backgrounds lack strong conditioning cues.
3. **Rank 3 — Validation Variance Across Epochs**:
   - Early validation L1 spikes sharply (`1.1649` at Epoch 23) and fluctuates between `0.23` and `0.43` in epochs 70–100 due to small batch count (`10` batches/epoch) and small validation split (`5` images).

---

## 3. Selected Improvement Strategy (Single Controlled Variable)

- **Strategy**: Increase L1 reconstruction loss weight (`lambda_l1`) from **`100.0` (baseline)** to **`200.0` (Experiment 01)**.
- **Hypothesis**: Doubling `lambda_l1` strengthens pixel- and structure-level supervision relative to PatchGAN adversarial noise, which should improve road/building layout fidelity, color consistency, and structural metrics (PSNR / SSIM / MAE) while suppressing spurious checkerboard artifacts without changing the Pix2Pix architecture.
- **Controlled Variables Held Constant**:
  - Exact same `UNetGenerator` and `PatchGANDiscriminator` architecture
  - Exact same dataset splits (`40 / 5 / 5`), image size (`256 × 256`), and random seed (`42`)
  - Exact same optimizer (`Adam`, `lr=0.0002`, `betas=(0.5, 0.999)`), batch size (`4`), AMP (`True`), and epoch count (`100`)

---

## 4. Expected Risk & Estimated Training Time

- **Expected Risk**: Overly high L1 weighting can slightly soften fine textures ("blurrier" edges) if adversarial realism is suppressed too strongly. Quantitative metrics AND visual side-by-side quality will both be evaluated before final model selection.
- **Estimated Training Time**: Baseline 100 epochs completed in `00:04:22` on the NVIDIA RTX 3050 6GB Laptop GPU (`~1.2s/epoch` + checkpoint saves). Experiment 01 is expected to take **~4.5 minutes** using `< 1.5 GB` VRAM.
