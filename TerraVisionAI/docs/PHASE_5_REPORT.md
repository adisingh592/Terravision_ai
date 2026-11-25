# TerraVision AI – Phase 5 Training, Inference & Evaluation Report

**Project**: TerraVision AI – Schematic-to-Satellite Style Renderer  
**Phase**: Phase 5 – Actual Training, Inference, Quantitative/Visual Evaluation & Live Terminal Monitoring  
**Date**: November 25, 2026  
**Experiment**: `baseline`  
**Status**: Completed and Verified

---

## 1. Executive Summary

Phase 5 transitioned **TerraVision AI** from verified pipeline scaffolding into an executed, end-to-end generative AI workflow:
- Conducted a formal 8-point **Pre-Training Audit** ([`docs/PHASE_5_PRE_TRAINING_AUDIT.md`](PHASE_5_PRE_TRAINING_AUDIT.md)).
- Upgraded the training, validation, checkpointing, sample generation, inference, and plotting interfaces with **live in-place `tqdm` terminal progress bars**, standardized status tags, and **real-time CUDA / `nvidia-smi` GPU telemetry**.
- Executed the **100-epoch Pix2Pix `baseline` experiment** on the NVIDIA GeForce RTX 3050 6GB Laptop GPU in **`00:04:22`**.
- Selected the best-performing checkpoint (**Epoch 73**, `best_model.pth`, Validation L1 = **`0.2292`**).
- Implemented and verified **`inference/predict.py`** (single-image & batch folder modes on CUDA and CPU) and **`evaluation/evaluate.py`** on the 5 held-out test pairs.

> **Important Terminology Note:** Outputs produced by TerraVision AI are **AI-generated satellite-style imagery**, not real earth-observation satellite photography.

---

## 2. Pre-Training Audit Summary

All 8 pre-training checks passed prior to baseline training ([`tests/pre_training_audit.py`](../tests/pre_training_audit.py)):
1. **Dataset**: 40 training, 5 validation, 5 testing pairs (50 total, 256×256 RGB, aligned).
2. **Generator**: `UNetGenerator` (`54,414,019` trainable parameters).
3. **Discriminator**: 70×70 `PatchGANDiscriminator` (`2,768,705` trainable parameters).
4. **Losses**: `BCEWithLogitsLoss` + `100.0 × L1Loss`.
5. **CUDA**: Active (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `6.00 GB` VRAM, CUDA `12.8`).
6. **Checkpoints**: Isolated experiment folder `checkpoints/experiments/baseline/` writable.
7. **Configuration**: Baseline Pix2Pix hyperparameters verified.
8. **Audit Report**: Saved to [`docs/PHASE_5_PRE_TRAINING_AUDIT.md`](PHASE_5_PRE_TRAINING_AUDIT.md).

---

## 3. Baseline Architecture, Dataset & Training Configuration

### Architecture
- **Generator (`models/generator.py`)**: 8-level U-Net (`NGF=64`, skip connections, `Dropout(0.5)` in bottleneck/early decoder blocks, `Tanh` output).
- **Discriminator (`models/discriminator.py`)**: Conditional 70×70 PatchGAN (`NDF=64`, `LeakyReLU(0.2)`, `[Map, Satellite]` 6-channel input $\to$ `1×30×30` patch logits).

### Dataset (`Pix2PixHD_YandexMaps`, MIT License)
- **Train Split**: 40 aligned pairs (`dataset/train/`) with synchronized augmentation (286→256 jitter crop, random horizontal & vertical flips, `[-1.0, 1.0]` normalization).
- **Validation Split**: 5 aligned pairs (`dataset/validation/`), evaluated without augmentation.
- **Test Split**: 5 held-out aligned pairs (`dataset/test/`: `2.jpg`, `8.jpg`, `16.jpg`, `18.jpg`, `41.jpg`).

### Hyperparameters & Hardware (`checkpoints/experiments/baseline/config.json`)

| Parameter | Value |
| :--- | :--- |
| **Experiment Name** | `baseline` |
| **Epochs Completed** | `100 / 100` |
| **Batch Size** | `4` (10 batches/epoch) |
| **Image Resolution** | `256 × 256` RGB |
| **Generator / Discriminator LR** | `0.0002` / `0.0002` |
| **Optimizer** | `Adam` ($\beta_1 = 0.5, \beta_2 = 0.999$) |
| **L1 Loss Weight ($\lambda_{L1}$)** | `100.0` |
| **Automatic Mixed Precision (AMP)** | Enabled (`torch.amp.autocast('cuda')` + `GradScaler`) |
| **Random Seed** | `42` |
| **GPU Hardware** | NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6.00 GB` VRAM) |
| **Total Training Duration** | `00:04:22` (~`1.2–1.6s` per epoch) |
| **GPU Memory Usage (Training)** | `0.86 GB` allocated / `1.21 GB` reserved (`14.3%` allocated of 6 GB) |

---

## 4. Training Progression & Convergence Analysis

All 100 epochs were logged to [`logs/training_history.csv`](../logs/training_history.csv) and plotted in [`outputs/training_plots/training_curves.png`](../outputs/training_plots/training_curves.png).

### Key Epoch Checkpoints Observed

| Epoch | Gen Total Loss | Gen GAN (Adv) | Gen L1 (Train) | Disc Loss | Disc Real / Fake | Validation L1 | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `37.7907` | `1.1847` | `0.3661` | `0.7271` | `0.8002 / 0.6541` | `0.3797` | Initial baseline |
| **10** | `30.3270` | `2.3737` | `0.2795` | `0.2230` | `0.2503 / 0.1957` | `0.2772` | Early structural alignment |
| **23** | `29.8953` | `2.3173` | `0.2758` | `0.2144` | `0.2692 / 0.1596` | `1.1649` | Early val variance spike |
| **40** | `28.9982` | `2.1052` | `0.2689` | `0.3973` | `0.4047 / 0.3899` | `0.2556` | Validation stabilizing |
| **60** | `28.5338` | `2.0567` | `0.2648` | `0.2968` | `0.2881 / 0.3055` | `0.2478` | Improving tone realism |
| **73 (Best)** | `26.8123` | `1.9108` | `0.2490` | `0.5017` | `0.5438 / 0.4596` | **`0.2292`** | **Lowest Val L1 (`best_model.pth`)** |
| **92** | `26.7783` | `1.8977` | `0.2488` | `0.4220` | `0.3870 / 0.4571` | `0.2349` | Near-best validation |
| **100** | `26.3959` | `1.6195` | `0.2478` | `0.3587` | `0.3327 / 0.3847` | `0.3116` | Final epoch completed |

### Convergence Observations
- **Training L1 Loss** dropped monotonically from `0.3661` (Epoch 1) down to `0.2461` (Epoch 99) and `0.2478` (Epoch 100).
- **Adversarial Balance**: Discriminator loss stayed balanced in the `0.30–0.55` range during the second half of training (Epoch 100: `0.3587`), avoiding Discriminator collapse.
- **Validation Fluctuations**: With only 5 validation samples and `BatchNorm2d` inside `eval()`/`train()`, validation L1 exhibited high variance between epochs 8 and 36 (peaking at `1.1649` at Epoch 23) before converging cleanly into the `0.23–0.43` band in epochs 60–100.
- **Selected Checkpoint**: `checkpoints/experiments/baseline/best_model.pth` (Epoch 73, Validation L1 = `0.2292`).

---

## 5. Quantitative Test Set Evaluation (`evaluation/evaluate.py`)

Evaluated on the **5 held-out test images** using the selected best checkpoint (`best_model.pth`, Epoch 73), pixel metrics computed in `[0.0, 1.0]`:

| Test Image | PSNR (dB) | SSIM | MAE (`[0, 1]`) | Visual Scene Content |
| :--- | :---: | :---: | :---: | :--- |
| `2.jpg` | `15.00 dB` | `0.1534` | `0.1371` | Dense urban blocks + diagonal avenue |
| `8.jpg` | `15.08 dB` | `0.1404` | `0.1391` | Parkland / forest + T-junction highway + mid-rise buildings |
| `16.jpg` | **`16.63 dB`** | **`0.2646`** | `0.1182` | Shoreline / dark open zone + diagonal street + residential row blocks |
| `18.jpg` | `14.77 dB` | `0.0921` | `0.1455` | Large grey industrial yard / warehouses + perimeter roads |
| `41.jpg` | `16.39 dB` | `0.1865` | **`0.1175`** | Diagonal boulevard + parallel linear apartment complexes |
| **Mean (5 Images)** | **`15.57 dB`** | **`0.1674`** | **`0.1315`** | — |

> **Note on FID:** Fréchet Inception Distance (FID) was **not computed** because $n = 5$ test images is statistically insufficient for covariance estimation (FID typically requires $\ge 2{,}048$ samples).

---

## 6. Visual Evaluation & Qualitative Analysis

Inspection of [`outputs/evaluation/test_comparison.png`](../outputs/evaluation/test_comparison.png) and validation grids in `outputs/experiments/baseline/`:

1. **Road Structure & Spatial Layout (Strong)**:
   - Major diagonal streets, intersections, and avenues (`2.jpg`, `8.jpg`, `16.jpg`, `41.jpg`) are preserved at accurate pixel locations and angles thanks to U-Net skip connections.
2. **Building Placement (Good)**:
   - Linear apartment rows and courtyard blocks in `2.jpg`, `16.jpg`, `41.jpg`, and validation rows 1–2 closely match the footprints drawn in the schematic input maps.
3. **Vegetation & Color Palette (Moderate)**:
   - Urban vegetation and tree canopies adopt realistic dark olive/green hues consistent with the training domain.
   - Red/bright accent roofs and varied urban surfaces are largely averaged toward grey/white highlights due to L1 pixel averaging.
4. **Water Bodies & Sparse Inputs (Weak)**:
   - In `16.jpg` and validation row 3, the schematic map uses uniform pale cream for both open terrain and water bodies. Because the map lacks a distinct water-body color class in those regions, the Generator synthesizes dark textured green forest/foliage instead of smooth water.
5. **Texture & Artifacts (Noticeable Checkerboard Pattern)**:
   - Uniform, low-contrast regions (most prominently the large grey industrial lot in `18.jpg` and open regions in `16.jpg` and validation rows 3–4) exhibit periodic **checkerboard/grid artifacts**. This is a known effect of `ConvTranspose2d(kernel_size=4, stride=2)` upsampling combined with a very small 40-image training set.

---

## 7. Inference & Evaluation Commands

All verification commands below were executed and verified on both CUDA and CPU:

```powershell
# Single-image inference (CUDA default)
.venv\Scripts\python.exe inference\predict.py `
  --input dataset\test\maps\16.jpg `
  --output outputs\generated\single_sample_16_generated.png

# Single-image inference (CPU fallback)
.venv\Scripts\python.exe inference\predict.py `
  --input dataset\test\maps\16.jpg `
  --output outputs\generated\single_sample_16_cpu.png `
  --device cpu

# Batch folder inference
.venv\Scripts\python.exe inference\predict.py `
  --input dataset\test\maps `
  --output outputs\generated\test_batch

# Test set evaluation (PSNR, SSIM, MAE + test_comparison.png)
.venv\Scripts\python.exe evaluation\evaluate.py

# Plot training & validation curves
.venv\Scripts\python.exe evaluation\plot_training_history.py
```

---

## 8. Limitations, Problems & Future Improvements

### Observed Limitations & Problems
1. **Small Dataset Size (40 Train / 5 Val / 5 Test)**: Downsampling 50 full 2940×2940 scenes directly to 256×256 yields only 40 training samples, limiting texture diversity and causing validation L1 variance (`0.23–1.16` early on).
2. **Decoder Checkerboard Artifacts**: Transposed convolutions (`ConvTranspose2d`) introduce subtle grid patterns in flat industrial or open areas (`18.jpg`).
3. **Schematic Ambiguity**: Sparse or white map regions without explicit water/vegetation polygons force the Generator to guess land cover.

### Recommended Future Improvements (Next Experiment / Phase 6+)
1. **Patch Tiling from High-Res Raw Maps**: Crop each 2940×2940 raw pair into non-overlapping `512×512` or `256×256` patches, instantly expanding the dataset from **50 pairs to 1,000+ aligned pairs** without downloading new data.
2. **Eliminate Checkerboard Artifacts**: Replace `ConvTranspose2d` in `UNetDecoderBlock` with `nn.Upsample(scale_factor=2, mode='bilinear') + nn.Conv2d(...)` (resize-convolution).
3. **Perceptual Loss (VGG / LPIPS)**: Add perceptual feature loss alongside L1 to sharpen rooftops and reduce grid noise.
4. **Learning Rate Decay Schedule**: Linearly decay LR from epoch 100 to 200 (as in the original Pix2Pix schedule) once dataset size is expanded.
5. **Phase 6 Interactive UI**: Build the Streamlit frontend (`app/`) for interactive schematic upload and side-by-side AI-generated satellite-style rendering.
