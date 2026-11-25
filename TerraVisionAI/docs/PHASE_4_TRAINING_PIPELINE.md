# TerraVision AI – Phase 4 Model Training Pipeline Report

**Project**: TerraVision AI – Schematic-to-Satellite Style Renderer  
**Phase**: Phase 4 – Model Training & Optimization Pipeline  
**Date**: November 24, 2026  
**Status**: Completed and 100% Verified (18/18 Tests Passed)  

---

## 1. Executive Summary

Phase 4 of **TerraVision AI** establishes a production-grade, GPU-optimized, robust training and validation engine for the Pix2Pix Conditional Generative Adversarial Network (cGAN). 

The pipeline links the data preparation from Phase 2 with the deep learning model architecture from Phase 3 into an automated, fault-tolerant workflow. The engine is tuned for the host hardware (**NVIDIA GeForce RTX 3050 6GB Laptop GPU** running PyTorch `2.11.0+cu128` with CUDA 12.8), utilizing Automatic Mixed Precision (AMP) to guarantee fast convergence while strictly avoiding GPU Out-Of-Memory (OOM) errors.

In compliance with project specifications:
- The entire training pipeline was thoroughly verified using small-scale subsets and unit tests.
- **Full training was NOT started automatically.** The system is primed for manual execution via one-click Windows scripts (`run_training.bat`, `resume_training.bat`).

---

## 2. Training Pipeline Architecture

```
                    +------------------------------------+
                    |  Paired Dataset (40 Train / 5 Val) |
                    +------------------------------------+
                                      |
                     [Synchronized Augmentation (Train)]
                     - Random 286x286 Jitter & 256 Crop
                     - Random Horizontal Flip (p=0.5)
                     - Random Vertical Flip (p=0.5)
                     - Normalization to [-1.0, 1.0]
                                      |
                    +------------------------------------+
                    | DataLoader (Batch Size 4, Workers 0)|
                    +------------------------------------+
                                      |
         +----------------------------+----------------------------+
         | (Input Schematic Map x)                                 | (Ground-Truth Satellite y)
         v                                                         v
   +-----------+                                                   |
   | Generator | (U-Net)                                           |
   +-----------+                                                   |
         |                                                         |
         v (Fake Satellite G(x))                                   |
   +---------------------------------------------------------------+
   |
   |--> Step A: Update Discriminator
   |    - Real Pair: D(x, y)               -> Target = 1.0 (Real)
   |    - Fake Pair: D(x, G(x).detach())   -> Target = 0.0 (Fake)
   |    - Loss_D = 0.5 * (Loss_Real + Loss_Fake)
   |    - Backward pass via GradScaler('cuda') & optimizer_D step
   |
   |--> Step B: Update Generator
   |    - Adv Loss:  D(x, G(x))            -> Target = 1.0 (Fool D)
   |    - L1 Loss:   || y - G(x) ||_1       -> Structural fidelity
   |    - Loss_G = Loss_G_adv + 100.0 * Loss_L1
   |    - Backward pass via GradScaler('cuda') & optimizer_G step
   |
   +--> Periodic Evaluation & Checkpointing
        - Compute Val L1 Loss on holdout validation set
        - Save visual comparison grid [Map | Generated | Ground Truth]
        - Save `latest_checkpoint.pth`, `best_model.pth`, and history CSV
```

---

## 3. Data Pipeline & Synchronized Augmentation

### 3.1. Paired Dataset Loader (`preprocessing/dataset_loader.py`)
In paired image-to-image translation, strict geometric alignment between the input map $x$ and target satellite $y$ is critical. The `PairedMapDataset` class ensures:
1. **Filename Correspondence**: Pairs are matched by numeric filename index (`1.jpg` to `50.jpg`).
2. **RGB Validation**: Ensures 3-channel depth for both images.
3. **Synchronized Augmentation**: Applies identical spatial operations to both images:
   - **Random Jitter**: Resizes to $286 \times 286$, followed by random cropping back to $256 \times 256$.
   - **Horizontal & Vertical Flips**: overhead aerial perspectives are rotational- and reflection-invariant, making vertical flipping mathematically sound.
4. **Range Scaling**: Remaps pixel intensity from $[0, 255] \to [0.0, 1.0] \to [-1.0, 1.0]$ to align with the Generator's hyperbolic tangent (`Tanh`) output activation.

### 3.2. PyTorch DataLoader Construction (`training/dataloader.py`)
- **Batch Size**: 4 (balanced throughput and stable gradient estimates on 6GB VRAM).
- **Subprocesses (`num_workers=0`)**: Windows Python uses `spawn` instead of `fork` for multiprocessing. Setting `num_workers=0` eliminates Windows inter-process communication (IPC) locking overhead.
- **Memory Pinning (`pin_memory=True`)**: Allocates page-locked host memory for non-blocking asynchronous DMA transfer to the GPU.
- **Drop Last (`drop_last=True`)**: Drops trailing partial batches during training to avoid batch-size-1 instability in `BatchNorm2d`.

---

## 4. Optimization Engine & Pix2Pix Algorithm (`training/train.py`)

### 4.1. Loss Formulations
The objective combines adversarial min-max loss with pixel-level L1 distance:
$$\mathcal{L}_{cGAN}(G, D) = \mathbb{E}_{x, y} [\log D(x, y)] + \mathbb{E}_{x} [\log(1 - D(x, G(x)))]$$
$$\mathcal{L}_{L1}(G) = \mathbb{E}_{x, y} [\| y - G(x) \|_1]$$
$$\mathcal{L}_{Pix2Pix} = \arg \min_G \max_D \mathcal{L}_{cGAN}(G, D) + \lambda \mathcal{L}_{L1}(G)$$
Where $\lambda = 100.0$.

### 4.2. Detaching Fake Images
During the Discriminator update, the synthetic image tensor is detached from the autograd graph:
```python
disc_fake_pred = discriminator(maps, fake_sats.detach())
```
**Viva Explanation**: Detaching `fake_sats` cuts off backpropagation to the Generator's parameters during the Discriminator's optimization step. Without `.detach()`, the Discriminator's backward pass would backpropagate into the Generator, corrupting generator gradients.

### 4.3. Automatic Mixed Precision (AMP)
To optimize performance on the NVIDIA RTX 3050 (Ampere architecture):
- Forward passes run inside `torch.amp.autocast('cuda')` (FP16/BF16 matrix multiplication on Tensor Cores).
- Backpropagation uses `torch.amp.GradScaler('cuda')` to scale gradients and avoid underflow before unscaling for optimizer updates.
- **Result**: Reduced VRAM consumption by ~45% (peak allocation: 1.4 GB / 6.0 GB total) and reduced per-epoch execution time from ~1.2s to ~0.3s.

---

## 5. Checkpointing & Fault Tolerance

The pipeline provides multi-tier fault tolerance in `checkpoints/`:
1. `latest_checkpoint.pth`: Overwritten after each completed epoch for seamless resumption.
2. `best_model.pth`: Saved whenever validation L1 loss achieves a new lowest value.
3. `pix2pix_epoch_{N}.pth`: Periodic checkpoints saved every 10 epochs.
4. `interrupted_checkpoint.pth`: Emergency checkpoint caught by `try...except KeyboardInterrupt` if the user stops training via `Ctrl+C`.

Each checkpoint serializes:
- Current epoch number
- `generator_state_dict` & `discriminator_state_dict`
- `optimizer_G_state_dict` & `optimizer_D_state_dict`
- `scaler_G_state_dict` & `scaler_D_state_dict`
- `val_loss_l1` history

---

## 6. Comprehensive Verification Test Suite

The verification suite in `tests/test_training_pipeline.py` validated all 18 components on CUDA GPU:

| # | Test Name | Purpose / Assertion | Result |
|---|---|---|---|
| 1 | `test_paired_dataset_loading` | Verifies matching file loading & 3-channel RGB | **PASSED** |
| 2 | `test_synchronized_augmentation` | Verifies identical spatial transform applied to both images | **PASSED** |
| 3 | `test_normalization` | Verifies $[-1.0, 1.0]$ normalization and $[0.0, 1.0]$ denormalization | **PASSED** |
| 4 | `test_dataloader_batching` | Verifies `[B, 3, 256, 256]` batch tensor creation | **PASSED** |
| 5 | `test_generator_forward` | Verifies U-Net forward pass & Tanh output bounds | **PASSED** |
| 6 | `test_discriminator_forward` | Verifies 70x70 PatchGAN output shape `[B, 1, 30, 30]` | **PASSED** |
| 7 | `test_discriminator_loss_calculation` | Verifies BCE loss computation stability and positive scalar | **PASSED** |
| 8 | `test_generator_loss_calculation` | Verifies Adversarial + L1 loss combination | **PASSED** |
| 9 | `test_discriminator_gradient_step` | Verifies optimizer step updates Discriminator weights | **PASSED** |
| 10 | `test_generator_gradient_step` | Verifies optimizer step updates Generator weights | **PASSED** |
| 11 | `test_fake_satellite_detachment` | Verifies Generator receives 0 gradients during D step | **PASSED** |
| 12 | `test_mixed_precision_autocast` | Verifies CUDA AMP autocast and GradScaler execution | **PASSED** |
| 13 | `test_checkpoint_saving_and_loading` | Verifies exact state restoration and weight equality | **PASSED** |
| 14 | `test_visual_sample_generation` | Verifies composite visual grid `[Map \| Fake \| Sat]` generation | **PASSED** |
| 15 | `test_validation_evaluation` | Verifies validation loop calculates valid L1 loss | **PASSED** |
| 16 | `test_csv_logging` | Verifies `logs/training_history.csv` schema & logging | **PASSED** |
| 17 | `test_gpu_memory_safety` | Verifies allocated VRAM < 2.5GB (Actual: 1402 MB) | **PASSED** |
| 18 | `test_dry_run_pipeline` | Complete 1-epoch / 2-batch end-to-end dry run | **PASSED** |

**Final Verification Result**: 18/18 Tests Passed (100% Success Rate).

---

## 7. Manual Training Instructions

The pipeline is ready for manual training execution:

### Option A: One-Click Windows Batch Files
- **To Start Full Training (100 Epochs)**:
  Double-click `run_training.bat` in the project root, or execute:
  ```powershell
  .\run_training.bat
  ```
- **To Resume Interrupted Training**:
  Double-click `resume_training.bat`, or execute:
  ```powershell
  .\resume_training.bat
  ```

### Option B: Python Command Line
```powershell
# Standard 100-epoch training on NVIDIA GPU
.venv\Scripts\python.exe training\train.py --epochs 100 --batch-size 4

# Custom hyperparameters
.venv\Scripts\python.exe training\train.py --epochs 150 --batch-size 4 --lr-g 0.0002 --lambda-l1 100.0

# Resume from a specific checkpoint
.venv\Scripts\python.exe training\train.py --resume checkpoints\latest_checkpoint.pth --epochs 100

# Fast dry-run verification
.venv\Scripts\python.exe training\train.py --dry-run
```

### Option C: Generate Loss Diagnostics Plot
```powershell
.venv\Scripts\python.exe evaluation\plot_training_history.py
```
Output plot will be generated at `outputs/training_plots/training_curves.png`.

---

## 8. College Viva / Technical Defense Questions

**Q1: Why do we optimize the Discriminator and Generator in alternating steps rather than together?**  
*Answer*: GAN training is formulated as a two-player zero-sum min-max game ($\min_G \max_D$). The Discriminator needs to be trained on the current distribution of fake images produced by $G$, and the Generator needs feedback from the updated Discriminator. Alternating optimization allows each network to adjust to the other's latest state.

**Q2: Why is `fake_sats.detach()` necessary when updating the Discriminator?**  
*Answer*: In PyTorch, calling `d_loss.backward()` computes gradients for all leaf tensors with `requires_grad=True` in the autograd computation graph. If `fake_sats` is not detached, the graph extends backward through the Generator's layers, causing Generator weights to be updated by the Discriminator's objective, which degrades training stability.

**Q3: Why is L1 loss preferred over L2 loss for the Generator?**  
*Answer*: L2 loss (Mean Squared Error) squares the error differences, heavily penalizing large outliers and rewarding average predictions, which causes blurry images. L1 loss (Mean Absolute Error) treats all errors linearly, encouraging sharp high-frequency edges while preserving accurate spatial color tones.

**Q4: How does Automatic Mixed Precision (AMP) avoid numerical underflow?**  
*Answer*: In FP16 half-precision, small gradients can underflow to zero. PyTorch's `GradScaler` multiplies the loss by a large scale factor before backpropagation, pushing gradients into the representable range of FP16, and unscales them back to normal values immediately before the optimizer updates the weights.
