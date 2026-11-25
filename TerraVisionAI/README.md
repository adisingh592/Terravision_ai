# TerraVision AI – Schematic-to-Satellite Style Renderer

**An image-to-image translation system using a Pix2Pix Conditional GAN (U-Net Generator + 70×70 PatchGAN Discriminator) to convert schematic land-use and street maps into realistic AI-generated satellite-style imagery.**

> **Project Status:** **Phase 5 Complete & Verified** — Baseline 100-epoch GPU training (`00:04:22` on RTX 3050 6GB), live terminal monitoring, standalone inference (`inference/predict.py`), quantitative evaluation (`evaluation/evaluate.py`), and training curve visualization are completed and verified. **Phase 6 (Streamlit Web App)** is the next phase.

---

## Project Roadmap & Phase Status

| Phase | Milestone | Status | Key Deliverables & Verification |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Environment & GPU Setup | ✅ Completed | Python 3.13 `.venv`, PyTorch `2.11.0+cu128` (CUDA 12.8 on RTX 3050 6GB), diagnostics |
| **Phase 2** | Dataset Research & Preparation | ✅ Completed | 50 aligned pairs (`Pix2PixHD_YandexMaps`), 80/10/10 split (`40/5/5`), 0 corrupted images |
| **Phase 3** | Pix2Pix Model Architecture | ✅ Completed | U-Net Generator (54.4M params), PatchGAN Discriminator (2.8M params), 8/8 CPU & GPU tests |
| **Phase 4** | Training & Optimization Pipeline | ✅ Completed | AMP training loop, synchronized augmentation, checkpointing, CSV logs, 18/18 pipeline tests |
| **Phase 5** | Baseline Training, Inference & Evaluation | ✅ Completed | 100-epoch baseline (Best Val L1: `0.2292` @ Epoch 73), Test PSNR `15.57 dB` / SSIM `0.1674` / MAE `0.1315` |
| **Phase 6** | Interactive Web Application | ⏳ Planned | Streamlit schematic-to-satellite web UI (`app/`) |

---

## 1. Overview & Visual Pipeline

**TerraVision AI** learns a conditional mapping $G: x \to y$ from abstract cartographic/land-use maps ($x$) to synthetic satellite-style imagery ($y$) while preserving road geometry, intersections, vegetation, and urban footprints.

```
[Schematic Map (3×256×256)]
         │
         ├──► [U-Net Generator G] ──► [AI-Generated Satellite-Style (3×256×256)]
         │                                       │
         └───────────────► Concat ◄──────────────┤  (or Real Satellite y)
                              │
                              ▼
                  [70×70 PatchGAN D] ──► [30×30 Realism Patch Map]
```

### Dataset Preview (`Pix2PixHD_YandexMaps`)

![Dataset Preview Contact Sheet](outputs/dataset_preview/dataset_contact_sheet.png)

---

## 2. Baseline Results Summary (Phase 5)

### Training & Convergence (`outputs/training_plots/training_curves.png`)

![Training Curves](outputs/training_plots/training_curves.png)

- **Best Validation Checkpoint:** `checkpoints/experiments/baseline/best_model.pth` (**Epoch 73**, `Val_L1 = 0.2292`)
- **Total Baseline Training Duration (100 Epochs):** `00:04:22` on NVIDIA GeForce RTX 3050 6GB Laptop GPU (`0.86 GB` alloc / `1.21 GB` reserved VRAM)

### Held-Out Test Set Metrics (`n = 5` pairs)

| Metric | Mean Score | Per-Image Range |
| :--- | :---: | :--- |
| **PSNR** ↑ | **`15.57 dB`** | `14.77 – 16.63 dB` |
| **SSIM** ↑ | **`0.1674`** | `0.0921 – 0.2646` |
| **MAE** ↓ (`[0, 1]`) | **`0.1315`** | `0.1175 – 0.1455` |

![Test Set Visual Comparison](outputs/evaluation/test_comparison.png)

---

## 3. Tech Stack

- **Language:** Python 3.13+
- **Deep Learning:** PyTorch (`2.11.0+cu128`), TorchVision (`0.26.0+cu128`), Automatic Mixed Precision (`torch.amp`)
- **Architecture:** Pix2Pix Conditional GAN (U-Net 256 Generator + 70×70 PatchGAN Discriminator)
- **Image Processing & Metrics:** OpenCV, Pillow (PIL), NumPy, Matplotlib, Scikit-Image (`PSNR`, `SSIM`)
- **Terminal Monitoring:** `tqdm` + live CUDA/NVML (`nvidia-smi`) memory & utilization telemetry
- **Hardware Acceleration:** NVIDIA CUDA (NVIDIA GeForce RTX 3050 6GB Laptop GPU) with automatic CPU fallback
- **Web Frontend (Phase 6):** Streamlit

---

## 4. Repository Structure

```text
.
├── .vscode/                         # VS Code interpreter & extension settings
├── checkpoints/
│   └── experiments/baseline/        # Baseline checkpoints & experiment configs (weights ignored)
├── dataset/
│   ├── raw/                         # Raw 2940×2940 map & satellite pairs (ignored)
│   ├── processed/                   # 512×256 [Map | Satellite] composites (ignored)
│   ├── train/                       # 40 training pairs at 256×256 (ignored)
│   ├── validation/                  # 5 validation pairs at 256×256 (ignored)
│   ├── test/                        # 5 test pairs at 256×256 (ignored)
│   ├── dataset_info.json            # Dataset metadata & statistics
│   └── dataset_split_manifest.json  # Reproducible split manifest (seed=42)
├── docs/                            # Phase reports & audits
│   ├── PHASE_1_REPORT.md
│   ├── PHASE_2_DATASET_REPORT.md
│   ├── PHASE_3_MODEL_ARCHITECTURE.md
│   ├── PHASE_4_TRAINING_PIPELINE.md
│   ├── PHASE_5_PRE_TRAINING_AUDIT.md
│   └── PHASE_5_REPORT.md
├── evaluation/
│   ├── evaluate.py                  # Quantitative PSNR/SSIM/MAE & visual test evaluator
│   └── plot_training_history.py     # Training & validation curve plotter
├── inference/
│   └── predict.py                   # Single-image & folder batch Generator inference
├── logs/                            # Training CSV logs (ignored by git)
├── models/
│   ├── config.py                    # Centralized architecture & device config
│   ├── generator.py                 # U-Net 256 Generator (54,414,019 params)
│   ├── discriminator.py             # 70×70 PatchGAN Discriminator (2,768,705 params)
│   ├── losses.py                    # BCEWithLogits adversarial + L1 reconstruction loss
│   └── optimizers.py                # Adam optimizers (lr=0.0002, betas=(0.5, 0.999))
├── outputs/
│   ├── dataset_preview/             # Contact sheet & paired sample previews
│   ├── model_verification/          # Forward-pass pipeline verification image
│   ├── evaluation/                  # Test comparison grid & JSON metrics
│   ├── training_plots/              # Diagnostic training loss curves
│   ├── experiments/                 # Per-epoch validation sample comparisons (ignored)
│   └── generated/                   # Inference outputs (ignored)
├── preprocessing/
│   ├── download_dataset.py          # Automated dataset downloader with retry logic
│   ├── prepare_and_split.py         # 80/10/10 split & 256×256 resizing pipeline
│   ├── analyze_dataset.py           # Resolution, format & corruption diagnostics
│   ├── verify_pairs.py              # Pair alignment & parity checker
│   ├── create_visualizations.py     # Preview & contact sheet generator
│   └── dataset_loader.py            # PairedMapDataset with synchronized augmentation
├── tests/
│   ├── pre_training_audit.py        # 8-point pre-training audit & report generator
│   ├── model_summary.py             # Layer-by-layer summary & parameter counts
│   ├── test_models.py               # Model unit tests across CPU & CUDA (8/8)
│   ├── test_forward_pass.py         # End-to-end forward pass & visual test
│   └── test_training_pipeline.py    # Training pipeline verification suite (18/18)
├── training/
│   ├── monitor.py                   # Live terminal tqdm bars & CUDA GPU telemetry
│   ├── dataloader.py                # Windows-safe DataLoader (num_workers=0, pin_memory)
│   ├── train_config.py              # Training hyperparameters & experiment path helpers
│   └── train.py                     # Complete Pix2Pix training loop & checkpointing
├── TerraVisionAI/                   # Mirrored project directory structure
├── check_environment.py             # Python/OpenCV/GPU environment check
├── test_gpu.py                      # CUDA tensor creation & speed benchmark
├── test_image_libraries.py          # Pillow, OpenCV, Matplotlib & skimage smoke test
├── requirements.txt                 # Core Python package dependencies
├── run_training.bat                 # One-click Windows launcher for 100-epoch training
├── resume_training.bat              # One-click Windows launcher to resume training
└── README.md
```

---

## 5. Installation & Environment Setup (Windows)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/adisingh592/Terravision_ai.git
   cd Terravision_ai
   ```

2. **Create and activate the virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install PyTorch with CUDA support first, then remaining dependencies:**
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

4. **Verify GPU & environment:**
   ```powershell
   python check_environment.py
   python test_gpu.py
   python test_image_libraries.py
   ```

---

## 6. Usage Guide (Audit, Training, Inference & Evaluation)

### Dataset Setup (After Cloning)
```powershell
python preprocessing/download_dataset.py
python preprocessing/prepare_and_split.py
python preprocessing/analyze_dataset.py
python preprocessing/verify_pairs.py
```

### Pre-Training Audit & Pipeline Tests
```powershell
python tests/pre_training_audit.py     # Generates docs/PHASE_5_PRE_TRAINING_AUDIT.md
python tests/test_models.py            # 8/8 unit tests across CPU & CUDA
python tests/test_training_pipeline.py # 18/18 end-to-end training pipeline tests
```

### Training & Curve Plotting
```powershell
# Start 100-epoch baseline training (or double-click run_training.bat)
python training/train.py --experiment baseline --epochs 100 --batch-size 4

# Resume interrupted training (or double-click resume_training.bat)
python training/train.py --resume checkpoints/experiments/baseline/latest_checkpoint.pth --epochs 100

# Plot training & validation loss curves
python evaluation/plot_training_history.py
```

### Inference (Generator Only, CUDA / CPU)
```powershell
# Single schematic map image
python inference/predict.py --input dataset/test/maps/16.jpg --output outputs/generated/sample_16.png

# Folder batch inference
python inference/predict.py --input dataset/test/maps --output outputs/generated/test_batch

# Explicit CPU fallback
python inference/predict.py --input dataset/test/maps/16.jpg --output outputs/generated/sample_16_cpu.png --device cpu
```

### Held-Out Test Set Evaluation
```powershell
python evaluation/evaluate.py --checkpoint checkpoints/experiments/baseline/best_model.pth
```

---

## 7. Documentation

- [Phase 1 Report — Environment & GPU Setup](docs/PHASE_1_REPORT.md)
- [Phase 2 Report — Dataset Research, Analysis & Preparation](docs/PHASE_2_DATASET_REPORT.md)
- [Phase 3 Report — Pix2Pix Model Architecture](docs/PHASE_3_MODEL_ARCHITECTURE.md)
- [Phase 4 Report — Model Training & Optimization Pipeline](docs/PHASE_4_TRAINING_PIPELINE.md)
- [Phase 5 Pre-Training Audit](docs/PHASE_5_PRE_TRAINING_AUDIT.md)
- [Phase 5 Report — Training, Inference & Quantitative/Visual Evaluation](docs/PHASE_5_REPORT.md)
