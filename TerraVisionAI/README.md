# TerraVision AI – Schematic-to-Satellite Style Renderer

**An image-to-image translation system using a Pix2Pix Conditional GAN (U-Net Generator + 70×70 PatchGAN Discriminator) to convert schematic land-use and street maps into realistic satellite-style imagery.**

> **Project Status:** **Phase 4 Complete & Verified** — Environment setup, paired dataset pipeline, Pix2Pix architecture, and GPU-accelerated AMP training pipeline are implemented and passing all automated checks (8/8 model tests, 18/18 training pipeline tests). Full training is ready for manual launch via [`run_training.bat`](run_training.bat).

---

## Project Roadmap & Phase Status

| Phase | Milestone | Status | Key Deliverables & Verification |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Environment & GPU Setup | ✅ Completed | Python 3.13 `.venv`, PyTorch `2.11.0+cu128` (CUDA 12.8 on RTX 3050 6GB), VS Code & diagnostics |
| **Phase 2** | Dataset Research & Preparation | ✅ Completed | 50 aligned pairs (`Pix2PixHD_YandexMaps`), 80/10/10 split (`40/5/5`), 0 corrupted images |
| **Phase 3** | Pix2Pix Model Architecture | ✅ Completed | U-Net Generator (54.4M params), PatchGAN Discriminator (2.8M params), 8/8 CPU & GPU tests |
| **Phase 4** | Training & Optimization Pipeline | ✅ Completed | AMP training loop, synchronized augmentation, checkpointing, CSV logs, plotter, 18/18 tests |
| **Phase 5** | Inference & Quantitative Evaluation | ⏳ Planned | Single/batch generation (`inference/`), PSNR / SSIM / FID metrics (`evaluation/`) |
| **Phase 6** | Interactive Web Application | ⏳ Planned | Streamlit schematic-to-satellite web UI (`app/`) |

---

## 1. Overview & Visual Pipeline

**TerraVision AI** learns a conditional mapping $G: x \to y$ from abstract cartographic/land-use maps ($x$) to synthetic satellite orthophotography ($y$) while preserving road geometry, intersections, water bodies, vegetation, and urban footprints.

```
[Schematic Map (3×256×256)]
         │
         ├──► [U-Net Generator G] ──► [Generated Satellite (3×256×256)]
         │                                       │
         └───────────────► Concat ◄──────────────┤  (or Real Satellite y)
                              │
                              ▼
                  [70×70 PatchGAN D] ──► [30×30 Realism Patch Map]
```

### Dataset Preview (`Pix2PixHD_YandexMaps`)

![Dataset Preview Contact Sheet](outputs/dataset_preview/dataset_contact_sheet.png)

---

## 2. Tech Stack

- **Language:** Python 3.13+
- **Deep Learning:** PyTorch (`2.11.0+cu128`), TorchVision (`0.26.0+cu128`), Automatic Mixed Precision (`torch.amp`)
- **Architecture:** Pix2Pix Conditional GAN (U-Net 256 Generator + 70×70 PatchGAN Discriminator)
- **Image Processing & Visualization:** OpenCV, Pillow (PIL), NumPy, Matplotlib, Scikit-Image
- **Hardware Acceleration:** NVIDIA CUDA (tested on NVIDIA GeForce RTX 3050 6GB Laptop GPU) with automatic CPU fallback
- **Web Frontend (Phase 6):** Streamlit

---

## 3. Repository Structure

```text
.
├── .vscode/                         # VS Code interpreter & extension settings
├── checkpoints/                     # Saved model weights (.pth ignored by git)
├── dataset/
│   ├── raw/                         # Raw 2940×2940 map & satellite pairs (ignored)
│   ├── processed/                   # 512×256 [Map | Satellite] composites (ignored)
│   ├── train/                       # 40 training pairs at 256×256 (ignored)
│   ├── validation/                  # 5 validation pairs at 256×256 (ignored)
│   ├── test/                        # 5 test pairs at 256×256 (ignored)
│   ├── dataset_info.json            # Dataset metadata & statistics
│   └── dataset_split_manifest.json  # Reproducible split manifest (seed=42)
├── docs/                            # Phase reports & viva Q&A
│   ├── PHASE_1_REPORT.md
│   ├── PHASE_2_DATASET_REPORT.md
│   ├── PHASE_3_MODEL_ARCHITECTURE.md
│   └── PHASE_4_TRAINING_PIPELINE.md
├── evaluation/
│   └── plot_training_history.py     # 4-panel training & validation loss plotter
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
│   ├── training_samples/            # Epoch visual comparison grids (ignored)
│   └── training_plots/              # Generated loss charts (ignored)
├── preprocessing/
│   ├── download_dataset.py          # Automated dataset downloader with retry logic
│   ├── prepare_and_split.py         # 80/10/10 split & 256×256 resizing pipeline
│   ├── analyze_dataset.py           # Resolution, format & corruption diagnostics
│   ├── verify_pairs.py              # Pair alignment & parity checker
│   ├── create_visualizations.py     # Preview & contact sheet generator
│   └── dataset_loader.py            # PairedMapDataset with synchronized augmentation
├── tests/
│   ├── model_summary.py             # Layer-by-layer summary & parameter counts
│   ├── test_models.py               # Model unit tests across CPU & CUDA (8/8)
│   ├── test_forward_pass.py         # End-to-end forward pass & visual test
│   └── test_training_pipeline.py    # Full Phase 4 pipeline verification suite (18/18)
├── training/
│   ├── dataloader.py                # Windows-safe DataLoader (num_workers=0, pin_memory)
│   ├── train_config.py              # Training hyperparameters, AMP & directory setup
│   └── train.py                     # Complete Pix2Pix training loop & checkpointing
├── TerraVisionAI/                   # Mirrored project directory structure
├── check_environment.py             # Phase 1 Python/OpenCV/GPU environment check
├── test_gpu.py                      # CUDA tensor creation & speed benchmark
├── test_image_libraries.py          # Pillow, OpenCV, Matplotlib & skimage smoke test
├── requirements.txt                 # Core Python package dependencies
├── run_training.bat                 # One-click Windows launcher for 100-epoch training
├── resume_training.bat              # One-click Windows launcher to resume training
└── README.md
```

---

## 4. Installation & Environment Setup (Windows)

### Prerequisites
- Windows 10/11 with an NVIDIA GPU (CUDA-capable) and updated NVIDIA drivers
- Python 3.10+ (tested on Python 3.13)
- Git

### Setup Steps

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
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or use `.venv\Scripts\activate.bat` in Command Prompt.)*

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

## 5. Dataset Acquisition & Preparation (Phase 2)

Large dataset images are excluded from Git via [`.gitignore`](.gitignore). After cloning, download and prepare the dataset (`Pix2PixHD_YandexMaps`, MIT License — 50 raw $2940 \times 2940$ aligned pairs $\to$ 40 train / 5 validation / 5 test pairs at $256 \times 256$):

```powershell
# 1. Download raw aligned map-satellite pairs
python preprocessing/download_dataset.py

# 2. Resize to 256x256 and create reproducible 80/10/10 splits (seed=42)
python preprocessing/prepare_and_split.py

# 3. Verify integrity, pair parity, and regenerate previews
python preprocessing/analyze_dataset.py
python preprocessing/verify_pairs.py
python preprocessing/create_visualizations.py
```

---

## 6. Model Architecture & Verification (Phase 3)

| Component | Architecture | Parameters | Key Details |
| :--- | :--- | :--- | :--- |
| **Generator** | `UNetGenerator` (U-Net 256) | 54,414,019 | 8 encoder blocks, bottleneck, 7 decoder blocks with skip connections, `Tanh` output |
| **Discriminator** | `PatchGANDiscriminator` (70×70) | 2,768,705 | Conditional input `[Map, Satellite]` (`6×256×256`) $\to$ `1×30×30` patch logits |
| **Losses** | `Pix2PixLosses` | — | $\mathcal{L}_G = \mathcal{L}_{\text{BCEWithLogits}} + 100.0 \cdot \mathcal{L}_{L1}$ |
| **Optimizers** | Dual Adam | — | `lr = 0.0002`, `betas = (0.5, 0.999)` |

Run the Phase 3 verification checks:
```powershell
python tests/test_models.py        # 8/8 unit tests across CPU & CUDA
python tests/model_summary.py      # Print layer-by-layer architecture summary
python tests/test_forward_pass.py  # End-to-end forward pass & visual test
```

![Forward Pass Verification](outputs/model_verification/forward_pass_test.png)

---

## 7. Training Pipeline & Usage (Phase 4)

The training engine in [`training/train.py`](training/train.py) includes:
- **Synchronized Spatial Augmentation:** Identical jitter crop ($286 \to 256$) and horizontal/vertical flips applied simultaneously to map and satellite pairs.
- **Automatic Mixed Precision (AMP):** `torch.amp.autocast('cuda')` and `GradScaler('cuda')` keep peak GPU usage around ~1.4 GB on a 6 GB RTX 3050.
- **Gradient Isolation:** `fake_sats.detach()` isolates Generator weights during Discriminator updates.
- **Multi-Tier Checkpointing:** Saves `latest_checkpoint.pth`, `best_model.pth` (lowest validation L1), periodic `pix2pix_epoch_{N}.pth` every 10 epochs, and `interrupted_checkpoint.pth` on `Ctrl+C`.
- **Progress Tracking:** Logs metrics per epoch to `logs/training_history.csv` and renders validation comparison grids `[Map | Generated | Ground Truth]` in `outputs/training_samples/`.

### Verify the Training Pipeline (Small-Scale Test Suite)
```powershell
python tests/test_training_pipeline.py
```
*Runs 18 automated checks including DataLoader batching, forward/backward steps, gradient detachment, AMP stability, checkpoint save/load, validation loop, VRAM safety, and a 1-epoch/2-batch dry run.*

### Launch or Resume Full Training
- **Windows One-Click Launchers:**
  - Double-click [`run_training.bat`](run_training.bat) to start 100-epoch training (`batch_size=4`, AMP enabled) and automatically generate loss plots on completion.
  - Double-click [`resume_training.bat`](resume_training.bat) to resume from `checkpoints/latest_checkpoint.pth` (or `interrupted_checkpoint.pth`).
- **Command Line:**
  ```powershell
  # Start 100-epoch GPU training
  .venv\Scripts\python.exe training\train.py --epochs 100 --batch-size 4

  # Fast 1-epoch / 2-batch pipeline dry run
  .venv\Scripts\python.exe training\train.py --dry-run

  # Resume from a checkpoint
  .venv\Scripts\python.exe training\train.py --resume checkpoints\latest_checkpoint.pth --epochs 100

  # Generate 4-panel training & validation curves (outputs/training_plots/training_curves.png)
  .venv\Scripts\python.exe evaluation\plot_training_history.py
  ```

---

## 8. Documentation

Detailed technical reports and viva defense notes for each completed phase are available in [`docs/`](docs/):
- [Phase 1 Report — Environment & GPU Setup](docs/PHASE_1_REPORT.md)
- [Phase 2 Report — Dataset Research, Analysis & Preparation](docs/PHASE_2_DATASET_REPORT.md)
- [Phase 3 Report — Pix2Pix Model Architecture](docs/PHASE_3_MODEL_ARCHITECTURE.md)
- [Phase 4 Report — Model Training & Optimization Pipeline](docs/PHASE_4_TRAINING_PIPELINE.md)
