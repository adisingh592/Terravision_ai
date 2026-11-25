# TerraVision AI – Schematic-to-Satellite Style Renderer

> **Current Status: Phase 4 – Model Training & Optimization Pipeline Implemented**  
> *(Phase 1 Environment Setup, Phase 2 Dataset Pipeline, Phase 3 Pix2Pix Architecture, and Phase 4 Training Pipeline are completed and 100% verified. Full training is prepared for manual launch via `run_training.bat`.)*

---

## 1. Project Overview

**TerraVision AI** is an image-to-image translation system designed to convert schematic land-use maps and architectural/urban layouts into realistic, satellite-style visualizations using Generative AI (GANs).

---

## 2. Project Goal

The goal of TerraVision AI is to automate the translation between abstract cadastral/schematic land-use plans and synthetic satellite imagery using conditional Generative Adversarial Networks (Pix2Pix) featuring a U-Net generator and a PatchGAN discriminator.

- **Phase 1 (Completed)**: Configured Python 3.13 virtual environment with CUDA 12.8 GPU acceleration (NVIDIA RTX 3050 6GB) and verified core computer vision/PyTorch packages.
- **Phase 2 (Completed)**: Researched geospatial datasets, acquired pixel-aligned paired schematic-to-satellite imagery, created diagnostic/verification tooling, generated previews, and established reproducible train/val/test splits.
- **Phase 3 (Completed)**: Implemented complete Pix2Pix conditional GAN architecture in PyTorch (U-Net Generator with skip connections, 70x70 PatchGAN Discriminator, Adversarial + L1 Loss, Adam optimizers), verified across CPU and CUDA GPU.
- **Phase 4 (Completed)**: Implemented and verified the full GPU-accelerated Pix2Pix training pipeline with Automatic Mixed Precision (AMP), multi-tier checkpointing, validation metrics, synchronized augmentation, history plotting, and manual batch execution scripts.

---

## 3. Technologies Used

- **Programming Language**: Python 3.13+
- **Deep Learning Framework**: PyTorch (with CUDA GPU acceleration & AMP)
- **Generative AI Architecture**: Pix2Pix Conditional GAN (U-Net Generator + PatchGAN Discriminator)
- **Computer Vision & Image Processing**: OpenCV, Pillow (PIL), NumPy, Matplotlib, Scikit-Image
- **Utilities & Tracking**: tqdm, CSV logging
- **Interactive Web UI (Future Phase)**: Streamlit
- **Hardware Acceleration**: NVIDIA CUDA Toolkit / cu128 runtime (GeForce RTX 3050 Laptop GPU)

---

## 4. Project Folder Structure

```
TerraVisionAI/
├── dataset/                     # Dataset storage
│   ├── raw/
│   │   └── pix2pix_maps/        # Raw high-resolution paired images (2940x2940)
│   │       ├── maps/            # Input schematic maps
│   │       └── satellites/      # Target satellite imagery
│   ├── processed/               # Standard 512x256 composite pairs [Map | Satellite]
│   ├── train/                   # 80% Training split (256x256 pairs)
│   ├── validation/              # 10% Validation split (256x256 pairs)
│   ├── test/                    # 10% Testing split (256x256 pairs)
│   ├── dataset_info.json        # Machine-readable dataset metadata
│   └── dataset_split_manifest.json # Split filenames and manifest
├── models/                      # Pix2Pix model architecture modules
│   ├── config.py                # Centralized hyperparameters & device selection
│   ├── generator.py             # U-Net Generator with skip connections (54.4M params)
│   ├── discriminator.py         # 70x70 PatchGAN Discriminator (2.8M params)
│   ├── losses.py                # Adversarial BCE loss + Weighted L1 reconstruction loss
│   └── optimizers.py            # Adam optimizers for Generator and Discriminator
├── tests/                       # Model & pipeline verification suites
│   ├── test_models.py           # Unit tests across CPU and CUDA GPU (8/8 passing)
│   ├── model_summary.py         # Model architecture & parameter counter
│   ├── test_forward_pass.py     # End-to-end forward pass pipeline test
│   └── test_training_pipeline.py# Phase 4 verification suite (18/18 passing)
├── training/                    # Training pipeline modules
│   ├── dataloader.py            # PyTorch DataLoader with Windows-safe settings
│   ├── train_config.py          # Training hyperparameters & directory paths
│   └── train.py                 # Complete Pix2Pix training loop with AMP & checkpointing
├── preprocessing/               # Analysis, verification, download, and preparation scripts
│   ├── dataset_loader.py        # PairedMapDataset with synchronized data augmentation
│   ├── download_dataset.py      # Automated dataset downloader with retry logic
│   ├── analyze_dataset.py       # Diagnostic script (file counts, dimensions, corruption checks)
│   ├── verify_pairs.py          # Pair parity and dimension alignment checker
│   ├── create_visualizations.py # Pair comparison and contact sheet generator
│   └── prepare_and_split.py     # 80/10/10 split and 256x256 resizing pipeline
├── evaluation/                  # Quality metrics and training history visualization
│   └── plot_training_history.py # 4-panel training loss curve visualizer
├── inference/                   # Model inference, single image generation, batch processing (Phase 5)
├── app/                         # Streamlit web application frontend (Phase 6)
├── outputs/                     # Saved model outputs & visualizations
│   ├── dataset_preview/         # Side-by-side previews and dataset contact sheet
│   ├── model_verification/      # Forward pass visual test artifacts
│   ├── training_samples/        # Validation visual comparison grids generated during training
│   ├── training_plots/          # Generated training curves (training_curves.png)
│   ├── generated/               # Generated synthetic satellite images
│   └── comparisons/             # Comparison images (Input | Generated | Ground Truth)
├── checkpoints/                 # Saved model weights (.pth)
├── logs/                        # Training logs and metrics (training_history.csv)
├── run_training.bat             # One-click Windows batch launcher for training
├── resume_training.bat          # One-click Windows batch launcher to resume training
└── docs/                        # Documentation and phase reports
    ├── PHASE_1_REPORT.md        # Detailed Phase 1 environment report
    ├── PHASE_2_DATASET_REPORT.md# Comprehensive Phase 2 dataset report
    ├── PHASE_3_MODEL_ARCHITECTURE.md # Detailed Phase 3 model architecture report
    └── PHASE_4_TRAINING_PIPELINE.md  # Detailed Phase 4 training pipeline report
```

---

## 5. Environment Setup Instructions

### Prerequisites
- Windows 10/11 with an NVIDIA GPU.
- Python 3.10+ (tested with Python 3.13).
- NVIDIA Graphics Driver (Version 550+ / 617+).

---

## 6. Virtual Environment Activation (Windows)

1. **Clone or Open the Project Directory**:
   ```powershell
   cd "G:\genai project"
   ```

2. **Create the Virtual Environment** (if not already created):
   ```powershell
   python -m venv .venv
   ```

3. **Activate the Virtual Environment**:
   - In PowerShell:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
     *(If script execution is disabled on your system, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once).*
   - In Command Prompt (cmd.exe):
     ```cmd
     .venv\Scripts\activate.bat
     ```

---

## 7. Dependency Installation Instructions

To ensure PyTorch correctly detects your NVIDIA GPU and CUDA runtime, install PyTorch **first** with the CUDA index before installing the general requirements:

1. **Install PyTorch with CUDA support**:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```

2. **Install Remaining Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 8. GPU Verification Instructions

To verify that PyTorch is recognizing your NVIDIA GPU and that CUDA is operational, run:

```powershell
python test_gpu.py
```

---

## 9. Phase 1 & 2 Verification Commands

```powershell
# Environment diagnostics
python check_environment.py

# Dataset diagnostics
python preprocessing/analyze_dataset.py

# Pair parity verification
python preprocessing/verify_pairs.py

# Generate dataset preview contact sheet
python preprocessing/create_visualizations.py
```

---

## 10. Phase 3: Model Architecture & Testing

### Architecture Specifications
- **Generator**: U-Net 256 (`models/generator.py`)
  - 8 downsampling encoder blocks, 1 bottleneck, 7 upsampling decoder blocks with skip connections, 1 Tanh output layer.
  - Parameters: **54,414,019** (100% trainable).
  - Preserves exact street geometry while mapping into photographic texture space.
- **Discriminator**: 70x70 PatchGAN (`models/discriminator.py`)
  - Evaluates local $70 \times 70$ image patches on a $30 \times 30$ grid.
  - Inputs: Channel-concatenated Map + Candidate Satellite image $[B, 6, 256, 256]$.
  - Parameters: **2,768,705** (100% trainable).
  - Encourages high-frequency realism, sharp boundaries, and realistic ground surfaces.
- **Loss Functions** (`models/losses.py`):
  - Adversarial Loss: `nn.BCEWithLogitsLoss`
  - Content / Reconstruction Loss: `nn.L1Loss`
  - Generator Objective: $\mathcal{L}_G = \mathcal{L}_{\text{adv}} + 100 \cdot \mathcal{L}_{L1}$
- **Optimizers** (`models/optimizers.py`):
  - Two separate Adam optimizers ($\alpha = 0.0002, \beta_1 = 0.5, \beta_2 = 0.999$).

### Running Phase 3 Tests

1. **Run Full Model Test Suite** (CPU & GPU execution, shape tests, loss stability):
   ```powershell
   python tests/test_models.py
   ```
   *Runs 8 test cases verifying Generator, Discriminator, Loss functions, and Optimizers across both CPU and CUDA devices.*

2. **Display Model Architecture & Parameter Counts**:
   ```powershell
   python tests/model_summary.py
   ```
   *Displays detailed layer-by-layer breakdown and exact parameter counts for Generator and Discriminator.*

3. **Run End-to-End Forward Pass Verification**:
   ```powershell
   python tests/test_forward_pass.py
   ```
   *Executes complete `Map -> Generator -> Fake Sat -> Discriminator -> Loss` pipeline and writes visual artifact to `outputs/model_verification/forward_pass_test.png`.*

---

## 11. Next Steps (Phase 4 Preview)

With Phase 1, Phase 2, and Phase 3 completed, the project advances to **Phase 4: Model Training and Optimization**:
- Custom PyTorch `Dataset` and `DataLoader` for loading paired images.
- Data augmentation pipeline (Random horizontal flip, scaling $286 \to 256$ crop).
- Adversarial training loop with alternating Discriminator and Generator updates.
- Checkpoint saving mechanism in `checkpoints/`.
- Training loss logging and visualization in `logs/`.
