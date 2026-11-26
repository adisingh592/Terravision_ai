# TerraVision AI

**Schematic-to-Satellite-Style Image Renderer Using Conditional GANs**

> **Project Status:** **Complete & Verified (Phases 1–8)** — Trained Pix2Pix Conditional GAN (Baseline + Phase 7 improved model), evaluation suite, REST API backend, Gemini-inspired React + TypeScript workspace, and complete academic/viva documentation.

---

## 1. Overview & Problem Statement

Cartographic schematic maps convey roads, building footprints, and land-use zones using flat symbolic colors that are often unintuitive for non-technical stakeholders. **TerraVision AI** translates 2D schematic land-use and street maps into AI-generated satellite-style visualizations while preserving street geometry, intersections, and building locations.

> **Note:** TerraVision AI generates **satellite-style visualizations** learned from paired examples, not real earth-observation satellite photography.

---

## 2. Objectives

1. Establish a reproducible GPU-accelerated PyTorch + CUDA environment.
2. Acquire, verify, and split a pixel-aligned paired schematic-to-satellite dataset (`80/10/10`).
3. Implement a modular **Pix2Pix** Conditional GAN (`U-Net` Generator + `70×70 PatchGAN` Discriminator).
4. Build an Automatic Mixed Precision (AMP) training pipeline with synchronized augmentation, validation, and checkpointing.
5. Evaluate models quantitatively (`PSNR`, `SSIM`, `MAE`) and qualitatively via visual comparison grids.
6. Conduct controlled model improvement (Phase 7) and select the best-performing checkpoint.
7. Provide a clean, responsive local web workspace for upload, generation, interactive comparison, download, and history tracking.

---

## 3. Implemented Features

- **Pix2Pix Deep Learning Pipeline**: Training (`training/train.py`), standalone single/folder CLI inference (`inference/predict.py`), quantitative evaluation (`evaluation/evaluate.py`), and training curve visualization (`evaluation/plot_training_history.py`).
- **Gemini-Inspired Web Workspace (`frontend/`)**:
  - Collapsible desktop sidebar (`New Generation`, `History`, `Model`, `Settings`) + mobile drawer.
  - Drag-and-drop & file-browse upload (`PNG`, `JPG`, `JPEG`, `WebP` up to `25 MB`) with validation and optional test-map chips.
  - Real PyTorch Generator inference (`CUDA` GPU with `CPU` fallback), indeterminate processing view, and quiet result toolbar (`Download`, `Compare`, `Fullscreen`, `Regenerate`, `New Generation`).
  - Interactive pointer/touch/keyboard draggable before/after comparison slider.
  - SQLite-backed local generation history (`Open`, `Download`, `Delete`, `Clear All`).

---

## 4. Technology Stack

- **Frontend:** React 19, Vite 6, TypeScript, Tailwind CSS v4, Lucide React
- **Backend API:** Python 3.13, Starlette (`1.10.0`), Uvicorn (`0.54.0`), `python-multipart` *(with legacy Streamlit UI preserved in `app/main.py`)*
- **AI / Deep Learning:** PyTorch (`2.11.0+cu128`), TorchVision (`0.26.0+cu128`), Pix2Pix (`UNetGenerator` + `PatchGANDiscriminator`), CUDA AMP
- **Image Processing & Metrics:** Pillow (`PIL`), OpenCV (`cv2`), NumPy, Matplotlib, Scikit-Image (`PSNR`, `SSIM`)
- **Database:** SQLite (`outputs/app_history/terravision_history.db`, storing metadata and file paths)

---

## 5. System & Model Architecture

```text
Upload Schematic (React UI) ─► Starlette/Uvicorn API (/api/generate)
   ─► Validation & 256×256 RGB Normalization [-1, 1]
   ─► PyTorch UNetGenerator (torch.inference_mode, CUDA/CPU)
   ─► Postprocess [0, 255] & Save ─► SQLite History ─► Preview / Slider / Download
```

- **U-Net Generator (`models/generator.py`, `54,414,019` params):** 8 encoder downsampling layers + bottleneck + 7 decoder upsampling layers with skip connections that preserve exact road/building coordinates, `Dropout(0.5)`, and `Tanh` output.
- **70×70 PatchGAN Discriminator (`models/discriminator.py`, `2,768,705` params):** Evaluates `[Map, Satellite]` (`6×256×256`) into a `30×30` grid of local `70×70` patch realism logits during training.
- **Combined Objective (`models/losses.py`):** $\mathcal{L}_G = \mathcal{L}_{\text{BCEWithLogits}} + \lambda_{L1} \mathcal{L}_{L1}$ ($\lambda_{L1} = 100.0$ baseline; $\lambda_{L1} = 200.0$ Phase 7 Experiment 01).

---

## 6. Dataset

- **Baseline Source:** [`valeriylo/Pix2PixHD_YandexMaps`](https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps) (MIT License) — `50` aligned pairs (`40` Train / `5` Validation / `5` Test, `seed=42`)
- **Expanded Multi-Dataset (`scripts/download_all_datasets.py`):** Combines **YandexMaps** (`50` pairs) + **Google Maps** (`alogreer/maps-to-satellite`, `1,096` pairs) + **DeepGlobe Land Cover** (`Zongrong/DeepGlobe_LandCover_Classification_Dataset`, `300` paired scenes) into `dataset/combined/`:
  - `combined/train`: `1,296` paired images (`256×256` RGB)
  - `combined/validation`: `145` paired images (`256×256` RGB)
  - `combined/test`: `5` held-out YandexMaps test images
- **Augmentation (Train only):** Synchronized `286→256` random jitter crop + horizontal/vertical flips (`p=0.5`)

---

## 7. Training & Verified Results (Phase 5 & Phase 7)

Both 100-epoch runs used `batch_size=4`, `Adam(lr=0.0002, betas=(0.5, 0.999))`, `AMP=True`, and `seed=42` on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`0.86 GB` allocated VRAM):

| Model | $\lambda_{L1}$ | Best Val L1 | Train Time | Test PSNR ↑ | Test SSIM ↑ | Test MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Phase 5)** | `100.0` | `0.2292` (Ep 73) | `00:04:22` | `15.5732 dB` | `0.1674` | `0.1315` |
| **Experiment 01 (Phase 7, Final)** | `200.0` | `0.2299` (Ep 91) | `00:03:36` | **`16.0783 dB`** | **`0.1833`** | **`0.1218`** |

- **Key Finding:** Doubling $\lambda_{L1}$ improved all three test metrics (`+0.5051 dB` PSNR, `+0.0159` SSIM, `-0.0097` MAE) and visibly suppressed spotted checkerboard artifacts on uniform surfaces (`18.jpg`: `+1.47 dB` PSNR).
- **Checkpoints:**
  - Baseline (preserved untouched): `checkpoints/experiments/baseline/best_model.pth` (default in web app)
  - Final Improved Model (Phase 7): `experiments/phase7/experiment_01/checkpoints/best_model.pth`

![Phase 7 Visual Comparison](experiments/phase7/comparisons/baseline_vs_exp01.png)

---

## 8. Installation & Usage (Windows)

### System Requirements
- Windows 10/11, Python `3.10+` (tested `3.13.14`), Node.js `18+` (tested `v24.14.0`) & npm (`11.9.0`)
- Recommended: NVIDIA CUDA GPU (`>= 4 GB` VRAM; tested on RTX 3050 6GB), `16–32 GB` RAM, `~6 GB` disk space

### Setup
```powershell
git clone https://github.com/adisingh592/Terravision_ai.git
cd Terravision_ai

# 1. Python virtual environment & CUDA PyTorch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. Frontend dependencies & production build
npm --prefix frontend install
npm --prefix frontend run build

# 3. Download & prepare baseline dataset (excluded from git)
python preprocessing/download_dataset.py
python preprocessing/prepare_and_split.py

# 4. (Optional) Download expanded Google Maps + DeepGlobe dataset & train (175 epochs)
python scripts/download_all_datasets.py
.\train_all_datasets.bat
```

### Run the Web Application
```powershell
# Single all-in-one Windows launcher (loads best checkpoint: gmaps_deepglobe_v1 -> Phase 7 -> Baseline,
# serves API + React UI at http://127.0.0.1:8000)
.\run_terravision.bat

# Or manual launch:
.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

### Verification Commands
```powershell
python tests/test_models.py               # 8/8 Model unit tests (CPU & CUDA)
python tests/test_training_pipeline.py    # 18/18 Training pipeline tests
python tests/test_app_phase6.py           # 12/12 Backend utility & Streamlit tests
python tests/test_gemini_ui_backend.py    # 10/10 Live Uvicorn API + React SPA tests
python tests/test_phase7_validation.py    # 5/5 Phase 7 validation suites
```

---

## 9. Limitations & Future Scope

- **Limitations:** Small dataset (`40` training pairs) limits fine rooftop/vehicle detail; sparse pale-cream regions do not always distinguish water from vegetation (`16.jpg`); native output is fixed at `256×256`; outputs are AI satellite-style approximations, not real imagery.
- **Future Scope:** Tile `2940×2940` raw scenes into `1,000+` `256×256` patches; replace `ConvTranspose2d` with bilinear upsampling + `Conv2d` to eliminate residual grid patterns; add perceptual (`LPIPS`) loss and LR decay scheduling.

---

## 10. Documentation Index

- [`docs/SYSTEM_ARCHITECTURE.md`](docs/SYSTEM_ARCHITECTURE.md)
- [`docs/DATASET_DOCUMENTATION.md`](docs/DATASET_DOCUMENTATION.md)
- [`docs/MODEL_DOCUMENTATION.md`](docs/MODEL_DOCUMENTATION.md)
- [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md)
- [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md)
- [`docs/FINAL_PROJECT_REPORT_CONTENT.md`](docs/FINAL_PROJECT_REPORT_CONTENT.md)
- [`docs/PRESENTATION_CONTENT.md`](docs/PRESENTATION_CONTENT.md)
- [`docs/VIVA_QUESTIONS.md`](docs/VIVA_QUESTIONS.md)
- [`docs/FINAL_TEST_REPORT.md`](docs/FINAL_TEST_REPORT.md)
- [`docs/PHASE_8_AUDIT.md`](docs/PHASE_8_AUDIT.md)
- Phase Reports: [`PHASE_1`](docs/PHASE_1_REPORT.md) | [`PHASE_2`](docs/PHASE_2_DATASET_REPORT.md) | [`PHASE_3`](docs/PHASE_3_MODEL_ARCHITECTURE.md) | [`PHASE_4`](docs/PHASE_4_TRAINING_PIPELINE.md) | [`PHASE_5`](docs/PHASE_5_REPORT.md) | [`PHASE_6`](docs/PHASE_6_REPORT.md) | [`PHASE_6_UI`](docs/PHASE_6_UI_REDESIGN_REPORT.md) | [`PHASE_7`](docs/PHASE_7_REPORT.md)

---

## 11. License

This project currently has **no specified repository license** (`LICENSE` file not added). The source dataset (`valeriylo/Pix2PixHD_YandexMaps`) is published under the MIT License.
