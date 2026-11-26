# TerraVision AI – Phase 6 Interactive Web Application Report

**Project**: TerraVision AI – Schematic-to-Satellite Style Renderer  
**Phase**: Phase 6 – Interactive Streamlit Web Application  
**Date**: November 26, 2026  
**Status**: Completed and Verified (`12/12` Automated Suite + Interactive `AppTest` Passed)

---

## 1. Executive Summary

Phase 6 delivers a functional, locally hosted **Streamlit** web application for **TerraVision AI** (*"From Schematic Maps to Satellite-Style Visuals"*). The interface connects directly to the real trained **Pix2Pix U-Net Generator** checkpoint from Phase 5 (`checkpoints/experiments/baseline/best_model.pth`, Epoch 73, Validation L1 = `0.2292`) without using fake outputs or placeholder imagery.

---

## 2. Application Architecture

```text
app/
├── main.py                         # Main Streamlit dashboard, status bar, tabs & workflows
├── assets/
│   └── style.css                   # Clean minimal earth-toned research UI CSS
├── components/
│   ├── __init__.py
│   ├── sidebar.py                  # Device, format, directory, preview size & history settings
│   ├── image_comparison.py         # Side-by-side, interactive HTML/JS slider, full-size & download
│   └── history.py                  # SQLite history selector, comparison viewer & delete control
└── utils/
    ├── __init__.py
    ├── model_loader.py             # @st.cache_resource Generator loader & Auto/CUDA/CPU resolver
    ├── image_processing.py         # Format/size/corruption validation, upload saving & export bytes
    ├── database.py                 # SQLite local history CRUD (paths only, explicit connection close)
    └── generation.py               # Single & sequential inference pipeline reusing inference/predict.py
```

Supporting workspace configuration & launcher:
- [`.streamlit/config.toml`](../.streamlit/config.toml): Light earth-accented Streamlit theme (`#2E6F40` primary, `#F6F8F6` background) and 25 MB upload limit.
- [`run_app.bat`](../run_app.bat): Windows launcher activating `.venv` and running `streamlit run app/main.py` with visible terminal logs.

---

## 3. Model Integration, Checkpoint & Compute Handling

- **Trained Checkpoint**: Verified `checkpoints/experiments/baseline/best_model.pth` (`Epoch 73`, `Val L1: 0.2292`).
- **Architecture Reuse**: `app/utils/model_loader.py` and `app/utils/generation.py` import `load_generator_for_inference`, `preprocess_map_image`, and `postprocess_tensor_to_pil` directly from [`inference/predict.py`](../inference/predict.py). Neither `UNetGenerator` nor preprocessing logic is duplicated.
- **Generator-Only Inference**: Only the 54.4M-parameter U-Net Generator is loaded; the Discriminator is never instantiated or loaded.
- **Memory & Speed Optimization**:
  - `@st.cache_resource` keeps the Generator resident in memory across UI reruns (`0.02s` warm inference per 256×256 image on RTX 3050 CUDA; `0.10s` on CPU fallback).
  - Inference runs strictly inside `with torch.inference_mode():`.
  - Device selection supports `Auto` (CUDA when available, CPU fallback), `CUDA`, and `CPU`.
  - Temporary GPU tensors are freed after each generation, and CUDA OOM errors trigger `torch.cuda.empty_cache()` plus a clear UI/terminal recovery message.

---

## 4. UI Features & Workflows

1. **Header & Real-Time Status Indicators (`app/main.py`)**:
   - Displays **Model Status** (`Loaded & Ready`), **Compute Device** (`CUDA GPU` / `CPU Fallback` + hardware name), **Checkpoint** (`best_model.pth`, Epoch 73, Val L1 `0.2292`), and **Generation History** record count.
2. **Image Upload & Validation (`app/utils/image_processing.py`)**:
   - Drag-and-drop upload supporting **PNG, JPG, JPEG, WebP** (plus optional quick selector for held-out test maps in `dataset/test/maps/`).
   - Rejects empty (`0 B`) files, unsupported extensions, corrupted/unreadable files, tiny images (`< 32×32 px`), oversized dimensions (`> 8192×8192 px`), and files exceeding `25 MB` without crashing.
   - Untouched original bytes are preserved in `outputs/app_uploads/` before preprocessing resizes a copy to `256×256` RGB and normalizes to `[-1.0, 1.0]`.
3. **Live Progress & Terminal Logging (`app/utils/generation.py`)**:
   - UI `st.status` updates through real stages (`Preparing image...`, `Loading model...`, `Generating satellite-style image...`, `Finalizing output...`).
   - Terminal prints real-time structured logs: `[UPLOAD]`, `[MODEL]`, `[GPU]`/`[CPU]`, `[PREPROCESS]`, `[INFERENCE]`, `[SAVE]`, `[DATABASE]`, `[COMPLETE]`, and `[ERROR]`.
4. **Image Comparison & Download (`app/components/image_comparison.py`)**:
   - **Side-by-Side**: Displays Input Schematic Map and AI-Generated Satellite-Style Image with exact pixel dimensions.
   - **Interactive Slider**: Custom HTML5/CSS/JS draggable split-overlay slider rendered via `st.html(..., unsafe_allow_javascript=True)`.
   - **Full-Size Preview**: Expands both images to full container width.
   - **Direct Downloads**: Downloads exact generated image bytes in **PNG (default)** or **JPEG**, plus **ZIP** archive export for batch generations.
5. **Sequential Multiple-Image Generation (`app/main.py`)**:
   - Processes uploaded maps sequentially (`Image 1/N`, `Image 2/N`, ...) with a live progress bar so 6 GB VRAM is never overloaded.
6. **SQLite Local History (`app/utils/database.py`, `app/components/history.py`)**:
   - Stores generation ID, original filename, original file path, generated file path, output format, input/output dimensions, timestamp, inference duration, checkpoint path, and compute device in `outputs/app_history/terravision_history.db` (paths only — no large BLOBs).
   - Explicitly closes every SQLite connection after transaction completion to avoid Windows file locks.
7. **Sidebar Settings (`app/components/sidebar.py`)**:
   - Compute Device (`Auto` / `CUDA` / `CPU`), Output Format (`PNG` / `JPEG`), Output Directory (`outputs/generated/app`), Image Preview Size (`256` / `384` / `512 px`), and Clear History with confirmation checkbox.

---

## 5. Verification & Testing Results

### 5.1. Automated Phase 6 Test Suite (`tests/test_app_phase6.py`)
Executed on November 26, 2026 via `.venv\Scripts\python.exe tests\test_app_phase6.py` — **12/12 PASSED (100%)**:
- Checkpoint discovery & Epoch 73 metadata check (`best_model.pth`).
- Cached Generator loading on `Auto` (`CUDA: NVIDIA GeForce RTX 3050 6GB Laptop GPU`) and `CPU` fallback.
- Clean `FileNotFoundError` handling on missing checkpoints.
- Format validation across PNG, JPEG, WebP and safe rejection of 5 invalid inputs (empty, `.txt`, corrupted bytes, `16×16` tiny, `9000×128` oversized).
- End-to-end single generation on CUDA (`0.23s` cold, `0.02s` warm) and CPU (`0.10s`), verifying output files and PNG/JPEG download bytes.
- Sequential 3-image batch generation and SQLite CRUD operations (insert, list, count, delete, clear).
- Base64 comparison slider encoding and Streamlit `AppTest` smoke render (`0` exceptions).

### 5.2. Interactive Streamlit `AppTest` & Live Server Verification
- Verified interactive end-to-end flow inside `streamlit.testing.v1.AppTest`: loaded `16.jpg` from `dataset/test/maps/`, triggered `Generate Satellite-Style Image` (`0.19s` on CUDA), verified `4` download buttons rendered, switched comparison mode to `Interactive Slider`, and verified SQLite record creation with **0 warnings and 0 exceptions**.
- Launched live server (`streamlit run app/main.py --server.port 8501 --server.headless true`) and verified HTTP probe (`HTTP Status: 200`, `7,863` bytes returned).
- **Browser Screenshot Note**: Live Chrome DevTools UI screenshot capture was attempted, but Chrome remote debugging was unavailable (`DevToolsActivePort` not present on the system), so no screenshots are attached.

---

## 6. Known Limitations

1. **Fixed 256×256 Model Resolution**: Uploaded images of arbitrary aspect ratios are resized to `256×256` to match the trained Pix2Pix Generator's receptive field; outputs are generated at native `256×256`.
2. **Baseline Visual Artifacts**: Inherited from Phase 5 baseline training on 40 training pairs (`15.57 dB` PSNR), outputs can exhibit mild checkerboard textures on uniform areas and greenery/water ambiguity on sparse maps.
3. **Local Single-User Deployment**: SQLite history and local disk paths are intended for single-machine local usage rather than multi-tenant cloud hosting.

---

## 7. Launch Instructions

### Option A: Windows Batch Launcher
Double-click [`run_app.bat`](../run_app.bat) in the project root, or run from PowerShell/CMD:
```powershell
.\run_app.bat
```

### Option B: Command Line
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/main.py
```
Then open `http://localhost:8501` in your browser.
