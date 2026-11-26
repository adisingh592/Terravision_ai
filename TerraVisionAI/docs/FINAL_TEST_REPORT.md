# TerraVision AI – Final Test Report

**Date**: November 26, 2026  
**Test Environment**: Windows 11 (`10.0.26300`), Python `3.13.14` (`.venv`), Node.js `v24.14.0`, npm `11.9.0`  
**Hardware**: Intel i7-13650HX, 32 GB RAM, NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA `12.8`, Driver `617.42`)  
**Software**: PyTorch `2.11.0+cu128`, TorchVision `0.26.0+cu128`, Starlette `1.10.0`, Uvicorn `0.54.0`, React `19.1.0`, Vite `6.3.5` / `6.4.6`, TypeScript `5.8.3`, Tailwind CSS `4.1.8`

---

## 1. Automated Verification Summary

| Suite / Check | Command | Scope | Result | Status |
| :--- | :--- | :--- | :---: | :---: |
| **Phase 8 Project Audit** | `.venv\Scripts\python.exe tests\phase8_audit.py` | Directory structure, checkpoints, dataset, scripts, docs | All checks OK | **PASS** |
| **Model Architecture Suite** | `.venv\Scripts\python.exe tests\test_models.py` | Generator, PatchGAN Discriminator, Losses, Optimizers (CPU & CUDA) | `8 / 8` passed | **PASS** |
| **Training Pipeline Suite** | `.venv\Scripts\python.exe tests\test_training_pipeline.py` | Dataset loader, augmentation, AMP, detach, checkpoints, dry-run *(verified in Phase 5)* | `18 / 18` passed | **PASS** |
| **Backend & Streamlit Suite** | `.venv\Scripts\python.exe tests\test_app_phase6.py` | Checkpoint load, CUDA/CPU inference, upload validation, SQLite CRUD, `AppTest` | `12 / 12` passed | **PASS** |
| **API & React SPA Suite** | `.venv\Scripts\python.exe tests\test_gemini_ui_backend.py` | Live Uvicorn server + React `dist/`, `/api/model`, `/api/generate`, `/api/history`, downloads | `10 / 10` passed | **PASS** |
| **Phase 7 Validation Suite** | `.venv\Scripts\python.exe tests\test_phase7_validation.py` | Baseline & Exp 01 checkpoints, CPU/CUDA inference, metrics, comparison grid, API+SPA regression | `5 / 5` suites passed | **PASS** |
| **Frontend Production Build** | `npm --prefix frontend run build` | TypeScript strict typecheck (`tsc -b`) + Vite bundle | Built in `2.03s`, 0 errors | **PASS** |

---

## 2. Performance Observed During Tests

- **Cold Generator Load + First Inference (CUDA)**: `0.22s – 0.32s`
- **Warm Cached Generator Inference (CUDA)**: `0.05s – 0.07s` per `256×256` image (`API` test) / `0.02s` (`direct Python`)
- **CPU Fallback Inference**: `0.10s – 0.11s` per `256×256` image
- **100-Epoch Training Duration (RTX 3050 + AMP)**: `00:04:22` (Baseline), `00:03:36` (Phase 7 Exp 01)

---

## 3. Failed & Not-Tested Items

- **Failed Tests**: `0` failures across all executed automated suites.
- **NOT TESTED (Browser DevTools Interactive E2E / Screenshots)**:
  - Live interactive browser DOM click-testing and automated screenshot capture via Chrome DevTools could not be executed because Chrome remote debugging (`DevToolsActivePort`) was not active on the host machine.
  - All React TypeScript compilation, Tailwind CSS bundling, and HTTP SPA serving (`200 OK`) + backend API round-trips passed via automated integration tests.

---

## 4. Known Issues

1. **No Project `LICENSE` File**: Root repository does not yet contain a `LICENSE` file (`Pix2PixHD_YandexMaps` dataset carries MIT License).
2. **Small Dataset (`40` train / `5` val / `5` test)**: Limits fine-grained texture diversity and causes sparse schematic water regions (`16.jpg`) to appear as vegetation.
3. **256×256 Fixed Resolution**: Inputs of arbitrary sizes are resized to `256×256` for inference.
