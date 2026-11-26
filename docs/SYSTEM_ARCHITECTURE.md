# TerraVision AI – System Architecture

## 1. High-Level Architecture

TerraVision AI follows a clean client-server architecture connecting a **React + TypeScript** single-page application to a **Starlette/Uvicorn** REST API backed by a **PyTorch Pix2Pix** inference engine and a local **SQLite** history database.

```mermaid
flowchart TD
    A[Upload Schematic Map] --> B[React + TypeScript Frontend]
    B -->|POST /api/generate| C[Starlette / Uvicorn Backend API]
    C --> D[Image Validation & Preprocessing]
    D -->|Resize 256x256, Normalize -1..1| E[PyTorch U-Net Generator]
    E -->|CUDA GPU or CPU Fallback| F[Postprocessing & Disk Save]
    F -->|Log Paths & Metadata| G[(SQLite History DB)]
    F -->|JSON + Image URLs| B
    B --> H[Result View, Comparison Slider & Download]
```

---

## 2. Frontend Architecture (`frontend/src/`)

- **`App.tsx`**: Top-level application state coordinator (active section, workspace phase `empty -> uploaded -> generating -> result`, settings, model status, history list).
- **`components/Sidebar.tsx` & `LogoMark.tsx`**: Collapsible desktop navigation (`308px` / `72px`) and mobile slide-over drawer with `New Generation`, `History`, `Model`, `Settings`, and live backend readiness status.
- **`components/UploadZone.tsx`**: Drag-and-drop and click-to-browse uploader validating PNG/JPG/JPEG/WebP up to 25 MB, plus quick test-map chips.
- **`components/WorkspaceView.tsx`**: Focused image workspace handling upload preview, indeterminate processing animation, quiet result toolbar (`Download`, `Compare`, `Fullscreen`, `Regenerate`, `New Generation`), and fullscreen lightbox.
- **`components/ComparisonSlider.tsx`**: Pointer-, touch-, and keyboard-accessible draggable before/after divider slider.
- **`components/HistoryView.tsx`**: Minimalist session gallery with thumbnails, timestamps, `Open`, `Download`, and delete controls.
- **`components/ModelView.tsx`**: Displays active model, architecture, resolution, checkpoint, and detected compute device.
- **`components/SettingsModal.tsx` & `HelpModal.tsx`**: Device (`Auto`/`CUDA`/`CPU`), output format (`PNG`/`JPEG`), and history clearing.

*(Note: A legacy Streamlit interface is also preserved in `app/main.py`.)*

---

## 3. Backend Architecture (`backend/api.py` & `app/utils/`)

- **`backend/api.py`** (Starlette + Uvicorn ASGI server):
  - `GET /api/health` — Service health check
  - `GET /api/model?device=Auto|CUDA|CPU` — Cached Generator preload & hardware telemetry
  - `POST /api/generate` — Multipart upload -> threadpool PyTorch inference -> JSON response
  - `GET /api/history`, `DELETE /api/history/{id}`, `DELETE /api/history` — SQLite CRUD
  - `GET /api/history/{id}/original`, `/generated`, `/download?format=png|jpeg` — Image & attachment serving
  - `GET /api/samples`, `/api/samples/{filename}` — Held-out test map samples
  - `Mount("/")` — Serves production built `frontend/dist/` SPA
- **`app/utils/model_loader.py`**: Resolves `Auto`/`CUDA`/`CPU`, caches Generator-only weights via `@st.cache_resource`.
- **`app/utils/image_processing.py`**: Enforces extension, byte-size (`<=25 MB`), dimension (`32..8192 px`), and PIL structural integrity checks.
- **`app/utils/database.py`**: Manages `outputs/app_history/terravision_history.db` (stores file paths & metadata only, closing SQLite connections explicitly).
- **`app/utils/generation.py`**: Orchestrates validation, preprocessing, `torch.inference_mode()` execution, disk output, and SQLite insertion.

---

## 4. AI Inference Pipeline

1. **Input Image**: User uploads a schematic map (`PNG`, `JPG`, `JPEG`, or `WebP`).
2. **Validation**: Verify non-empty bytes, valid extension, valid PIL decode, and safe dimensions.
3. **Preprocessing** (`inference/predict.py`): Convert to RGB, bicubic resize to `256 × 256`, scale to `[0, 1]`, normalize to `[-1.0, 1.0]`.
4. **Tensor Conversion**: Shape `[1, 3, 256, 256]` moved to CUDA GPU (or CPU fallback).
5. **Generator Inference**: Forward pass through trained 8-level `UNetGenerator` inside `torch.inference_mode()` (Discriminator is not loaded).
6. **Postprocessing**: Clamp `[-1.0, 1.0]` $\to$ `[0.0, 1.0]`, convert to 8-bit RGB PIL image.
7. **Output Image**: Saved to `outputs/generated/app/` and recorded in SQLite.
8. **Display & Download**: Returned to React UI for preview, draggable comparison, or PNG/JPEG download.

---

## 5. Model Architecture Summary

- **U-Net Generator (`models/generator.py`, `54,414,019` params)**: 8 encoder blocks downsampling `256×256` $\to$ `1×1` bottleneck, followed by 7 decoder blocks with skip connections concatenating encoder feature maps to preserve street geometry and building coordinates, ending in `Tanh`.
- **70×70 PatchGAN Discriminator (`models/discriminator.py`, `2,768,705` params)**: Used during training only; evaluates `[Map, Satellite]` (`6×256×256`) into a `1×30×30` grid of patch realism logits.
- **Combined Objective (`models/losses.py`)**: $\mathcal{L}_G = \mathcal{L}_{\text{BCEWithLogits}} + \lambda_{L1} \mathcal{L}_{L1}$ ($\lambda_{L1}=100.0$ baseline, `200.0` Phase 7 Experiment 01).
