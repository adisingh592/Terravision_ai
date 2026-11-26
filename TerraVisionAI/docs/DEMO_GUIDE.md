# TerraVision AI – Live Demonstration Guide

**Approximate Demo Duration:** 5–7 minutes  
**Recommended Demo Images:** `dataset/test/maps/16.jpg`, `dataset/test/maps/41.jpg`, `dataset/test/maps/2.jpg`

---

## Pre-Demo Checklist
1. Ensure `.venv` and `frontend/dist/index.html` exist.
2. Launch the application via `.\run_terravision.bat` (or `.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000`).
3. Verify terminal prints `[CHECK] Generator loaded (Epoch 73, Val L1: 0.2292)` and `Uvicorn running on http://127.0.0.1:8000`.
4. Open `http://127.0.0.1:8000` in Chrome/Edge and confirm sidebar bottom shows **Pix2Pix Ready** (`GPU: RTX 3050`).

---

## 10-Step Demonstration Workflow

1. **Introduce TerraVision AI**: Show the clean Gemini-inspired workspace and explain the problem: turning abstract schematic maps into intuitive satellite-style visuals.
2. **Explain the Schematic Input**: Point out roads, intersections, building blocks, and land-use zones in `dataset/test/maps/41.jpg` or `16.jpg`.
3. **Upload a Test Image**: Drag-and-drop `41.jpg` into the floating upload box (or click a quick-try test map chip). Show filename and `256 × 256` dimensions.
4. **Show Preprocessing & Model Info**: Briefly open the **Model** tab in the sidebar to show Pix2Pix, `U-Net Generator + 70x70 PatchGAN Discriminator`, `256 × 256`, and detected CUDA GPU (`RTX 3050`), then return to **New Generation**.
5. **Generate the Satellite-Style Image**: Click **Generate Satellite Image**; point out the calm loading stages (`Preparing image`, `Processing schematic`, `Running Pix2Pix`, `Preparing output`) and live terminal inference log (`[INFERENCE] Generation completed`).
6. **Show Original & Generated Results**: Highlight the centered AI-generated satellite-style output and how diagonal roads and building rows match the schematic.
7. **Use the Comparison Slider**: Click **Compare** in the bottom toolbar and drag the divider slider horizontally between **Original Schematic** and **Generated Image** to prove spatial alignment.
8. **Download the Generated Output**: Click **Download** to save `<name>_satellite.png` locally and open the downloaded file.
9. **Show Generation History**: Click **History** in the sidebar to display the SQLite-backed session list, reopen a past generation, and show download/delete controls.
10. **Explain AI Model & Evaluation**: Summarize training (100 epochs, AMP, RTX 3050), Phase 5 baseline vs. Phase 7 Experiment 01 (`PSNR 15.57 -> 16.08 dB`, `SSIM 0.1674 -> 0.1833`, `MAE 0.1315 -> 0.1218`), and show [`experiments/phase7/comparisons/baseline_vs_exp01.png`](../experiments/phase7/comparisons/baseline_vs_exp01.png).

---

## Troubleshooting
- **Port 8000 already in use**: Close previous terminal running Uvicorn or check `netstat -ano | findstr ":8000"`.
- **CUDA unavailable**: Switch Compute Device to `CPU` in Settings (top-right gear icon); CPU inference runs cleanly in ~`0.10s`.
- **Blank page on `:8000`**: Run `npm --prefix frontend run build` and restart `run_terravision.bat`.
