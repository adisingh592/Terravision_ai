# TerraVision AI – Final Academic Project Report Content

## 1. Title
**TerraVision AI: Schematic-to-Satellite-Style Image Renderer Using Conditional Generative Adversarial Networks**

## 2. Abstract
Urban planners, GIS analysts, and civil engineers frequently work with abstract schematic land-use and street maps that are difficult for non-technical stakeholders to interpret visually. **TerraVision AI** addresses this gap by implementing a paired image-to-image translation pipeline based on the **Pix2Pix Conditional GAN** framework (`U-Net` Generator + `70×70 PatchGAN` Discriminator) in PyTorch with CUDA acceleration and Automatic Mixed Precision (AMP). Trained on `40` aligned `256×256` schematic-to-satellite pairs from `Pix2PixHD_YandexMaps` (with `5` validation and `5` held-out test pairs), the baseline model ($\lambda_{L1}=100.0$) achieved `15.5732 dB` PSNR, `0.1674` SSIM, and `0.1315` MAE. A controlled Phase 7 experiment doubling the L1 reconstruction weight ($\lambda_{L1}=200.0$) reduced checkerboard artifacts and improved held-out test metrics to **`16.0783 dB` PSNR**, **`0.1833` SSIM**, and **`0.1218` MAE**. The trained model is deployed locally through a Starlette/Uvicorn REST API and a Gemini-inspired React + TypeScript web workspace supporting drag-and-drop upload, real-time GPU/CPU inference, an interactive comparison slider, PNG/JPEG downloads, and SQLite generation history.

## 3. Introduction
Cartographic schematic maps represent roads, buildings, and land-use zones using flat symbolic colors and vector outlines. Translating these abstract representations into realistic satellite-style imagery requires learning both global spatial structure and local surface textures. Conditional GANs—specifically Pix2Pix—enable end-to-end paired translation without manual rule-based rendering engines.

## 4. Problem Statement
Given a 2D schematic land-use/road map $x \in \mathbb{R}^{3 \times 256 \times 256}$, synthesize a corresponding satellite-style visualization $\hat{y} = G(x) \in \mathbb{R}^{3 \times 256 \times 256}$ that preserves street geometry, intersections, and building placements while remaining accessible through an interactive web interface.

## 5. Objectives
1. Configure a reproducible GPU-accelerated PyTorch deep learning environment.
2. Acquire, verify, and split a pixel-aligned paired schematic-to-satellite dataset (`80/10/10`).
3. Implement a modular Pix2Pix architecture (`UNetGenerator`, `PatchGANDiscriminator`, adversarial + L1 loss, Adam optimizers).
4. Build an AMP-optimized training pipeline with synchronized augmentation, validation, checkpointing, and live terminal monitoring.
5. Implement CLI inference, quantitative evaluation (`PSNR`, `SSIM`, `MAE`), and visual comparison grids.
6. Conduct controlled model improvement (Phase 7) and verify gains objectively.
7. Deliver a responsive React + Starlette/Uvicorn web application with SQLite history tracking.

## 6. Literature Review
- **Pix2Pix (Isola et al., CVPR 2017)**: Established paired image-to-image translation using a U-Net Generator with skip connections, a 70×70 PatchGAN Discriminator, and combined cGAN + L1 loss.
- **U-Net (Ronneberger et al., 2015)**: Introduced symmetric encoder-decoder skip connections to preserve fine spatial localization across downsampling stages.
- *(Additional academic citations should be manually verified and formatted in IEEE/APA style by the author prior to final binding.)*

## 7. Proposed Methodology
1. **Data Preparation**: Align 50 raw `2940×2940` pairs, resize to `256×256`, split deterministically (`seed=42`) into `40` train / `5` val / `5` test.
2. **Training**: Train Pix2Pix for `100` epochs with synchronized `286→256` jitter crop and horizontal/vertical flips.
3. **Controlled Refinement**: Evaluate baseline weaknesses and double $\lambda_{L1}$ from `100.0` to `200.0` in Experiment 01.
4. **Deployment (Local)**: Serve the trained Generator over HTTP via Starlette/Uvicorn (`backend/api.py`) to a React/TypeScript SPA (`frontend/`).

## 8. System Architecture
Client (`React 19 + Vite + TypeScript + Tailwind CSS`) $\to$ REST API (`Starlette + Uvicorn`) $\to$ Validation & Preprocessing (`Pillow`, `TorchVision`) $\to$ Inference (`PyTorch UNetGenerator`, `torch.inference_mode()`) $\to$ Persistence (`outputs/` + `SQLite`) $\to$ Interactive UI (Preview, Draggable Slider, Download, History). *(See `docs/SYSTEM_ARCHITECTURE.md`.)*

## 9. Dataset
`Pix2PixHD_YandexMaps` (MIT License), `50` aligned RGB pairs (`2940×2940` raw $\to$ `256×256` processed), split `40 / 5 / 5`. Zero corrupted images detected. *(See `docs/DATASET_DOCUMENTATION.md`.)*

## 10. Model Architecture
- **U-Net Generator**: `54,414,019` trainable parameters, 8 encoder blocks, 7 decoder blocks with skip connections, `Dropout(0.5)`, `Tanh` output.
- **70×70 PatchGAN Discriminator**: `2,768,705` trainable parameters, `[Map, Satellite]` (`6×256×256`) $\to$ `1×30×30` logits.
- **Loss**: $\mathcal{L}_G = \mathcal{L}_{\text{BCEWithLogits}} + \lambda_{L1}\mathcal{L}_{L1}$.

## 11. Implementation
Implemented modularly across `models/`, `preprocessing/`, `training/`, `inference/`, `evaluation/`, `app/utils/`, `backend/api.py`, and `frontend/src/`.

## 12. Training Methodology
Alternating Discriminator (`fake_sats.detach()`) and Generator updates with `Adam(lr=0.0002, betas=(0.5, 0.999))`, `batch_size=4`, CUDA AMP (`GradScaler` + `autocast`), and multi-tier checkpointing (`latest`, `best`, periodic).

## 13. Experimental Setup
- **Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (`6.00 GB` VRAM), Intel i7-13650HX, `32 GB` RAM, Windows 11.
- **Software**: Python `3.13.14`, PyTorch `2.11.0+cu128` (CUDA `12.8`), Node.js `v24.14.0`.

## 14. Results
- **Baseline ($\lambda_{L1}=100.0$, Epoch 73)**: Val L1 `0.2292`, Test PSNR `15.5732 dB`, SSIM `0.1674`, MAE `0.1315` (`00:04:22` training).
- **Experiment 01 ($\lambda_{L1}=200.0$, Epoch 91)**: Val L1 `0.2299`, Test PSNR **`16.0783 dB`**, SSIM **`0.1833`**, MAE **`0.1218`** (`00:03:36` training).

## 15. Evaluation Metrics
- **PSNR** (Peak Signal-to-Noise Ratio): Pixel fidelity in dB (higher is better).
- **SSIM** (Structural Similarity Index): Luminance, contrast, and structure similarity in `[0, 1]` (higher is better).
- **MAE** (Mean Absolute Error): Average pixel error in `[0, 1]` (lower is better).

## 16. Discussion
Doubling $\lambda_{L1}$ improved all three test metrics (`+0.51 dB` PSNR, `+0.0159` SSIM, `-0.0097` MAE) and visibly suppressed spotted checkerboard hallucinations on uniform industrial and parkland regions (`18.jpg`, `8.jpg`), while preserving road and building layouts.

## 17. Limitations
1. Small dataset (`40` train pairs) limits fine rooftop/vehicle detail.
2. Sparse white schematic regions do not always distinguish water from vegetation (`16.jpg`).
3. Fixed `256×256` model resolution.
4. Outputs are AI-generated satellite-style visualizations, not real satellite imagery.

## 18. Future Scope
1. Patch-tile the `2940×2940` raw images into 1,000+ `256×256` training pairs.
2. Replace `ConvTranspose2d` with bilinear upsampling + `Conv2d` to eliminate residual grid patterns.
3. Incorporate perceptual (LPIPS/VGG) loss and learning-rate decay scheduling.

## 19. Conclusion
TerraVision AI successfully demonstrates end-to-end schematic-to-satellite-style translation with verified quantitative and visual improvements in Phase 7 and a responsive local web application ready for academic demonstration.

## 20. References
1. Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR.
2. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
3. `valeriylo/Pix2PixHD_YandexMaps` Dataset Repository, Hugging Face (`https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps`).
*(Verify and expand bibliography citations per university formatting guidelines before submission.)*
