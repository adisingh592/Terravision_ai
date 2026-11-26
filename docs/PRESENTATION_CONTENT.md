# TerraVision AI – Presentation Content (20 Slides)

### Slide 1: Title
- **Bullets**: TerraVision AI — Schematic-to-Satellite-Style Image Renderer Using Conditional GANs | B.Tech CSE Project | PyTorch + CUDA + React
- **Visual**: TerraVision AI logo + hero side-by-side preview (`outputs/dataset_preview/pair_sample_01_1.png`)
- **Speaker Notes**: Introduce the project title, objective, and end-to-end AI + Web stack.

### Slide 2: Introduction
- **Bullets**: Converts abstract schematic maps into satellite-style visuals | Bridges cartographic symbols and photographic intuition | Powered by Pix2Pix Conditional GAN
- **Visual**: Input schematic vs. AI-generated satellite-style example
- **Speaker Notes**: Explain why planners and non-technical users benefit from photorealistic previews of schematic plans.

### Slide 3: Problem Statement
- **Bullets**: Schematic maps are abstract and hard to visualize | Manual 3D/GIS rendering is slow and costly | Need automated layout-preserving image translation
- **Visual**: Simple flow diagram (`Schematic Map -> ? -> Satellite-Style View`)
- **Speaker Notes**: Highlight the core challenge: generating realistic textures without moving roads or buildings.

### Slide 4: Objectives
- **Bullets**: Curate aligned map–satellite pairs | Implement U-Net + PatchGAN Pix2Pix | Train efficiently on 6 GB GPU (AMP) | Deliver interactive web UI with comparison & history
- **Visual**: 4-step milestone graphic
- **Speaker Notes**: Walk through the project goals from dataset preparation to local web deployment.

### Slide 5: Existing System
- **Bullets**: Traditional GIS tools require manual styling | Unconditional GANs ignore spatial layout | L2/MSE regression produces blurry averages
- **Visual**: Comparison bullets (Rule-based vs. Unconditional vs. cGAN)
- **Speaker Notes**: Briefly explain why standard MSE regression or unconditional GANs are insufficient.

### Slide 6: Proposed System
- **Bullets**: Conditional Pix2Pix GAN guided by input map | Skip connections preserve street geometry | Combined Adversarial + L1 loss | Interactive React + Starlette/Uvicorn web workspace
- **Visual**: High-level pipeline (`Upload -> Preprocess -> Pix2Pix -> Compare & Download`)
- **Speaker Notes**: Present TerraVision AI as a complete end-to-end solution.

### Slide 7: System Architecture
- **Bullets**: React 19 + TypeScript frontend | Starlette/Uvicorn REST API | PyTorch Generator inference (`torch.inference_mode`) | SQLite history database
- **Visual**: Mermaid flowchart from `docs/SYSTEM_ARCHITECTURE.md`
- **Speaker Notes**: Trace a single request from drag-and-drop upload to SQLite persistence and download.

### Slide 8: Dataset
- **Bullets**: `Pix2PixHD_YandexMaps` (50 aligned pairs, MIT License) | Raw `2940×2940` $\to$ `256×256` RGB | Reproducible `40 / 5 / 5` split (`seed=42`) | Synchronized jitter & flip augmentation
- **Visual**: `outputs/dataset_preview/dataset_contact_sheet.png`
- **Speaker Notes**: Emphasize strict 1:1 spatial alignment and synchronized augmentation.

### Slide 9: Pix2Pix Overview
- **Bullets**: Conditional GAN (`G: x -> y`) | Two-player min-max optimization | Adversarial loss for realism + L1 loss for structure
- **Visual**: Pix2Pix cGAN block diagram
- **Speaker Notes**: Explain how conditioning both G and D on the input map enforces layout fidelity.

### Slide 10: U-Net Generator
- **Bullets**: `54,414,019` trainable parameters | 8 encoder + 7 decoder blocks | Skip connections copy spatial edges | `Dropout(0.5)` + `Tanh` output
- **Visual**: U-Net encoder-decoder skip-connection diagram
- **Speaker Notes**: Explain why skip connections prevent loss of road corners at the 1×1 bottleneck.

### Slide 11: PatchGAN Discriminator
- **Bullets**: `2,768,705` trainable parameters | Concatenated `[Map, Satellite]` (`6×256×256`) | Outputs `30×30` grid of `70×70` patch scores | Encourages crisp local textures
- **Visual**: `70×70` PatchGAN receptive-field grid diagram
- **Speaker Notes**: Contrast full-image scalar discriminator vs. PatchGAN local texture critic.

### Slide 12: Training Methodology
- **Bullets**: 100 epochs, `batch_size=4`, Adam (`lr=0.0002`, `betas=(0.5, 0.999)`) | CUDA AMP (`GradScaler`) on RTX 3050 (`0.86 GB` VRAM) | Alternating D (`detach`) & G updates | Multi-tier checkpointing
- **Visual**: `outputs/training_plots/training_curves.png`
- **Speaker Notes**: Highlight fast `~3.5–4.3 min` 100-epoch training and `fake.detach()` gradient isolation.

### Slide 13: Implementation
- **Bullets**: Modular Python packages (`models/`, `training/`, `inference/`, `evaluation/`) | Starlette/Uvicorn REST API (`backend/api.py`) | Reusable validation & SQLite CRUD (`app/utils/`)
- **Visual**: Clean repository folder tree
- **Speaker Notes**: Emphasize clean separation of ML pipeline, API, and frontend.

### Slide 14: Application UI
- **Bullets**: Gemini-inspired minimal React + Tailwind workspace | Collapsible sidebar, New Generation, History, Model | Draggable before/after comparison slider | PNG/JPEG download & CPU/CUDA toggle
- **Visual**: Live demo or UI workflow screenshot/diagram
- **Speaker Notes**: Explain the user flow: Upload $\to$ Generate $\to$ Compare $\to$ Download $\to$ History.

### Slide 15: Results (Baseline vs. Phase 7 Experiment 01)
- **Bullets**: Baseline (`L1=100`): PSNR `15.57 dB`, SSIM `0.1674`, MAE `0.1315` | Exp 01 (`L1=200`): PSNR **`16.08 dB`**, SSIM **`0.1833`**, MAE **`0.1218`** | Checkerboard noise strongly reduced (`18.jpg`: `+1.47 dB`)
- **Visual**: `experiments/phase7/comparisons/baseline_vs_exp01.png`
- **Speaker Notes**: Walk through both quantitative gains and visual artifact reduction on `18.jpg` and `8.jpg`.

### Slide 16: Evaluation Metrics
- **Bullets**: PSNR (`16.08 dB`) measures pixel fidelity | SSIM (`0.1833`) measures structural similarity | MAE (`0.1218`) measures average pixel error | FID omitted due to small test set (`n=5`)
- **Visual**: Comparison bar chart or metrics table from `docs/FINAL_RESULTS.md`
- **Speaker Notes**: Explain why visual inspection is paired with PSNR/SSIM/MAE.

### Slide 17: Limitations
- **Bullets**: Small dataset (`40` training pairs) | Sparse map areas lack explicit water cues (`16.jpg`) | Fixed `256×256` native output | Generates AI satellite-style approximations, not real imagery
- **Visual**: Example highlight on `16.jpg` left shoreline
- **Speaker Notes**: Be transparent about dataset scale and research boundaries.

### Slide 18: Future Scope
- **Bullets**: Tile `2940×2940` raw scenes into `1,000+` patches | Replace `ConvTranspose2d` with resize-convolution | Add perceptual (LPIPS) loss | Cloud deployment & `512×512` resolution
- **Visual**: 4-item roadmap icons
- **Speaker Notes**: Present concrete, realistic next engineering steps.

### Slide 19: Conclusion
- **Bullets**: Complete end-to-end Pix2Pix system implemented & verified | Phase 7 controlled tuning improved PSNR, SSIM, MAE, and visual quality | Clean, reproducible web app ready for demonstration
- **Visual**: Final summary card (`16.08 dB` PSNR | `0.1833` SSIM | `0.1218` MAE)
- **Speaker Notes**: Wrap up key achievements across Phases 1–8.

### Slide 20: Thank You
- **Bullets**: Thank you! | Questions & Live Demonstration | Repository: `github.com/adisingh592/Terravision_ai`
- **Visual**: Minimal TerraVision AI closing slide
- **Speaker Notes**: Invite panel questions and transition to live demo.
