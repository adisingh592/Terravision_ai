# TerraVision AI – Viva Questions & Answers

## A. Project Questions
1. **What is TerraVision AI?**  
   An AI-based schematic-to-satellite-style image translation system built with a Pix2Pix Conditional GAN (PyTorch) and a React + Starlette/Uvicorn web workspace.
2. **What problem does it solve?**  
   It converts abstract schematic street/land-use maps into intuitive satellite-style visualizations while preserving road and building layouts.
3. **Why did you choose this project?**  
   It combines practical computer vision (paired image-to-image translation), GPU-optimized deep learning, and full-stack software engineering.
4. **What is the input and output?**  
   Input: 256×256 RGB schematic map. Output: 256×256 RGB AI-generated satellite-style image.
5. **Does it generate real satellite photography?**  
   No. It synthesizes satellite-style imagery from learned visual patterns; it should not be used as real earth-observation data.
6. **What are the main limitations?**  
   Small dataset (40 training pairs), fixed 256×256 resolution, ambiguity on unmarked sparse regions (e.g., water bodies), and mild upsampling grid texture.

## B. AI & Model Questions
7. **What is a GAN?**  
   A Generative Adversarial Network pits a Generator ($G$) that synthesizes data against a Discriminator ($D$) that distinguishes real data from fake data.
8. **What is a Conditional GAN (cGAN)?**  
   A GAN where generation is conditioned on an observed input $x$ (our schematic map) rather than random noise alone, learning $G: x \to y$.
9. **What is Pix2Pix?**  
   A cGAN framework (Isola et al., CVPR 2017) for paired image-to-image translation using a U-Net Generator, PatchGAN Discriminator, and cGAN + L1 loss.
10. **Why use Pix2Pix instead of a plain CNN with MSE loss?**  
    Pure MSE/L1 regression averages plausible textures and produces blurry results; Pix2Pix's adversarial loss enforces sharp, realistic textures.
11. **What is a U-Net?**  
    An encoder-decoder CNN with symmetric skip connections between matching downsampling and upsampling resolutions.
12. **Why are skip connections critical in U-Net?**  
    Severe downsampling to a 1×1 bottleneck loses exact pixel coordinates of roads and buildings; skip connections shuttle low-level spatial edges directly to the decoder.
13. **What is PatchGAN?**  
    A convolutional discriminator that outputs an $N \times N$ grid (`30×30`) where each cell judges a `70×70` local patch as real or fake, enforcing sharp local textures.
14. **Why use two networks (Generator and Discriminator)?**  
    The Discriminator acts as a learned, adaptive perceptual critic that pushes the Generator toward realistic high-frequency detail.
15. **What is adversarial loss?**  
    Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`) measuring how well $D$ separates real pairs from fake pairs and how well $G$ fools $D$.
16. **What is L1 loss, and why L1 instead of L2?**  
    L1 is Mean Absolute Error ($\|y - G(x)\|_1$). Compared to L2 (MSE), L1 penalizes outliers linearly and produces noticeably sharper edges.
17. **Why combine adversarial loss and L1 loss?**  
    Adversarial loss drives realistic texture synthesis, while $\lambda_{L1} \cdot \mathcal{L}_{L1}$ anchors global color, building placement, and street layout.
18. **Why is `fake_sats.detach()` used when updating the Discriminator?**  
    Detaching stops gradients from flowing back through $G$ during $D$'s backward pass, keeping $D$ and $G$ optimization steps independent.
19. **Why use `Dropout(0.5)` in the U-Net decoder?**  
    It acts as regularization and stochasticity during training to prevent overfitting on our small 40-image training set.
20. **Why does the Generator end with `Tanh`?**  
    `Tanh` bounds outputs cleanly to `[-1.0, 1.0]`, matching our normalized ground-truth satellite tensors.

## C. Dataset Questions
21. **What dataset was used?**  
    `Pix2PixHD_YandexMaps` (MIT License) — 50 aligned schematic map and satellite pairs (`2940×2940` raw, resized to `256×256`).
22. **Why are paired images necessary for Pix2Pix?**  
    Pix2Pix computes pixel-wise L1 loss $\|y - G(x)\|_1$ and feeds concatenated `[x, y]` pairs to $D$, requiring exact 1:1 geometric alignment.
23. **How did you split the dataset?**  
    Reproducibly (`seed=42`) into 40 train (80%), 5 validation (10%), and 5 held-out test (10%).
24. **What data augmentation was applied?**  
    Synchronized `286→256` random jitter crop and synchronized horizontal/vertical flips (`p=0.5`) applied identically to both map and satellite.
25. **Why can vertical flip be used on satellite maps?**  
    Top-down overhead imagery has no fixed "up" orientation, so vertical flips preserve physical realism while doubling effective orientation diversity.

## D. Training Questions
26. **How was the model trained?**  
    For 100 epochs with `batch_size=4`, dual Adam optimizers (`lr=0.0002`, `betas=(0.5, 0.999)`), and CUDA AMP on an RTX 3050 6GB GPU.
27. **What is an epoch vs. a batch?**  
    A batch (`4` pairs) is one forward/backward update; one epoch (`10` batches) is one full pass over all 40 training pairs.
28. **Why is Adam `beta1` set to `0.5` instead of `0.9`?**  
    Lower momentum (`0.5`) stabilizes adversarial min-max training and reduces oscillations in GANs.
29. **What is overfitting, and how did you monitor it?**  
    Overfitting occurs when $G$ memorizes training pairs without generalizing. We tracked holdout Validation L1 every epoch and saved `best_model.pth` at minimum validation L1.
30. **What is a checkpoint?**  
    A `.pth` file serializing model weights, optimizer states, AMP scalers, and epoch index for inference or resuming interrupted training.
31. **What is AMP (Automatic Mixed Precision)?**  
    Using FP16 Tensor Core operations (`torch.amp.autocast`) with `GradScaler` to cut VRAM usage (~`0.86 GB` allocated) and accelerate training without underflow.

## E. Evaluation Questions
32. **What is PSNR?**  
    Peak Signal-to-Noise Ratio (dB), measuring logarithmic pixel-level fidelity (higher is better; `16.08 dB` in Phase 7 Exp 01).
33. **What is SSIM?**  
    Structural Similarity Index (`0` to `1`), comparing luminance, contrast, and local structure (higher is better; `0.1833` in Exp 01).
34. **What is MAE?**  
    Mean Absolute Error across normalized `[0, 1]` pixels (lower is better; `0.1218` in Exp 01).
35. **Why didn't you report FID?**  
    Fréchet Inception Distance requires thousands of samples (`>= 2,048`) to estimate feature covariance reliably; with `5` test images it would be statistically invalid.
36. **Why can a higher PSNR still look worse visually?**  
    PSNR rewards smooth pixel averages; an overly blurry image can score higher PSNR while lacking crisp textures. That is why we evaluate both metrics and 4-column visual grids.

## F. Application Questions
37. **Why use React + TypeScript instead of keeping only Streamlit?**  
    React + Tailwind CSS enables a responsive, Gemini-inspired workspace with smooth state transitions, collapsible sidebar, and custom pointer-draggable comparison slider.
38. **Why use Starlette/Uvicorn for the backend?**  
    Starlette/Uvicorn provides a fast, lightweight ASGI HTTP server already installed in `.venv` that wraps PyTorch inference without blocking the event loop (`run_in_threadpool`).
39. **How does the frontend communicate with the backend?**  
    Via REST endpoints (`/api/model`, `/api/generate`, `/api/history`, `/api/history/{id}/download`) using `fetch` and `FormData`.
40. **Is the Discriminator loaded during web inference?**  
    No. Only the 54.4M-parameter U-Net Generator is loaded (`torch.inference_mode()`), saving VRAM and latency (`0.02–0.25s` per image).
41. **Why store file paths in SQLite instead of image BLOBs?**  
    Keeping images on disk and storing metadata/paths in SQLite keeps the database fast, lightweight, and easy to inspect.

## G. Advanced & Phase 7 Questions
42. **What weakness did you fix in Phase 7, and how?**  
    Baseline (`L1=100`) produced spotted checkerboard artifacts on uniform regions (`18.jpg`). Increasing `lambda_l1` to `200.0` suppressed those artifacts and improved PSNR (`+0.51 dB`), SSIM (`+0.0159`), and MAE (`-0.0097`).
43. **How would you eliminate checkerboard artifacts completely in future work?**  
    Replace `ConvTranspose2d` in the U-Net decoder with bilinear `nn.Upsample` + `nn.Conv2d` (resize-convolution).
44. **How could you expand the 50-image dataset without downloading more data?**  
    Tile the raw `2940×2940` images into non-overlapping `256×256` or `512×512` patches, yielding 1,000+ aligned training pairs.
45. **How does the app handle CUDA Out-of-Memory or missing GPU?**  
    Users can switch Compute Device (`Auto` / `CUDA` / `CPU`) in Settings, and `backend/api.py` + `app/utils/model_loader.py` catch `OutOfMemoryError`, clear CUDA cache, and support `CPU` fallback.
