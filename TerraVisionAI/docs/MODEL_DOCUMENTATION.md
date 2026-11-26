# TerraVision AI – Model Documentation (Viva & Technical Guide)

## 1. Overview
TerraVision AI performs **paired image-to-image translation**: converting an abstract schematic land-use/road map into an AI-generated satellite-style image that preserves the input spatial layout.

## 2. Generative Adversarial Networks (GAN) & Conditional GAN (cGAN)
- A standard **GAN** trains two competing networks: a **Generator ($G$)** that creates synthetic images from random noise, and a **Discriminator ($D$)** that distinguishes real images from fake ones.
- A **Conditional GAN (cGAN)** conditions generation on an observed input image $x$ (our schematic map) rather than pure noise, learning $G: x \to y$.

## 3. Pix2Pix Framework
**Pix2Pix** (Isola et al., CVPR 2017) is a general-purpose cGAN architecture for aligned image pairs $(x, y)$. It pairs a U-Net Generator with a PatchGAN Discriminator and combines adversarial loss with an L1 pixel reconstruction penalty.

## 4. Generator & U-Net with Skip Connections (`models/generator.py`)
- **Structure**: 8 encoder downsampling layers (`Conv2d`, stride 2) compress `3×256×256` down to a `512×1×1` bottleneck, followed by 7 decoder upsampling layers (`ConvTranspose2d`, stride 2) and a final `Tanh` layer outputting `3×256×256` in `[-1, 1]`. Total parameters: **`54,414,019`**.
- **Why Skip Connections?**: Bottleneck compression loses fine pixel coordinates (road edges, building corners). Skip connections concatenate each encoder layer's feature map directly onto the matching decoder layer, preserving exact street geometry while synthesizing satellite-style textures.
- **Regularization**: `Dropout(0.5)` is applied in early decoder blocks to reduce overfitting on small datasets.

## 5. Discriminator & 70×70 PatchGAN (`models/discriminator.py`)
- **Structure**: Takes channel-concatenated `[Map, Satellite]` (`6×256×256`) and outputs a `1×30×30` grid of raw logits (**`2,768,705` parameters**).
- **Why PatchGAN?**: Instead of a single real/fake score for the whole image, each cell in the `30×30` output corresponds to a `70×70` receptive field patch. This forces the Generator to produce sharp local textures across every region of the map.

## 6. Loss Functions & Combined Objective (`models/losses.py`)
1. **Adversarial Loss (`BCEWithLogitsLoss`)**:
   - Discriminator minimizes: $\mathcal{L}_D = \frac{1}{2}\left[\text{BCE}(D(x, y), 1) + \text{BCE}(D(x, G(x)), 0)\right]$
   - Generator minimizes: $\mathcal{L}_{G,\text{adv}} = \text{BCE}(D(x, G(x)), 1)$
2. **L1 Reconstruction Loss (`L1Loss`)**:
   - $\mathcal{L}_{L1} = \| y - G(x) \|_1$ — preferred over L2 (MSE) because L1 reduces blurry averaging.
3. **Combined Generator Objective**:
   $$\mathcal{L}_G = \mathcal{L}_{G,\text{adv}} + \lambda_{L1} \cdot \mathcal{L}_{L1}$$
   - Baseline used $\lambda_{L1} = 100.0$; Phase 7 Experiment 01 improved structural quality with $\lambda_{L1} = 200.0$.

## 7. Training & Inference Process
- **Training (`training/train.py`)**: Alternating updates (`D` updated with `fake_sats.detach()` so gradients do not leak into `G`, then `G` updated) using dual Adam optimizers (`lr=0.0002`, `betas=(0.5, 0.999)`) and CUDA Automatic Mixed Precision (`torch.amp`).
- **Inference (`inference/predict.py`, `app/utils/generation.py`)**: Loads **only** the Generator inside `torch.inference_mode()`. Input is resized to `256×256`, normalized to `[-1, 1]`, passed through `G`, and denormalized back to `[0, 255]` RGB.

## 8. Model Limitations
- Trained on `40` images at `256×256` resolution; generates AI satellite-style approximations rather than real earth-observation imagery.
- `ConvTranspose2d` decoder layers can introduce subtle grid/checkerboard textures on large flat surfaces (significantly reduced, though not completely eliminated, in Experiment 01).
