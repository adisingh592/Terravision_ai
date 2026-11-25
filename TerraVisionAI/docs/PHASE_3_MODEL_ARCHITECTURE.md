# TerraVision AI – Phase 3 Model Architecture Report

**Project**: TerraVision AI – Schematic-to-Satellite Style Renderer  
**Phase**: Phase 3 – Model Architecture Implementation  
**Date**: November 24, 2026  
**Status**: Completed and 100% Verified  

---

## 1. What is Pix2Pix?

**Pix2Pix** is a landmark deep learning framework designed for **paired image-to-image translation**, introduced by Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, and Alexei A. Efros at CVPR 2017 (*"Image-to-Image Translation with Conditional Adversarial Networks"*).

Unlike traditional Generative Adversarial Networks (GANs) that generate synthetic imagery from random noise vectors ($z \sim \mathcal{N}(0, I)$), Pix2Pix is a **conditional GAN (cGAN)**. It learns a conditional mapping from an observed input image $x$ (in our case, a schematic land-use/street map) to an output image $y$ (a realistic satellite view):
$$G: \{x, z\} \to y$$

---

## 2. Why Pix2Pix was Selected for TerraVision AI

Standard CNN-based regression models trained solely with Mean Squared Error (MSE / L2 loss) or Mean Absolute Error (MAE / L1 loss) suffer from the **"regression to the mean"** problem. When multiple realistic pixel arrangements are plausible (e.g., different tree textures, roof shingles, or asphalt variations), L2 loss minimizes error by averaging all plausible outcomes, resulting in blurry, unnatural images.

Pix2Pix overcomes this limitation through a dual objective:
1. **Adversarial Training**: The Generator is forced to synthesize crisp, high-frequency textures that can fool a Discriminator trained to spot fake features.
2. **Conditional Guidance**: By conditioning both the Generator and the Discriminator on the input schematic map, the model preserves exact spatial alignments (road widths, intersection locations, riverbanks) rather than hallucinating arbitrary layouts.

---

## 3. GAN Fundamentals: Generator vs. Discriminator

A Generative Adversarial Network operates as a two-player min-max game:
- **The Generator ($G$)**: Acts as an artist or counterfeiter. Its job is to take the schematic map and synthesize an authentic-looking satellite photograph that matches the exact layout.
- **The Discriminator ($D$)**: Acts as an inspector or critic. Its job is to examine paired inputs $(x, y)$ and distinguish whether the satellite image $y$ is a genuine aerial photo (Label = 1.0) or an artificial creation produced by $G$ (Label = 0.0).
- **The Dynamic**: Over training epochs, the Discriminator gets better at spotting subtle visual flaws, pushing the Generator to synthesize increasingly realistic textures, lighting, and architectural details.

```
       [Input Schematic Map]
          |              \
          v               \ (Conditional Guidance)
    +-----------+          \
    | Generator |           v
    +-----------+      +---------------+
          |            |               |
          v            | Discriminator | ---> Real / Fake Patch Scores
    [Synthetic Sat] -> |               |
                       +---------------+
                               ^
                              / (Conditional Guidance)
                             /
              [Real Target Sat]
```

---

## 4. Generator Architecture: U-Net Explained

The Generator converts a 3-channel schematic map $[3, 256, 256]$ into a 3-channel satellite image $[3, 256, 256]$. It is implemented in `models/generator.py` using the **U-Net** architecture.

A standard autoencoder compresses the image through progressively smaller layers down to a low-dimensional bottleneck (e.g., $1 \times 1$). While the bottleneck captures high-level global context (e.g., "this is an urban zone near a coastline"), much of the fine spatial information—such as the exact pixel coordinates of an alleyway or building corner—is irretrievably lost during severe downsampling.

### The U-Net Solution
U-Net incorporates **skip connections** between mirrored layers of the encoder and decoder. Low-level geometric coordinates bypass the information bottleneck and are concatenated directly into the upsampling layers, allowing the network to retain pinpoint spatial accuracy.

---

## 5. Layer-by-Layer U-Net Breakdown

The U-Net consists of 8 Encoder (Downsampling) stages, 1 Bottleneck, and 7 Decoder (Upsampling) stages followed by a final output layer:

### Encoder (Downsampling Path)
Each encoder block uses a $4 \times 4$ convolution with `stride=2` and `padding=1`, halving spatial dimensions:
- **e1**: $\text{Conv}(3 \to 64)$ + $\text{LeakyReLU}(0.2)$ $\to [B, 64, 128, 128]$ *(No BatchNorm on first layer)*
- **e2**: $\text{Conv}(64 \to 128)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2)$ $\to [B, 128, 64, 64]$
- **e3**: $\text{Conv}(128 \to 256)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2)$ $\to [B, 256, 32, 32]$
- **e4**: $\text{Conv}(256 \to 512)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2)$ $\to [B, 512, 16, 16]$
- **e5**: $\text{Conv}(512 \to 512)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2)$ $\to [B, 512, 8, 8]$
- **e6**: $\text{Conv}(512 \to 512)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2)$ $\to [B, 512, 4, 4]$
- **e7**: $\text{Conv}(512 \to 512)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2)$ $\to [B, 512, 2, 2]$
- **e8 (Bottleneck)**: $\text{Conv}(512 \to 512)$ + $\text{ReLU}$ $\to [B, 512, 1, 1]$

### Decoder (Upsampling Path with Skip Connections)
Each decoder block uses a $4 \times 4$ transposed convolution (`stride=2`, `padding=1`) to double spatial dimensions, followed by concatenation with the mirrored encoder skip connection:
- **d1**: $\text{Deconv}(512 \to 512)$ + $\text{BatchNorm}$ + $\text{Dropout}(0.5)$ + $\text{ReLU} \to [B, 512, 2, 2]$  
  *Skip from e7* $\to \text{Concat}[512, 512] \to [B, 1024, 2, 2]$
- **d2**: $\text{Deconv}(1024 \to 512)$ + $\text{BatchNorm}$ + $\text{Dropout}(0.5)$ + $\text{ReLU} \to [B, 512, 4, 4]$  
  *Skip from e6* $\to \text{Concat}[512, 512] \to [B, 1024, 4, 4]$
- **d3**: $\text{Deconv}(1024 \to 512)$ + $\text{BatchNorm}$ + $\text{Dropout}(0.5)$ + $\text{ReLU} \to [B, 512, 8, 8]$  
  *Skip from e5* $\to \text{Concat}[512, 512] \to [B, 1024, 8, 8]$
- **d4**: $\text{Deconv}(1024 \to 512)$ + $\text{BatchNorm}$ + $\text{ReLU} \to [B, 512, 16, 16]$  
  *Skip from e4* $\to \text{Concat}[512, 512] \to [B, 1024, 16, 16]$
- **d5**: $\text{Deconv}(1024 \to 256)$ + $\text{BatchNorm}$ + $\text{ReLU} \to [B, 256, 32, 32]$  
  *Skip from e3* $\to \text{Concat}[256, 256] \to [B, 512, 32, 32]$
- **d6**: $\text{Deconv}(512 \to 128)$ + $\text{BatchNorm}$ + $\text{ReLU} \to [B, 128, 64, 64]$  
  *Skip from e2* $\to \text{Concat}[128, 128] \to [B, 256, 64, 64]$
- **d7**: $\text{Deconv}(256 \to 64)$ + $\text{BatchNorm}$ + $\text{ReLU} \to [B, 64, 128, 128]$  
  *Skip from e1* $\to \text{Concat}[64, 64] \to [B, 128, 128, 128]$
- **Final Output Stage**: $\text{Deconv}(128 \to 3)$ + $\text{Tanh}() \to [B, 3, 256, 256]$

The $\text{Tanh}$ activation normalizes output RGB color channels strictly between $[-1.0, 1.0]$.

---

## 6. Discriminator Architecture: PatchGAN Explained

The Discriminator is implemented in `models/discriminator.py` as a **$70 \times 70$ PatchGAN**.

### What makes PatchGAN different from standard discriminators?
A conventional GAN discriminator outputs a single probability score for the whole image (e.g., $0.85 = \text{Real}$). In contrast, PatchGAN maps the input to an $N \times N$ spatial grid of scores (specifically, $30 \times 30$). Each element in the $30 \times 30$ output matrix has an effective receptive field of $70 \times 70$ pixels in the original input image.

### Why is this crucial for TerraVision AI?
1. **Focus on High Frequencies**: While L1 loss handles overall low-frequency spatial correctness (ensuring water is blue and roads run in the right direction), PatchGAN focuses on high-frequency details (ensuring asphalt has realistic texture and building rooftops have crisp boundaries).
2. **Computational Efficiency**: A $70 \times 70$ patch discriminator has significantly fewer parameters than a full-image discriminator, enabling fast training and lower VRAM consumption on our RTX 3050 GPU.

### Discriminator Layers:
Input is the concatenation of the schematic map and candidate satellite image along the channel dimension $[B, 6, 256, 256]$:
- **Layer 1**: $\text{Conv}(6 \to 64, k=4, s=2, p=1)$ + $\text{LeakyReLU}(0.2) \to [B, 64, 128, 128]$
- **Layer 2**: $\text{Conv}(64 \to 128, k=4, s=2, p=1)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2) \to [B, 128, 64, 64]$
- **Layer 3**: $\text{Conv}(128 \to 256, k=4, s=2, p=1)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2) \to [B, 256, 32, 32]$
- **Layer 4**: $\text{Conv}(256 \to 512, k=4, s=1, p=1)$ + $\text{BatchNorm}$ + $\text{LeakyReLU}(0.2) \to [B, 512, 31, 31]$
- **Layer 5 (Output)**: $\text{Conv}(512 \to 1, k=4, s=1, p=1) \to [B, 1, 30, 30]$ (Raw logits)

---

## 7. Mathematical Loss Functions

The loss functions are implemented in `models/losses.py`:

### 1. Discriminator Loss ($\mathcal{L}_D$)
The Discriminator evaluates real pairs and fake pairs using Binary Cross-Entropy with Logits (`nn.BCEWithLogitsLoss`):
$$\mathcal{L}_D = \frac{1}{2} \Big( \mathbb{E}_{x, y} \big[ \log D(x, y) \big] + \mathbb{E}_{x} \big[ \log (1 - D(x, G(x))) \big] \Big)$$

### 2. Generator Loss ($\mathcal{L}_G$)
The Generator's objective is a weighted combination of adversarial deception and pixel-level L1 reconstruction:
$$\mathcal{L}_{G,\text{adv}} = \mathbb{E}_{x} \big[ -\log D(x, G(x)) \big]$$
$$\mathcal{L}_{L1} = \mathbb{E}_{x, y} \big[ \| y - G(x) \|_1 \big]$$
$$\mathcal{L}_G = \mathcal{L}_{G,\text{adv}} + \lambda_{L1} \cdot \mathcal{L}_{L1}$$
Where $\lambda_{L1} = 100.0$. The $100\times$ weighting ensures that structural map geometry is strictly obeyed while adversarial feedback refines local photorealism.

---

## 8. Optimizers Configuration

Implemented in `models/optimizers.py`:
- Two separate **Adam** optimizers are initialized for the Generator and Discriminator.
- **Learning Rate**: $\alpha = 0.0002$
- **Betas**: $\beta_1 = 0.5, \beta_2 = 0.999$
- *Why $\beta_1 = 0.5$ instead of 0.9?* In GAN optimization, momentum from a high $\beta_1$ can cause oscillations and mode collapse. Lowering $\beta_1$ to 0.5 stabilizes adversarial equilibrium.

---

## 9. Parameter Counts and Memory Footprint

Executing `tests/model_summary.py` on the NVIDIA RTX 3050 6GB GPU produced the following verified specifications:

| Model Component | Architecture | Input Shape | Output Shape | Parameters | Trainable? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Generator** | U-Net 256 | $[B, 3, 256, 256]$ | $[B, 3, 256, 256]$ | **54,414,019** | Yes (100%) |
| **Discriminator** | 70x70 PatchGAN | $[B, 6, 256, 256]$ | $[B, 1, 30, 30]$ | **2,768,705** | Yes (100%) |
| **Total System** | Pix2Pix cGAN | — | — | **57,182,724** | **100% Trainable** |

- **Estimated Model Memory**: $\sim 218 \text{ MB}$ (FP32 weights).
- **VRAM Utilization on RTX 3050 (6.00 GB)**: Easily accommodates batch sizes of $4$ to $16$ during Phase 4 training without Out-Of-Memory (OOM) risks.

---

## 10. Comprehensive Verification & Test Results

All verification tests were executed via `.venv\Scripts\python.exe`:

### Test Suite Results (`tests/test_models.py`)

| Test Case | Target Device | Verified Specification | Status |
| :--- | :---: | :--- | :---: |
| **Generator Output Shape** | CPU | Input $[2, 3, 256, 256] \to$ Output $[2, 3, 256, 256]$, Tanh bounded $[-1, 1]$ | **PASSED** |
| **Discriminator Output Shape** | CPU | Input $[2, 6, 256, 256] \to$ Patch Grid $[2, 1, 30, 30]$ | **PASSED** |
| **Loss Numerical Stability** | CPU | Discriminator & Generator losses are finite, non-NaN, non-Inf | **PASSED** |
| **Optimizer Initialization** | CPU | Adam parameters assigned with $\text{lr}=0.0002, \beta_1=0.5$ | **PASSED** |
| **Generator Output Shape** | CUDA GPU | GPU tensor creation and forward pass without memory error | **PASSED** |
| **Discriminator Output Shape** | CUDA GPU | Concatenated 6-channel GPU tensor produces $[2, 1, 30, 30]$ patch grid | **PASSED** |
| **Loss Numerical Stability** | CUDA GPU | CUDA loss calculations are finite, non-negative, and stable | **PASSED** |
| **Optimizer Initialization** | CUDA GPU | CUDA parameters tracked cleanly by Adam optimizers | **PASSED** |

**Summary**: **8 / 8 Tests Passed (100% Success Rate)**.

### Forward Pass Test (`tests/test_forward_pass.py`)
- Full forward flow verified end-to-end:
  $$\text{Input Map } [1, 3, 256, 256] \to G \to \text{Synthetic Satellite } [1, 3, 256, 256] \to D \to \text{Patch Logits } [1, 1, 30, 30]$$
- Average Discriminator Real Logit: `-0.0069`
- Average Discriminator Fake Logit: `-0.0071`
- Generator L1 Reconstruction Loss: `0.6819`
- Total Generator Loss ($\lambda=100$): `68.8857`
- Verification visual saved to [outputs/model_verification/forward_pass_test.png](file:///G:/genai%20project/outputs/model_verification/forward_pass_test.png).

---

## 11. Known Limitations & Architectural Notes

1. **Untrained Generator Output**: As expected for randomly initialized weights, running inference prior to Phase 4 produces neural noise rather than photorealistic satellite scenes.
2. **Fixed Resolution**: The U-Net architecture is optimized for $256 \times 256$ inputs. While it can run on arbitrary resolutions that are powers of 2, higher resolutions (e.g., $512 \times 512$ or $1024 \times 1024$) require either additional encoder/decoder stages or tiling/sliding-window inference.

---

## 12. Preview of Phase 4 (Next Phase)

With Phase 1 (Environment), Phase 2 (Dataset), and Phase 3 (Model Architecture) complete and verified, the project advances to **Phase 4: Model Training and Optimization**:
1. Implement the PyTorch custom `Dataset` and `DataLoader` for loading processed paired images from `dataset/train/` and `dataset/validation/`.
2. Implement data augmentation (random horizontal flip, random jitter scaling $286 \to 256$).
3. Construct the adversarial training loop with alternating Discriminator and Generator backpropagation steps.
4. Implement automatic checkpoint saving (`checkpoints/generator_epoch_*.pth` and `checkpoints/discriminator_epoch_*.pth`).
5. Track loss curves (Discriminator Loss, Generator Adversarial Loss, L1 Reconstruction Loss) in `logs/`.
