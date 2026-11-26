"""
generate_reference_pdf.py
TerraVision AI - Generates a clean, multi-page PDF reference document
covering all datasets researched/used, model origins, architecture details,
training runs, evaluation metrics, tech stack, and embedded visual figures.

Output: docs/TerraVision_AI_Dataset_and_Model_Reference.pdf
"""

import os
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(PROJECT_ROOT, "docs", "TerraVision_AI_Dataset_and_Model_Reference.pdf")


def add_text_page(pdf, title, subtitle, sections):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.axis("off")

    y = 0.98
    ax.text(0.0, y, title, fontsize=16, fontweight="bold", color="#1A202C", va="top")
    y -= 0.032
    if subtitle:
        ax.text(0.0, y, subtitle, fontsize=9.5, color="#4A5568", va="top")
        y -= 0.025

    ax.plot([0, 1], [y, y], color="#4285F4", linewidth=1.5, transform=ax.transAxes)
    y -= 0.025

    for sec_title, lines in sections:
        if y < 0.08:
            break
        ax.text(0.0, y, sec_title, fontsize=11.5, fontweight="bold", color="#1967D2", va="top")
        y -= 0.024
        for item in lines:
            wrapped = textwrap.wrap(item, width=98)
            for wline in wrapped:
                if y < 0.04:
                    break
                ax.text(0.015, y, wline, fontsize=8.8, color="#202124", va="top", family="sans-serif")
                y -= 0.0185
            y -= 0.004
        y -= 0.012

    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def add_image_page(pdf, title, caption, img_rel_path):
    img_path = os.path.join(PROJECT_ROOT, img_rel_path)
    if not os.path.isfile(img_path):
        return
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.suptitle(title, fontsize=14, fontweight="bold", color="#1A202C", y=0.96)
    ax = fig.add_axes([0.05, 0.08, 0.90, 0.84])
    ax.axis("off")
    img = mpimg.imread(img_path)
    ax.imshow(img)
    fig.text(0.5, 0.04, caption, ha="center", va="center", fontsize=9, color="#4A5568")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def build_pdf():
    os.makedirs(os.path.dirname(PDF_PATH), exist_ok=True)
    with PdfPages(PDF_PATH) as pdf:
        # Page 1: Project Overview & Dataset Sources
        add_text_page(
            pdf,
            "TerraVision AI — Complete Dataset, Model & Architecture Reference",
            "Schematic-to-Satellite-Style Image Renderer Using Conditional GANs (Phases 1–8)",
            [
                ("1. Project Overview", [
                    "• TerraVision AI converts 2D schematic land-use and road maps into AI-generated satellite-style visualizations while preserving street layout, intersections, and building footprints.",
                    "• Note: Outputs are synthetic satellite-style visualizations learned from paired examples, not real earth-observation satellite imagery.",
                ]),
                ("2. Primary Dataset Used", [
                    "• Dataset Name: Pix2PixHD_YandexMaps (Curated Paired Schematic Map & Satellite Subset).",
                    "• Source URL: https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps",
                    "• License: MIT License (as published on Hugging Face).",
                    "• Why Selected: The original UC Berkeley Pix2Pix maps.tar.gz server suffered severe throttling and TCP resets; Pix2PixHD_YandexMaps offered fast CloudFront CDN hosting, 100% pixel-aligned pairs, and 2940x2940 RGB resolution.",
                    "• Composition: 50 paired images (100 files total; 93.24 MB raw: 17.03 MB maps + 76.21 MB satellites); 0 corrupted images.",
                    "• Splits (seed=42, resized to 256x256 RGB): 40 Train (80%), 5 Validation (10%), 5 Held-Out Test (10%: 2.jpg, 8.jpg, 16.jpg, 18.jpg, 41.jpg).",
                    "• Preprocessing & Augmentation: Train split uses synchronized 286->256 random crop + horizontal/vertical flips (p=0.5); Val/Test use deterministic 256x256 resize. All tensors normalized to [-1.0, 1.0].",
                ]),
                ("3. All Datasets Investigated & Compared (Phase 2)", [
                    "1) Pix2PixHD_YandexMaps (SELECTED - 9.8/10): 50 aligned pairs, 2940x2940, MIT License, true schematic maps + satellite.",
                    "2) Google Maps / Satellite (Isola et al., UC Berkeley - 8.5/10): http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/maps.tar.gz | 2,194 pairs, 1200x600 (~250 MB). Rejected due to server throttling & connection drops.",
                    "3) DeepGlobe Land Cover (CVPR 2018 - 7.5/10): Kaggle balraj98/deepglobe-land-cover-classification-dataset | 1,146 images, 2448x2448 (~3.5 GB), CC BY-NC-SA 4.0. Contains segmentation masks, not schematic street maps.",
                    "4) LandCover.ai (7.0/10): 512x512 (~1.4 GB), 4 semantic classes; lacks cartographic schematic styling.",
                    "5) Massachusetts Roads (Mnih, 2013 - 6.5/10): https://www.cs.toronto.edu/~vmnih/data/ | 1,171 images, 1500x1500 (~1.5 GB). Binary road masks only.",
                    "6) Inria Aerial Image Labeling (5.5/10): https://project.inria.fr/aerialimagelabeling/ | 360 images, 5000x5000 (~20 GB). Binary building footprints only.",
                    "7) SpaceNet 1-8 (5.0/10): AWS S3 s3://spacenet-dataset/ | 30-100+ GB GeoTIFF + GeoJSON requiring complex GIS rasterization.",
                ]),
            ],
        )

        # Page 2: Model Origin & Complete Architecture
        add_text_page(
            pdf,
            "Model Origin, Architecture & Training Details",
            "Custom PyTorch Implementation Based on Pix2Pix (Isola et al., CVPR 2017)",
            [
                ("4. Where the Model Came From", [
                    "• Theoretical Reference: Pix2Pix Conditional GAN (Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros — 'Image-to-Image Translation with Conditional Adversarial Networks', CVPR 2017) + U-Net (Ronneberger et al., 2015).",
                    "• Implementation Origin: Built from scratch in PyTorch inside models/ (generator.py, discriminator.py, losses.py, optimizers.py, config.py) — no external pre-trained weights were downloaded. Weights were normal-initialized (mean=0.0, std=0.02) and trained locally on GPU.",
                ]),
                ("5. Generator Architecture — U-Net 256 (54,414,019 Params)", [
                    "• Input/Output Shape: [Batch, 3, 256, 256] -> [Batch, 3, 256, 256] (Tanh bounded to [-1.0, 1.0]).",
                    "• Encoder (8 blocks, Conv2d k=4 s=2 p=1 + BatchNorm2d [except e1] + LeakyReLU(0.2)): 3 -> 64 -> 128 -> 256 -> 512 -> 512 -> 512 -> 512 -> 512 (1x1 bottleneck).",
                    "• Decoder (7 blocks, ConvTranspose2d k=4 s=2 p=1 + BatchNorm2d + Dropout(0.5 on d1-d3) + ReLU) + Skip Connections concatenating encoder activations (e7..e1) to preserve road edges and building corners.",
                    "• Final Output Layer: ConvTranspose2d(128 -> 3, k=4, s=2, p=1) + Tanh.",
                ]),
                ("6. Discriminator Architecture — 70x70 PatchGAN (2,768,705 Params)", [
                    "• Conditional Input: Channel-concatenated [Schematic Map, Candidate Satellite] = [Batch, 6, 256, 256].",
                    "• Layers: Conv(6->64, s=2) -> Conv(64->128, s=2) -> Conv(128->256, s=2) -> Conv(256->512, s=1) -> Conv(512->1, s=1).",
                    "• Output: [Batch, 1, 30, 30] raw logits; each cell evaluates a 70x70 local image patch. Used only during training (not loaded in web/CLI inference).",
                ]),
                ("7. Loss Functions, Optimizers & Hardware", [
                    "• Adversarial Loss: BCEWithLogitsLoss | Reconstruction Loss: L1Loss (MAE).",
                    "• Combined Generator Objective: Loss_G = Loss_G_adv + lambda_L1 * Loss_L1.",
                    "• Optimizers: Separate Adam optimizers for G and D (lr=0.0002, betas=(0.5, 0.999)).",
                    "• Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, CUDA 12.8, AMP Enabled), Intel i7-13650HX, 32 GB RAM.",
                ]),
                ("8. Training Runs, Metrics & Full-Stack Software", [
                    "• Baseline (Phase 5, lambda_L1=100.0): 100 epochs in 00:04:22 | Best Val L1: 0.2292 (Ep 73) | Test PSNR: 15.5732 dB | SSIM: 0.1674 | MAE: 0.1315. Saved: checkpoints/experiments/baseline/best_model.pth.",
                    "• Experiment 01 (Phase 7 Final Model, lambda_L1=200.0): 100 epochs in 00:03:36 | Best Val L1: 0.2299 (Ep 91) | Test PSNR: 16.0783 dB (+0.5051) | SSIM: 0.1833 (+0.0159) | MAE: 0.1218 (-0.0097). Saved: experiments/phase7/experiment_01/checkpoints/best_model.pth.",
                    "• Web Application Stack: Starlette 1.10.0 + Uvicorn 0.54.0 REST API (backend/api.py) + SQLite history (terravision_history.db) + React 19 + Vite 6 + TypeScript + Tailwind CSS v4 + Lucide React (frontend/), launched via run_terravision.bat.",
                ]),
            ],
        )

        # Page 3: Dataset Preview
        add_image_page(
            pdf,
            "Dataset Preview — Pix2PixHD_YandexMaps (Aligned Pairs)",
            "Sample aligned schematic map and satellite pairs from dataset/train/ (256x256 RGB).",
            os.path.join("outputs", "dataset_preview", "dataset_contact_sheet.png"),
        )

        # Page 4: Training Curves
        add_image_page(
            pdf,
            "Baseline 100-Epoch Training & Validation Curves",
            "Recorded on NVIDIA RTX 3050 6GB GPU with AMP enabled (outputs/training_plots/training_curves.png).",
            os.path.join("outputs", "training_plots", "training_curves.png"),
        )

        # Page 5: Phase 7 Visual Comparison
        add_image_page(
            pdf,
            "Phase 7 Test Set Comparison — Baseline vs. Experiment 01",
            "Held-out test set (5 images): Input Schematic, Ground Truth, Baseline (L1=100), and Experiment 01 (L1=200).",
            os.path.join("experiments", "phase7", "comparisons", "baseline_vs_exp01.png"),
        )

    print(f"[OK] PDF successfully created -> {PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
