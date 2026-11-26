"""
generate_report_diagrams.py
Generates clean, high-resolution academic diagrams for the TerraVision AI Capstone Report:
1. System Workflow Flowchart (outputs/report_figures/system_flowchart.png)
2. Pix2Pix U-Net + PatchGAN Architecture Diagram (outputs/report_figures/pix2pix_architecture.png)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "outputs", "report_figures")
os.makedirs(FIG_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#F8FAFC", edgecolor="#2B4C7E", lw=1.4):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#1A202C", family="Times New Roman")
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=7.8, color="#4A5568", family="Times New Roman")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#1A202C", family="Times New Roman")


def draw_arrow(ax, x1, y1, x2, y2, color="#2B4C7E", lw=1.3, style="-|>"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=12,
        linewidth=lw, color=color, shrinkA=2, shrinkB=2
    )
    ax.add_patch(arr)


def build_system_flowchart():
    fig, ax = plt.subplots(figsize=(9.5, 4.4), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "TerraVision AI — End-to-End System Workflow",
            ha="center", va="center", fontsize=12.5, fontweight="bold",
            color="#111827", family="Times New Roman")

    # Top Row: User -> Frontend -> Backend -> Preprocessing
    draw_box(ax, 0.03, 0.58, 0.20, 0.24, "1. Input Schematic", "PNG / JPG / WebP\nDrag & Drop Upload", "#EFF6FF", "#1D4ED8")
    draw_box(ax, 0.28, 0.58, 0.20, 0.24, "2. React Frontend", "Vite + TypeScript\nPOST /api/generate", "#EFF6FF", "#1D4ED8")
    draw_box(ax, 0.53, 0.58, 0.20, 0.24, "3. Starlette API", "Uvicorn ASGI Server\nInput & Size Validation", "#F0FDF4", "#15803D")
    draw_box(ax, 0.77, 0.58, 0.20, 0.24, "4. Preprocessing", "RGB, 256x256 Resize\nNormalize [-1.0, 1.0]", "#F0FDF4", "#15803D")

    draw_arrow(ax, 0.23, 0.70, 0.28, 0.70)
    draw_arrow(ax, 0.48, 0.70, 0.53, 0.70)
    draw_arrow(ax, 0.73, 0.70, 0.77, 0.70)

    # Downward arrow on right
    draw_arrow(ax, 0.87, 0.58, 0.87, 0.36)

    # Bottom Row (Right to Left): Generator -> Postprocessing -> SQLite -> UI Display
    draw_box(ax, 0.77, 0.12, 0.20, 0.24, "5. Pix2Pix Generator", "U-Net (54.4M Params)\nCUDA GPU / CPU Mode", "#FEF3C7", "#B45309")
    draw_box(ax, 0.53, 0.12, 0.20, 0.24, "6. Postprocessing", "Clamp [0, 1] -> RGB\nSave PNG / JPEG File", "#FEF3C7", "#B45309")
    draw_box(ax, 0.28, 0.12, 0.20, 0.24, "7. SQLite History", "terravision_history.db\nPaths & Metadata Only", "#F3E8FF", "#6D28D9")
    draw_box(ax, 0.03, 0.12, 0.20, 0.24, "8. Results & Compare", "Draggable Slider UI\nDownload & History", "#EFF6FF", "#1D4ED8")

    draw_arrow(ax, 0.77, 0.24, 0.73, 0.24, color="#B45309")
    draw_arrow(ax, 0.53, 0.24, 0.48, 0.24, color="#6D28D9")
    draw_arrow(ax, 0.28, 0.24, 0.23, 0.24, color="#1D4ED8")

    out_path = os.path.join(FIG_DIR, "system_flowchart.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def build_pix2pix_diagram():
    fig, ax = plt.subplots(figsize=(10.0, 5.0), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Pix2Pix Conditional GAN Architecture (U-Net Generator + 70x70 PatchGAN Discriminator)",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color="#111827", family="Times New Roman")

    # Input
    draw_box(ax, 0.02, 0.42, 0.13, 0.20, "Input Map (x)", "3 x 256 x 256\nSchematic", "#EFF6FF", "#1D4ED8")

    # U-Net Encoder & Decoder container
    unet_bg = FancyBboxPatch((0.18, 0.34), 0.48, 0.54, boxstyle="round,pad=0.01,rounding_size=0.02",
                             facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.2, linestyle="--")
    ax.add_patch(unet_bg)
    ax.text(0.42, 0.85, "U-Net Generator G (54,414,019 Parameters)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1E293B", family="Times New Roman")

    # Encoder blocks (left descending)
    enc_labels = [("e1: 64\n128x128", 0.20, 0.71), ("e2..e4\n256->512", 0.26, 0.56), ("e5..e8\n1x1 Bottleneck", 0.34, 0.40)]
    for lbl, bx, by in enc_labels:
        draw_box(ax, bx, by, 0.13, 0.10, lbl, "", "#DBEAFE", "#2563EB", lw=1.1)

    # Decoder blocks (right ascending)
    dec_labels = [("d1..d4\nDropout(0.5)", 0.49, 0.40), ("d5..d7\nUpsample", 0.52, 0.56), ("Out: Tanh\n3x256x256", 0.52, 0.71)]
    for lbl, bx, by in dec_labels:
        draw_box(ax, bx, by, 0.12, 0.10, lbl, "", "#DCFCE7", "#15803D", lw=1.1)

    # Skip connection arrows
    draw_arrow(ax, 0.33, 0.76, 0.52, 0.76, color="#0F766E", lw=1.1)
    ax.text(0.425, 0.785, "Skip Connections", ha="center", va="center", fontsize=7.5, color="#0F766E", family="Times New Roman")
    draw_arrow(ax, 0.39, 0.61, 0.52, 0.61, color="#0F766E", lw=1.1)
    draw_arrow(ax, 0.47, 0.45, 0.49, 0.45, color="#1E293B", lw=1.1)

    # Encoder internal arrows
    draw_arrow(ax, 0.26, 0.71, 0.30, 0.66, color="#2563EB", lw=1.1)
    draw_arrow(ax, 0.33, 0.56, 0.38, 0.50, color="#2563EB", lw=1.1)
    draw_arrow(ax, 0.55, 0.50, 0.57, 0.56, color="#15803D", lw=1.1)
    draw_arrow(ax, 0.58, 0.66, 0.58, 0.71, color="#15803D", lw=1.1)

    # Input -> U-Net
    draw_arrow(ax, 0.15, 0.56, 0.20, 0.74, color="#1D4ED8")

    # Generated output
    draw_box(ax, 0.69, 0.62, 0.13, 0.18, "Generated G(x)", "3 x 256 x 256\nSatellite-Style", "#FEF3C7", "#B45309")
    draw_arrow(ax, 0.64, 0.75, 0.69, 0.71, color="#B45309")

    # Ground truth
    draw_box(ax, 0.69, 0.36, 0.13, 0.16, "Ground Truth (y)", "3 x 256 x 256\nReal Satellite", "#F3E8FF", "#6D28D9")

    # Discriminator
    draw_box(ax, 0.85, 0.45, 0.13, 0.26, "PatchGAN D\n(Training Only)", "2.77M Params\n6x256x256 Input\n-> 1x30x30 Grid", "#FEE2E2", "#B91C1C")
    draw_arrow(ax, 0.82, 0.68, 0.85, 0.62, color="#B45309")
    draw_arrow(ax, 0.82, 0.44, 0.85, 0.52, color="#6D28D9")

    # Loss box at bottom
    draw_box(
        ax, 0.18, 0.06, 0.78, 0.18,
        "Combined Training Objective:  Loss_G = BCEWithLogits(D(x, G(x)), 1.0)  +  lambda_L1 * || y - G(x) ||_1",
        "Baseline: lambda_L1 = 100.0   |   Phase 7 Experiment 01 (Final): lambda_L1 = 200.0   |   Adam(lr=0.0002, betas=(0.5, 0.999))",
        "#F1F5F9", "#334155"
    )
    draw_arrow(ax, 0.91, 0.45, 0.91, 0.24, color="#B91C1C")
    draw_arrow(ax, 0.75, 0.62, 0.75, 0.24, color="#B45309", style="-|>")

    out_path = os.path.join(FIG_DIR, "pix2pix_architecture.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = build_system_flowchart()
    p2 = build_pix2pix_diagram()
    print("Generated:", p1)
    print("Generated:", p2)
