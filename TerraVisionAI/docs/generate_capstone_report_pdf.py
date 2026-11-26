"""
generate_capstone_report_pdf.py
Generates the full academic Capstone Project Report PDF for TerraVision AI
matching the exact visual design, page borders, Times New Roman typography,
front page, certificate, acknowledgements, abstract, two-pass TOC, tables,
flowcharts, architecture diagrams, and embedded result figures.

Output: docs/TerraVision_AI_Capstone_Project_Report.pdf
"""

import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle, Circle, Ellipse, Wedge
from matplotlib.backends.backend_pdf import PdfPages

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(PROJECT_ROOT, "docs", "TerraVision_AI_Capstone_Project_Report.pdf")

FONT = "Times New Roman"
LEFT = 0.115
RIGHT = 0.885
WIDTH = RIGHT - LEFT
TOP = 0.905
BOTTOM = 0.095


def new_bordered_page():
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    border = Rectangle((0.055, 0.045), 0.89, 0.91, fill=False, edgecolor="#000000", linewidth=1.1)
    ax.add_patch(border)
    return fig, ax


def draw_srm_emblem(ax, cx=0.5, cy=0.49, r=0.088):
    """Draws a true-circle SRM University-AP style academic emblem."""
    aspect = 8.5 / 11.0
    rw = r
    rh = r * aspect
    outer = Ellipse((cx, cy), rw * 2, rh * 2, facecolor="#5D5932", edgecolor="#3E3B1F", linewidth=1.5)
    inner = Ellipse((cx, cy), rw * 1.32, rh * 1.32, facecolor="#FAF8EF", edgecolor="#8F8852", linewidth=1.2)
    ax.add_patch(outer)
    ax.add_patch(inner)

    # Stylized tree trunk & canopy leaves
    ax.plot([cx, cx], [cy - rh * 0.42, cy + rh * 0.05], color="#6E5A38", linewidth=3.2, solid_capstyle="round")
    ax.plot([cx, cx - rw * 0.18], [cy - rh * 0.14, cy + rh * 0.04], color="#6E5A38", linewidth=1.8)
    ax.plot([cx, cx + rw * 0.18], [cy - rh * 0.14, cy + rh * 0.04], color="#6E5A38", linewidth=1.8)
    for dx, dy, col in [
        (0.0, 0.24, "#6F8A47"), (-0.19, 0.15, "#879B52"), (0.19, 0.15, "#879B52"),
        (-0.28, -0.02, "#A5A35D"), (0.28, -0.02, "#A5A35D"), (-0.10, 0.06, "#7A934E"), (0.10, 0.06, "#7A934E"),
    ]:
        leaf = Ellipse((cx + dx * rw * 1.4, cy + dy * rh * 1.4), rw * 0.30, rh * 0.30, facecolor=col, edgecolor="none")
        ax.add_patch(leaf)

    # Ring text
    ax.text(cx, cy + rh * 0.80, "SRM UNIVERSITY", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#F5F2DC", family=FONT)
    ax.text(cx, cy - rh * 0.81, "AP", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#F5F2DC", family=FONT)


def draw_cover_page(pdf):
    fig, ax = new_bordered_page()
    ax.text(0.5, 0.855, "TERRAVISION AI: SCHEMATIC-TO-SATELLITE-STYLE", ha="center", va="center",
            fontsize=17, fontweight="bold", color="#000000", family=FONT)
    ax.text(0.5, 0.822, "IMAGE RENDERER USING CONDITIONAL GANS", ha="center", va="center",
            fontsize=17, fontweight="bold", color="#000000", family=FONT)

    ax.text(0.5, 0.745, "Capstone Project Report", ha="center", va="center",
            fontsize=12.5, color="#000000", family=FONT)
    ax.text(0.5, 0.705, "Presented by", ha="center", va="center",
            fontsize=12, color="#000000", family=FONT)

    ax.text(0.32, 0.660, "Aditya Pratap Singh", ha="left", va="center",
            fontsize=12, fontweight="bold", color="#000000", family=FONT)
    ax.text(0.68, 0.660, "AP24110011050", ha="right", va="center",
            fontsize=12, fontweight="bold", color="#000000", family=FONT)

    draw_srm_emblem(ax, cx=0.5, cy=0.495, r=0.088)

    ax.text(0.5, 0.345, "Under the Guidance of", ha="center", va="center",
            fontsize=11.5, color="#000000", family=FONT)
    ax.text(0.5, 0.310, "Dr. Sanjay Kumar,", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#000000", family=FONT)
    ax.text(0.5, 0.278, "Assistant Professor, Dept. of CSE", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#000000", family=FONT)

    ax.text(0.5, 0.215, "SRM University–AP", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#000000", family=FONT)
    ax.text(0.5, 0.184, "Neerukonda, Mangalagiri, Guntur", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#000000", family=FONT)
    ax.text(0.5, 0.153, "Andhra Pradesh – 522 240", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#000000", family=FONT)
    ax.text(0.5, 0.120, "November, 2026", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#000000", family=FONT)

    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def draw_certificate_page(pdf):
    fig, ax = new_bordered_page()
    ax.text(0.5, 0.88, "CERTIFICATE", ha="center", va="center",
            fontsize=15.5, fontweight="bold", color="#000000", family=FONT)
    ax.text(RIGHT, 0.825, "Date: 26-11-2026", ha="right", va="center",
            fontsize=11, color="#000000", family=FONT)

    body = (
        "This is to certify that the work presented in this project entitled "
        "“TerraVision AI: Schematic-to-Satellite-Style Image Renderer Using Conditional GANs” "
        "has been carried out by Aditya Pratap Singh (AP24110011050) under my supervision. "
        "The work is genuine, original, and suitable for submission to the SRM University – AP "
        "for the award of Bachelor of Technology in School of Engineering and Sciences."
    )
    y = 0.775
    for line in textwrap.wrap(body, width=82):
        ax.text(LEFT, y, line, ha="left", va="top", fontsize=11, color="#000000", family=FONT)
        y -= 0.025

    ax.text(0.71, 0.56, "Supervisor", ha="left", va="center", fontsize=11, fontweight="bold", family=FONT)
    ax.text(0.71, 0.532, "(Signature)", ha="left", va="center", fontsize=11, family=FONT)
    ax.text(0.71, 0.500, "Dr. Sanjay Kumar", ha="left", va="center", fontsize=11, fontweight="bold", family=FONT)
    ax.text(0.71, 0.472, "Assistant Professor,", ha="left", va="center", fontsize=11, family=FONT)
    ax.text(0.71, 0.445, "Department of CSE", ha="left", va="center", fontsize=11, family=FONT)

    ax.text(0.5, 0.065, "ii", ha="center", va="center", fontsize=10.5, family=FONT)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def draw_acknowledgements_page(pdf):
    fig, ax = new_bordered_page()
    ax.text(0.5, 0.88, "Acknowledgements", ha="center", va="center",
            fontsize=15.5, fontweight="bold", color="#000000", family=FONT)

    paras = [
        "We would like to express our sincere gratitude to our guide, Dr. Sanjay Kumar, Assistant Professor, Department of CSE, for his continuous guidance, encouragement, and constructive feedback throughout the development of TerraVision AI. His insights helped us evaluate both quantitative metrics and visual fidelity rigorously.",
        "We are deeply thankful to SRM University – AP for providing the academic environment, computing encouragement, and opportunity to execute this generative AI capstone project.",
        "Finally, we gratefully acknowledge the open-source research community—particularly the authors of Pix2Pix and U-Net, PyTorch contributors, and the creators of the Pix2PixHD_YandexMaps dataset—whose publicly available tools and datasets made this work possible.",
    ]
    y = 0.815
    for p in paras:
        for line in textwrap.wrap(p, width=82):
            ax.text(LEFT, y, line, ha="left", va="top", fontsize=11, color="#000000", family=FONT)
            y -= 0.024
        y -= 0.018

    ax.text(RIGHT, y - 0.04, "Aditya Pratap Singh", ha="right", va="center", fontsize=11, fontweight="bold", family=FONT)
    ax.text(RIGHT, y - 0.068, "AP24110011050", ha="right", va="center", fontsize=10.5, family=FONT)
    ax.text(0.5, 0.065, "iii", ha="center", va="center", fontsize=10.5, family=FONT)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def draw_abstract_page(pdf):
    fig, ax = new_bordered_page()
    ax.text(0.5, 0.88, "ABSTRACT", ha="center", va="center",
            fontsize=15.5, fontweight="bold", color="#000000", family=FONT)

    paras = [
        "Schematic land-use and street maps convey urban infrastructure using abstract polygons and symbolic lines that are often difficult for non-technical stakeholders to interpret intuitively. Converting these abstract cartographic layouts into realistic satellite-style visualizations requires learning both precise spatial geometry and plausible surface textures.",
        "TerraVision AI implements an end-to-end paired image-to-image translation system using the Pix2Pix Conditional Generative Adversarial Network (cGAN) in PyTorch with CUDA acceleration and Automatic Mixed Precision (AMP). The architecture pairs an 8-level U-Net Generator (54,414,019 parameters) featuring skip connections with a 70x70 PatchGAN Discriminator (2,768,705 parameters), trained using a combined Binary Cross-Entropy adversarial loss and L1 pixel reconstruction loss.",
        "Seven public geospatial datasets were investigated, and the pixel-aligned Pix2PixHD_YandexMaps dataset (50 aligned 2940x2940 pairs, resized to 256x256 RGB and split 40/5/5 with seed 42) was selected. On an NVIDIA GeForce RTX 3050 6GB Laptop GPU, the 100-epoch baseline (lambda_L1 = 100.0) achieved a best validation L1 of 0.2292 (Epoch 73) and held-out test metrics of 15.5732 dB PSNR, 0.1674 SSIM, and 0.1315 MAE. A controlled Phase 7 improvement experiment doubling lambda_L1 to 200.0 suppressed spotted checkerboard artifacts and improved test performance to 16.0783 dB PSNR, 0.1833 SSIM, and 0.1218 MAE.",
        "The trained Generator is served locally via a Starlette/Uvicorn REST API and a Gemini-inspired React + TypeScript web workspace supporting drag-and-drop schematic upload, GPU/CPU inference, an interactive before/after comparison slider, PNG/JPEG downloads, and SQLite generation history.",
    ]
    y = 0.815
    for p in paras:
        for line in textwrap.wrap(p, width=82):
            ax.text(LEFT, y, line, ha="left", va="top", fontsize=11, color="#000000", family=FONT)
            y -= 0.023
        y -= 0.015

    kw = "Keywords: Conditional GAN, Pix2Pix, U-Net, PatchGAN, Image-to-Image Translation, Schematic-to-Satellite, PyTorch, React"
    for idx, line in enumerate(textwrap.wrap(kw, width=82)):
        ax.text(LEFT, y - idx * 0.023, line, ha="left", va="top",
                fontsize=10.8, fontweight="bold" if idx == 0 else "normal", color="#000000", family=FONT)

    ax.text(0.5, 0.065, "iv", ha="center", va="center", fontsize=10.5, family=FONT)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def draw_toc_page(pdf, toc_entries):
    fig, ax = new_bordered_page()
    ax.text(LEFT, 0.88, "Contents", ha="left", va="center",
            fontsize=17, fontweight="bold", color="#000000", family=FONT)

    y = 0.825
    for level, num, title, page_num in toc_entries:
        is_major = (level == 1)
        indent = LEFT if is_major else LEFT + 0.035
        weight = "bold" if is_major else "normal"
        fsize = 11 if is_major else 10.2
        label = f"{num}   {title}" if num else title

        ax.text(indent, y, label, ha="left", va="center", fontsize=fsize, fontweight=weight, family=FONT)
        ax.text(RIGHT, y, str(page_num), ha="right", va="center", fontsize=fsize, fontweight=weight, family=FONT)

        # Subtle dot leader
        approx_start = indent + len(label) * 0.0086 + 0.015
        if approx_start < RIGHT - 0.04:
            dots_x = np.arange(approx_start, RIGHT - 0.03, 0.012)
            ax.plot(dots_x, np.full_like(dots_x, y - 0.002), ".", markersize=1.4, color="#666666")

        y -= 0.0255 if is_major else 0.0215
        if is_major and level == 1:
            y -= 0.002

    ax.text(0.5, 0.065, "v", ha="center", va="center", fontsize=10.5, family=FONT)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


class ReportBuilder:
    """Two-pass academic layout engine with automatic pagination and exact TOC tracking."""

    def __init__(self):
        self.toc = []
        self.pages = []  # list of draw callbacks? No, we record items and render cleanly!
        self.elements = []

    def add_section(self, num, title):
        self.elements.append(("section", num, title))

    def add_subsection(self, num, title):
        self.elements.append(("subsection", num, title))

    def add_paragraph(self, text):
        self.elements.append(("para", text))

    def add_bullet(self, lead, text):
        self.elements.append(("bullet", lead, text))

    def add_table(self, caption, headers, rows, col_widths):
        self.elements.append(("table", caption, headers, rows, col_widths))

    def add_figure(self, rel_path, caption, height_frac=0.33):
        self.elements.append(("figure", rel_path, caption, height_frac))

    def add_equation(self, eq_text):
        self.elements.append(("equation", eq_text))

    def add_page_break(self):
        self.elements.append(("page_break",))

    def render(self, pdf=None, collect_toc=True):
        if collect_toc:
            self.toc = []

        page_num = 1
        fig, ax = (new_bordered_page() if pdf is not None else (None, None))
        y = TOP

        def flush_page():
            nonlocal page_num, fig, ax, y
            if pdf is not None:
                ax.text(0.5, 0.065, str(page_num), ha="center", va="center", fontsize=10.5, family=FONT)
                pdf.savefig(fig, dpi=200)
                plt.close(fig)
            page_num += 1
            if pdf is not None:
                fig, ax = new_bordered_page()
            y = TOP

        def ensure_space(needed):
            if y - needed < BOTTOM:
                flush_page()

        for elem in self.elements:
            kind = elem[0]

            if kind == "page_break":
                if y < TOP - 0.02:
                    flush_page()

            elif kind == "section":
                _, num, title = elem
                if y < TOP - 0.05:
                    ensure_space(0.14)
                y -= 0.010
                if collect_toc:
                    self.toc.append((1, num, title, page_num))
                if pdf is not None:
                    heading = f"{num}.  {title}" if num else title
                    ax.text(LEFT, y, heading, ha="left", va="top",
                            fontsize=14.5, fontweight="bold", color="#000000", family=FONT)
                y -= 0.036

            elif kind == "subsection":
                _, num, title = elem
                ensure_space(0.18)
                y -= 0.008
                if collect_toc:
                    self.toc.append((2, num, title, page_num))
                if pdf is not None:
                    ax.text(LEFT, y, f"{num}  {title}", ha="left", va="top",
                            fontsize=12.2, fontweight="bold", color="#000000", family=FONT)
                y -= 0.028

            elif kind == "para":
                _, text = elem
                lines = textwrap.wrap(text, width=84)
                for line in lines:
                    ensure_space(0.026)
                    if pdf is not None:
                        ax.text(LEFT, y, line, ha="left", va="top",
                                fontsize=10.5, color="#000000", family=FONT)
                    y -= 0.0215
                y -= 0.010

            elif kind == "bullet":
                _, lead, text = elem
                full = f"•  {lead}: {text}" if lead else f"•  {text}"
                lines = textwrap.wrap(full, width=80)
                for idx, line in enumerate(lines):
                    ensure_space(0.024)
                    x_pos = LEFT + 0.020 if idx == 0 else LEFT + 0.033
                    if pdf is not None:
                        ax.text(x_pos, y, line, ha="left", va="top",
                                fontsize=10.3, color="#000000", family=FONT)
                    y -= 0.0205
                y -= 0.006

            elif kind == "equation":
                _, eq_text = elem
                ensure_space(0.045)
                if pdf is not None:
                    ax.text(0.5, y - 0.012, eq_text, ha="center", va="center",
                            fontsize=10.8, color="#000000", family=FONT)
                y -= 0.038

            elif kind == "figure":
                _, rel_path, caption, height_frac = elem
                img_path = os.path.join(PROJECT_ROOT, rel_path)
                if not os.path.isfile(img_path):
                    continue
                ensure_space(height_frac + 0.065)
                if pdf is not None:
                    img = mpimg.imread(img_path)
                    ih, iw = img.shape[0], img.shape[1]
                    aspect = iw / max(1, ih)
                    box_w = WIDTH * 0.96
                    box_h = box_w / (aspect * (8.5 / 11.0))
                    if box_h > height_frac:
                        box_h = height_frac
                        box_w = box_h * aspect * (8.5 / 11.0)
                    img_x = 0.5 - box_w / 2
                    img_y = y - box_h
                    ax_img = fig.add_axes([img_x, img_y, box_w, box_h])
                    ax_img.imshow(img)
                    ax_img.axis("off")
                    ax.text(0.5, img_y - 0.016, caption, ha="center", va="top",
                            fontsize=9.5, fontweight="bold", color="#111111", family=FONT)
                y -= (height_frac + 0.045)

            elif kind == "table":
                _, caption, headers, rows, col_widths = elem
                row_heights = []
                wrapped_rows = []
                for r in rows:
                    max_lines = 1
                    w_cells = []
                    for c_idx, cell in enumerate(r):
                        max_chars = max(8, int(col_widths[c_idx] * 92))
                        clines = textwrap.wrap(str(cell), width=max_chars) or [""]
                        w_cells.append(clines)
                        max_lines = max(max_lines, len(clines))
                    wrapped_rows.append(w_cells)
                    row_heights.append(0.014 + max_lines * 0.0175)

                header_h = 0.032
                total_h = 0.032 + header_h + sum(row_heights) + 0.015
                ensure_space(min(total_h, 0.35))

                if pdf is not None:
                    ax.text(0.5, y, caption, ha="center", va="top",
                            fontsize=10.0, fontweight="bold", color="#000000", family=FONT)
                y -= 0.024

                # Normalize col_widths to WIDTH
                scale = WIDTH / sum(col_widths)
                widths = [w * scale for w in col_widths]

                def draw_table_header(curr_y):
                    cx = LEFT
                    for c_idx, htext in enumerate(headers):
                        cw = widths[c_idx]
                        if pdf is not None:
                            rect = Rectangle((cx, curr_y - header_h), cw, header_h,
                                             facecolor="#F3F4F6", edgecolor="#000000", linewidth=0.8)
                            ax.add_patch(rect)
                            ax.text(cx + 0.006, curr_y - header_h / 2, htext,
                                    ha="left", va="center", fontsize=9.2, fontweight="bold", family=FONT)
                        cx += cw
                    return curr_y - header_h

                y = draw_table_header(y)
                for r_idx, w_cells in enumerate(wrapped_rows):
                    rh = row_heights[r_idx]
                    if y - rh < BOTTOM:
                        flush_page()
                        y = draw_table_header(y)
                    cx = LEFT
                    for c_idx, clines in enumerate(w_cells):
                        cw = widths[c_idx]
                        if pdf is not None:
                            rect = Rectangle((cx, y - rh), cw, rh,
                                             fill=False, edgecolor="#000000", linewidth=0.7)
                            ax.add_patch(rect)
                            ty = y - 0.009
                            for ln in clines:
                                ax.text(cx + 0.006, ty, ln, ha="left", va="top",
                                        fontsize=8.9, family=FONT)
                                ty -= 0.017
                        cx += cw
                    y -= rh
                y -= 0.018

        if pdf is not None:
            ax.text(0.5, 0.065, str(page_num), ha="center", va="center", fontsize=10.5, family=FONT)
            pdf.savefig(fig, dpi=200)
            plt.close(fig)


def populate_report(rb: ReportBuilder):
    # 1. INTRODUCTION
    rb.add_section("1", "Introduction")
    rb.add_paragraph(
        "Schematic land-use and street maps represent urban geography—roads, highways, residential blocks, "
        "green parks, and waterways—through flat symbolic colors and geometric polygons. While compact, "
        "lightweight, and geometrically unambiguous for civil engineering, navigation, and cartographic "
        "workflows, these abstract representations strip away natural surface textures, shadows, foliage "
        "density, and architectural detail. Consequently, non-technical stakeholders, municipal planners, "
        "and real-estate or infrastructure decision-makers often find it difficult to visualize how a "
        "flat schematic plan translates into real-world physical terrain."
    )
    rb.add_paragraph(
        "Translating a symbolic schematic map into a plausible satellite-style rendering is a classic "
        "ill-posed, one-to-many visual synthesis problem. A single flat road polygon or uniform green "
        "park region corresponds to countless valid real-world surface textures—asphalt lanes, road "
        "markings, tree canopies, building rooftops, cast shadows, and paved courtyards—that must be "
        "synthesized realistically. At the same time, the generated image cannot distort the underlying "
        "spatial layout: every intersection, highway curve, and building footprint in the input schematic "
        "must remain strictly aligned in the rendered output."
    )
    rb.add_paragraph(
        "TerraVision AI bridges this visualization gap using Generative AI. Built around the Pix2Pix "
        "Conditional Generative Adversarial Network (cGAN) framework, TerraVision AI learns a pixel-aligned "
        "mapping from 256x256 RGB schematic maps to AI-generated satellite-style visualizations while "
        "preserving street alignment, intersections, and building placements. Beyond offline model training, "
        "the project delivers a reproducible quantitative and visual evaluation suite, a controlled Phase 7 "
        "model-improvement study, and an interactive local web workspace for real-time inference, before/after "
        "slider comparison, and persistent generation history."
    )
    rb.add_subsection("1.1", "Purpose")
    rb.add_paragraph(
        "The primary objective of TerraVision AI is to design, implement, train, rigorously evaluate, and "
        "deploy an end-to-end schematic-to-satellite-style translation pipeline that preserves layout "
        "geometry, trains and infers efficiently on consumer GPU hardware (NVIDIA GeForce RTX 3050 6GB "
        "Laptop GPU), and exposes its capabilities through a clean, modern web workspace. Specifically, the "
        "project targets four engineering pillars:"
    )
    rb.add_bullet("Paired Data Pipeline", "Acquire and verify strict 1:1 pixel-aligned schematic-to-satellite pairs, enforce a deterministic 80/10/10 split (seed=42) to prevent data leakage, and apply synchronized geometric augmentation.")
    rb.add_bullet("Pix2Pix Architecture", "Implement an 8-level U-Net Generator (54,414,019 parameters) and a 70x70 PatchGAN Discriminator (2,768,705 parameters) from scratch in PyTorch without external pre-trained weights.")
    rb.add_bullet("Controlled Improvement", "Conduct systematic visual and metric auditing of the 100-epoch baseline model, identify failure modes such as checkerboard artifacts, and validate improvements through single-variable loss tuning.")
    rb.add_bullet("Interactive Workspace", "Serve real-time GPU/CPU inference through a Starlette/Uvicorn REST API and a Gemini-inspired React + TypeScript UI featuring drag-and-drop upload, draggable comparison slider, and SQLite history.")

    rb.add_subsection("1.2", "Scope")
    rb.add_paragraph(
        "TerraVision AI operates on 256x256 RGB schematic map tiles and produces 256x256 RGB AI-generated "
        "satellite-style images. Through the web application, users can upload PNG, JPG, JPEG, or WebP "
        "schematics up to 25 MB, run real-time PyTorch inference on CUDA GPU (with automatic CPU fallback), "
        "inspect input-output alignment via an interactive before/after comparison slider, download results "
        "in PNG or JPEG format, and revisit or manage previous generations stored in a local SQLite database."
    )
    rb.add_paragraph(
        "It is important to delineate the domain boundaries of this system. All generated outputs are "
        "synthetic visualizations learned statistically from paired cartographic examples rather than real-time "
        "earth-observation satellite photography; therefore, they are intended for visual prototyping and "
        "stakeholder communication rather than authoritative surveying or GIS measurement. Multi-scale "
        "sliding-window tiling above 256x256 and public cloud deployment remain outside the current scope "
        "and are documented as future extensions."
    )

    rb.add_subsection("1.3", "Definitions, Acronyms and Abbreviations")
    rb.add_paragraph(
        "Table 1 defines the core deep learning architectures, acceleration techniques, and image-quality "
        "metrics referenced throughout the remainder of this report."
    )
    rb.add_table(
        "Table 1: Definitions, Acronyms and Abbreviations",
        ["Term", "Meaning"],
        [
            ["GAN / cGAN", "Generative Adversarial Network / Conditional GAN"],
            ["Pix2Pix", "Paired image-to-image translation framework (Isola et al., CVPR 2017)"],
            ["U-Net", "Encoder-decoder CNN with symmetric skip connections"],
            ["PatchGAN", "70x70 local patch discriminator outputting a 30x30 logit grid"],
            ["AMP", "Automatic Mixed Precision (FP16 Tensor Core acceleration + GradScaler)"],
            ["PSNR / SSIM", "Peak Signal-to-Noise Ratio (dB) / Structural Similarity Index Measure"],
            ["MAE / L1", "Mean Absolute Error across pixel intensities"],
            ["VRAM / CUDA", "Video Random Access Memory / NVIDIA parallel compute platform"],
        ],
        [0.24, 0.76],
    )

    # 2. LITERATURE REVIEW
    rb.add_page_break()
    rb.add_section("2", "Literature Review")
    rb.add_subsection("2.1", "Paired Image-to-Image Translation")
    rb.add_paragraph(
        "Early convolutional encoder-decoder networks for image translation relied primarily on pixel-wise "
        "L1 or L2 (Mean Squared Error) reconstruction losses. When multiple high-frequency textures are "
        "consistent with a single low-frequency input region—such as different tree species or rooftop "
        "materials within a schematic polygon—minimizing Euclidean pixel error encourages the network to "
        "average all plausible solutions, producing visibly blurry, washed-out imagery."
    )
    rb.add_paragraph(
        "Isola et al. [1] introduced Pix2Pix as a general-purpose framework for paired image-to-image "
        "translation that overcomes this limitation. By conditioning both the Generator G and the "
        "Discriminator D on the observed input image x, and combining a conditional adversarial loss with "
        "an L1 reconstruction penalty, Pix2Pix separates responsibilities cleanly: the L1 term enforces "
        "accurate low-frequency color and global spatial structure, while the adversarial term penalizes "
        "blurriness and forces crisp, realistic high-frequency surface detail."
    )
    rb.add_subsection("2.2", "U-Net and PatchGAN Foundations")
    rb.add_paragraph(
        "In a conventional bottleneck encoder-decoder network, the input image is progressively downsampled "
        "to a compact 1x1 latent vector before being upsampled back to full resolution. While effective for "
        "semantic abstraction, forcing all information through a narrow bottleneck discards fine spatial "
        "coordinates. Ronneberger et al. [2] solved this in biomedical segmentation with U-Net, introducing "
        "symmetric skip connections that concatenate feature maps from each encoder stage directly to the "
        "corresponding decoder stage. In TerraVision AI, these skip connections allow exact road edges, "
        "intersections, and building corners from the schematic map to bypass the bottleneck and anchor "
        "the synthesized satellite image."
    )
    rb.add_paragraph(
        "To judge local realism without inflating parameter count or training instability, Pix2Pix pairs "
        "the U-Net Generator with a 70x70 PatchGAN Discriminator. Instead of compressing an entire 256x256 "
        "image into a single real/fake probability, PatchGAN applies strided convolutions to produce a "
        "1x30x30 grid of logits, where each logit evaluates a 70x70 receptive-field patch. Effectively "
        "treating the image as a Markov random field, PatchGAN assumes pixels separated by more than a "
        "patch diameter are independent, which focuses adversarial capacity on sharp local textures "
        "such as asphalt grain, foliage, and roof edges while keeping parameter count at 2.77 million."
    )
    rb.add_subsection("2.3", "Geospatial Dataset Benchmarks")
    rb.add_paragraph(
        "Publicly available geospatial datasets vary substantially in modality, annotation structure, and "
        "alignment guarantees. True paired cartographic benchmarks—most notably UC Berkeley's Google Maps "
        "dataset [1] and Pix2PixHD_YandexMaps [3]—provide co-registered schematic street maps alongside "
        "matching overhead satellite tiles, making them directly usable for supervised conditional GAN "
        "training."
    )
    rb.add_paragraph(
        "In contrast, widely cited remote-sensing benchmarks such as DeepGlobe Land Cover [4], "
        "LandCover.ai, Massachusetts Roads [5], Inria Aerial Image Labeling [6], and SpaceNet [7] were "
        "designed for semantic segmentation or vector extraction rather than map-to-satellite rendering. "
        "They supply categorical masks, binary road/building footprints, or multi-spectral GeoJSON vectors "
        "that lack cartographic styling (e.g., highway shields, multi-tone road widths, and land-use "
        "color palettes), requiring synthetic rasterization before paired translation can be attempted."
    )
    rb.add_subsection("2.4", "Summary of Related Work")
    rb.add_paragraph(
        "Table 2 summarizes the foundational architectures and geospatial benchmarks reviewed during "
        "Phase 2 and Phase 3, highlighting their direct relevance to TerraVision AI."
    )
    rb.add_table(
        "Table 2: Summary of Related Work and Benchmarks",
        ["No.", "Source / Study", "Contribution / Scope", "Relevance to TerraVision AI"],
        [
            ["1", "Isola et al., 2017 [1]", "Pix2Pix cGAN + U-Net + PatchGAN + L1 loss", "Core architecture and training objective"],
            ["2", "Ronneberger et al., 2015 [2]", "Symmetric encoder-decoder skip connections", "Preserves street and building coordinates"],
            ["3", "Lohvynenko (HF) [3]", "Pix2PixHD_YandexMaps (2940x2940 aligned pairs)", "Selected primary training/eval dataset"],
            ["4", "Demir et al., 2018 [4]", "DeepGlobe Land Cover (2448x2448 masks)", "Evaluated; lacks cartographic road styling"],
            ["5", "Mnih, 2013 [5]", "Massachusetts Roads binary road masks", "Evaluated; lacks buildings & land-use colors"],
        ],
        [0.08, 0.25, 0.35, 0.32],
    )
    rb.add_subsection("2.5", "Research Gap")
    rb.add_paragraph(
        "A review of existing open-source Pix2Pix map-translation implementations reveals three recurring "
        "limitations: (1) dependence on legacy dataset mirrors that frequently fail with TCP resets during "
        "automated setup, (2) absence of systematic qualitative failure auditing and controlled single-variable "
        "ablation studies to diagnose artifacts such as checkerboard hallucinations, and (3) termination at "
        "command-line scripts without an interactive, user-friendly interface for non-technical evaluation. "
        "TerraVision AI directly addresses all three gaps within a unified, reproducible codebase."
    )
    rb.add_subsection("2.6", "Contributions of This Work")
    rb.add_paragraph(
        "The key technical and engineering contributions of this capstone project are summarized below:"
    )
    rb.add_bullet("End-to-End PyTorch Pipeline", "A modular, reproducible training, inference, and evaluation codebase (training/train.py, inference/predict.py, evaluation/evaluate.py) featuring live terminal telemetry, CUDA AMP FP16 acceleration, and multi-tier checkpointing.")
    rb.add_bullet("Controlled Phase 7 Study", "Evidence-backed hyperparameter ablation isolating L1 loss weight (lambda_L1: 100.0 -> 200.0), yielding +0.5051 dB PSNR, +0.0159 SSIM, -0.0097 MAE, and substantial suppression of spotted checkerboard artifacts.")
    rb.add_bullet("Modern Web Workspace", "A Gemini-inspired React 19 + TypeScript + Tailwind CSS v4 frontend backed by a Starlette/Uvicorn REST API and SQLite persistence, enabling instant drag-and-drop rendering and interactive slider comparison.")

    # 3. DATASETS AND EXPLORATORY ANALYSIS
    rb.add_page_break()
    rb.add_section("3", "Datasets and Exploratory Analysis")
    rb.add_subsection("3.1", "Overview of All Datasets Investigated")
    rb.add_paragraph(
        "During Phase 2, seven publicly available geospatial datasets were systematically researched, "
        "documented, and scored on a 10-point suitability scale across five engineering criteria: (1) strict "
        "1:1 pixel-level spatial alignment between input and target, (2) presence of rich cartographic "
        "schematic styling (arterial roads, local streets, buildings, vegetation, and water), (3) native "
        "image resolution sufficient for downsampling to 256x256 without upscaling artifacts, (4) CDN/server "
        "download reliability, and (5) permissive licensing."
    )
    rb.add_paragraph(
        "As detailed in Table 3, although UC Berkeley's Google Maps dataset is the canonical Pix2Pix "
        "benchmark, its origin server exhibited intermittent TCP connection resets and offered lower native "
        "resolution (1200x600 paired strips). Segmentation and GIS vector datasets such as DeepGlobe, "
        "LandCover.ai, Massachusetts Roads, Inria Aerial, and SpaceNet were excluded because they lack "
        "cartographic map styling or require multi-gigabyte GDAL preprocessing."
    )
    rb.add_table(
        "Table 3: Comparison of Geospatial Datasets Researched",
        ["Dataset & Source", "Paired / Aligned", "Resolution & Size", "Suitability & Decision"],
        [
            ["Pix2PixHD_YandexMaps (Hugging Face) [3]", "Yes / 100% Aligned", "2940x2940 (~93 MB)", "SELECTED (9.8/10): MIT License, CloudFront CDN, full schematic maps"],
            ["Google Maps (UC Berkeley) [1]", "Yes / Aligned", "1200x600 (~250 MB)", "8.5/10: Official benchmark, but source server suffers TCP resets"],
            ["DeepGlobe Land Cover (Kaggle) [4]", "Masks Only", "2448x2448 (~3.5 GB)", "7.5/10: Segmentation masks, not cartographic street maps"],
            ["LandCover.ai", "Masks Only", "512x512 (~1.4 GB)", "7.0/10: Semantic classes only; lacks schematic road styling"],
            ["Massachusetts Roads [5]", "Binary Masks", "1500x1500 (~1.5 GB)", "6.5/10: Road lines only; missing buildings, water, vegetation"],
            ["Inria Aerial Labeling [6]", "Building Masks", "5000x5000 (~20 GB)", "5.5/10: Binary footprints only; excessive download size"],
            ["SpaceNet 1-8 (AWS S3) [7]", "GeoJSON Vectors", "Multi-spectral (50+ GB)", "5.0/10: Requires heavy GDAL/rasterio GIS preprocessing"],
        ],
        [0.30, 0.16, 0.20, 0.34],
    )

    rb.add_subsection("3.2", "Selected Dataset: Pix2PixHD_YandexMaps")
    rb.add_paragraph(
        "Based on the Phase 2 evaluation, Pix2PixHD_YandexMaps (hosted on Hugging Face by valeriylo under "
        "the MIT License: https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps) achieved the "
        "highest suitability score (9.8/10). The dataset provides 50 ultra-high-resolution aligned urban "
        "pairs—100 JPEG RGB images totaling 93.24 MB, comprising 17.03 MB of schematic maps and 76.21 MB "
        "of corresponding overhead satellite tiles at 2940x2940 native resolution."
    )
    rb.add_paragraph(
        "Automated dataset integrity checks verified that all 100 files open cleanly with zero corrupted "
        "images, uniform 3-channel RGB encoding, and exact 1:1 filename and coordinate correspondence. "
        "Downsampling from 2940x2940 to 256x256 preserves crisp vector-like map edges while providing "
        "clean, noise-free ground-truth satellite textures."
    )

    rb.add_subsection("3.3", "Dataset Preview and Alignment Examples")
    rb.add_paragraph(
        "Figures 1 and 2 present representative aligned pairs (1.jpg and 2.jpg) from the curated dataset. "
        "Strict spatial registration between the schematic input (left) and satellite ground truth (right) "
        "is essential because the Pix2Pix L1 objective penalizes pixel-by-pixel intensity differences; any "
        "translational offset between modalities would cause the Generator to blur road shoulders and "
        "building edges. In both examples, diagonal highways, T-junctions, residential courtyards, and "
        "vegetated blocks correspond at exact pixel coordinates."
    )
    rb.add_figure("outputs/dataset_preview/pair_sample_01_1.png",
                  "Figure 1: Sample aligned pair (1.jpg) showing schematic map (left) and satellite ground truth (right)", 0.34)
    rb.add_figure("outputs/dataset_preview/pair_sample_02_2.png",
                  "Figure 2: Sample aligned pair (2.jpg) demonstrating street and building block alignment", 0.34)

    rb.add_subsection("3.4", "Data Preparation, Splitting and Synchronized Augmentation")
    rb.add_paragraph(
        "To eliminate train/test leakage and ensure full reproducibility across experiments, the 50 image "
        "pairs were deterministically shuffled using random seed 42 and partitioned into 40 training pairs "
        "(80%), 5 validation pairs (10%), and 5 held-out test pairs (10%: 2.jpg, 8.jpg, 16.jpg, 18.jpg, "
        "and 41.jpg). Validation and test splits are never exposed to gradient updates and are evaluated "
        "using deterministic 256x256 resizing."
    )
    rb.add_paragraph(
        "Because 40 training pairs represent a compact dataset, data augmentation is vital to prevent "
        "memorization. During training, each pair undergoes synchronized random jittering: both images are "
        "first resized with bicubic interpolation to 286x286, cropped using identical random (x, y) offsets "
        "back to 256x256, and subjected to synchronized horizontal and vertical flips (p=0.5). Applying "
        "identical geometric transforms preserves strict 1:1 alignment while multiplying effective spatial "
        "diversity. Finally, all RGB tensors are normalized to [-1, 1] to match the Generator's Tanh output."
    )
    rb.add_table(
        "Table 4: Reproducible Dataset Splits and Preprocessing (Random Seed = 42)",
        ["Split", "Pairs", "Ratio", "Preprocessing & Augmentation"],
        [
            ["Train", "40", "80%", "Bicubic 286x286 -> synchronized 256x256 crop + H/V flip (p=0.5), norm [-1, 1]"],
            ["Validation", "5", "10%", "Deterministic 256x256 resize, norm [-1, 1] (no augmentation)"],
            ["Test (Held-Out)", "5", "10%", "Deterministic 256x256 resize (2.jpg, 8.jpg, 16.jpg, 18.jpg, 41.jpg)"],
        ],
        [0.18, 0.10, 0.10, 0.62],
    )

    # 4. METHODOLOGY
    rb.add_page_break()
    rb.add_section("4", "Methodology")
    rb.add_subsection("4.1", "Overall System Workflow")
    rb.add_paragraph(
        "TerraVision AI is architected as a two-tier system uniting an offline PyTorch research pipeline "
        "(training/train.py, inference/predict.py, evaluation/evaluate.py) with a live full-stack web "
        "application launched through a single unified script (run_terravision.bat). The backend is built "
        "on Starlette 1.10.0 and Uvicorn 0.54.0 (backend/api.py), exposing REST endpoints including "
        "/api/health, /api/model-info, /api/generate, and /api/history/{id}/download, while serving the "
        "compiled React 19 + Vite 6 + TypeScript + Tailwind CSS v4 frontend."
    )
    rb.add_paragraph(
        "As illustrated in Figure 3, when a user drags and drops a schematic map (PNG, JPG, JPEG, or WebP "
        "up to 25 MB) into the browser, the frontend dispatches a multipart POST request to /api/generate. "
        "The backend validates file integrity and size, converts the image to 3-channel RGB, resizes it to "
        "256x256, and normalizes pixel values to [-1.0, 1.0]. The cached UNetGenerator executes inside "
        "run_in_threadpool under torch.inference_mode() using CUDA GPU acceleration (with seamless CPU "
        "fallback). The output tensor is clamped, rescaled to [0, 255] RGB, saved alongside the uploaded "
        "input, and recorded in SQLite (terravision_history.db) using lightweight path and metadata fields. "
        "The frontend then renders the input and AI-generated satellite output inside an interactive "
        "before/after slider with PNG/JPEG export and history recall."
    )
    rb.add_figure("outputs/report_figures/system_flowchart.png",
                  "Figure 3: End-to-end TerraVision AI system workflow from schematic upload to interactive display", 0.38)

    rb.add_subsection("4.2", "Model Architecture (Pix2Pix)")
    rb.add_paragraph(
        "Both neural networks were implemented from scratch in PyTorch inside the models/ directory "
        "(models/generator.py, models/discriminator.py, and models/losses.py) without downloading external "
        "pre-trained weights. Following Isola et al. [1], all convolutional and batch-normalization weights "
        "were initialized from a zero-mean Gaussian distribution with standard deviation 0.02:"
    )
    rb.add_bullet("U-Net 256 Generator (54,414,019 params)", "Constructed with 8 encoder downsampling blocks (3->64->128->256->512->512->512->512->512) using 4x4 stride-2 convolutions, BatchNorm, and LeakyReLU(0.2) down to a 1x1 bottleneck, followed by 7 symmetric decoder blocks using ConvTranspose2d, ReLU, Dropout(0.5) on the deepest bottleneck layers for stochasticity, channel-wise skip concatenations, and a final Tanh activation producing [-1, 1] RGB outputs.")
    rb.add_bullet("70x70 PatchGAN Discriminator (2,768,705 params)", "Takes the channel-wise concatenation of the input schematic and either the real or generated satellite image ([Map, Satellite], shape 6x256x256) and passes it through strided 4x4 convolutions with LeakyReLU(0.2) to output a 1x30x30 grid of patch realism logits. Used exclusively during training to drive sharp local texture synthesis.")
    rb.add_figure("outputs/report_figures/pix2pix_architecture.png",
                  "Figure 4: Pix2Pix U-Net Generator and 70x70 PatchGAN Discriminator architecture", 0.40)

    rb.add_subsection("4.3", "Training Setup & Hardware")
    rb.add_paragraph(
        "All training and evaluation runs were executed on a local workstation equipped with an NVIDIA "
        "GeForce RTX 3050 Laptop GPU (6 GB VRAM), Intel Core i7-13650HX CPU, and 32 GB system RAM, running "
        "Python 3.13.14, PyTorch 2.11.0+cu128, and TorchVision 0.26.0+cu128. Enabling PyTorch Automatic "
        "Mixed Precision (AMP FP16 + GradScaler) accelerated convolutional throughput while keeping peak "
        "allocated VRAM at just 0.86 GB at batch size 4."
    )
    rb.add_paragraph(
        "Both networks were optimized for 100 epochs using Adam with learning rate 0.0002 and momentum "
        "coefficients betas=(0.5, 0.999); lowering beta_1 from the default 0.9 to 0.5 is a standard GAN "
        "stabilization practice that prevents gradient oscillation. In Phase 7 Experiment 01, every dataset "
        "split, seed (42), optimizer setting, and epoch count was held strictly constant, changing only "
        "lambda_L1 from 100.0 to 200.0 to isolate its causal effect."
    )
    rb.add_table(
        "Table 5: Training Hyperparameters and Hardware Environment",
        ["Setting", "Baseline (Phase 5)", "Experiment 01 (Phase 7)"],
        [
            ["Epochs / Batch Size", "100 epochs / Batch size 4", "100 epochs / Batch size 4"],
            ["Optimizer & LR", "Adam (lr=0.0002, betas=(0.5, 0.999))", "Adam (lr=0.0002, betas=(0.5, 0.999))"],
            ["L1 Loss Weight (lambda_L1)", "100.0", "200.0 (Single controlled change)"],
            ["GPU & Precision", "RTX 3050 6GB + CUDA 12.8 + AMP", "RTX 3050 6GB + CUDA 12.8 + AMP"],
            ["Random Seed / VRAM", "42 / 0.86 GB allocated", "42 / 0.86 GB allocated"],
        ],
        [0.32, 0.34, 0.34],
    )

    rb.add_subsection("4.4", "Loss Functions and Evaluation Metrics")
    rb.add_paragraph(
        "During each training step, the Discriminator minimizes Binary Cross-Entropy with Logits against "
        "real pairs [x, y] (target 1.0) and detached fake pairs [x, G(x)] (target 0.0), scaled by 0.5 to "
        "slow Discriminator dominance. Simultaneously, the Generator optimizes the composite objective below, "
        "where BCEWithLogits drives realistic local texture synthesis and lambda_L1 weights pixel-wise "
        "structural and color fidelity relative to ground truth y:"
    )
    rb.add_equation("L_G = BCEWithLogits(D(x, G(x)), 1.0)  +  lambda_L1 * || y - G(x) ||_1")
    rb.add_paragraph(
        "For objective evaluation on the 5 held-out test scenes, generated tensors are mapped to the [0, 1] "
        "intensity range and scored using three complementary metrics: Peak Signal-to-Noise Ratio (PSNR in "
        "dB, sensitive to pixel-level reconstruction error), Structural Similarity Index Measure (SSIM, "
        "measuring local luminance, contrast, and structural correlation), and Mean Absolute Error (MAE). "
        "Frechet Inception Distance (FID) was deliberately omitted because n=5 test images is statistically "
        "too small for reliable Inception feature covariance estimation."
    )

    # 5. RESULTS
    rb.add_page_break()
    rb.add_section("5", "Results")
    rb.add_subsection("5.1", "Baseline Training & Convergence Analysis")
    rb.add_paragraph(
        "The 100-epoch baseline run (lambda_L1=100.0) completed in 00:04:22, averaging approximately 1.25 "
        "seconds per epoch under CUDA AMP acceleration. As shown in Figure 5, training L1 loss decreased "
        "smoothly from 0.3661 at Epoch 1 to 0.2478 at Epoch 100, while Discriminator real and fake BCE losses "
        "remained balanced in the 0.25–0.65 range without mode collapse."
    )
    rb.add_paragraph(
        "During the first 40 epochs, validation L1 exhibited sharp oscillatory spikes—peaking at 1.1649 at "
        "Epoch 23—reflecting early adversarial exploration on a 40-image training set. After Epoch 50, "
        "validation loss stabilized substantially and reached its global minimum of 0.2292 at Epoch 73, "
        "which was saved as the baseline best checkpoint (checkpoints/experiments/baseline/best_model.pth)."
    )
    rb.add_figure("outputs/training_plots/training_curves.png",
                  "Figure 5: Baseline 100-epoch Generator, Discriminator, L1, and throughput curves", 0.50)

    rb.add_subsection("5.2", "Quantitative Comparison: Baseline vs. Phase 7 Experiment 01")
    rb.add_paragraph(
        "Table 6 reports aggregate held-out test metrics across all five unseen test scenes, and Table 7 "
        "provides the per-image breakdown. Increasing lambda_L1 from 100.0 to 200.0 (Phase 7 Experiment 01, "
        "best checkpoint at Epoch 91) improved every aggregate metric simultaneously: mean PSNR rose by "
        "+0.5051 dB (15.5732 -> 16.0783 dB), mean SSIM increased by +0.0159 (0.1674 -> 0.1833), and mean "
        "MAE fell by -0.0097 (0.1315 -> 0.1218), while total 100-epoch training time decreased to 00:03:36."
    )
    rb.add_paragraph(
        "Examining Table 7 reveals that the strongest improvements occurred on scenes previously degraded by "
        "artifacts: 18.jpg improved by +1.47 dB PSNR (14.77 -> 16.24 dB) and +54% relative SSIM (0.0921 -> "
        "0.1423), while 8.jpg improved by +1.25 dB PSNR (15.08 -> 16.33 dB) and reduced MAE from 0.1391 to "
        "0.1172. Even on dense residential scenes such as 2.jpg and 41.jpg, Experiment 01 matched or "
        "exceeded baseline PSNR while lowering overall pixel error."
    )
    rb.add_table(
        "Table 6: Held-Out Test Set Quantitative Comparison (5 Test Images)",
        ["Metric", "Baseline (L1=100, Ep 73)", "Experiment 01 (L1=200, Ep 91)", "Difference"],
        [
            ["PSNR (dB) [Higher Better]", "15.5732", "16.0783", "+0.5051"],
            ["SSIM [Higher Better]", "0.1674", "0.1833", "+0.0159"],
            ["MAE [0,1] [Lower Better]", "0.1315", "0.1218", "-0.0097"],
            ["Training Time (100 Ep)", "00:04:22", "00:03:36", "-00:00:46"],
        ],
        [0.32, 0.23, 0.27, 0.18],
    )
    rb.add_table(
        "Table 7: Per-Image Held-Out Test Breakdown",
        ["Test Image", "Baseline PSNR / SSIM / MAE", "Experiment 01 PSNR / SSIM / MAE"],
        [
            ["2.jpg", "15.00 dB / 0.1534 / 0.1371", "15.03 dB / 0.1608 / 0.1367"],
            ["8.jpg", "15.08 dB / 0.1404 / 0.1391", "16.33 dB / 0.1580 / 0.1172"],
            ["16.jpg", "16.63 dB / 0.2646 / 0.1182", "16.34 dB / 0.2832 / 0.1130"],
            ["18.jpg", "14.77 dB / 0.0921 / 0.1455", "16.24 dB / 0.1423 / 0.1235"],
            ["41.jpg", "16.39 dB / 0.1865 / 0.1175", "16.45 dB / 0.1721 / 0.1187"],
        ],
        [0.18, 0.41, 0.41],
    )

    rb.add_subsection("5.3", "Visual Evaluation & Output Comparisons")
    rb.add_paragraph(
        "Figures 6 and 7 present side-by-side visual comparisons across all five held-out test scenes "
        "(2.jpg, 8.jpg, 16.jpg, 18.jpg, and 41.jpg). Figure 6 isolates the baseline model (Epoch 73) "
        "against the input schematic and ground-truth satellite view, demonstrating strong geometric "
        "preservation of roads and building blocks alongside local texture synthesis. Figure 7 provides a "
        "4-column comparison directly contrasting the baseline (lambda_L1=100) against Phase 7 Experiment 01 "
        "(lambda_L1=200), clearly illustrating artifact suppression on 18.jpg and 8.jpg."
    )
    rb.add_figure("outputs/evaluation/test_comparison.png",
                  "Figure 6: Baseline held-out test comparison (Input Schematic | AI Output | Ground Truth)", 0.70)
    rb.add_figure("experiments/phase7/comparisons/baseline_vs_exp01.png",
                  "Figure 7: Phase 7 4-column comparison (Input | Ground Truth | Baseline L1=100 | Exp 01 L1=200)", 0.70)

    rb.add_subsection("5.4", "Discussion")
    rb.add_paragraph(
        "Visual inspection confirms that both models preserve major diagonal arterial roads, T-junctions, "
        "green vegetation belts, and residential building rows with high geometric fidelity—validating the "
        "role of U-Net skip connections in transferring cartographic boundaries. However, the baseline model "
        "(lambda_L1=100) exhibited severe spotted checkerboard hallucinations across low-texture, uniform "
        "regions, most noticeably on the large grey industrial yard in 18.jpg and open ground in 8.jpg."
    )
    rb.add_paragraph(
        "From an architectural standpoint, these spotted patterns stem from uneven kernel overlap in "
        "ConvTranspose2d decoder layers amplified by unconstrained adversarial gradients where the input "
        "schematic contains few high-frequency edges. Doubling lambda_L1 from 100.0 to 200.0 in Experiment 01 "
        "rebalanced the Generator objective in favor of pixel-level consistency, substantially suppressing "
        "spotted hallucinations on 18.jpg and 8.jpg without blurring primary road networks or building "
        "clusters. Because Experiment 01 outperforms the baseline on PSNR, SSIM, MAE, and visual cleanliness, "
        "it was selected as the final Phase 7 improved model."
    )

    # 6. CONCLUSION & 7. FUTURE WORK
    rb.add_section("6", "Conclusion")
    rb.add_paragraph(
        "TerraVision AI successfully delivers a complete, reproducible, end-to-end schematic-to-satellite-style "
        "image translation system. Beginning with a structured evaluation of seven public geospatial datasets "
        "and selection of the pixel-aligned Pix2PixHD_YandexMaps benchmark, the project implemented a modular "
        "PyTorch Pix2Pix architecture (54.4M-parameter U-Net Generator and 2.77M-parameter 70x70 PatchGAN "
        "Discriminator) trained with CUDA AMP FP16 acceleration under a 0.86 GB VRAM footprint."
    )
    rb.add_paragraph(
        "Through controlled Phase 7 ablation, doubling the L1 reconstruction weight (lambda_L1=200.0) "
        "improved held-out test performance to 16.0783 dB PSNR, 0.1833 SSIM, and 0.1218 MAE while visibly "
        "suppressing checkerboard artifacts. Finally, the trained model was operationalized inside a "
        "Starlette/Uvicorn REST API and Gemini-inspired React + TypeScript web workspace, enabling real-time "
        "inference, interactive slider comparison, PNG/JPEG export, and persistent SQLite history."
    )

    rb.add_section("7", "Future Work")
    rb.add_paragraph(
        "While Experiment 01 substantially improves structural stability and visual cleanliness, four "
        "targeted engineering enhancements are identified for future development:"
    )
    rb.add_bullet("Dataset Patch Tiling", "Crop the 50 native 2940x2940 scenes into 1,000+ non-overlapping 256x256 tiles instead of resizing full scenes, dramatically increasing texture diversity and reducing overfitting.")
    rb.add_bullet("Eliminate Checkerboard Artifacts", "Replace ConvTranspose2d layers in the U-Net decoder with bilinear Upsample followed by standard Conv2d convolutions to eliminate transposed-convolution grid artifacts structurally.")
    rb.add_bullet("Perceptual Loss & LR Scheduling", "Integrate VGG-based LPIPS perceptual loss alongside linear learning-rate decay after Epoch 100 to sharpen fine rooftop, shadow, and foliage textures.")
    rb.add_bullet("Higher Resolution & Cloud Hosting", "Scale inference to 512x512 or seamless tiled rendering for large city maps, and containerize the Starlette/PyTorch backend for cloud GPU/CPU deployment.")

    # REFERENCES
    rb.add_page_break()
    rb.add_section("", "References")
    refs = [
        "[1] P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, “Image-to-Image Translation with Conditional Adversarial Networks,” IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2017.",
        "[2] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” Medical Image Computing and Computer-Assisted Intervention (MICCAI), 2015.",
        "[3] V. Lohvynenko, “Pix2PixHD_YandexMaps Dataset,” Hugging Face Datasets (MIT License). Available: https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps",
        "[4] I. Demir et al., “DeepGlobe 2018: A Challenge to Parse the Earth through Satellite Images,” IEEE/CVF CVPR Workshops, 2018.",
        "[5] V. Mnih, “Machine Learning for Aerial Image Labeling (Massachusetts Roads Dataset),” Ph.D. Thesis, University of Toronto, 2013.",
        "[6] E. Maggiori, Y. Tarabalka, G. Charpiat, and P. Alliez, “Can Semantic Labeling Methods Generalize to Any City? The Inria Aerial Image Labeling Benchmark,” IEEE IGARSS, 2017.",
        "[7] A. Van Etten, D. Lindenbaum, and T. M. Bacastow, “SpaceNet: A Remote Sensing Dataset and Challenge Series,” arXiv:1807.01232, 2018.",
        "[8] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” Advances in Neural Information Processing Systems (NeurIPS), 2019.",
    ]
    for r in refs:
        rb.add_paragraph(r)


def main():
    rb = ReportBuilder()
    populate_report(rb)

    # Pass 1: compute exact page numbers for Table of Contents
    rb.render(pdf=None, collect_toc=True)

    # Pass 2: render complete PDF
    os.makedirs(os.path.dirname(PDF_PATH), exist_ok=True)
    with PdfPages(PDF_PATH) as pdf:
        draw_cover_page(pdf)
        draw_certificate_page(pdf)
        draw_acknowledgements_page(pdf)
        draw_abstract_page(pdf)
        draw_toc_page(pdf, rb.toc)
        rb.render(pdf=pdf, collect_toc=False)

    print(f"[OK] Capstone Report PDF created -> {PDF_PATH}")
    print(f"[INFO] Total body pages: {rb.toc[-1][3] if rb.toc else 0} (+ 5 front-matter pages)")


if __name__ == "__main__":
    main()
