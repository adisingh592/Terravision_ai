"""
create_visualizations.py
TerraVision AI - Dataset Visualization & Contact Sheet Generator

Generates high-quality visual samples showing:
1. Input Schematic Map vs. Corresponding Target Satellite Image side-by-side.
2. Saves at least 10 individual comparison pairs in outputs/dataset_preview/.
3. Creates a composite contact sheet for rapid inspection of the dataset.
"""

import os
import random
from PIL import Image, ImageDraw, ImageFont

def generate_previews():
    print("=" * 65)
    print("      TerraVision AI - Dataset Visualization Generator")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maps_dir = os.path.join(base_dir, "dataset", "raw", "pix2pix_maps", "maps")
    sat_dir = os.path.join(base_dir, "dataset", "raw", "pix2pix_maps", "satellites")
    preview_dir = os.path.join(base_dir, "outputs", "dataset_preview")
    preview_dir_tv = os.path.join(base_dir, "TerraVisionAI", "outputs", "dataset_preview")

    os.makedirs(preview_dir, exist_ok=True)
    os.makedirs(preview_dir_tv, exist_ok=True)

    if not os.path.exists(maps_dir) or not os.path.exists(sat_dir):
        print(f"[ERROR] Raw dataset directories not found: {maps_dir}")
        return False

    map_files = set(f for f in os.listdir(maps_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    sat_files = set(f for f in os.listdir(sat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    common_pairs = sorted(list(map_files.intersection(sat_files)), key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

    total_pairs = len(common_pairs)
    print(f"Available paired images: {total_pairs}")

    if total_pairs == 0:
        print("[ERROR] No common pairs found to visualize.")
        return False

    # Select 10 pairs for individual side-by-side preview
    preview_count = min(10, total_pairs)
    selected_pairs = common_pairs[:preview_count]
    print(f"Generating {preview_count} side-by-side pair comparisons...")

    tile_size = 512  # Clean display resolution per side
    preview_items = []

    for idx, filename in enumerate(selected_pairs, 1):
        map_path = os.path.join(maps_dir, filename)
        sat_path = os.path.join(sat_dir, filename)

        with Image.open(map_path) as m_raw, Image.open(sat_path) as s_raw:
            m_thumb = m_raw.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            s_thumb = s_raw.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)

        # Create side-by-side canvas: Width = 2 * tile_size, Height = tile_size + header (60px)
        header_h = 50
        comp_w = tile_size * 2
        comp_h = tile_size + header_h

        comparison = Image.new("RGB", (comp_w, comp_h), color=(30, 30, 30))
        draw = ImageDraw.Draw(comparison)

        # Paste Map on left, Satellite on right
        comparison.paste(m_thumb, (0, header_h))
        comparison.paste(s_thumb, (tile_size, header_h))

        # Add text labels
        draw.text((20, 15), f"INPUT: Schematic Map [{filename}]", fill=(255, 255, 255))
        draw.text((tile_size + 20, 15), f"TARGET: Satellite View [{filename}]", fill=(255, 255, 255))
        # Draw dividing line
        draw.line([(tile_size, 0), (tile_size, comp_h)], fill=(70, 70, 70), width=2)

        out_name = f"pair_sample_{idx:02d}_{os.path.splitext(filename)[0]}.png"
        out_path = os.path.join(preview_dir, out_name)
        comparison.save(out_path, quality=95)
        # Also save to TerraVisionAI outputs
        comparison.save(os.path.join(preview_dir_tv, out_name), quality=95)
        preview_items.append((m_thumb, s_thumb, filename))
        print(f"  -> Saved preview: {out_name}")

    # Generate a Contact Sheet (e.g. 5 rows x 2 columns of pairs)
    print("\nGenerating composite contact sheet...")
    contact_thumb_size = 200
    rows = preview_count
    contact_w = contact_thumb_size * 2 + 40
    contact_h = (contact_thumb_size + 30) * rows + 60

    contact_sheet = Image.new("RGB", (contact_w, contact_h), color=(25, 25, 25))
    draw_cs = ImageDraw.Draw(contact_sheet)
    draw_cs.text((20, 20), "TerraVision AI - Dataset Contact Sheet (Map -> Satellite)", fill=(255, 255, 255))

    for i, (m_thumb, s_thumb, fn) in enumerate(preview_items):
        y_offset = 60 + i * (contact_thumb_size + 30)
        m_small = m_thumb.resize((contact_thumb_size, contact_thumb_size), Image.Resampling.BILINEAR)
        s_small = s_thumb.resize((contact_thumb_size, contact_thumb_size), Image.Resampling.BILINEAR)

        contact_sheet.paste(m_small, (20, y_offset + 20))
        contact_sheet.paste(s_small, (20 + contact_thumb_size + 10, y_offset + 20))
        draw_cs.text((20, y_offset + 3), f"Pair {i+1}: {fn}", fill=(200, 200, 200))

    contact_path = os.path.join(preview_dir, "dataset_contact_sheet.png")
    contact_sheet.save(contact_path, quality=95)
    contact_sheet.save(os.path.join(preview_dir_tv, "dataset_contact_sheet.png"), quality=95)
    print(f"  -> Saved contact sheet: {contact_path}")

    print("\n" + "=" * 65)
    print("Dataset visualizations generated successfully!")
    print(f"Saved in: {preview_dir}")
    print("=" * 65)
    return True

if __name__ == "__main__":
    generate_previews()
