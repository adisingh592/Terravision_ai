"""
extract_real_test_inputs.py
TerraVision AI - Extract real Yandex Maps schematics from dataset previews

The pair_sample_XX.png files are 1024x512 side-by-side images:
  Left  half (0,0,512,512) = schematic map input
  Right half (512,0,1024,512) = satellite ground truth

This script crops the left half (schematic only), resizes to 256x256,
and saves as a proper test input - these are EXACTLY what the model was trained on.

Run: python docs/extract_real_test_inputs.py
Output: outputs/test_samples/real_XX_<name>.png
"""

import os
import sys
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREVIEW_DIR  = os.path.join(PROJECT_ROOT, "outputs", "dataset_preview")
OUT_DIR      = os.path.join(PROJECT_ROOT, "outputs", "test_samples")
os.makedirs(OUT_DIR, exist_ok=True)

PAIRS = [
    ("pair_sample_01_1.png",  "real_01_city_arterial"),
    ("pair_sample_02_2.png",  "real_02_residential"),
    ("pair_sample_03_3.png",  "real_03_suburban_highway"),
    ("pair_sample_05_5.png",  "real_05_dense_grid"),
    ("pair_sample_07_7.png",  "real_07_mixed_blocks"),
    ("pair_sample_09_9.png",  "real_09_city_centre"),
    ("pair_sample_10_10.png", "real_10_diagonal_roads"),
]

print(f"\n{'='*55}")
print("TERRAVISION AI - Extracting Real Schematic Test Inputs")
print(f"{'='*55}")
print(f"Source  : {PREVIEW_DIR}")
print(f"Output  : {OUT_DIR}\n")

saved = []
for src_name, out_name in PAIRS:
    src_path = os.path.join(PREVIEW_DIR, src_name)
    if not os.path.isfile(src_path):
        print(f"  [SKIP] {src_name} not found")
        continue

    with Image.open(src_path) as img:
        w, h = img.size
        # Side-by-side pair: left half is schematic map
        half_w = w // 2
        schematic = img.crop((0, 0, half_w, h))   # left half only
        # Resize to 256x256 (what the model expects)
        schematic_256 = schematic.resize((256, 256), Image.Resampling.BICUBIC)
        # Also save a larger 512x512 version for comparison
        out_path = os.path.join(OUT_DIR, f"{out_name}.png")
        schematic_256.save(out_path)
        saved.append(out_path)
        print(f"  [OK] {out_name}.png  ({half_w}x{h} -> 256x256)")

print(f"\n[DONE] {len(saved)} real schematic test inputs saved to:\n       {OUT_DIR}")
print(f"\nThese are the EXACT schematic maps the model was trained on.")
print(f"Upload any to http://127.0.0.1:8000 for best results.")
print(f"{'='*55}\n")
