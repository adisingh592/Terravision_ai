"""
generate_test_samples.py
TerraVision AI - Generate synthetic Yandex-Maps-style schematic test images

Creates 6 sample 256x256 schematic maps matching the training data distribution:
- Cream/beige background
- 3D-shaded buildings (pink/rose, tan, mauve/grey)
- Orange/amber arterial roads
- Light grey local streets
- Small green patches (parks/vegetation)
- Grey parking lots and open areas

Run: python docs/generate_test_samples.py
Output: outputs/test_samples/sample_01.png ... sample_06.png
"""

import os
import sys
import math
import random
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "test_samples")
os.makedirs(OUT_DIR, exist_ok=True)

SIZE = 256

# ── Yandex-Maps colour palette ──────────────────────────────────────────────
BG          = (245, 240, 228)   # cream background
ROAD_ARTERY = (225, 165,  60)   # orange/amber arterial
ROAD_LOCAL  = (220, 215, 205)   # light grey local street
ROAD_LANE   = (235, 225, 185)   # lane marking / secondary
BLDG_PINK   = (220, 175, 160)   # rose/pink buildings
BLDG_TAN    = (200, 190, 170)   # tan buildings
BLDG_MAUVE  = (190, 185, 200)   # mauve/grey buildings
BLDG_SHADOW = (170, 160, 150)   # shadow face of 3-D buildings
BLDG_ROOF   = (230, 220, 205)   # top face
PARK_FILL   = (200, 220, 190)   # pale green park
PARK_EDGE   = (170, 200, 160)   # slightly deeper green outline
WATER       = (185, 210, 230)   # light blue water
GREY_LOT    = (210, 205, 195)   # car park / grey open area
WALK        = (230, 225, 215)   # pedestrian path


def rng(seed):
    r = random.Random(seed)
    return r


def draw_3d_building(draw, x, y, w, h, face_col, seed_v=0):
    """Draws a simple pseudo-3-D building block (top-face + right-shadow)."""
    depth = max(3, min(w, h) // 5)
    # top face (roof)
    top = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    draw.polygon(top, fill=BLDG_ROOF, outline=BLDG_SHADOW)
    # right shadow
    rsh = [(x + w, y), (x + w + depth, y - depth),
           (x + w + depth, y + h - depth), (x + w, y + h)]
    draw.polygon(rsh, fill=BLDG_SHADOW)
    # bottom shadow
    bsh = [(x, y + h), (x + w, y + h),
           (x + w + depth, y + h - depth), (x + depth, y + h - depth + depth // 2)]
    draw.polygon(bsh, fill=BLDG_SHADOW)
    # main face
    face = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    draw.polygon(face, fill=face_col, outline=BLDG_SHADOW)


def make_sample_grid_city(seed):
    """Dense city-centre grid: diagonal arterials, tight building blocks."""
    r = rng(seed)
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)

    # Parks
    for _ in range(r.randint(1, 3)):
        px, py = r.randint(10, 180), r.randint(10, 180)
        pw, ph = r.randint(20, 50), r.randint(20, 50)
        d.rectangle([px, py, px + pw, py + ph], fill=PARK_FILL, outline=PARK_EDGE)

    # Local streets (horizontal + vertical grid)
    step = r.randint(28, 40)
    angle = r.uniform(-15, 15)
    # draw horizontal streets at angle
    for i in range(0, SIZE + 20, step):
        x0 = -20; y0 = i
        x1 = SIZE + 20
        dy = int(math.tan(math.radians(angle)) * (x1 - x0))
        d.line([(x0, y0), (x1, y0 + dy)], fill=ROAD_LOCAL, width=4)
    # draw vertical streets
    for i in range(0, SIZE + 20, step):
        y0 = -20; x0 = i
        y1 = SIZE + 20
        dx = int(math.tan(math.radians(angle)) * (y1 - y0))
        d.line([(x0, y0), (x0 - dx, y1)], fill=ROAD_LOCAL, width=4)

    # Arterial roads
    for route in [((-10, SIZE // 2 + 10), (SIZE + 10, SIZE // 2 - 20)),
                  ((SIZE // 2 - 15, -10), (SIZE // 2 + 10, SIZE + 10))]:
        d.line(route, fill=ROAD_ARTERY, width=10)
        # lane center line
        d.line(route, fill=ROAD_LANE, width=2)

    # Buildings
    colors = [BLDG_PINK, BLDG_TAN, BLDG_MAUVE, BLDG_PINK, BLDG_TAN]
    for _ in range(r.randint(30, 50)):
        bx = r.randint(2, SIZE - 40)
        by = r.randint(2, SIZE - 40)
        bw = r.randint(10, 36)
        bh = r.randint(10, 28)
        col = r.choice(colors)
        draw_3d_building(d, bx, by, bw, bh, col)

    return img


def make_sample_residential(seed):
    """Residential neighbourhood: curved arterial, clusters of small buildings."""
    r = rng(seed)
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)

    # Green zones
    for _ in range(r.randint(2, 5)):
        px, py = r.randint(5, 190), r.randint(5, 190)
        pw, ph = r.randint(15, 45), r.randint(15, 45)
        d.ellipse([px, py, px + pw, py + ph], fill=PARK_FILL, outline=PARK_EDGE)

    # Street grid (looser)
    for y in range(0, SIZE, r.randint(35, 55)):
        d.line([(-5, y), (SIZE + 5, y)], fill=ROAD_LOCAL, width=3)
    for x in range(0, SIZE, r.randint(35, 55)):
        d.line([(x, -5), (x, SIZE + 5)], fill=ROAD_LOCAL, width=3)

    # Curved arterial approximation (polyline)
    pts = []
    y_cur = r.randint(60, 100)
    for x in range(-5, SIZE + 10, 8):
        y_cur += r.randint(-3, 3)
        pts.append((x, y_cur))
    if len(pts) >= 2:
        d.line(pts, fill=ROAD_ARTERY, width=12)
        d.line(pts, fill=ROAD_LANE, width=2)

    # Small residential buildings (many, varied colors)
    colors = [BLDG_PINK, BLDG_TAN, BLDG_MAUVE]
    for _ in range(r.randint(40, 65)):
        bx = r.randint(2, SIZE - 25)
        by = r.randint(2, SIZE - 25)
        bw = r.randint(8, 22)
        bh = r.randint(8, 20)
        draw_3d_building(d, bx, by, bw, bh, r.choice(colors))

    return img


def make_sample_highway_interchange(seed):
    """Major highway interchange: wide arterials crossing, sparse buildings."""
    r = rng(seed)
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)

    # Parking / grey lots
    for _ in range(r.randint(2, 4)):
        gx, gy = r.randint(10, 170), r.randint(10, 170)
        gw, gh = r.randint(25, 55), r.randint(20, 45)
        d.rectangle([gx, gy, gx + gw, gy + gh], fill=GREY_LOT, outline=BLDG_SHADOW)

    # Green strips
    d.rectangle([0, 115, SIZE, 125], fill=PARK_FILL)

    # Local streets
    for y in range(0, SIZE, 45):
        d.line([(-5, y), (SIZE + 5, y)], fill=ROAD_LOCAL, width=3)
    for x in range(0, SIZE, 45):
        d.line([(x, -5), (x, SIZE + 5)], fill=ROAD_LOCAL, width=3)

    # Main highways
    # Horizontal
    d.rectangle([(-5, 110), (SIZE + 5, 136)], fill=ROAD_ARTERY)
    d.line([(-5, 123), (SIZE + 5, 123)], fill=ROAD_LANE, width=2)
    # Diagonal
    d.line([(-5, -5), (SIZE + 5, SIZE + 5)], fill=ROAD_ARTERY, width=14)
    d.line([(5, -5), (SIZE + 5, SIZE - 5)], fill=ROAD_LANE, width=2)

    # Sparse large buildings
    for _ in range(r.randint(10, 20)):
        bx = r.randint(2, SIZE - 55)
        by = r.randint(2, SIZE - 55)
        bw = r.randint(18, 48)
        bh = r.randint(14, 38)
        col = r.choice([BLDG_PINK, BLDG_TAN, BLDG_MAUVE])
        draw_3d_building(d, bx, by, bw, bh, col)

    return img


def make_sample_waterfront(seed):
    """Riverside district: water body on one edge, mixed buildings."""
    r = rng(seed)
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)

    # Water body (irregular polygon along bottom edge)
    water_pts = [(0, SIZE)]
    wx = 0
    wy = r.randint(170, 200)
    while wx <= SIZE:
        water_pts.append((wx, wy + r.randint(-8, 8)))
        wx += r.randint(10, 25)
    water_pts.extend([(SIZE, SIZE)])
    d.polygon(water_pts, fill=WATER, outline=(160, 195, 220))

    # Green riverside park
    d.rectangle([0, 155, SIZE, 175], fill=PARK_FILL, outline=PARK_EDGE)

    # Streets
    for y in range(0, 160, r.randint(35, 50)):
        d.line([(-5, y), (SIZE + 5, y)], fill=ROAD_LOCAL, width=3)
    for x in range(0, SIZE, r.randint(35, 50)):
        d.line([(x, -5), (x, 155)], fill=ROAD_LOCAL, width=3)

    # Riverside arterial
    d.line([(-5, 160), (SIZE + 5, 155)], fill=ROAD_ARTERY, width=10)

    # Buildings (above water)
    for _ in range(r.randint(25, 45)):
        bx = r.randint(2, SIZE - 35)
        by = r.randint(2, 148)
        bw = r.randint(12, 32)
        bh = r.randint(10, 26)
        col = r.choice([BLDG_PINK, BLDG_TAN, BLDG_MAUVE])
        draw_3d_building(d, bx, by, bw, bh, col)

    return img


def make_sample_mixed_dense(seed):
    """Dense mixed-use block: multiple road angles, varied building sizes."""
    r = rng(seed)
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)

    # Parks and green pockets
    for _ in range(r.randint(2, 4)):
        px, py = r.randint(5, 190), r.randint(5, 190)
        pw = r.randint(18, 40)
        d.ellipse([px, py, px + pw, py + pw], fill=PARK_FILL, outline=PARK_EDGE)

    # Diagonal street grid
    ang = 30
    for i in range(-SIZE, SIZE * 2, 32):
        x0 = i; y0 = -10
        x1 = i + SIZE; y1 = SIZE + 10
        d.line([(x0, y0), (x1, y1)], fill=ROAD_LOCAL, width=4)
    for i in range(-SIZE, SIZE * 2, 32):
        x0 = i; y0 = SIZE + 10
        x1 = i + SIZE; y1 = -10
        d.line([(x0, y0), (x1, y1)], fill=ROAD_LOCAL, width=4)

    # Two crossing arterials
    d.line([(-5, SIZE // 3), (SIZE + 5, SIZE // 3 + 20)], fill=ROAD_ARTERY, width=12)
    d.line([(SIZE // 3 + 10, -5), (SIZE // 3 - 10, SIZE + 5)], fill=ROAD_ARTERY, width=12)

    # Dense buildings
    for _ in range(r.randint(35, 55)):
        bx = r.randint(2, SIZE - 35)
        by = r.randint(2, SIZE - 35)
        bw = r.randint(10, 30)
        bh = r.randint(10, 25)
        col = r.choice([BLDG_PINK, BLDG_TAN, BLDG_MAUVE, BLDG_PINK])
        draw_3d_building(d, bx, by, bw, bh, col)

    return img


def make_sample_suburban(seed):
    """Suburban outskirts: sparse buildings, wide green zones, main road."""
    r = rng(seed)
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)

    # Large green zones
    d.rectangle([0, 160, SIZE, SIZE], fill=PARK_FILL, outline=PARK_EDGE)
    for _ in range(r.randint(3, 6)):
        px, py = r.randint(5, 190), r.randint(5, 155)
        pw, ph = r.randint(15, 50), r.randint(15, 50)
        d.rectangle([px, py, px + pw, py + ph], fill=PARK_FILL, outline=PARK_EDGE)

    # Sparse local roads
    for y in range(0, SIZE, r.randint(50, 70)):
        d.line([(-5, y), (SIZE + 5, y)], fill=ROAD_LOCAL, width=3)
    for x in range(0, SIZE, r.randint(50, 70)):
        d.line([(x, -5), (x, SIZE + 5)], fill=ROAD_LOCAL, width=3)

    # Main arterial through middle
    d.line([(-5, 100), (SIZE + 5, 108)], fill=ROAD_ARTERY, width=14)
    d.line([(-5, 104), (SIZE + 5, 112)], fill=ROAD_LANE, width=2)

    # Sparse buildings
    for _ in range(r.randint(15, 28)):
        bx = r.randint(2, SIZE - 40)
        by = r.randint(2, SIZE - 40)
        bw = r.randint(14, 42)
        bh = r.randint(12, 32)
        col = r.choice([BLDG_PINK, BLDG_TAN, BLDG_MAUVE])
        draw_3d_building(d, bx, by, bw, bh, col)

    return img


GENERATORS = [
    ("sample_01_grid_city",        make_sample_grid_city,         42),
    ("sample_02_residential",      make_sample_residential,       99),
    ("sample_03_highway",          make_sample_highway_interchange, 7),
    ("sample_04_waterfront",       make_sample_waterfront,        55),
    ("sample_05_mixed_dense",      make_sample_mixed_dense,       13),
    ("sample_06_suburban",         make_sample_suburban,          77),
]


def main():
    print(f"\n{'='*55}")
    print("TERRAVISION AI - Generating Test Sample Schematic Maps")
    print(f"{'='*55}")
    print(f"Output directory : {OUT_DIR}")
    print(f"Samples          : {len(GENERATORS)}")
    print(f"Style            : Yandex Maps (training distribution)\n")

    paths = []
    for name, fn, seed in GENERATORS:
        img = fn(seed)
        out_path = os.path.join(OUT_DIR, f"{name}.png")
        img.save(out_path)
        paths.append(out_path)
        print(f"  [OK] {name}.png")

    print(f"\n[DONE] {len(paths)} sample images saved to:\n       {OUT_DIR}")
    print(f"\nUpload any of these to the TerraVision AI web app at http://127.0.0.1:8000")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
