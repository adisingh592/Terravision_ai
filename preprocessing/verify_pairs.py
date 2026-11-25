"""
verify_pairs.py
TerraVision AI - Paired Image Verification Program

Validates that every schematic map image has an exact, corresponding,
pixel-aligned satellite image pair:
1. Matches filenames between input (maps) and target (satellite) folders.
2. Identifies any missing or orphan pairs.
3. Confirms that paired images open successfully without errors.
4. Verifies dimension parity (Map width == Satellite width, Map height == Satellite height).
5. Displays diagnostic details for randomly sampled pairs.
"""

import os
import random
from PIL import Image

def verify_dataset_pairs():
    print("=" * 65)
    print("      TerraVision AI - Paired Image Verification")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maps_dir = os.path.join(base_dir, "dataset", "raw", "pix2pix_maps", "maps")
    sat_dir = os.path.join(base_dir, "dataset", "raw", "pix2pix_maps", "satellites")

    if not os.path.exists(maps_dir) or not os.path.exists(sat_dir):
        print(f"[ERROR] Maps or Satellites directory missing.")
        print(f"  Maps path: {maps_dir}")
        print(f"  Satellites path: {sat_dir}")
        return False

    map_files = set(f for f in os.listdir(maps_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    sat_files = set(f for f in os.listdir(sat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))

    common_files = sorted(list(map_files.intersection(sat_files)))
    missing_in_sat = sorted(list(map_files.difference(sat_files)))
    missing_in_map = sorted(list(sat_files.difference(map_files)))

    print(f"\n[1] File Pairing Check:")
    print(f"  - Maps count                : {len(map_files)}")
    print(f"  - Satellites count          : {len(sat_files)}")
    print(f"  - Perfectly matched pairs   : {len(common_files)}")
    print(f"  - Maps missing satellite    : {len(missing_in_sat)}")
    print(f"  - Satellites missing map    : {len(missing_in_map)}")

    if missing_in_sat:
        print(f"  [WARNING] Maps without satellite match: {missing_in_sat[:5]}...")
    if missing_in_map:
        print(f"  [WARNING] Satellites without map match: {missing_in_map[:5]}...")

    # Step 2: Dimension and alignment check
    print(f"\n[2] Checking Dimension Parity across All {len(common_files)} Pairs:")
    dimension_mismatches = []
    readable_pairs = 0

    for filename in common_files:
        map_path = os.path.join(maps_dir, filename)
        sat_path = os.path.join(sat_dir, filename)

        try:
            with Image.open(map_path) as m_img, Image.open(sat_path) as s_img:
                m_size = m_img.size
                s_size = s_img.size
                readable_pairs += 1

                if m_size != s_size:
                    dimension_mismatches.append((filename, m_size, s_size))
        except Exception as e:
            print(f"  [ERROR] Could not read pair {filename}: {e}")

    print(f"  - Verified readable pairs   : {readable_pairs}/{len(common_files)}")
    print(f"  - Dimension mismatches      : {len(dimension_mismatches)}")
    if dimension_mismatches:
        for f, m_s, s_s in dimension_mismatches:
            print(f"    - Mismatch in {f}: Map={m_s} vs Satellite={s_s}")
    else:
        print("  - ALL pairs have identical pixel dimensions!")

    # Step 3: Random visual inspection sampling
    sample_size = min(5, len(common_files))
    if sample_size > 0:
        print(f"\n[3] Random Inspection Sample ({sample_size} Pairs):")
        random.seed(42)
        sample_pairs = random.sample(common_files, sample_size)
        for idx, filename in enumerate(sample_pairs, 1):
            map_path = os.path.join(maps_dir, filename)
            sat_path = os.path.join(sat_dir, filename)
            with Image.open(map_path) as m_img, Image.open(sat_path) as s_img:
                print(f"  Sample {idx}: '{filename}'")
                print(f"    - Map Input    : Size={m_img.size}, Mode={m_img.mode}, Format={m_img.format}")
                print(f"    - Satellite Out: Size={s_img.size}, Mode={s_img.mode}, Format={s_img.format}")

    print("\n" + "=" * 65)
    all_ok = (len(missing_in_sat) == 0 and len(missing_in_map) == 0 and len(dimension_mismatches) == 0 and readable_pairs == len(common_files))
    if all_ok:
        print("RESULT: ALL IMAGE PAIRS ARE 100% VERIFIED AND MATCHED!")
    else:
        print("RESULT: ISSUES DETECTED IN IMAGE PAIRING.")
    print("=" * 65)
    return all_ok

if __name__ == "__main__":
    verify_dataset_pairs()
