"""
prepare_and_split.py
TerraVision AI - Dataset Preparation and Reproducible Splitting

1. Splits the dataset into Train (80%), Validation (10%), and Test (10%) splits
   using a fixed random seed (seed=42) for complete scientific reproducibility.
2. Generates clean 256x256 paired images for Pix2Pix training inside:
   - dataset/train/ (maps & satellites)
   - dataset/validation/ (maps & satellites)
   - dataset/test/ (maps & satellites)
3. Also saves standard concatenated [Map | Satellite] 512x256 composite pairs
   inside dataset/processed/ for standard Pix2Pix pipeline compatibility.
4. Leaves raw original images completely untouched inside dataset/raw/.
5. Exports reproducible JSON manifests for all splits.
"""

import os
import json
import random
from PIL import Image

def prepare_and_split():
    print("=" * 65)
    print("      TerraVision AI - Dataset Preparation & Splitting")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_maps_dir = os.path.join(base_dir, "dataset", "raw", "pix2pix_maps", "maps")
    raw_sat_dir = os.path.join(base_dir, "dataset", "raw", "pix2pix_maps", "satellites")

    if not os.path.exists(raw_maps_dir) or not os.path.exists(raw_sat_dir):
        print("[ERROR] Raw dataset not found. Please run download_dataset.py first.")
        return False

    map_files = set(f for f in os.listdir(raw_maps_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    sat_files = set(f for f in os.listdir(raw_sat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    common_pairs = sorted(list(map_files.intersection(sat_files)), key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

    total_pairs = len(common_pairs)
    print(f"Total verified paired images available: {total_pairs}")

    if total_pairs < 10:
        print(f"[ERROR] Insufficient image pairs ({total_pairs}) for reliable splitting.")
        return False

    # Reproducible Split: 80% Train, 10% Validation, 10% Test
    random.seed(42)
    shuffled_pairs = common_pairs.copy()
    random.shuffle(shuffled_pairs)

    n_train = int(total_pairs * 0.80)
    n_val = int(total_pairs * 0.10)
    n_test = total_pairs - n_train - n_val

    train_pairs = sorted(shuffled_pairs[:n_train])
    val_pairs = sorted(shuffled_pairs[n_train:n_train + n_val])
    test_pairs = sorted(shuffled_pairs[n_train + n_val:])

    print(f"\n[1] Partitioning Dataset (Fixed Random Seed = 42):")
    print(f"  - Training Set   : {len(train_pairs)} pairs ({len(train_pairs)/total_pairs*100:.1f}%)")
    print(f"  - Validation Set : {len(val_pairs)} pairs ({len(val_pairs)/total_pairs*100:.1f}%)")
    print(f"  - Testing Set    : {len(test_pairs)} pairs ({len(test_pairs)/total_pairs*100:.1f}%)")

    # Define directories in both dataset/ and TerraVisionAI/dataset/
    split_configs = [
        ("train", train_pairs),
        ("validation", val_pairs),
        ("test", test_pairs)
    ]

    base_roots = [
        os.path.join(base_dir, "dataset"),
        os.path.join(base_dir, "TerraVisionAI", "dataset")
    ]

    target_res = (256, 256)
    print(f"\n[2] Processing & Resizing Pairs to {target_res[0]}x{target_res[1]} (Lanczos)...")

    manifest = {
        "dataset_name": "Pix2PixHD_YandexMaps",
        "random_seed": 42,
        "total_pairs": total_pairs,
        "train_count": len(train_pairs),
        "validation_count": len(val_pairs),
        "test_count": len(test_pairs),
        "processed_resolution": f"{target_res[0]}x{target_res[1]}",
        "train_files": train_pairs,
        "validation_files": val_pairs,
        "test_files": test_pairs
    }

    # Save manifest
    manifest_path = os.path.join(base_dir, "dataset", "dataset_split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    # Mirror manifest
    with open(os.path.join(base_dir, "TerraVisionAI", "dataset", "dataset_split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    print(f"  -> Saved dataset split manifest: {manifest_path}")

    # Process and organize each split
    for split_name, pairs in split_configs:
        print(f"  -> Preparing {split_name} split ({len(pairs)} pairs)...")
        for b_root in base_roots:
            split_map_dir = os.path.join(b_root, split_name, "maps")
            split_sat_dir = os.path.join(b_root, split_name, "satellites")
            os.makedirs(split_map_dir, exist_ok=True)
            os.makedirs(split_sat_dir, exist_ok=True)

        # Process images
        for fn in pairs:
            m_path = os.path.join(raw_maps_dir, fn)
            s_path = os.path.join(raw_sat_dir, fn)

            with Image.open(m_path) as m_raw, Image.open(s_path) as s_raw:
                m_proc = m_raw.convert("RGB").resize(target_res, Image.Resampling.LANCZOS)
                s_proc = s_raw.convert("RGB").resize(target_res, Image.Resampling.LANCZOS)

            # Save in both base_roots
            for b_root in base_roots:
                out_m = os.path.join(b_root, split_name, "maps", fn)
                out_s = os.path.join(b_root, split_name, "satellites", fn)
                m_proc.save(out_m, quality=95)
                s_proc.save(out_s, quality=95)

    # In dataset/processed, create side-by-side [Map | Satellite] 512x256 images (standard Pix2Pix format)
    print(f"\n[3] Creating Pix2Pix Standard Composites [Map | Satellite] in dataset/processed/...")
    for b_root in base_roots:
        proc_dir = os.path.join(b_root, "processed")
        os.makedirs(proc_dir, exist_ok=True)
        for fn in common_pairs:
            m_path = os.path.join(raw_maps_dir, fn)
            s_path = os.path.join(raw_sat_dir, fn)

            with Image.open(m_path) as m_raw, Image.open(s_path) as s_raw:
                m_proc = m_raw.convert("RGB").resize(target_res, Image.Resampling.LANCZOS)
                s_proc = s_raw.convert("RGB").resize(target_res, Image.Resampling.LANCZOS)

            # Concatenate horizontally: Map on Left (Input A), Satellite on Right (Target B)
            composite = Image.new("RGB", (target_res[0] * 2, target_res[1]))
            composite.paste(m_proc, (0, 0))
            composite.paste(s_proc, (target_res[0], 0))

            composite.save(os.path.join(proc_dir, fn), quality=95)

    print(f"  -> Generated {len(common_pairs)} composite pairs in dataset/processed/")

    print("\n" + "=" * 65)
    print("Dataset preparation and splitting completed successfully!")
    print("=" * 65)
    return True

if __name__ == "__main__":
    prepare_and_split()
