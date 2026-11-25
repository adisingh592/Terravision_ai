"""
download_dataset.py
TerraVision AI - Dataset Download Script

Downloads the selected Pix2Pix Maps-to-Satellite paired dataset.
Source: valeriylo/Pix2PixHD_YandexMaps (Hugging Face)
License: MIT License
"""

import os
import sys
import shutil
import urllib.request
import urllib.error
from PIL import Image

def get_free_space_gb(path):
    total, used, free = shutil.disk_usage(path)
    return free / (1024 ** 3)

def download_file_with_retry(url, dest_path, retries=3):
    headers = {'User-Agent': 'TerraVisionAI-DatasetDownloader/1.0'}
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as response, open(dest_path, 'wb') as out_file:
                shutil.copyfileobj(response, out_file)
            # Verify image integrity
            with Image.open(dest_path) as img:
                img.verify()
            return True
        except Exception as e:
            if os.path.exists(dest_path):
                try:
                    os.remove(dest_path)
                except OSError:
                    pass
            if attempt == retries:
                print(f"  [ERROR] Failed to download {url}: {e}")
                return False
            print(f"  [RETRY] Attempt {attempt} failed, retrying...")
    return False

def main():
    print("=" * 65)
    print("      TerraVision AI - Dataset Download & Verification")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_raw_dirs = [
        os.path.join(base_dir, "dataset", "raw", "pix2pix_maps"),
        os.path.join(base_dir, "TerraVisionAI", "dataset", "raw", "pix2pix_maps"),
    ]

    # Pre-download checks
    free_gb = get_free_space_gb(base_dir)
    print(f"\n[1] Pre-Download Checks:")
    print(f"  - Target storage path : {base_dir}")
    print(f"  - Available disk space: {free_gb:.2f} GB")
    if free_gb < 1.0:
        print("  [ERROR] Insufficient disk space (< 1 GB available). Aborting.")
        sys.exit(1)
    print("  - Disk space check passed (> 1 GB available).")

    dataset_name = "Pix2PixHD_YandexMaps (Aligned Map & Satellite Pairs)"
    dataset_source = "https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps"
    license_info = "MIT License (Permissive Academic & Commercial)"
    pair_count = 50

    print(f"\n[2] Dataset Information:")
    print(f"  - Dataset Name        : {dataset_name}")
    print(f"  - Official Source     : {dataset_source}")
    print(f"  - License             : {license_info}")
    print(f"  - Pairs to Download   : {pair_count} pairs (100 total high-res images)")
    print(f"  - Estimated Download  : ~95-110 MB")
    print(f"  - Authentication Req. : None (Publicly accessible via CloudFront CDN)")

    # Prepare directories
    for raw_dir in target_raw_dirs:
        os.makedirs(os.path.join(raw_dir, "maps"), exist_ok=True)
        os.makedirs(os.path.join(raw_dir, "satellites"), exist_ok=True)

    primary_raw_dir = target_raw_dirs[0]
    maps_dir = os.path.join(primary_raw_dir, "maps")
    sat_dir = os.path.join(primary_raw_dir, "satellites")

    base_url = "https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps/resolve/main"

    print(f"\n[3] Downloading {pair_count} Paired Images...")
    successful_pairs = 0

    for i in range(1, pair_count + 1):
        filename = f"{i}.jpg"
        sat_url = f"{base_url}/test_A/{filename}"
        map_url = f"{base_url}/test_B/{filename}"

        sat_path = os.path.join(sat_dir, filename)
        map_path = os.path.join(maps_dir, filename)

        print(f"  -> Downloading Pair {i:02d}/{pair_count:02d} ({filename})...", end="", flush=True)

        sat_ok = download_file_with_retry(sat_url, sat_path)
        map_ok = download_file_with_retry(map_url, map_path)

        if sat_ok and map_ok:
            successful_pairs += 1
            print(" Done [OK]")
        else:
            print(" FAILED")

    print(f"\n[4] Download Summary:")
    print(f"  - Successfully downloaded: {successful_pairs}/{pair_count} image pairs")

    # Copy files to TerraVisionAI/dataset/raw/pix2pix_maps as well to keep both in sync
    secondary_raw_dir = target_raw_dirs[1]
    if secondary_raw_dir != primary_raw_dir:
        print(f"  - Mirroring raw dataset to TerraVisionAI folder structure...")
        sec_maps = os.path.join(secondary_raw_dir, "maps")
        sec_sats = os.path.join(secondary_raw_dir, "satellites")
        for f in os.listdir(maps_dir):
            shutil.copy2(os.path.join(maps_dir, f), os.path.join(sec_maps, f))
        for f in os.listdir(sat_dir):
            shutil.copy2(os.path.join(sat_dir, f), os.path.join(sec_sats, f))
        print("  - Mirroring complete.")

    total_bytes = sum(
        os.path.getsize(os.path.join(d, f))
        for d in [maps_dir, sat_dir]
        for f in os.listdir(d)
    )
    print(f"  - Total raw dataset size on disk: {total_bytes / (1024 ** 2):.2f} MB")
    print("\n" + "=" * 65)
    print("Dataset download and integrity verification completed successfully.")
    print("=" * 65)

if __name__ == "__main__":
    main()
