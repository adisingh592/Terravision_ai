"""
download_all_datasets.py
Downloads all 6 additional geospatial datasets (disk-safe & resumable) and
builds a unified paired 256x256 training dataset in dataset/combined/
without modifying the original dataset/train, validation, or test splits.
"""

import os
import sys
import tarfile
import zipfile
import shutil
import random
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = PROJECT_ROOT / "dataset" / "external"
COMBINED_DIR = PROJECT_ROOT / "dataset" / "combined"


def download_file(url: str, dest: Path, desc: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[SKIP] {desc} already downloaded ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return
    import requests

    print(f"[DOWNLOAD] {desc} -> {dest}")
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def download_google_maps():
    out_dir = EXTERNAL_DIR / "google_maps"
    tgz_path = out_dir / "maps.tar.gz"
    download_file(
        "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/maps.tar.gz",
        tgz_path,
        "Google Maps (UC Berkeley)",
    )
    extracted = out_dir / "maps"
    if not extracted.exists():
        print("[EXTRACT] Extracting maps.tar.gz ...")
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(out_dir)
    print(f"[OK] Google Maps ready at {extracted}")
    return extracted


def download_landcover_ai():
    out_dir = EXTERNAL_DIR / "landcover_ai"
    zip_path = out_dir / "landcover.ai.v1.zip"
    download_file(
        "https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip",
        zip_path,
        "LandCover.ai (v1)",
    )
    images_dir = out_dir / "images"
    if not images_dir.exists():
        print("[EXTRACT] Extracting landcover.ai.v1.zip ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
    print(f"[OK] LandCover.ai ready at {out_dir}")
    return out_dir


def _save_pair(inp_rgb: Image.Image, sat_rgb: Image.Image, split: str, name: str):
    map_dir = COMBINED_DIR / split / "maps"
    sat_dir = COMBINED_DIR / split / "satellites"
    map_dir.mkdir(parents=True, exist_ok=True)
    sat_dir.mkdir(parents=True, exist_ok=True)
    inp_rgb.resize((256, 256), Image.Resampling.BICUBIC).save(map_dir / f"{name}.png")
    sat_rgb.resize((256, 256), Image.Resampling.BICUBIC).save(sat_dir / f"{name}.png")


def _mask_to_schematic(mask_arr: np.ndarray, mode: str) -> Image.Image:
    """
    Converts semantic/binary masks into a clean cartographic schematic palette
    aligned with Pix2PixHD_YandexMaps (cream background, tan buildings, orange roads,
    soft green vegetation, light blue water) so the Generator learns unified styling.
    """
    h, w = mask_arr.shape[:2]
    canvas = np.full((h, w, 3), (249, 246, 232), dtype=np.uint8)  # cream background

    if mode == "landcover":
        # 0: unlabeled, 1: building, 2: woodland, 3: water, 4: road
        canvas[mask_arr == 2] = (214, 232, 188)  # soft park green
        canvas[mask_arr == 3] = (182, 217, 242)  # water blue
        canvas[mask_arr == 4] = (247, 198, 102)  # road orange-yellow
        canvas[mask_arr == 1] = (224, 214, 188)  # building tan
    elif mode == "roads":
        road = mask_arr > 127 if mask_arr.max() > 1 else mask_arr > 0
        canvas[road] = (247, 198, 102)
    elif mode == "buildings":
        bld = mask_arr > 127 if mask_arr.max() > 1 else mask_arr > 0
        canvas[bld] = (224, 214, 188)
    elif mode == "rgb_mask":
        # DeepGlobe color mask: urban=cyan, agri=yellow, range=magenta, forest=green, water=blue
        if mask_arr.ndim == 3:
            r, g, b = mask_arr[:, :, 0], mask_arr[:, :, 1], mask_arr[:, :, 2]
            forest = (g > 150) & (r < 100) & (b < 100)
            water = (b > 150) & (r < 100) & (g < 100)
            urban = (g > 150) & (b > 150) & (r < 100)
            canvas[forest] = (214, 232, 188)
            canvas[water] = (182, 217, 242)
            canvas[urban] = (224, 214, 188)
    return Image.fromarray(canvas, mode="RGB")


def process_yandex_baseline():
    count = 0
    for split_src, split_dst in [("train", "train"), ("validation", "validation"), ("test", "test")]:
        m_dir = PROJECT_ROOT / "dataset" / split_src / "maps"
        s_dir = PROJECT_ROOT / "dataset" / split_src / "satellites"
        if not m_dir.exists():
            continue
        for f in sorted(m_dir.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                sat_f = s_dir / f.name
                if sat_f.exists():
                    with Image.open(f) as im_m, Image.open(sat_f) as im_s:
                        _save_pair(im_m.convert("RGB"), im_s.convert("RGB"), split_dst, f"yandex_{f.stem}")
                        count += 1
    print(f"[OK] Added {count} YandexMaps baseline pairs to dataset/combined/")


def process_google_maps(maps_dir: Path, max_train=1096, max_val=200):
    count = 0
    # In UC Berkeley maps.tar.gz, each image is 1200x600: left=satellite (A), right=map (B)
    for src_split, dst_split, limit in [("train", "train", max_train), ("val", "validation", max_val)]:
        src_dir = maps_dir / src_split
        if not src_dir.exists():
            continue
        files = sorted(src_dir.glob("*.jpg"))[:limit]
        for f in tqdm(files, desc=f"Processing Google Maps ({src_split})"):
            with Image.open(f) as im:
                im = im.convert("RGB")
                w, h = im.size
                sat = im.crop((0, 0, w // 2, h))
                mp = im.crop((w // 2, 0, w, h))
                _save_pair(mp, sat, dst_split, f"gmaps_{src_split}_{f.stem}")
                count += 1
    print(f"[OK] Added {count} Google Maps pairs to dataset/combined/")


def process_landcover_ai(lc_dir: Path, max_tiles=300):
    images_dir = lc_dir / "images"
    masks_dir = lc_dir / "masks"
    if not images_dir.exists() or not masks_dir.exists():
        print("[WARN] LandCover.ai images/masks folders not found, skipping.")
        return
    saved = 0
    img_files = sorted(images_dir.glob("*.tif"))
    for img_path in tqdm(img_files, desc="Tiling LandCover.ai"):
        if saved >= max_tiles:
            break
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            continue
        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = mask.shape
        step = 512
        for y in range(0, h - step + 1, step):
            for x in range(0, w - step + 1, step):
                if saved >= max_tiles:
                    break
                m_patch = mask[y:y + step, x:x + step]
                # Keep informative tiles with buildings/roads/water/woodland
                if np.count_nonzero(m_patch) < (step * step * 0.15):
                    continue
                i_patch = img_rgb[y:y + step, x:x + step]
                sat_pil = Image.fromarray(i_patch, mode="RGB")
                map_pil = _mask_to_schematic(m_patch, "landcover")
                split = "validation" if saved % 10 == 0 else "train"
                _save_pair(map_pil, sat_pil, split, f"landcover_{img_path.stem}_{y}_{x}")
                saved += 1
    print(f"[OK] Added {saved} LandCover.ai tiles to dataset/combined/")


def download_and_process_hf_dataset(repo_id: str, prefix: str, mode: str, max_items: int = 200):
    from datasets import load_dataset

    out_dir = EXTERNAL_DIR / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[HF] Streaming/downloading up to {max_items} pairs from {repo_id} ...")
    try:
        ds = load_dataset(repo_id, split="train", streaming=True)
    except Exception as e:
        print(f"[WARN] Could not stream {repo_id}: {e}")
        return

    saved = 0
    for idx, sample in enumerate(ds):
        if saved >= max_items:
            break
        keys = list(sample.keys())
        img_obj = None
        mask_obj = None
        for k in keys:
            kl = k.lower()
            v = sample[k]
            if isinstance(v, Image.Image):
                if any(t in kl for t in ("mask", "label", "target", "road", "building", "ground", "seg")):
                    if mask_obj is None:
                        mask_obj = v
                elif any(t in kl for t in ("image", "img", "sat", "rgb", "input")):
                    if img_obj is None:
                        img_obj = v
        if img_obj is None or mask_obj is None:
            imgs = [sample[k] for k in keys if isinstance(sample[k], Image.Image)]
            if len(imgs) >= 2:
                img_obj, mask_obj = imgs[0], imgs[1]
            else:
                continue

        sat_pil = img_obj.convert("RGB")
        if mode == "rgb_mask":
            m_arr = np.array(mask_obj.convert("RGB"))
        else:
            m_arr = np.array(mask_obj.convert("L"))
        map_pil = _mask_to_schematic(m_arr, mode)
        split = "validation" if saved % 10 == 0 else "train"
        _save_pair(map_pil, sat_pil, split, f"{prefix}_{saved:04d}")
        saved += 1

    print(f"[OK] Added {saved} pairs from {repo_id} to dataset/combined/")


def main():
    print("=" * 68)
    print("TerraVision AI - Multi-Dataset Downloader & Unified Pair Builder")
    print("=" * 68)

    process_yandex_baseline()

    # 1. Google Maps (UC Berkeley)
    try:
        gmaps_dir = download_google_maps()
        process_google_maps(gmaps_dir, max_train=1096, max_val=200)
    except Exception as e:
        print(f"[ERROR] Google Maps failed: {e}")

    # 2. LandCover.ai
    try:
        lc_dir = download_landcover_ai()
        process_landcover_ai(lc_dir, max_tiles=300)
    except Exception as e:
        print(f"[ERROR] LandCover.ai failed: {e}")

    # 3. Massachusetts Roads (Hugging Face)
    download_and_process_hf_dataset("asolodin/massachusetts_roads_dataset_500", "mass_roads", "roads", max_items=250)

    # 4. DeepGlobe Land Cover (Hugging Face)
    download_and_process_hf_dataset("snchen1230/DeepGlobeLandCover", "deepglobe", "rgb_mask", max_items=200)

    # 5. Inria Aerial Image Labeling (Hugging Face)
    download_and_process_hf_dataset("blanchon/INRIA-Aerial-Image-Labeling", "inria", "buildings", max_items=150)

    # 6. SpaceNet (Hugging Face)
    download_and_process_hf_dataset("Alcif36001/roof-spacenet-mini", "spacenet", "buildings", max_items=150)

    for s in ("train", "validation", "test"):
        n = len(list((COMBINED_DIR / s / "maps").glob("*.png"))) if (COMBINED_DIR / s / "maps").exists() else 0
        print(f"[SUMMARY] combined/{s}: {n} pairs")

    print("\n[DONE] Multi-dataset preparation complete. Run train_all_datasets.bat to train!")


if __name__ == "__main__":
    main()
