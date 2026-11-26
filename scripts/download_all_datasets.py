"""
download_all_datasets.py
Downloads ONLY:
  1. Google Maps (alogreer/maps-to-satellite on Hugging Face)
  2. DeepGlobe Land Cover (Zongrong/DeepGlobe_LandCover_Classification_Dataset on Hugging Face)
and combines them with the existing YandexMaps baseline pairs into dataset/combined/
with live terminal progress bars.
"""

import os
import sys
import json
import shutil
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = PROJECT_ROOT / "dataset" / "external"
COMBINED_DIR = PROJECT_ROOT / "dataset" / "combined"


def download_file_live(url: str, dest: Path, desc: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 100:
        print(f"[SKIP] {desc} already downloaded ({dest.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        return
    print(f"[DOWNLOAD] {desc} -> {dest}", flush=True)
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, unit_divisor=1024, desc=desc, dynamic_ncols=True
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def _save_pair(inp_rgb: Image.Image, sat_rgb: Image.Image, split: str, name: str):
    map_dir = COMBINED_DIR / split / "maps"
    sat_dir = COMBINED_DIR / split / "satellites"
    map_dir.mkdir(parents=True, exist_ok=True)
    sat_dir.mkdir(parents=True, exist_ok=True)
    inp_rgb.resize((256, 256), Image.Resampling.BICUBIC).save(map_dir / f"{name}.png")
    sat_rgb.resize((256, 256), Image.Resampling.BICUBIC).save(sat_dir / f"{name}.png")


def _deepglobe_mask_to_schematic(mask_arr: np.ndarray) -> Image.Image:
    """
    Maps DeepGlobe RGB land-cover classes into TerraVision's cartographic palette:
      - Urban (cyan: R<100, G>150, B>150)       -> tan/beige building blocks (224, 214, 188)
      - Forest (green: R<100, G>150, B<100)     -> soft park green (214, 232, 188)
      - Water (blue: R<100, G<100, B>150)       -> light water blue (182, 217, 242)
      - Agriculture (yellow: R>150, G>150, B<100)-> pale yellow-cream (245, 240, 210)
      - Rangeland (magenta: R>150, G<100, B>150)-> warm cream (247, 236, 206)
      - Barren / Unknown                        -> cream base (249, 246, 232)
    """
    h, w = mask_arr.shape[:2]
    canvas = np.full((h, w, 3), (249, 246, 232), dtype=np.uint8)
    r, g, b = mask_arr[:, :, 0], mask_arr[:, :, 1], mask_arr[:, :, 2]

    agri = (r > 150) & (g > 150) & (b < 100)
    rangeland = (r > 150) & (g < 100) & (b > 150)
    forest = (r < 100) & (g > 150) & (b < 100)
    water = (r < 100) & (g < 100) & (b > 150)
    urban = (r < 100) & (g > 150) & (b > 150)

    canvas[agri] = (245, 240, 210)
    canvas[rangeland] = (247, 236, 206)
    canvas[forest] = (214, 232, 188)
    canvas[water] = (182, 217, 242)
    canvas[urban] = (224, 214, 188)
    return Image.fromarray(canvas, mode="RGB")


def process_yandex_baseline():
    print("\n[1/3] Copying YandexMaps baseline pairs...", flush=True)
    count = 0
    for split in ("train", "validation", "test"):
        m_dir = PROJECT_ROOT / "dataset" / split / "maps"
        s_dir = PROJECT_ROOT / "dataset" / split / "satellites"
        if not m_dir.exists():
            continue
        for f in sorted(m_dir.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                sat_f = s_dir / f.name
                if sat_f.exists():
                    with Image.open(f) as im_m, Image.open(sat_f) as im_s:
                        _save_pair(im_m.convert("RGB"), im_s.convert("RGB"), split, f"yandex_{f.stem}")
                        count += 1
    print(f"[OK] Added {count} YandexMaps pairs.", flush=True)


def download_and_process_google_maps():
    print("\n[2/3] Downloading Google Maps (alogreer/maps-to-satellite)...", flush=True)
    gmaps_dir = EXTERNAL_DIR / "google_maps"
    gmaps_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://huggingface.co/datasets/alogreer/maps-to-satellite/resolve/main"

    for fname in ("metadata.jsonl", "source.zip", "target.zip"):
        download_file_live(f"{base_url}/{fname}", gmaps_dir / fname, f"Google Maps ({fname})")

    src_extract = gmaps_dir / "source"
    tgt_extract = gmaps_dir / "target"
    if not src_extract.exists():
        print("[EXTRACT] Extracting source.zip ...", flush=True)
        with zipfile.ZipFile(gmaps_dir / "source.zip", "r") as zf:
            zf.extractall(gmaps_dir)
    if not tgt_extract.exists():
        print("[EXTRACT] Extracting target.zip ...", flush=True)
        with zipfile.ZipFile(gmaps_dir / "target.zip", "r") as zf:
            zf.extractall(gmaps_dir)

    src_files = sorted(p for p in src_extract.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")) if src_extract.exists() else []
    added = 0
    for idx, sp in enumerate(tqdm(src_files, desc="Processing Google Maps", dynamic_ncols=True)):
        tp = tgt_extract / sp.name
        if not tp.exists():
            continue
        split = "validation" if idx % 10 == 0 else "train"
        with Image.open(sp) as im_m, Image.open(tp) as im_s:
            _save_pair(im_m.convert("RGB"), im_s.convert("RGB"), split, f"gmaps_{idx:04d}")
            added += 1

    print(f"[OK] Added {added} Google Maps pairs.", flush=True)


def download_and_process_deepglobe(max_pairs: int = 300):
    print("\n[3/3] Listing & downloading DeepGlobe Land Cover (Zongrong/DeepGlobe_LandCover_Classification_Dataset)...", flush=True)
    dg_dir = EXTERNAL_DIR / "deepglobe_land_cover"
    dg_dir.mkdir(parents=True, exist_ok=True)
    repo_id = "Zongrong/DeepGlobe_LandCover_Classification_Dataset"
    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main"

    api = HfApi()
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    sat_files = {f.replace("train/", "").replace("_sat.jpg", ""): f for f in all_files if f.startswith("train/") and f.endswith("_sat.jpg")}
    mask_files = {f.replace("train/", "").replace("_mask.png", ""): f for f in all_files if f.startswith("train/") and f.endswith("_mask.png")}

    common_ids = sorted(set(sat_files.keys()) & set(mask_files.keys()))[:max_pairs]
    print(f"[INFO] Found {len(sat_files)} paired train scenes; downloading {len(common_ids)} pairs...", flush=True)

    def _fetch_pair(scene_id: str):
        sat_rel = sat_files[scene_id]
        msk_rel = mask_files[scene_id]
        sat_local = dg_dir / sat_rel
        msk_local = dg_dir / msk_rel
        sat_local.parent.mkdir(parents=True, exist_ok=True)
        for rel, local in ((sat_rel, sat_local), (msk_rel, msk_local)):
            if not local.exists() or local.stat().st_size == 0:
                r = requests.get(f"{base_url}/{rel}", timeout=60, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                local.write_bytes(r.content)
        return scene_id, sat_local, msk_local

    downloaded = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(_fetch_pair, sid): sid for sid in common_ids}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading DeepGlobe pairs", dynamic_ncols=True):
            try:
                downloaded.append(fut.result())
            except Exception as exc:
                print(f"[WARN] Failed {futures[fut]}: {exc}", flush=True)

    added = 0
    for idx, (sid, sat_local, msk_local) in enumerate(tqdm(sorted(downloaded), desc="Processing DeepGlobe pairs", dynamic_ncols=True)):
        with Image.open(sat_local) as im_s, Image.open(msk_local) as im_m:
            sat_rgb = im_s.convert("RGB")
            mask_arr = np.array(im_m.convert("RGB"))
            map_rgb = _deepglobe_mask_to_schematic(mask_arr)
            split = "validation" if idx % 10 == 0 else "train"
            _save_pair(map_rgb, sat_rgb, split, f"deepglobe_{sid}")
            added += 1

    print(f"[OK] Added {added} DeepGlobe Land Cover pairs.", flush=True)


def main():
    print("=" * 72, flush=True)
    print("TerraVision AI - Google Maps & DeepGlobe Land Cover Downloader", flush=True)
    print("=" * 72, flush=True)

    if COMBINED_DIR.exists():
        print("[CLEAN] Resetting dataset/combined/ for clean rebuild...", flush=True)
        shutil.rmtree(COMBINED_DIR)

    process_yandex_baseline()
    download_and_process_google_maps()
    download_and_process_deepglobe(max_pairs=300)

    print("\n" + "=" * 72, flush=True)
    for s in ("train", "validation", "test"):
        n = len(list((COMBINED_DIR / s / "maps").glob("*.png"))) if (COMBINED_DIR / s / "maps").exists() else 0
        print(f"  combined/{s:<10} : {n} paired images", flush=True)
    print("=" * 72, flush=True)
    print("[DONE] Ready! Run train_all_datasets.bat in your terminal to train.", flush=True)


if __name__ == "__main__":
    main()
