# TerraVision AI – Dataset Documentation

## 1. Dataset Origin & Source

- **Dataset Name**: `Pix2PixHD_YandexMaps` (Curated Paired Schematic Map & Satellite Subset)
- **Source**: Hugging Face (`https://huggingface.co/datasets/valeriylo/Pix2PixHD_YandexMaps`)
- **License**: MIT License (as published on the source dataset repository)
- **Download Script**: [`preprocessing/download_dataset.py`](../preprocessing/download_dataset.py)
- **Metadata Files**: [`dataset/dataset_info.json`](../dataset/dataset_info.json) & [`dataset/dataset_split_manifest.json`](../dataset/dataset_split_manifest.json)

---

## 2. Composition & Dimensions

- **Total Pairs**: **50 paired images** (`100` individual image files)
- **Input Domain ($X$)**: Schematic / cartographic street and land-use maps
- **Target Domain ($Y$)**: Corresponding satellite / aerial orthophotography
- **Raw Resolution**: `2940 × 2940` pixels, 24-bit RGB JPEG (`93.24 MB` total raw storage)
- **Processed Model Resolution**: `256 × 256` pixels, 24-bit RGB JPEG
- **Composite Format**: `512 × 256` horizontal `[Map | Satellite]` pairs stored in `dataset/processed/`
- **Integrity Check**: `0` corrupted images detected across all 100 files

---

## 3. Data Organization & Pairing Methodology

- Raw files are stored in `dataset/raw/pix2pix_maps/maps/` and `dataset/raw/pix2pix_maps/satellites/` with exact numeric filename parity (`1.jpg` through `50.jpg`).
- `preprocessing/verify_pairs.py` enforces 1:1 filename intersection, RGB color mode, and matching dimensions between each schematic map and its corresponding satellite tile.

---

## 4. Train / Validation / Test Split (`seed = 42`)

Prepared reproducibly by [`preprocessing/prepare_and_split.py`](../preprocessing/prepare_and_split.py):

| Split | Pair Count | Percentage | Purpose |
| :--- | :---: | :---: | :--- |
| **Train** | `40` | `80%` | Gradient updates for Generator & Discriminator |
| **Validation** | `5` | `10%` | Epoch-level L1 monitoring & best checkpoint selection |
| **Test (Held-Out)** | `5` | `10%` | Unseen evaluation (`2.jpg`, `8.jpg`, `16.jpg`, `18.jpg`, `41.jpg`) |

---

## 5. Preprocessing & Synchronized Augmentation

Implemented in [`preprocessing/dataset_loader.py`](../preprocessing/dataset_loader.py):
1. **Training Split (`augment=True`)**:
   - Bicubic resize to `286 × 286` followed by **synchronized random crop** to `256 × 256` (identical crop coordinates for both map and satellite).
   - Synchronized random horizontal flip ($p = 0.5$) and vertical flip ($p = 0.5$).
   - Tensor conversion and normalization from `[0, 255]` $\to$ `[0.0, 1.0]` $\to$ `[-1.0, 1.0]`.
2. **Validation & Test Splits (`augment=False`)**:
   - Deterministic bicubic resize to `256 × 256` and normalization to `[-1.0, 1.0]`.

---

## 6. Dataset Limitations

- **Small Sample Count (`50` pairs)**: Downsampling 50 large `2940 × 2940` scenes directly to `256 × 256` yields 40 training pairs, restricting texture diversity and causing early validation variance.
- **Cartographic Ambiguity**: Sparse pale-cream regions in the schematic maps do not always distinguish open fields from water bodies (e.g., `16.jpg`).
- **Regional Bias**: Scenes reflect urban/suburban layouts present in the YandexMaps source subset.
