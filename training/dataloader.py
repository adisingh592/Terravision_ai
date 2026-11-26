"""
dataloader.py
TerraVision AI - DataLoader Construction for Training & Validation

Handles:
1. Instantiation of PairedMapDataset for train and validation splits.
2. Synchronized data augmentation for training (Random jitter crop, horizontal/vertical flip).
3. Deterministic center-resize preprocessing for validation without augmentation.
4. PyTorch DataLoader creation with optimal batching, shuffling, and memory pinning.
5. Windows-compatible multiprocess settings (num_workers=0 by default).
"""

import os
import sys
import torch
from torch.utils.data import DataLoader

# Add project root to sys.path to ensure modular imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.dataset_loader import PairedMapDataset


def create_dataloaders(
    train_maps_dir=None,
    train_sats_dir=None,
    val_maps_dir=None,
    val_sats_dir=None,
    batch_size=4,
    img_size=256,
    num_workers=0,
    pin_memory=True
):
    """
    Creates and returns train and validation DataLoaders.

    Args:
        train_maps_dir (str): Path to training maps directory.
        train_sats_dir (str): Path to training satellites directory.
        val_maps_dir (str): Path to validation maps directory.
        val_sats_dir (str): Path to validation satellites directory.
        batch_size (int): Number of image pairs per batch (default: 4).
        img_size (int): Square image resolution (default: 256).
        num_workers (int): Number of subprocesses for data loading (default: 0 for Windows).
        pin_memory (bool): If True, pins memory tensors for fast GPU transfer.

    Returns:
        train_loader (DataLoader): Training DataLoader with augmentation and shuffling.
        val_loader (DataLoader or None): Validation DataLoader without augmentation.
    """
    # Default path resolution relative to TERRAVISION_DATASET_ROOT or PROJECT_ROOT/dataset
    dataset_root = os.environ.get("TERRAVISION_DATASET_ROOT", os.path.join(PROJECT_ROOT, "dataset"))
    if not os.path.isabs(dataset_root):
        dataset_root = os.path.join(PROJECT_ROOT, dataset_root)

    if train_maps_dir is None:
        train_maps_dir = os.path.join(dataset_root, "train", "maps")
    if train_sats_dir is None:
        train_sats_dir = os.path.join(dataset_root, "train", "satellites")
    if val_maps_dir is None:
        val_maps_dir = os.path.join(dataset_root, "validation", "maps")
    if val_sats_dir is None:
        val_sats_dir = os.path.join(dataset_root, "validation", "satellites")

    # Pin memory only if CUDA is actually available
    use_pin_memory = pin_memory and torch.cuda.is_available()

    # 1. Training Dataset & Loader
    train_dataset = PairedMapDataset(
        maps_dir=train_maps_dir,
        satellites_dir=train_sats_dir,
        img_size=img_size,
        augment=True
    )

    # drop_last=True ensures all batches have identical size (prevents batch_size=1 BatchNorm failure)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=(len(train_dataset) > batch_size)
    )

    # 2. Validation Dataset & Loader
    val_loader = None
    if os.path.exists(val_maps_dir) and os.path.exists(val_sats_dir):
        val_dataset = PairedMapDataset(
            maps_dir=val_maps_dir,
            satellites_dir=val_sats_dir,
            img_size=img_size,
            augment=False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(batch_size, len(val_dataset)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            drop_last=False
        )

    return train_loader, val_loader


if __name__ == "__main__":
    print("Testing DataLoader construction...")
    train_ld, val_ld = create_dataloaders(batch_size=2)
    print(f"  Train DataLoader batches : {len(train_ld)} (Total images: {len(train_ld.dataset)})")
    if val_ld:
        print(f"  Val DataLoader batches   : {len(val_ld)} (Total images: {len(val_ld.dataset)})")

    sample_batch = next(iter(train_ld))
    print(f"  Batch Map Tensor Shape   : {sample_batch['map'].shape}")
    print(f"  Batch Sat Tensor Shape   : {sample_batch['satellite'].shape}")
    print("  DataLoader Verification  : SUCCESSFUL!")
