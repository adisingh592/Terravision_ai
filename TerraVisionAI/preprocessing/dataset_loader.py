"""
dataset_loader.py
TerraVision AI - Paired Map & Satellite PyTorch Dataset

Reads paired schematic maps (input domain X) and satellite images (target domain Y):
1. Verifies that map and satellite images correspond to the exact same pair filename.
2. Ensures both images are RGB format.
3. Performs synchronized paired data augmentation (the identical spatial transformation
   is applied to BOTH images simultaneously).
4. Converts images to float32 tensors.
5. Normalizes pixel values from [0, 255] to [-1.0, 1.0], matching the Generator's Tanh range.
"""

import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class PairedMapDataset(Dataset):
    """
    PyTorch Dataset for paired schematic map to satellite image translation.
    """
    def __init__(self, maps_dir, satellites_dir, img_size=256, augment=False):
        """
        Args:
            maps_dir (str): Directory containing input schematic maps.
            satellites_dir (str): Directory containing ground-truth satellite images.
            img_size (int): Target square image dimension (default: 256).
            augment (bool): Whether to apply synchronized data augmentation.
        """
        self.maps_dir = maps_dir
        self.satellites_dir = satellites_dir
        self.img_size = img_size
        self.augment = augment

        if not os.path.exists(maps_dir):
            raise FileNotFoundError(f"Maps directory not found: {maps_dir}")
        if not os.path.exists(satellites_dir):
            raise FileNotFoundError(f"Satellites directory not found: {satellites_dir}")

        # Find matching image pairs by filename
        map_files = set(f for f in os.listdir(maps_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        sat_files = set(f for f in os.listdir(satellites_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))

        # Sort files numerically if filenames are numbers (e.g., '1.jpg', '2.jpg')
        self.filenames = sorted(
            list(map_files.intersection(sat_files)),
            key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x
        )

        if len(self.filenames) == 0:
            raise ValueError(f"No matching image pairs found between {maps_dir} and {satellites_dir}!")

    def __len__(self):
        return len(self.filenames)

    def apply_synchronized_augmentation(self, img_map, img_sat):
        """
        Applies identical spatial transformations to BOTH images in the pair.
        Never augment the input and target independently!
        """
        # 1. Random Jitter (Resize slightly larger then random crop)
        # Resize to 286x286, then randomly crop back to 256x256
        jitter_size = int(self.img_size * 1.12)  # 286 for img_size=256
        img_map = TF.resize(img_map, (jitter_size, jitter_size), interpolation=TF.InterpolationMode.BICUBIC)
        img_sat = TF.resize(img_sat, (jitter_size, jitter_size), interpolation=TF.InterpolationMode.BICUBIC)

        # Random crop with identical coordinates for both images
        max_y = jitter_size - self.img_size
        max_x = jitter_size - self.img_size
        top = random.randint(0, max(0, max_y))
        left = random.randint(0, max(0, max_x))
        img_map = TF.crop(img_map, top, left, self.img_size, self.img_size)
        img_sat = TF.crop(img_sat, top, left, self.img_size, self.img_size)

        # 2. Random Horizontal Flip (p=0.5)
        if random.random() > 0.5:
            img_map = TF.hflip(img_map)
            img_sat = TF.hflip(img_sat)

        # 3. Random Vertical Flip (p=0.5) - appropriate for overhead satellite/map imagery
        if random.random() > 0.5:
            img_map = TF.vflip(img_map)
            img_sat = TF.vflip(img_sat)

        return img_map, img_sat

    def normalize(self, tensor):
        """
        Converts a [0.0, 1.0] tensor to [-1.0, 1.0] range.
        Formula: (x - 0.5) / 0.5 = 2.0 * x - 1.0
        """
        return (tensor - 0.5) / 0.5

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        map_path = os.path.join(self.maps_dir, filename)
        sat_path = os.path.join(self.satellites_dir, filename)

        # 1. Load images and ensure 3-channel RGB
        with Image.open(map_path) as m_img:
            img_map = m_img.convert("RGB")
        with Image.open(sat_path) as s_img:
            img_sat = s_img.convert("RGB")

        # 2. Apply synchronized augmentation or standard resize
        if self.augment:
            img_map, img_sat = self.apply_synchronized_augmentation(img_map, img_sat)
        else:
            img_map = TF.resize(img_map, (self.img_size, self.img_size), interpolation=TF.InterpolationMode.BICUBIC)
            img_sat = TF.resize(img_sat, (self.img_size, self.img_size), interpolation=TF.InterpolationMode.BICUBIC)

        # 3. Convert PIL Image to PyTorch Tensor [C, H, W] in range [0.0, 1.0]
        tensor_map = TF.to_tensor(img_map)
        tensor_sat = TF.to_tensor(img_sat)

        # 4. Normalize to [-1.0, 1.0] to match Generator Tanh output
        tensor_map = self.normalize(tensor_map)
        tensor_sat = self.normalize(tensor_sat)

        return {
            "map": tensor_map,
            "satellite": tensor_sat,
            "filename": filename
        }


if __name__ == "__main__":
    # Quick sanity check
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_maps = os.path.join(base_dir, "dataset", "train", "maps")
    test_sats = os.path.join(base_dir, "dataset", "train", "satellites")

    dataset = PairedMapDataset(test_maps, test_sats, img_size=256, augment=True)
    print("PairedMapDataset Sanity Check:")
    print(f"  Dataset Length        : {len(dataset)} image pairs")
    item = dataset[0]
    print(f"  Sample Map Shape      : {item['map'].shape}")
    print(f"  Sample Satellite Shape: {item['satellite'].shape}")
    print(f"  Map Value Range       : [{item['map'].min():.2f}, {item['map'].max():.2f}]")
    print(f"  Sat Value Range       : [{item['satellite'].min():.2f}, {item['satellite'].max():.2f}]")
    assert item['map'].shape == (3, 256, 256)
    assert item['satellite'].shape == (3, 256, 256)
    assert item['map'].min() >= -1.0 and item['map'].max() <= 1.0
    assert item['satellite'].min() >= -1.0 and item['satellite'].max() <= 1.0
    print("  Verification: SUCCESSFUL!")
