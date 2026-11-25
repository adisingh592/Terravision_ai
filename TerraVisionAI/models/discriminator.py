"""
discriminator.py
TerraVision AI - PatchGAN Discriminator

Architecture Overview:
The Discriminator evaluates whether a given satellite image realistically corresponds
to the input schematic map.
It uses a 70x70 PatchGAN architecture.

Why PatchGAN?
Standard GAN discriminators output a single scalar (0 to 1) for the entire image,
which often causes the generator to produce blurry images that satisfy global
color distributions but lack crisp local structures.
PatchGAN penalizes structure at the scale of local image patches. It outputs an
NxN grid (e.g. 30x30) of realism scores, where each grid cell has a receptive
field of 70x70 pixels. This compels the Generator to synthesize sharp, high-frequency
textures (individual streets, building roofs, shorelines) rather than blurry averages.

Inputs:
- Input Map       : [Batch_Size, 3, 256, 256]
- Candidate Image : [Batch_Size, 3, 256, 256] (Real or Fake Satellite Image)
- Combined Input  : Concatenated along channel dimension -> [Batch_Size, 6, 256, 256]

Output:
- Patch Grid Scores: [Batch_Size, 1, 30, 30] (Raw logits)
"""

import torch
import torch.nn as nn

class PatchGANDiscriminator(nn.Module):
    """
    70x70 PatchGAN Discriminator for conditional GAN (Pix2Pix).
    """
    def __init__(self, in_channels=6, ndf=64):
        """
        Args:
            in_channels: 6 (3 channels from Map + 3 channels from Satellite)
            ndf: Base number of discriminator filters (default: 64)
        """
        super(PatchGANDiscriminator, self).__init__()

        # Layer 1: [B, 6, 256, 256] -> [B, 64, 128, 128]
        # (No BatchNorm on the very first layer, as recommended in the Pix2Pix paper)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 2: [B, 64, 128, 128] -> [B, 128, 64, 64]
        self.conv2 = nn.Sequential(
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 3: [B, 128, 64, 64] -> [B, 256, 32, 32]
        self.conv3 = nn.Sequential(
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 4: [B, 256, 32, 32] -> [B, 512, 31, 31]
        # Notice stride=1 here to control the receptive field to 70x70
        self.conv4 = nn.Sequential(
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Layer 5 (Output): [B, 512, 31, 31] -> [B, 1, 30, 30]
        # Produces raw logits (no Sigmoid, because BCEWithLogitsLoss provides superior numerical stability)
        self.conv5 = nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, map_input, satellite_candidate):
        """
        Concatenates map and satellite along channel dimension (dim=1) and produces patch scores.
        """
        combined_input = torch.cat([map_input, satellite_candidate], dim=1)
        x = self.conv1(combined_input)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        patch_scores = self.conv5(x)
        return patch_scores


def build_discriminator(in_channels=6, ndf=64, device=None):
    """Factory function to build and initialize the PatchGAN Discriminator."""
    discriminator = PatchGANDiscriminator(in_channels=in_channels, ndf=ndf)
    if device is not None:
        discriminator = discriminator.to(device)
    return discriminator

if __name__ == "__main__":
    # Quick sanity check with sample tensors
    batch_size = 2
    sample_map = torch.randn(batch_size, 3, 256, 256)
    sample_sat = torch.randn(batch_size, 3, 256, 256)

    disc = build_discriminator()
    out_scores = disc(sample_map, sample_sat)

    print("Discriminator Sanity Test:")
    print(f"  Input Map Shape       : {sample_map.shape}")
    print(f"  Input Satellite Shape : {sample_sat.shape}")
    print(f"  Combined Channels     : {sample_map.shape[1] + sample_sat.shape[1]}")
    print(f"  PatchGAN Output Shape : {out_scores.shape}")
    assert out_scores.shape == (batch_size, 1, 30, 30), "Expected [B, 1, 30, 30] patch output!"
    print("  Verification: SUCCESSFUL!")
