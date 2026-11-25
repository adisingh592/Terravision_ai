"""
generator.py
TerraVision AI - Pix2Pix U-Net Generator

Architecture Overview:
The Generator translates an input schematic map into a synthetic satellite image.
It uses an Encoder-Decoder structure with Skip Connections (U-Net).

Why U-Net and Skip Connections?
In a standard encoder-decoder, information is compressed down to a 1x1 bottleneck,
which risks losing low-level geometric spatial details like road boundaries and
fine building corners. Skip connections shuttle low-level features directly from
each encoder layer to the corresponding decoder layer, allowing the network to
preserve precise street layouts while synthesizing realistic satellite textures.

Dimensions:
- Input : [Batch_Size, 3, 256, 256] (Schematic Map)
- Output: [Batch_Size, 3, 256, 256] (Satellite-Style Visualization)
"""

import torch
import torch.nn as nn

class UNetEncoderBlock(nn.Module):
    """
    Downsampling block: Convolution -> [BatchNorm] -> LeakyReLU
    Halves spatial dimensions (stride=2) while increasing feature channels.
    """
    def __init__(self, in_channels, out_channels, apply_batchnorm=True):
        super(UNetEncoderBlock, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=not apply_batchnorm)
        ]
        if apply_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNetDecoderBlock(nn.Module):
    """
    Upsampling block: TransposedConv -> BatchNorm -> [Dropout] -> ReLU
    Doubles spatial dimensions (stride=2) and concatenates skip connection features.
    """
    def __init__(self, in_channels, out_channels, apply_dropout=False, dropout_rate=0.5):
        super(UNetDecoderBlock, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ]
        if apply_dropout:
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.ReLU(inplace=True))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x, skip_input):
        # 1. Upsample input tensor
        x = self.block(x)
        # 2. Concatenate along channel dimension (dim=1) with skip features from encoder
        x = torch.cat([x, skip_input], dim=1)
        return x


class UNetGenerator(nn.Module):
    """
    U-Net 256 Generator for Pix2Pix.
    Contains 8 Encoder stages, 1 Bottleneck, and 7 Decoder stages + 1 Output stage.
    """
    def __init__(self, in_channels=3, out_channels=3, ngf=64):
        super(UNetGenerator, self).__init__()

        # --- ENCODER (Downsampling) ---
        # e1: [B, 3, 256, 256] -> [B, 64, 128, 128] (No BatchNorm on first layer)
        self.e1 = UNetEncoderBlock(in_channels, ngf, apply_batchnorm=False)
        # e2: [B, 64, 128, 128] -> [B, 128, 64, 64]
        self.e2 = UNetEncoderBlock(ngf, ngf * 2, apply_batchnorm=True)
        # e3: [B, 128, 64, 64] -> [B, 256, 32, 32]
        self.e3 = UNetEncoderBlock(ngf * 2, ngf * 4, apply_batchnorm=True)
        # e4: [B, 256, 32, 32] -> [B, 512, 16, 16]
        self.e4 = UNetEncoderBlock(ngf * 4, ngf * 8, apply_batchnorm=True)
        # e5: [B, 512, 16, 16] -> [B, 512, 8, 8]
        self.e5 = UNetEncoderBlock(ngf * 8, ngf * 8, apply_batchnorm=True)
        # e6: [B, 512, 8, 8] -> [B, 512, 4, 4]
        self.e6 = UNetEncoderBlock(ngf * 8, ngf * 8, apply_batchnorm=True)
        # e7: [B, 512, 4, 4] -> [B, 512, 2, 2]
        self.e7 = UNetEncoderBlock(ngf * 8, ngf * 8, apply_batchnorm=True)
        # e8 (Bottleneck): [B, 512, 2, 2] -> [B, 512, 1, 1]
        self.e8 = nn.Sequential(
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(inplace=True)
        )

        # --- DECODER (Upsampling with Skip Connections) ---
        # d1: [B, 512, 1, 1] -> [B, 512, 2, 2] + skip e7 [512] -> [B, 1024, 2, 2]
        self.d1 = UNetDecoderBlock(ngf * 8, ngf * 8, apply_dropout=True)
        # d2: [B, 1024, 2, 2] -> [B, 512, 4, 4] + skip e6 [512] -> [B, 1024, 4, 4]
        self.d2 = UNetDecoderBlock(ngf * 16, ngf * 8, apply_dropout=True)
        # d3: [B, 1024, 4, 4] -> [B, 512, 8, 8] + skip e5 [512] -> [B, 1024, 8, 8]
        self.d3 = UNetDecoderBlock(ngf * 16, ngf * 8, apply_dropout=True)
        # d4: [B, 1024, 8, 8] -> [B, 512, 16, 16] + skip e4 [512] -> [B, 1024, 16, 16]
        self.d4 = UNetDecoderBlock(ngf * 16, ngf * 8, apply_dropout=False)
        # d5: [B, 1024, 16, 16] -> [B, 256, 32, 32] + skip e3 [256] -> [B, 512, 32, 32]
        self.d5 = UNetDecoderBlock(ngf * 16, ngf * 4, apply_dropout=False)
        # d6: [B, 512, 32, 32] -> [B, 128, 64, 64] + skip e2 [128] -> [B, 256, 64, 64]
        self.d6 = UNetDecoderBlock(ngf * 8, ngf * 2, apply_dropout=False)
        # d7: [B, 256, 64, 64] -> [B, 64, 128, 128] + skip e1 [64] -> [B, 128, 128, 128]
        self.d7 = UNetDecoderBlock(ngf * 4, ngf, apply_dropout=False)

        # Output stage: [B, 128, 128, 128] -> [B, 3, 256, 256]
        # Tanh normalizes output pixel values to [-1.0, 1.0]
        self.final_output = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        # Encoder forward pass (store activations for skip connections)
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        e8 = self.e8(e7)

        # Decoder forward pass with skip connections
        d1 = self.d1(e8, e7)
        d2 = self.d2(d1, e6)
        d3 = self.d3(d2, e5)
        d4 = self.d4(d3, e4)
        d5 = self.d5(d4, e3)
        d6 = self.d6(d5, e2)
        d7 = self.d7(d6, e1)

        # Final output layer
        output = self.final_output(d7)
        return output


def build_generator(in_channels=3, out_channels=3, ngf=64, device=None):
    """Factory function to build and initialize the U-Net Generator."""
    generator = UNetGenerator(in_channels=in_channels, out_channels=out_channels, ngf=ngf)
    if device is not None:
        generator = generator.to(device)
    return generator

if __name__ == "__main__":
    # Quick sanity check with a sample tensor
    test_input = torch.randn(1, 3, 256, 256)
    gen = build_generator()
    test_output = gen(test_input)
    print("Generator Sanity Test:")
    print(f"  Input  Shape: {test_input.shape}")
    print(f"  Output Shape: {test_output.shape}")
    assert test_input.shape == test_output.shape, "Output shape must match input shape!"
    print("  Verification: SUCCESSFUL!")
