"""
optimizers.py
TerraVision AI - Optimizer Initialization for Pix2Pix

Overview:
In Generative Adversarial Networks, the Generator and Discriminator are trained
using two separate optimizers.

Standard Pix2Pix Configuration (Isola et al., CVPR 2017):
- Optimizer: Adam
- Learning Rate: 0.0002
- Beta1: 0.5 (setting Beta1 to 0.5 instead of the standard 0.9 stabilizes GAN training
  and prevents oscillatory behavior)
- Beta2: 0.999
"""

import torch.optim as optim

def build_optimizers(generator, discriminator, lr=0.0002, beta1=0.5, beta2=0.999):
    """
    Initializes and returns Adam optimizers for both the Generator and Discriminator.

    Args:
        generator: UNetGenerator instance
        discriminator: PatchGANDiscriminator instance
        lr: Learning rate (default: 0.0002)
        beta1: Adam beta1 exponential decay rate (default: 0.5)
        beta2: Adam beta2 exponential decay rate (default: 0.999)

    Returns:
        optimizer_G: Adam optimizer for the Generator
        optimizer_D: Adam optimizer for the Discriminator
    """
    optimizer_G = optim.Adam(
        generator.parameters(),
        lr=lr,
        betas=(beta1, beta2)
    )

    optimizer_D = optim.Adam(
        discriminator.parameters(),
        lr=lr,
        betas=(beta1, beta2)
    )

    return optimizer_G, optimizer_D


if __name__ == "__main__":
    from generator import build_generator
    from discriminator import build_discriminator

    gen = build_generator()
    disc = build_discriminator()

    opt_g, opt_d = build_optimizers(gen, disc)

    print("Optimizers Sanity Test:")
    print(f"  Generator Optimizer     : {type(opt_g).__name__} (lr={opt_g.param_groups[0]['lr']}, betas={opt_g.param_groups[0]['betas']})")
    print(f"  Discriminator Optimizer : {type(opt_d).__name__} (lr={opt_d.param_groups[0]['lr']}, betas={opt_d.param_groups[0]['betas']})")
    print("  Verification: SUCCESSFUL!")
