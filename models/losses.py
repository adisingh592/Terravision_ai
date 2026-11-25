"""
losses.py
TerraVision AI - Loss Functions for Pix2Pix

Loss Formulations:
1. Adversarial Loss (cGAN loss):
   Uses Binary Cross Entropy with Logits (BCEWithLogitsLoss) for numerical stability.
   - For Discriminator: Penalizes failing to label real pairs as 1.0 and fake pairs as 0.0.
     Loss_D = 0.5 * [ BCE(D(Map, Real), 1.0) + BCE(D(Map, Fake), 0.0) ]
   - For Generator: Penalizes failing to fool the Discriminator into labeling fake pairs as 1.0.
     Loss_G_adv = BCE(D(Map, Fake), 1.0)

2. L1 Reconstruction Loss:
   Measures pixel-level Mean Absolute Error between the generated satellite image and the
   ground-truth real satellite image:
   Loss_L1 = || Real_Satellite - Fake_Satellite ||_1
   Why L1 instead of L2 (MSE)?
   L1 encourages sharp edges and structural realism without producing the blurry,
   averaged textures commonly caused by L2 loss.

3. Combined Generator Objective:
   Total_Loss_G = Loss_G_adv + (lambda_l1 * Loss_L1)
   The adversarial loss drives realism and texture synthesis, while the weighted L1 loss
   guarantees fidelity to the schematic map geometry.
"""

import torch
import torch.nn as nn

class Pix2PixLosses:
    """
    Encapsulates all loss calculations for Pix2Pix training and evaluation.
    """
    def __init__(self, lambda_l1=100.0, device=None):
        """
        Args:
            lambda_l1: Weight for L1 reconstruction penalty (default: 100.0)
            device: Target torch device (CPU or CUDA)
        """
        self.lambda_l1 = lambda_l1
        # BCEWithLogitsLoss combines a Sigmoid layer and standard BCE in one single
        # class, offering far greater numerical stability than a separate Sigmoid.
        self.adversarial_criterion = nn.BCEWithLogitsLoss()
        self.l1_criterion = nn.L1Loss()
        self.device = device

    def get_target_tensor(self, prediction, is_real):
        """
        Creates a tensor of ones (for real targets) or zeros (for fake targets)
        matching the shape and device of the prediction tensor.
        """
        target_value = 1.0 if is_real else 0.0
        return torch.full_like(prediction, target_value)

    def discriminator_loss(self, disc_real_pred, disc_fake_pred):
        """
        Calculates Discriminator loss:
        Loss = 0.5 * (BCE(Real_pred, 1.0) + BCE(Fake_pred, 0.0))
        """
        real_target = self.get_target_tensor(disc_real_pred, is_real=True)
        fake_target = self.get_target_tensor(disc_fake_pred, is_real=False)

        loss_real = self.adversarial_criterion(disc_real_pred, real_target)
        loss_fake = self.adversarial_criterion(disc_fake_pred, fake_target)

        # Average real and fake losses
        total_disc_loss = 0.5 * (loss_real + loss_fake)
        return total_disc_loss, loss_real, loss_fake

    def generator_loss(self, disc_fake_pred, fake_satellite, real_satellite):
        """
        Calculates Generator loss:
        Total = BCE(disc_fake_pred, 1.0) + lambda_l1 * L1(fake_satellite, real_satellite)
        """
        # Generator wants Discriminator to predict 1.0 (real) for its generated images
        real_target = self.get_target_tensor(disc_fake_pred, is_real=True)
        adversarial_loss = self.adversarial_criterion(disc_fake_pred, real_target)

        # L1 pixel-level difference
        l1_loss = self.l1_criterion(fake_satellite, real_satellite)

        # Weighted combination
        total_gen_loss = adversarial_loss + (self.lambda_l1 * l1_loss)

        return total_gen_loss, adversarial_loss, l1_loss


if __name__ == "__main__":
    # Quick sanity check with dummy tensors
    loss_module = Pix2PixLosses(lambda_l1=100.0)

    # Simulated discriminator outputs (shape: [2, 1, 30, 30])
    dummy_disc_real = torch.randn(2, 1, 30, 30)
    dummy_disc_fake = torch.randn(2, 1, 30, 30)

    # Simulated image tensors (shape: [2, 3, 256, 256])
    dummy_real_sat = torch.randn(2, 3, 256, 256)
    dummy_fake_sat = torch.randn(2, 3, 256, 256)

    # Calculate losses
    d_loss, d_real, d_fake = loss_module.discriminator_loss(dummy_disc_real, dummy_disc_fake)
    g_loss, g_adv, g_l1 = loss_module.generator_loss(dummy_disc_fake, dummy_fake_sat, dummy_real_sat)

    print("Losses Sanity Test:")
    print(f"  Discriminator Total Loss : {d_loss.item():.4f}")
    print(f"  Generator Total Loss     : {g_loss.item():.4f}")
    print(f"  Generator Adversarial    : {g_adv.item():.4f}")
    print(f"  Generator L1 Loss        : {g_l1.item():.4f}")
    assert not torch.isnan(d_loss) and not torch.isinf(d_loss), "D loss has NaN/Inf!"
    assert not torch.isnan(g_loss) and not torch.isinf(g_loss), "G loss has NaN/Inf!"
    print("  Verification: SUCCESSFUL (Losses are finite, non-NaN)!")
