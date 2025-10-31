import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image
from typing import Optional
import os


@torch.no_grad()
def generate_samples(model, device="cpu", num_samples=10, nz=100, model_type="auto"):
    """
    Generate samples from a trained model (VAE or GAN).

    Args:
        model: trained model (VAE or GAN generator)
        device: 'cpu' or 'cuda'
        num_samples: number of samples to generate
        nz: latent vector size (only used for GAN)
        model_type: 'VAE', 'GAN', or 'auto' (automatically infer type)
    """
    model.to(device)
    model.eval()

    if model_type == "auto":
        if hasattr(model, "encoder") and hasattr(model, "decoder"):
            model_type = "VAE"
        else:
            model_type = "GAN"

    # ============ VAE Generate ============
    if model_type == "VAE":
        latent_dim = model.encoder.fc_mu.out_features
        z = torch.randn(num_samples, latent_dim).to(device)
        samples = model.decoder(z).cpu()
        samples = samples.view(-1, 1, 28, 28)

    # ============ GAN Generate ============
    elif model_type == "GAN":
        z = torch.randn(num_samples, nz, device=device)
        samples = model(z).detach().cpu()
        # [-1, 1] → [0, 1] for Tanh output
        samples = (samples + 1) / 2 if samples.min() < 0 else samples.clamp_(0, 1)

    else:
        raise ValueError("model_type must be 'VAE', 'GAN', or 'auto'")

    # ============ Visualization ============
    nrow = min(10, num_samples)
    grid = make_grid(samples, nrow=nrow, padding=2)

    plt.figure(figsize=(nrow, 1.5))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0))
    plt.title(f"Generated Samples ({model_type})")
    plt.show()

    return samples


@torch.no_grad()
def save_gan_samples(model, nz, epoch, device="cpu", out_dir="gan_samples", nrow=8, num_samples=64):
    os.makedirs(out_dir, exist_ok=True)
    z = torch.randn(num_samples, nz, device=device)
    fake = model(z).detach().cpu()
    fake = (fake + 1) / 2 if fake.min() < 0 else fake.clamp_(0, 1)
    save_image(fake, f"{out_dir}/epoch_{epoch:03d}.png", nrow=nrow)
