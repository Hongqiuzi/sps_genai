from math import ceil, isfinite, sqrt

import torch
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from helper_lib.model import LATENT_DIM, diffusion_schedule


def generate_samples(model, device="cpu", num_samples=10, diffusion_steps=100, *, seed=None):
    """Return a PNG-ready grid of images from the trained generator."""
    if not 1 <= num_samples <= 16:
        raise ValueError("num_samples must be between 1 and 16")
    if hasattr(model, "denoise"):
        model.to(device)
        return generate_diffusion_images(model, num_samples, seed, diffusion_steps)
    generator = model.generator if hasattr(model, "generator") else model
    random_source = torch.Generator().manual_seed(seed) if seed is not None else None
    noise = torch.randn(num_samples, LATENT_DIM, generator=random_source).to(device)
    was_training = generator.training
    generator.eval()
    with torch.inference_mode():
        images = generator(noise).cpu()
    if was_training:
        generator.train()
    grid = make_grid((images + 1) / 2, nrow=ceil(sqrt(num_samples)), padding=2)
    return to_pil_image(grid)


def langevin_sample(model, images, steps=60, step_size=10.0, noise_std=0.005, rng=None):
    """Change the images using dE/dx; do not accumulate parameter gradients."""
    was_training = model.training
    parameter_flags = [parameter.requires_grad for parameter in model.parameters()]
    model.requires_grad_(False)
    model.eval()
    try:
        for _ in range(steps):
            with torch.no_grad():
                noise = torch.randn(images.shape, device=images.device, generator=rng)
                images = (images.detach() + noise * noise_std).clamp(-1, 1)
            with torch.enable_grad():
                images.requires_grad_(True)
                gradients, = torch.autograd.grad(model(images).sum(), images)
                if not torch.isfinite(gradients).all():
                    raise RuntimeError("Energy sampling produced non-finite input gradients.")
            with torch.no_grad():
                images = (images - step_size * gradients.clamp(-0.03, 0.03)).clamp(-1, 1)
        return images.detach()
    finally:
        for parameter, required in zip(model.parameters(), parameter_flags):
            parameter.requires_grad_(required)
        model.train(was_training)


def generate_energy_images(model, num_samples=10, seed=None, steps=None, noise_std=None):
    if not 1 <= num_samples <= 16:
        raise ValueError("num_samples must be between 1 and 16")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device)
    rng.seed() if seed is None else rng.manual_seed(seed)
    images = torch.rand(num_samples, 3, 32, 32, generator=rng, device=device) * 2 - 1
    config = getattr(model, "sampling_config", {})
    steps = config.get("inference_steps", 256) if steps is None else steps
    noise_std = config.get("inference_noise_std", 0.005) if noise_std is None else noise_std
    step_size = config.get("inference_step_size", config.get("step_size", 10.0))
    if type(steps) is not int or steps < 1:
        raise ValueError("Energy sampling steps must be a positive integer.")
    if type(noise_std) not in (int, float) or not isfinite(noise_std) or noise_std < 0:
        raise ValueError("Energy sampling noise must be finite and nonnegative.")
    if type(step_size) not in (int, float) or not isfinite(step_size) or step_size <= 0:
        raise ValueError("Energy sampling step size must be finite and positive.")
    images = langevin_sample(model, images, steps=steps, step_size=step_size, noise_std=noise_std, rng=rng)
    if not torch.isfinite(images).all():
        raise RuntimeError("Energy sampling produced non-finite pixels.")
    grid = make_grid(((images + 1) / 2).cpu(), nrow=ceil(sqrt(num_samples)), padding=2)
    return to_pil_image(grid)


def generate_diffusion_images(model, num_samples=10, seed=None, steps=None):
    config = getattr(model, "sampling_config", {})
    steps = config.get("inference_steps", 100) if steps is None else steps
    if not 1 <= num_samples <= 16 or type(steps) is not int or steps < 1:
        raise ValueError("Invalid sample count or diffusion steps")
    device = model.normalizer_mean.device
    rng = torch.Generator(device=device)
    rng.seed() if seed is None else rng.manual_seed(seed)
    images = torch.randn(num_samples, 3, 32, 32, generator=rng, device=device)
    with torch.inference_mode():
        for step in range(steps):
            times = torch.full((num_samples, 1, 1, 1), 1 - step / steps, device=device)
            noise_rates, signal_rates = diffusion_schedule(times)
            predicted_noise, predicted_image = model.denoise(images, noise_rates, signal_rates)
            next_noise, next_signal = diffusion_schedule(times - 1 / steps)
            images = next_signal * predicted_image + next_noise * predicted_noise
            if not torch.isfinite(images).all():
                raise RuntimeError(f"Diffusion sampling diverged at step {step + 1}.")
        images = predicted_image * model.normalizer_std + model.normalizer_mean
        if not torch.isfinite(images).all():
            raise RuntimeError("Diffusion sampling produced non-finite pixels.")
        grid = make_grid(images.clamp(0, 1).cpu(), nrow=ceil(sqrt(num_samples)), padding=2)
    return to_pil_image(grid)
