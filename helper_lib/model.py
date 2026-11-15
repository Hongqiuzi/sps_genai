from functools import lru_cache
from pathlib import Path
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


LATENT_DIM = 100
CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "mnist_gan_generator.pt"
ENERGY_CHECKPOINT = CHECKPOINT.parent / "cifar10_energy.pt"
DIFFUSION_CHECKPOINT = CHECKPOINT.parent / "cifar10_diffusion.pt"


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_DIM, 128 * 7 * 7)
        self.deconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.deconv2 = nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, noise):
        x = self.fc(noise).view(-1, 128, 7, 7)
        x = self.relu(self.bn1(self.deconv1(x)))
        return self.tanh(self.deconv2(x))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(128 * 7 * 7, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, image):
        x = self.leaky_relu(self.conv1(image))
        x = self.leaky_relu(self.bn2(self.conv2(x)))
        return self.sigmoid(self.fc(self.flatten(x)))


class GAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = Generator()
        self.discriminator = Discriminator()


def get_model(model_name):
    if model_name == "GAN":
        return GAN()
    if model_name == "Energy":
        return EnergyModel()
    if model_name == "Diffusion":
        return DiffusionModel()
    raise ValueError("model_name must be 'GAN', 'Energy', or 'Diffusion'")


@lru_cache(maxsize=1)
def load_generator():
    model = Generator()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()
    return model


class EnergyModel(nn.Module):
    """Module 8 Practical 1 network with three input channels for CIFAR-10."""

    def __init__(self, width=16):
        super().__init__()
        self.width = width
        self.layers = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(width * 4 * 2 * 2, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, images):
        return self.layers(images)


class SinusoidalEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        frequencies = torch.exp(torch.linspace(0, math.log(1000), 16))
        self.register_buffer("angular_speeds", 2 * math.pi * frequencies.view(1, 16, 1, 1))

    def forward(self, noise_variances):
        angles = noise_variances * self.angular_speeds
        return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = (nn.Conv2d(in_channels, out_channels, 1)
                           if in_channels != out_channels else nn.Identity())
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, x):
        return self.conv2(F.silu(self.conv1(x))) + self.projection(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, width):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(in_channels, width), ResidualBlock(width, width),
        ])

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return F.avg_pool2d(x, 2)


class UpBlock(nn.Module):
    def __init__(self, in_channels, width):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(in_channels + width, width), ResidualBlock(2 * width, width),
        ])

    def forward(self, x, skips):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        for block in self.blocks:
            x = block(torch.cat([x, skips.pop()], dim=1))
        return x


class UNet(nn.Module):
    """The unconditional UNet from Module 8 Practical 2, at 32 x 32."""

    def __init__(self):
        super().__init__()
        self.initial = nn.Conv2d(3, 32, 1)
        self.embedding = SinusoidalEmbedding()
        self.down = nn.ModuleList([DownBlock(64, 32), DownBlock(32, 64), DownBlock(64, 96)])
        self.middle = nn.Sequential(ResidualBlock(96, 128), ResidualBlock(128, 128))
        self.up = nn.ModuleList([UpBlock(128, 96), UpBlock(96, 64), UpBlock(64, 32)])
        self.final = nn.Conv2d(32, 3, 1)
        nn.init.zeros_(self.final.weight)

    def forward(self, noisy_images, noise_variances):
        skips = []
        embedding = self.embedding(noise_variances).expand(-1, -1, 32, 32)
        x = torch.cat([self.initial(noisy_images), embedding], dim=1)
        for block in self.down:
            x = block(x, skips)
        x = self.middle(x)
        for block in self.up:
            x = block(x, skips)
        return self.final(x)


def diffusion_schedule(times):
    start, end = math.acos(0.95), math.acos(0.02)
    angles = start + times * (end - start)
    return angles.sin(), angles.cos()


class DiffusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = UNet()
        self.ema_network = copy.deepcopy(self.network).requires_grad_(False)
        self.ema_decay = 0.8
        self.register_buffer("normalizer_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("normalizer_std", torch.ones(1, 3, 1, 1))

    def denoise(self, images, noise_rates, signal_rates, training=False):
        network = self.network if training else self.ema_network
        predicted_noise = network(images, noise_rates.square())
        predicted_image = (images - noise_rates * predicted_noise) / signal_rates
        return predicted_noise, predicted_image


def _load_cifar_checkpoint(path, model):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("Invalid checkpoint contents.") from exc
    if (not isinstance(checkpoint, dict) or checkpoint.get("dataset") != "CIFAR10"
            or checkpoint.get("image_shape") != [3, 32, 32]
            or not isinstance(checkpoint.get("epoch"), int)
            or checkpoint.get("epoch", 0) < 1
            or not isinstance(checkpoint.get("config", {}), dict)):
        raise ValueError("Invalid CIFAR-10 checkpoint metadata.")
    try:
        if isinstance(model, EnergyModel):
            width = checkpoint.get("config", {}).get("width", 16)
            if width not in (16, 32):
                raise ValueError("Unsupported energy network width.")
            model = EnergyModel(width)
        model.load_state_dict(checkpoint["model_state_dict"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid model state.") from exc
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("The checkpoint contains non-finite weights.")
    model.eval().requires_grad_(False)
    model.sampling_config = checkpoint.get("config", {})
    return model


@lru_cache(maxsize=1)
def load_energy():
    return _load_cifar_checkpoint(ENERGY_CHECKPOINT, EnergyModel())


@lru_cache(maxsize=1)
def load_diffusion():
    model = _load_cifar_checkpoint(DIFFUSION_CHECKPOINT, DiffusionModel())
    if not (model.normalizer_std > 0).all():
        raise ValueError("Normalization standard deviations must be positive.")
    return model
