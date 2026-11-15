import json
import time
from collections import deque
from statistics import median

import torch

from helper_lib.model import LATENT_DIM, diffusion_schedule
from helper_lib.generator import langevin_sample


def train_gan(model, data_loader, criterion, optimizers, device="cpu", epochs=10):
    """Train a standard GAN; optimizers are (generator, discriminator)."""
    optimizer_g, optimizer_d = optimizers
    model.to(device)
    history = []
    for epoch in range(epochs):
        model.train()
        total, total_g, total_d = 0, 0.0, 0.0
        for real, _ in data_loader:
            real = real.to(device)
            batch_size = real.size(0)
            true_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)
            noise = torch.randn(batch_size, LATENT_DIM, device=device)
            fake = model.generator(noise)

            optimizer_d.zero_grad()
            loss_d = criterion(model.discriminator(real), true_labels)
            loss_d += criterion(model.discriminator(fake.detach()), fake_labels)
            if not torch.isfinite(loss_d).item():
                raise RuntimeError("Discriminator loss is not finite.")
            loss_d.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()
            loss_g = criterion(model.discriminator(fake), true_labels)
            if not torch.isfinite(loss_g).item():
                raise RuntimeError("Generator loss is not finite.")
            loss_g.backward()
            optimizer_g.step()

            total += batch_size
            total_d += loss_d.item() * batch_size
            total_g += loss_g.item() * batch_size

        row = {"epoch": epoch + 1, "discriminator_loss": total_d / total,
               "generator_loss": total_g / total}
        history.append(row)
        print(json.dumps(row), flush=True)
    return model, history


def train_energy_epoch(model, data_loader, optimizer, buffer, sampling_steps=60):
    model.train()
    device = next(model.parameters()).device
    buffer = buffer.to(device)
    totals = dict(loss=0.0, contrastive_loss=0.0, regularization=0.0, real_energy=0.0, fake_energy=0.0)
    count, started = 0, time.perf_counter()
    for step, (raw, _) in enumerate(data_loader, 1):
        real = raw.to(device).float() / 127.5 - 1
        batch_size = len(real)
        n_new = int((torch.rand(batch_size, device=device) < 0.05).sum())
        new = torch.rand(n_new, 3, 32, 32, device=device) * 2 - 1
        old = buffer[torch.randint(len(buffer), (batch_size - n_new,), device=device)]
        fake = langevin_sample(model, torch.cat([new, old]), steps=sampling_steps)
        buffer = torch.cat([fake, buffer])[:8192].detach()
        real = (real + torch.randn_like(real) * 0.005).clamp(-1, 1)
        real_energy, fake_energy = model(torch.cat([real, fake])).split(batch_size)
        contrastive = real_energy.mean() - fake_energy.mean()
        regularization = 0.1 * (real_energy.square().mean() + fake_energy.square().mean())
        loss = contrastive + regularization
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite EBM loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
        optimizer.step()
        values = [loss, contrastive, regularization, real_energy.mean(), fake_energy.mean()]
        for key, value in zip(totals, values):
            totals[key] += value.item() * batch_size
        count += batch_size
        if step % 50 == 0:
            print(json.dumps({"model": "energy", "step": step, "batches": len(data_loader),
                              "seconds": round(time.perf_counter() - started, 1),
                              "loss": totals["loss"] / count}), flush=True)
    return {key: value / count for key, value in totals.items()}, buffer


def train_diffusion_epoch(model, data_loader, optimizer, criterion=None, recent_losses=None,
                          guard_loss_spikes=False):
    model.network.train()
    model.ema_network.eval()
    total, count, started = 0.0, 0, time.perf_counter()
    recent_losses = deque(maxlen=100) if recent_losses is None else recent_losses
    criterion = torch.nn.functional.l1_loss if criterion is None else criterion
    device = model.normalizer_mean.device
    for step, (raw, _) in enumerate(data_loader, 1):
        images = (raw.to(device).float() / 255 - model.normalizer_mean) / model.normalizer_std
        noise = torch.randn_like(images)
        times = torch.rand(len(images), 1, 1, 1, device=device)
        noise_rates, signal_rates = diffusion_schedule(times)
        noisy = signal_rates * images + noise_rates * noise
        predicted, _ = model.denoise(noisy, noise_rates, signal_rates, training=True)
        loss = criterion(predicted, noise)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite diffusion loss.")
        threshold = max(1.0, 5 * median(recent_losses)) if recent_losses else 1.0
        if guard_loss_spikes and loss.item() > threshold:
            raise RuntimeError(f"Diffusion loss spike before update: batch={step}, loss={loss.item():.6g}, threshold={threshold:.6g}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.network.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        recent_losses.append(loss.item())
        with torch.no_grad():
            for ema, parameter in zip(model.ema_network.parameters(), model.network.parameters()):
                ema.mul_(model.ema_decay).add_(parameter, alpha=1 - model.ema_decay)
        total += loss.item() * len(images)
        count += len(images)
        if step % 100 == 0:
            print(json.dumps({"model": "diffusion", "step": step, "batches": len(data_loader),
                              "seconds": round(time.perf_counter() - started, 1),
                              "loss": total / count}), flush=True)
    return {"noise_l1": total / count}


def train_diffusion(model, data_loader, criterion, optimizer, device="cpu", epochs=10):
    """Train on uint8 CIFAR-10 batches; return the model as in the class helper."""
    model.to(device)
    recent_losses = deque(maxlen=100)
    for _ in range(epochs):
        train_diffusion_epoch(model, data_loader, optimizer, criterion, recent_losses)
    return model


@torch.no_grad()
def evaluate_diffusion(model, data_loader):
    model.eval()
    rng = torch.Generator().manual_seed(1234)
    total, count = 0.0, 0
    for raw, _ in data_loader:
        images = (raw.float() / 255 - model.normalizer_mean) / model.normalizer_std
        noise = torch.randn(images.shape, generator=rng)
        times = torch.rand(len(images), 1, 1, 1, generator=rng)
        noise_rates, signal_rates = diffusion_schedule(times)
        predicted, _ = model.denoise(signal_rates * images + noise_rates * noise, noise_rates, signal_rates)
        total += torch.nn.functional.l1_loss(predicted, noise).item() * len(images)
        count += len(images)
    return total / count


@torch.no_grad()
def evaluate_energy(model, data_loader):
    model.eval()
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(1234)
    real_total, noise_total, count = 0.0, 0.0, 0
    for raw, _ in data_loader:
        real = raw.to(device).float() / 127.5 - 1
        noise = torch.rand(real.shape, generator=rng, device=device) * 2 - 1
        real_total += model(real).sum().item()
        noise_total += model(noise).sum().item()
        count += len(real)
    return {"real_energy": real_total / count, "uniform_noise_energy": noise_total / count}
