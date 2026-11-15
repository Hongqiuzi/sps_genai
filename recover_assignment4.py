"""Controlled recovery runs. Candidates stay separate until visual acceptance."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch
from torch.utils.data import DataLoader

from helper_lib.generator import generate_diffusion_images, generate_energy_images
from helper_lib.model import DiffusionModel, EnergyModel
from helper_lib.trainer import (
    evaluate_diffusion, evaluate_energy, train_diffusion_epoch, train_energy_epoch,
)
from train_assignment4 import ROOT, atomic_save, cifar_data, write_results


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["diffusion", "energy"], required=True)
    parser.add_argument("--epochs", type=int, required=True, help="Total epochs in this recovery phase")
    parser.add_argument("--width", type=int, choices=[16, 32], default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    limit = 15 if args.model == "diffusion" else (6 if args.width == 16 else 20)
    if not 1 <= args.epochs <= limit:
        parser.error(f"epochs must be between 1 and {limit}")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    name = args.model
    phase = "diffusion_recovery" if name == "diffusion" else f"energy_width{args.width}_120steps"
    run = ROOT / "runs" / "assignment4" / phase
    run.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "runs" / "assignment4" / "original_records"
    archive.mkdir(exist_ok=True)
    for item in (ROOT / f"{name}_training_results.json", ROOT / "models" / f"cifar10_{name}.pt"):
        if not (archive / item.name).exists():
            shutil.copy2(item, archive / item.name)
    train, validation, data = cifar_data()
    shuffle_rng = torch.Generator().manual_seed(42)
    batch_size = 64 if name == "diffusion" else 128
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=shuffle_rng)
    val_loader = DataLoader(validation, batch_size=batch_size)
    parent_path = (archive / "cifar10_diffusion.pt" if name == "diffusion" else
                   archive / "cifar10_energy.pt" if args.width == 32 else
                   ROOT / "runs" / "assignment4" / "energy_last.pt")
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    config = dict(parent["config"])
    config.update(phase=phase, threads=args.threads, seed=42, device="cpu")
    recent = deque(maxlen=100)
    if name == "diffusion":
        model = DiffusionModel()
        model.load_state_dict(parent["model_state_dict"])
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=1e-4, weight_decay=1e-4)
        config.update(learning_rate=1e-4, weight_gradient_clip=1.0,
                      loss_spike_floor=1.0, loss_spike_multiplier=5.0,
                      loss_window=100, optimizer_reset=True, parent_epoch=parent["epoch"])
        buffer = None
        draw = generate_diffusion_images
        best_val = evaluate_diffusion(model, val_loader)
    else:
        model = EnergyModel(args.width)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.0, 0.999))
        if args.width == 16:
            model.load_state_dict(parent["model_state_dict"])
            optimizer.load_state_dict(parent["optimizer_state_dict"])
            buffer = parent["replay_buffer"]
        else:
            buffer = torch.rand(128, 3, 32, 32) * 2 - 1
        config.update(width=args.width, sampling_steps=120, inference_steps=1024,
                      inference_noise_std=0.005, optimizer_reset=args.width == 32,
                      parent_epoch=parent["epoch"] if args.width == 16 else 0)
        model.sampling_config = config
        draw = generate_energy_images
        best_val = float("inf")
    provenance = dict(parent_sha256=sha(parent_path) if config["parent_epoch"] else None,
                      parent_epoch=config["parent_epoch"], optimizer_reset=config["optimizer_reset"])
    baseline_validation = best_val if name == "diffusion" else None
    history, start, selected, stale = [], 0, 0, 0
    last = run / "healthy_last.pt"
    if last.exists():
        previous = torch.load(last, map_location="cpu", weights_only=True)
        if previous["config"] != config or previous["data"] != data:
            raise ValueError("Recovery configuration changed; preserve this run and use a separate phase.")
        model.load_state_dict(previous["model_state_dict"])
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        buffer = previous["replay_buffer"]
        history, start, selected = previous["history"], previous["epoch"], previous["selected_epoch"]
        best_val, stale = previous["best_validation"], previous["stale_epochs"]
        recent.extend(previous["recent_losses"])
        torch.set_rng_state(previous["torch_rng_state"])
        shuffle_rng.set_state(previous["shuffle_rng_state"])
    elif name == "diffusion":
        # Epoch zero of recovery is the original, usable epoch-five checkpoint.
        atomic_save(dict(parent, config=config, provenance=provenance, recovery_epoch=0), run / "best.pt")
    results = dict(model=name, phase=phase, data=data, config=config, provenance=provenance,
                   history=history, baseline_validation=baseline_validation, selected_epoch=selected,
                   requested_epochs=args.epochs, completed=False, quality_accepted=False)
    write_results(results, run / "results.json")
    print(json.dumps(dict(phase=phase, start_epoch=start, target=args.epochs, config=config)), flush=True)
    for epoch in range(start + 1, args.epochs + 1):
        if name == "diffusion" and stale >= 3 and start >= 5:
            break
        started = time.perf_counter()
        print(json.dumps(dict(phase=phase, epoch_started=epoch)), flush=True)
        try:
            if name == "diffusion":
                metrics = train_diffusion_epoch(model, train_loader, optimizer, recent_losses=recent,
                                                guard_loss_spikes=True)
                val = {"noise_l1": evaluate_diffusion(model, val_loader)}
                if not torch.isfinite(torch.tensor(val["noise_l1"])):
                    raise RuntimeError("Non-finite validation loss")
            else:
                metrics, buffer = train_energy_epoch(model, train_loader, optimizer, buffer, 120)
                val = evaluate_energy(model, val_loader)
            for seed in (42, 2026):
                draw(model, num_samples=16, seed=seed).save(run / f"epoch_{epoch:03d}_seed{seed}.png")
        except Exception as exc:
            write_results(dict(phase=phase, epoch=epoch, error=str(exc),
                               last_healthy_epoch=start if not history else history[-1]["epoch"]),
                          run / "failure.json")
            raise
        row = dict(epoch=epoch, train=metrics, validation=val, train_examples=45000,
                   optimizer_updates=len(train_loader), seconds=round(time.perf_counter() - started, 2))
        history.append(row)
        improved = name == "energy" or val["noise_l1"] < best_val - 1e-4
        if improved:
            best_val = val.get("noise_l1", 0.0)
            selected, stale = epoch, 0
        else:
            stale += 1
        checkpoint = dict(dataset="CIFAR10", image_shape=[3, 32, 32],
                          epoch=config["parent_epoch"] + epoch, recovery_epoch=epoch,
                          model_state_dict=model.state_dict(), config=config, provenance=provenance,
                          train_examples=45000)
        atomic_save(checkpoint, run / f"epoch_{epoch:03d}.pt")
        if improved:
            atomic_save(checkpoint, run / "best.pt")
        healthy_state = dict(epoch=epoch, model_state_dict=model.state_dict(),
                         optimizer_state_dict=optimizer.state_dict(), history=history,
                         replay_buffer=buffer, best_validation=best_val, selected_epoch=selected,
                         stale_epochs=stale, recent_losses=list(recent),
                         torch_rng_state=torch.get_rng_state(), shuffle_rng_state=shuffle_rng.get_state(),
                         data=data, config=config, provenance=provenance)
        atomic_save(healthy_state, last)
        if improved:
            atomic_save(healthy_state, run / "best_training.pt")
        results.update(history=history, selected_epoch=selected, best_validation=best_val)
        write_results(results, run / "results.json")
        print(json.dumps(dict(phase=phase, **row, selected_epoch=selected)), flush=True)
        if name == "diffusion" and stale >= 3 and epoch >= 5:
            break
    results.update(completed=True, completed_epochs=len(history), selected_epoch=selected)
    write_results(results, run / "results.json")
    print(json.dumps(dict(phase=phase, completed=True, epochs=len(history), selected_epoch=selected)), flush=True)


if __name__ == "__main__":
    main()
