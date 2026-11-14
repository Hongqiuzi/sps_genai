import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import CIFAR10

from helper_lib.generator import generate_diffusion_images, generate_energy_images
from helper_lib.model import DIFFUSION_CHECKPOINT, ENERGY_CHECKPOINT, EnergyModel, get_model
from helper_lib.trainer import (
    evaluate_diffusion, evaluate_energy, train_diffusion_epoch, train_energy_epoch,
)

ROOT = Path(__file__).resolve().parent


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_results(results, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cifar_data():
    original = CIFAR10(ROOT / "data", train=True, download=True)
    assert len(original) == 50000 and original.data.shape == (50000, 32, 32, 3)
    images = torch.from_numpy(original.data).permute(0, 3, 1, 2)
    dataset = TensorDataset(images, torch.tensor(original.targets))
    indices = torch.randperm(50000, generator=torch.Generator().manual_seed(42))
    train_indices, val_indices = indices[:45000], indices[45000:]
    mean, squared, pixel_count = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 0
    for batch in train_indices.split(512):
        values = images[batch].to(torch.float64) / 255
        mean += values.sum(dim=(0, 2, 3))
        squared += values.square().sum(dim=(0, 2, 3))
        pixel_count += len(batch) * 32 * 32
    mean /= pixel_count
    std = (squared / pixel_count - mean.square()).sqrt()
    metadata = {
        "dataset": "CIFAR10", "source_url": original.url,
        "archive_md5": original.tgz_md5, "official_train_examples": len(dataset),
        "train_examples": 45000, "validation_examples": 5000,
        "image_shape": [3, 32, 32], "split_seed": 42,
        "split_indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        "training_channel_mean": mean.tolist(), "training_channel_std": std.tolist(),
        # Dataset transforms only; EBM training adds the separately documented pixel noise.
        "labels_used_for_training": False, "augmentation": None,
    }
    return Subset(dataset, train_indices.tolist()), Subset(dataset, val_indices.tolist()), metadata


def train_one(name, train_data, val_data, metadata, epochs, run_dir, energy_width=16, sampling_steps=120):
    torch.manual_seed(42)
    shuffle_rng = torch.Generator().manual_seed(42)
    batch_size = 128 if name == "energy" else 64
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=shuffle_rng)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    model = EnergyModel(energy_width) if name == "energy" else get_model("Diffusion")
    if name == "energy":
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.0, 0.999))
        buffer = torch.rand(128, 3, 32, 32) * 2 - 1
        config = dict(batch_size=128, optimizer="Adam", learning_rate=1e-4,
                      betas=[0.0, 0.999], alpha=0.1, sampling_steps=sampling_steps,
                      step_size=10.0, noise_std=0.005, replay_capacity=8192,
                      new_noise_probability=0.05, weight_gradient_clip=0.1,
                      input_gradient_clip=0.03, inference_steps=1024, inference_noise_std=0.005,
                      width=energy_width, real_noise_std=0.005)
        model.sampling_config = config
        destination, draw = ENERGY_CHECKPOINT, generate_energy_images
    else:
        model.normalizer_mean.copy_(torch.tensor(metadata["training_channel_mean"]).view(1, 3, 1, 1))
        model.normalizer_std.copy_(torch.tensor(metadata["training_channel_std"]).view(1, 3, 1, 1))
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=1e-4, weight_decay=1e-4)
        buffer = None
        config = dict(batch_size=64, optimizer="AdamW", learning_rate=1e-4, weight_gradient_clip=1.0,
                      weight_decay=1e-4, loss="L1 noise prediction", ema_decay=0.8,
                      schedule="offset cosine", min_signal_rate=0.02, max_signal_rate=0.95,
                      embedding="32 dimensions, sin then cos, frequencies 1 to 1000",
                      inference_steps=100)
        destination, draw = DIFFUSION_CHECKPOINT, generate_diffusion_images
    config.update(seed=42, device="cpu", torch_version=str(torch.__version__), threads=torch.get_num_threads())
    last_path = run_dir / f"{name}_last.pt"
    results_path = ROOT / f"{name}_training_results.json"
    history, start_epoch, best_val, selected_epoch = [], 0, float("inf"), 0
    if last_path.is_file():
        previous = torch.load(last_path, map_location="cpu", weights_only=True)
        if previous["config"] != config or previous["data"] != metadata:
            raise ValueError("Existing checkpoint uses different data/settings; select a new --run-dir.")
        model.load_state_dict(previous["model_state_dict"])
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        history, start_epoch = previous["history"], previous["epoch"]
        buffer = previous["replay_buffer"]
        best_val, selected_epoch = previous["best_validation"], previous["selected_epoch"]
        torch.set_rng_state(previous["torch_rng_state"])
        shuffle_rng.set_state(previous["shuffle_rng_state"])
        print(json.dumps({"model": name, "resuming_after_epoch": start_epoch}), flush=True)
    if epochs < start_epoch:
        raise ValueError("Requested epochs cannot be below the resumed epoch.")
    results = dict(model=name, data=metadata, config=config, requested_epochs=epochs,
                   completed=False, history=history, selected_epoch=selected_epoch)
    write_results(results, results_path)
    print(json.dumps({"model": name, "training_config": config, "data": metadata}), flush=True)
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.perf_counter()
        print(json.dumps({"model": name, "epoch_started": epoch, "target_epochs": epochs}), flush=True)
        if name == "energy":
            metrics, buffer = train_energy_epoch(model, train_loader, optimizer, buffer, config["sampling_steps"])
            validation = evaluate_energy(model, val_loader)
            selected_epoch = epoch
        else:
            metrics = train_diffusion_epoch(model, train_loader, optimizer)
            validation = {"noise_l1": evaluate_diffusion(model, val_loader)}
            if validation["noise_l1"] < best_val:
                best_val, selected_epoch = validation["noise_l1"], epoch
        row = dict(epoch=epoch, train=metrics, validation=validation,
                   seconds=round(time.perf_counter() - started, 2),
                   train_examples=45000, optimizer_updates=len(train_loader))
        # Check reverse sampling before promoting either inference or resume weights.
        draw(model, num_samples=16, seed=42).save(run_dir / f"{name}_epoch_{epoch:03d}.png")
        history.append(row)
        if selected_epoch == epoch:
            atomic_save(dict(dataset="CIFAR10", image_shape=[3, 32, 32], epoch=epoch,
                             model_state_dict=model.state_dict(), config=config,
                             train_examples=45000), destination)
        state = dict(epoch=epoch, model_state_dict=model.state_dict(),
                     optimizer_state_dict=optimizer.state_dict(), history=history,
                     replay_buffer=buffer, best_validation=best_val, selected_epoch=selected_epoch,
                     torch_rng_state=torch.get_rng_state(), shuffle_rng_state=shuffle_rng.get_state(),
                     data=metadata, config=config)
        atomic_save(state, last_path)
        results.update(history=history, selected_epoch=selected_epoch)
        write_results(results, results_path)
        print(json.dumps({"model": name, **row, "selected_epoch": selected_epoch}), flush=True)
    selected = torch.load(destination, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"])
    model.eval()
    test_original = CIFAR10(ROOT / "data", train=False, download=False)
    assert len(test_original) == 10000
    test_data = TensorDataset(torch.from_numpy(test_original.data).permute(0, 3, 1, 2),
                              torch.tensor(test_original.targets))
    test_loader = DataLoader(test_data, batch_size=batch_size)
    results["test"] = (evaluate_energy(model, test_loader) if name == "energy"
                       else {"noise_l1": evaluate_diffusion(model, test_loader)})
    results["test_examples"] = 10000
    results["completed"] = True
    results["completed_epochs"] = len(history)
    results["selected_epoch"] = selected["epoch"]
    results["checkpoint_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    results["sample_seeds"] = [42, 2026]
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    for seed in results["sample_seeds"]:
        draw(model, num_samples=16, seed=seed).save(assets / f"cifar10_{name}_seed{seed}.png")
    write_results(results, results_path)
    print(json.dumps({"model": name, "completed": True, "epochs": len(history),
                      "selected_epoch": selected["epoch"], "test": results["test"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train Assignment 4 models on CIFAR-10.")
    parser.add_argument("--model", choices=["all", "energy", "diffusion"], default="all")
    parser.add_argument("--energy-epochs", type=int, default=10)
    parser.add_argument("--diffusion-epochs", type=int, default=15)
    parser.add_argument("--energy-width", type=int, choices=[16, 32], default=16)
    parser.add_argument("--sampling-steps", type=int, default=120)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "assignment4")
    args = parser.parse_args()
    if min(args.energy_epochs, args.diffusion_epochs, args.threads, args.sampling_steps) < 1:
        parser.error("epochs and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    train_data, val_data, metadata = cifar_data()
    for name, epochs in (("energy", args.energy_epochs), ("diffusion", args.diffusion_epochs)):
        if args.model in ("all", name):
            train_one(name, train_data, val_data, metadata, epochs, args.run_dir, args.energy_width, args.sampling_steps)


if __name__ == "__main__":
    main()
