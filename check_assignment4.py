import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.main import app
from helper_lib.generator import generate_diffusion_images, generate_energy_images, generate_samples, langevin_sample
from helper_lib.model import (
    DIFFUSION_CHECKPOINT, ENERGY_CHECKPOINT, DiffusionModel, EnergyModel,
    diffusion_schedule, get_model, load_diffusion, load_energy,
)
from helper_lib.trainer import train_diffusion, train_diffusion_epoch, train_energy_epoch

ROOT = Path(__file__).resolve().parent


def check_theory():
    x = torch.tensor([2.0], requires_grad=True)
    (x**2 + 3*x).backward()
    assert x.grad.item() == 7
    x = torch.tensor([2.0])
    assert not x.requires_grad
    try:
        (x**2 + 3*x).backward()
    except RuntimeError:
        pass
    else:
        raise AssertionError("A graph without any tracked input must not backpropagate")
    x = torch.tensor([2.0], requires_grad=True)
    w = torch.tensor([1.0, 3.0])
    (w[0]*x**2 + w[1]*x).backward()
    assert w.grad is None and x.grad.item() == 7
    w.requires_grad_(True)
    (w[0]*x**2 + w[1]*x).backward()
    assert w.grad.tolist() == [4, 2]
    x = torch.tensor([1.0], requires_grad=True)
    y = x*3
    z = y.clone()
    (z*2).backward()
    assert x.grad.item() == 6
    x = torch.tensor([1.0], requires_grad=True)
    detached = (x*3).detach().requires_grad_(True)
    (detached*2).backward()
    assert x.grad is None and detached.grad.item() == 2
    x = torch.tensor([1.0], requires_grad=True)
    (x*2).backward()
    assert x.grad.item() == 2
    (x*3).backward()
    assert x.grad.item() == 5
    x.grad = None
    (x*3).backward()
    assert x.grad.item() == 3


def check_structure():
    energy, diffusion = get_model("Energy"), get_model("Diffusion")
    assert energy(torch.rand(2, 3, 32, 32)).shape == (2, 1)
    shape = diffusion.network(torch.rand(2, 3, 32, 32), torch.rand(2, 1, 1, 1)).shape
    assert shape == (2, 3, 32, 32)
    noise, signal = diffusion_schedule(torch.tensor([0., 0.5, 1.]))
    assert torch.allclose(noise.square() + signal.square(), torch.ones(3))
    assert torch.allclose(signal[[0, 2]], torch.tensor([.95, .02]), atol=1e-6)

    class QuadraticEnergy(nn.Module):
        def forward(self, x):
            return x.square().flatten(1).sum(1, keepdim=True)

    toy = QuadraticEnergy()
    start = torch.full((2, 3, 32, 32), .5)
    finish = langevin_sample(toy, start, steps=3, step_size=.1, noise_std=0)
    assert (toy(finish) < toy(start)).all() and not finish.requires_grad
    assert toy.training
    class InvalidEnergy(nn.Module):
        def forward(self, x):
            return x.flatten(1).sum(1) * float("nan")

    try:
        langevin_sample(InvalidEnergy(), start, steps=1)
    except RuntimeError as exc:
        assert "non-finite input gradients" in str(exc)
    else:
        raise AssertionError("Invalid input gradients must not be hidden by clipping")
    noise_images = torch.rand(2, 3, 32, 32)*2-1
    before = {key: value.clone() for key, value in energy.state_dict().items()}
    langevin_sample(energy, noise_images, steps=2)
    assert all(p.requires_grad for p in energy.parameters())
    assert all(p.grad is None for p in energy.parameters())
    assert all(torch.equal(before[key], value) for key, value in energy.state_dict().items())

    data = TensorDataset(torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8), torch.zeros(3))
    loader = DataLoader(data, batch_size=2)
    optimizer = torch.optim.Adam(energy.parameters(), lr=1e-4, betas=(0.0, .999))
    _, buffer = train_energy_epoch(energy, loader, optimizer, noise_images)
    assert len(buffer) == 5 and not buffer.requires_grad
    assert any(not torch.equal(before[k], value) for k, value in energy.state_dict().items())
    optimizer = torch.optim.AdamW(diffusion.network.parameters(), lr=1e-3, weight_decay=1e-4)
    train_diffusion_epoch(diffusion, loader, optimizer)
    assert diffusion.network.final.weight.abs().sum() > 0
    assert all(p.grad is None for p in diffusion.ema_network.parameters())
    assert train_diffusion(diffusion, loader, nn.L1Loss(), optimizer, epochs=1) is diffusion
    scaled_mse = lambda predicted, target: 2 * torch.nn.functional.mse_loss(predicted, target)
    assert train_diffusion(diffusion, loader, scaled_mse, optimizer, epochs=1) is diffusion
    before_spike = {key: value.clone() for key, value in diffusion.state_dict().items()}
    with patch("helper_lib.trainer.torch.nn.functional.l1_loss", return_value=torch.tensor(2.0)):
        try:
            train_diffusion_epoch(diffusion, loader, optimizer, guard_loss_spikes=True)
        except RuntimeError as exc:
            assert "before update" in str(exc)
        else:
            raise AssertionError("Loss spikes must be rejected before updating weights")
    assert all(torch.equal(before_spike[k], v) for k, v in diffusion.state_dict().items())
    assert generate_samples(diffusion, "cpu", 4, 2, seed=42).tobytes() == generate_diffusion_images(diffusion, 4, 42, steps=2).tobytes()
    assert EnergyModel(32)(torch.rand(2, 3, 32, 32)).shape == (2, 1)
    memory = BytesIO()
    torch.save(diffusion.state_dict(), memory)
    memory.seek(0)
    restored = DiffusionModel().eval()
    restored.load_state_dict(torch.load(memory, weights_only=True))
    assert generate_diffusion_images(diffusion, 4, 42, steps=2).tobytes() == generate_diffusion_images(restored, 4, 42, steps=2).tobytes()

    client = TestClient(app)
    with patch("app.main.load_diffusion", return_value=diffusion), patch("app.main.generate_diffusion_images", side_effect=RuntimeError("Non-finite sampling")):
        assert client.get("/generate-diffusion").status_code == 503
    for endpoint in ("/generate-energy", "/generate-diffusion"):
        for parameters in ({"num_samples": 0}, {"num_samples": 17}, {"seed": -1}, {"seed": 2**63}):
            assert client.get(endpoint, params=parameters).status_code == 422
    folder = ROOT / "runs" / "assignment4" / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    for loader_fn, constant, endpoint in (
        (load_energy, "ENERGY_CHECKPOINT", "/generate-energy"),
        (load_diffusion, "DIFFUSION_CHECKPOINT", "/generate-diffusion"),
    ):
        loader_fn.cache_clear()
        missing = folder / "missing.pt"
        assert not missing.exists()
        with patch("helper_lib.model." + constant, missing):
            assert client.get(endpoint).status_code == 503
        path = folder / (constant.lower() + "_invalid.pt")
        with patch("helper_lib.model." + constant, path):
            path.write_bytes(b"broken checkpoint")
            assert client.get(endpoint).status_code == 503
            torch.save({"dataset": "MNIST"}, path)
            assert client.get(endpoint).status_code == 503
            torch.save({"dataset": "CIFAR10", "image_shape": [3, 32, 32], "epoch": 1,
                        "config": "broken configuration", "model_state_dict": {}}, path)
            assert client.get(endpoint).status_code == 503
            fixture = EnergyModel() if constant == "ENERGY_CHECKPOINT" else DiffusionModel()
            torch.save({"dataset": "CIFAR10", "image_shape": [3, 32, 32], "epoch": 1,
                        "config": {"inference_steps": 0}, "model_state_dict": fixture.state_dict()}, path)
            assert client.get(endpoint).status_code == 503
        loader_fn.cache_clear()


def check_trained_models():
    client = TestClient(app)
    for name, checkpoint, loader in (
        ("energy", ENERGY_CHECKPOINT, load_energy),
        ("diffusion", DIFFUSION_CHECKPOINT, load_diffusion),
    ):
        assert checkpoint.is_file(), f"Missing trained {name} checkpoint"
        record = json.loads((ROOT / f"{name}_training_results.json").read_text())
        assert record["completed"] and record["data"]["train_examples"] == 45000
        assert record["quality_accepted"] is True or record.get("submission_ready") is True
        if not record["quality_accepted"]:
            assert record["quality_review"]["submission_approved_with_limitations"] is True
            assert record["quality_review"]["observations"].strip()
        assert record["sample_seeds"] == [42, 2026, 7, 123]
        assert record["data"]["validation_examples"] == 5000 and record["test_examples"] == 10000
        assert record["completed_epochs"] == len(record["history"])
        assert record["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["epoch"] == record["selected_epoch"] <= record["completed_epochs"]
        assert saved["config"] == record["config"] and saved["data"] == record["data"]
        assert all(row["train_examples"] == 45000 for row in record["history"])
        loader.cache_clear()
        model = loader()
        weights = {key: value.clone() for key, value in model.state_dict().items()}
        for n, size in ((1, (32, 32)), (4, (70, 70)), (16, (138, 138))):
            response = client.get(f"/generate-{name}", params={"num_samples": n, "seed": 42})
            assert response.status_code == 200, response.text[:200]
            assert response.headers["content-type"] == "image/png"
            with Image.open(BytesIO(response.content)) as image:
                assert image.size == size and image.mode == "RGB"
                image.verify()
            if n == 16:
                assert response.content == (ROOT / "assets" / f"cifar10_{name}_seed42.png").read_bytes()
            if n == 4:
                again = client.get(f"/generate-{name}", params={"num_samples": n, "seed": 42})
                other = client.get(f"/generate-{name}", params={"num_samples": n, "seed": 2026})
                assert response.content == again.content and response.content != other.content
        assert all(torch.equal(weights[key], value) for key, value in model.state_dict().items())
        assert all(p.grad is None for p in model.parameters())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structural-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    check_theory()
    check_structure()
    if args.structural_only:
        print("Structural and autograd checks passed. Trained checkpoints were not checked.")
    else:
        check_trained_models()
        print("Assignment 4 model, gradient, trained checkpoint and PNG API checks passed.")


if __name__ == "__main__":
    main()
