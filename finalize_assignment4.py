"""Prepare full sample grids, then publish only a visually reviewed checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

from helper_lib.generator import generate_diffusion_images, generate_energy_images
from helper_lib.model import DiffusionModel, EnergyModel
from helper_lib.trainer import evaluate_diffusion, evaluate_energy
from train_assignment4 import ROOT, atomic_save, write_results


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update_readme():
    records = [json.loads((ROOT / f"{name}_training_results.json").read_text()) for name in ("energy", "diffusion")]
    if not all(record.get("quality_accepted") or record.get("submission_ready") for record in records):
        return
    energy, diffusion = records
    ec, dc = energy["config"], diffusion["config"]
    width = ec["width"]
    section = f'''## Assignment 4: Energy and diffusion models

I used the original 32 x 32 RGB CIFAR-10 images, downloaded and checksum-verified by torchvision. With seed 42, the official 50,000 training images were split into 45,000 training and 5,000 validation images. Labels were unused, with no resizing, cropping or flipping. EBM training adds small Gaussian noise (standard deviation 0.005) to real images, following Practical 1. The 10,000 test images were evaluated after checkpoint selection.

### Models and recorded training

The energy model uses the Module 8 Practical 1 CNN with three input channels, widths {width}/{width*2}/{width*4}/{width*4}, Swish activations and linear layers {width*16}/64/1. Pixels are scaled to [-1, 1]. The loss is mean(E(real)) - mean(E(fake)) + 0.1 * (mean(E(real)^2) + mean(E(fake)^2)). Adam uses learning rate {ec['learning_rate']:g}, betas (0, 0.999) and batch size {ec['batch_size']}. Negative sampling uses {ec['sampling_steps']} Langevin steps, step size {ec['step_size']:g}, noise standard deviation {ec['noise_std']:g}, an 8,192-image replay buffer and 5% fresh starts. Input gradients are clipped to 0.03 and parameter gradient norm to 0.1. Sampling uses autograd.grad with respect to images and does not update model weights.

The diffusion model retains the unconditional Practical 2 residual UNet: widths 32/64/96, a 128-channel bottleneck, two residual blocks per level, average-pooling downsampling and bilinear upsampling with skip connections. Its bottleneck is 4 x 4 for CIFAR-10. It embeds noise variance with 32 sinusoidal dimensions and frequencies from 1 to 1000. The offset-cosine schedule has signal rates 0.95 to 0.02, L1 noise-prediction loss and EMA decay 0.8. Normalization uses training-only channel means and population standard deviations.

The initial diffusion run diverged after epoch 5. I restored epoch 5, reset AdamW, lowered its learning rate from 0.001 to {dc['learning_rate']:g} and clipped gradient norm to 1.0. The recovery phase completed {diffusion['recovery_epochs']} epochs; I selected recovery epoch {diffusion['selected_recovery_epoch']}. Failed epochs 6-10 are preserved separately. Validation uses fixed noise/times (seed 1234); it does not use test data. The selected test L1 is {diffusion['test']['noise_l1']:.5f}.

The EBM completed {energy['completed_epochs']} epochs in the retained training stages, and its selected checkpoint is epoch {energy['selected_epoch']}. Its test mean energies are {energy['test']['real_energy']:.5f} on real images and {energy['test']['uniform_noise_energy']:.5f} on uniform noise. Energy values and noise-prediction loss do not measure visual realism. Complete generated grids, including seeds 7 and 123 checked after development, are in assets/. Observations: {energy['quality_review']['observations']} {diffusion['quality_review']['observations']}

### Run and retrain

The included weights run directly with the Docker commands above. No dataset download or training is needed for inference. To train new models from random initialization with the final architecture and stable settings:

```powershell
uv run python train_assignment4.py --energy-width {width} --sampling-steps {ec['sampling_steps']} --energy-epochs {energy['completed_epochs']} --diffusion-epochs {diffusion['completed_epochs']} --run-dir runs/fresh
```

This starts a new experiment; it does not reconstruct the optimizer trajectory of the earlier recovery run. The local recovery script documents that procedure and requires its original checkpoints. Training history files preserve each experiment's settings and actual losses. Healthy resume checkpoints include optimizer/random state and replay samples. Inspect generated grids before accepting a new model.

The class helper entry points are get_model("Diffusion"), train_diffusion(model, data_loader, criterion, optimizer, device='cpu', epochs=10), and generate_samples(model, device='cpu', num_samples=10, diffusion_steps=100). This adaptation's training loader supplies uint8 CIFAR-10 batches; normalization happens inside the trainer. Existing GAN calls still work.

### Generate and verify

```powershell
curl.exe "http://127.0.0.1:8000/generate-energy?num_samples=10&seed=42" --output energy.png
curl.exe "http://127.0.0.1:8000/generate-diffusion?num_samples=10&seed=42" --output diffusion.png
uv run python check_assignment4.py
uv run python check_assignment3.py
uv run python check_assignment2.py
```

Both endpoints return PNG grids with 1-16 images; seed is optional (0 to 2^63-1). Four images produce a 70 x 70 PNG including padding. EBM inference starts from fresh uniform noise and uses {ec['inference_steps']} steps with noise standard deviation {ec['inference_noise_std']:g}; diffusion starts from Gaussian noise and uses {dc['inference_steps']} deterministic reverse steps. They do not return stored dataset or replay images. Invalid inputs return 422; missing, damaged or numerically unstable weights return 503.

Checks cover shapes, backward passes, input-gradient direction, unchanged weights during sampling, checkpoint reloads, PNG dimensions, seeds and error responses. The GitHub workflow separately builds Docker and queries old and new routes over HTTP. Passing code checks is distinct from reviewing generated images.

Class sources: [Practical 1](https://courseworks2.columbia.edu/courses/253746/files/28042565?wrap=1), [Practical 2](https://courseworks2.columbia.edu/courses/253746/files/28042604?wrap=1), [Practical 3](https://courseworks2.columbia.edu/courses/253746/files/28915258?wrap=1), and [helper-library activity](https://courseworks2.columbia.edu/courses/253746/files/28042563?wrap=1). Assignment 4 specifies CIFAR-10 for both models, overriding the datasets used in the practicals.
'''
    path = ROOT / "README.md"
    prefix = path.read_text(encoding="utf-8").split("## Assignment 4:", 1)[0]
    path.write_text(prefix + section, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--accept", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = args.run
    result = json.loads((run / "results.json").read_text())
    name = result["model"]
    if name == "energy":
        result["baseline_validation"] = None
    path = run / args.checkpoint
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = EnergyModel(checkpoint["config"].get("width", 16)) if name == "energy" else DiffusionModel()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)
    model.sampling_config = checkpoint["config"]
    draw = generate_energy_images if name == "energy" else generate_diffusion_images
    review_dir = run / (path.stem + "_review")
    review_dir.mkdir(exist_ok=True)
    review_path = review_dir / "review.json"
    seeds = [42, 2026, 7, 123]
    if not args.accept:
        hashes = {}
        for seed in seeds:
            image_path = review_dir / f"cifar10_{name}_seed{seed}.png"
            draw(model, num_samples=16, seed=seed).save(image_path)
            hashes[image_path.name] = digest(image_path)
        write_results(dict(quality_accepted=False, observations="", checkpoint_sha256=digest(path),
                           sample_sha256=hashes, sample_seeds=seeds), review_path)
        print(f"Prepared four complete grids for review: {review_dir}")
        return
    review = json.loads(review_path.read_text())
    assert result["completed"], "Finish the bounded training phase before publishing a checkpoint"
    assert (review["quality_accepted"] is True or review.get("submission_approved_with_limitations") is True)
    assert review["observations"].strip()
    assert review["checkpoint_sha256"] == digest(path)
    for filename, value in review["sample_sha256"].items():
        assert digest(review_dir / filename) == value
    test = CIFAR10(ROOT / "data", train=False, download=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(test.data).permute(0, 3, 1, 2),
                                           torch.tensor(test.targets)), batch_size=result["config"]["batch_size"])
    result["test"] = (evaluate_energy(model, test_loader) if name == "energy"
                      else {"noise_l1": evaluate_diffusion(model, test_loader)})
    original = json.loads((ROOT / "runs" / "assignment4" / "original_records" / f"{name}_training_results.json").read_text())
    parent_epoch = checkpoint["provenance"]["parent_epoch"]
    recovery_epoch = checkpoint["recovery_epoch"]
    parent_history = result.get("parent_history", original["history"][:parent_epoch])
    assert len(parent_history) == parent_epoch
    history = [dict(row, phase="parent") for row in parent_history]
    history += [dict(row, phase=result["phase"], phase_epoch=row["epoch"], epoch=parent_epoch + row["epoch"])
                for row in result["history"]]
    width = checkpoint["config"].get("width", 16)
    checkpoint["architecture"] = (
        dict(type="CNN energy", convolution_widths=[width, 2*width, 4*width, 4*width],
             linear_widths=[16*width, 64, 1], activation="SiLU") if name == "energy" else
        dict(type="Residual UNet", down_widths=[32, 64, 96], bottleneck_width=128,
             block_depth=2, time_embedding_dimensions=32))
    checkpoint["normalization"] = (dict(scale="uint8 / 127.5 - 1") if name == "energy" else
        dict(mean=model.normalizer_mean.flatten().tolist(), std=model.normalizer_std.flatten().tolist()))
    published_data = dict(result["data"])
    published_data["loader_augmentation"] = published_data.pop("augmentation", None)
    published_data["training_perturbation"] = (dict(real_gaussian_noise_std=0.005, clamp=[-1, 1])
                                               if name == "energy" else None)
    checkpoint["data"] = published_data
    if name == "energy":
        checkpoint["config"]["real_noise_std"] = 0.005
    checkpoint["selection_reason"] = review["observations"]
    destination = ROOT / "models" / f"cifar10_{name}.pt"
    atomic_save(checkpoint, destination)
    result.update(completed=True, quality_accepted=review["quality_accepted"], submission_ready=True,
                  quality_review=review, data=published_data,
                  config=checkpoint["config"], history=history, completed_epochs=len(history),
                  selected_epoch=checkpoint["epoch"], recovery_epochs=len(result["history"]),
                  selected_recovery_epoch=recovery_epoch,
                  epochs_in_selected_checkpoint=parent_epoch + recovery_epoch,
                  parent_epochs=parent_epoch, test_examples=len(test), sample_seeds=seeds,
                  checkpoint_sha256=digest(destination))
    write_results(result, ROOT / f"{name}_training_results.json")
    records = ROOT / "training_history"
    records.mkdir(exist_ok=True)
    write_results(original, records / f"{name}_initial.json")
    recovery_record = json.loads((run / "results.json").read_text())
    if name == "energy":
        recovery_record["baseline_validation"] = None
    write_results(recovery_record, records / f"{name}_recovery.json")
    experiments = []
    for experiment in sorted((ROOT / "runs" / "assignment4").glob(f"{name}*/results.json")):
        record = json.loads(experiment.read_text())
        if name == "energy":
            record["baseline_validation"] = None
        experiments.append(record)
    write_results(dict(experiments=experiments), records / f"{name}_experiments.json")
    for filename in review["sample_sha256"]:
        shutil.copy2(review_dir / filename, ROOT / "assets" / filename)
    update_readme()
    print(json.dumps(dict(model=name, checkpoint_sha256=result["checkpoint_sha256"],
                          completed_epochs=len(history), test=result["test"])), flush=True)


if __name__ == "__main__":
    main()
