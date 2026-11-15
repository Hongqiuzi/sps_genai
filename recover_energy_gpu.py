"""Continue an existing classroom EBM on a free Colab GPU, without resetting Adam."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from helper_lib.generator import generate_energy_images
from helper_lib.model import EnergyModel
from helper_lib.trainer import evaluate_energy, train_energy_epoch
from train_assignment4 import ROOT, atomic_save, cifar_data, write_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--total-epochs', type=int, default=20)
    args = parser.parse_args()
    assert torch.cuda.is_available(), 'A CUDA GPU is required for this continuation.'
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    parent = torch.load(args.parent, map_location='cpu', weights_only=True)
    start = parent['epoch']
    assert 0 < start < args.total_epochs <= 20
    assert parent['config']['width'] == 32 and parent['config']['sampling_steps'] == 120
    gpu_resume = parent['config']['device'] == 'cuda'
    base_epoch = parent['provenance']['parent_epoch'] if gpu_resume else start
    assert parent['config']['learning_rate'] == 1e-4
    assert {int(s['step'].item()) for s in parent['optimizer_state_dict']['state'].values()} == {start * 352}
    train, validation, data = cifar_data()
    assert data['split_indices_sha256'] == parent['data']['split_indices_sha256']
    # Keep the original float64 statistics; the EBM uses only [-1, 1] scaling.
    data = parent['data']
    rng = torch.Generator()
    rng.set_state(parent['shuffle_rng_state'])
    train_loader = DataLoader(train, batch_size=128, shuffle=True, generator=rng)
    val_loader = DataLoader(validation, batch_size=128)
    model = EnergyModel(32).cuda()
    model.load_state_dict(parent['model_state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.0, .999))
    optimizer.load_state_dict(parent['optimizer_state_dict'])
    buffer = parent['replay_buffer'].cuda()
    torch.set_rng_state(parent['torch_rng_state'])
    if gpu_resume:
        torch.cuda.set_rng_state_all(parent['cuda_rng_state'])
    else:
        torch.cuda.manual_seed_all(42)
    config = dict(parent['config'], device='cuda', threads=2,
                  torch_version=str(torch.__version__), gpu_name=torch.cuda.get_device_name(),
                  phase='energy_width32_gpu_continuation', optimizer_reset=False, parent_epoch=base_epoch)
    model.sampling_config = config
    provenance = parent['provenance'] if gpu_resume else dict(parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
                      parent_epoch=start, optimizer_reset=False,
                      random_state_note='CPU shuffle state retained; CUDA random stream initialized with seed 42.')
    run = ROOT / 'runs/assignment4/energy_width32_gpu_continuation'
    run.mkdir(parents=True, exist_ok=True)
    result = dict(model='energy', phase=config['phase'], config=config, data=data,
                  provenance=provenance, parent_history=parent['parent_history'] if gpu_resume else parent['history'],
                  history=list(parent['history']) if gpu_resume else [], requested_epochs=args.total_epochs-base_epoch,
                  completed=False, quality_accepted=False, baseline_validation=None)
    write_results(result, run / 'results.json')
    print(json.dumps(dict(start_epoch=start, target=args.total_epochs, provenance=provenance, config=config)), flush=True)
    for epoch in range(start+1, args.total_epochs+1):
        started = time.perf_counter()
        metrics, buffer = train_energy_epoch(model, train_loader, optimizer, buffer, 120)
        val = evaluate_energy(model, val_loader)
        phase_epoch = epoch-base_epoch
        # Review on CPU later with the exact deployment sampler and RNG.
        cpu_model = EnergyModel(32).eval().requires_grad_(False)
        cpu_model.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()})
        cpu_model.sampling_config = config
        for seed in (42,2026):
            generate_energy_images(cpu_model, num_samples=16, seed=seed).save(run/f'epoch_{epoch:03d}_seed{seed}.png')
        row = dict(epoch=phase_epoch, train=metrics, validation=val, train_examples=45000,
                   optimizer_updates=len(train_loader), seconds=round(time.perf_counter()-started,2))
        result['history'].append(row)
        checkpoint = dict(dataset='CIFAR10', image_shape=[3,32,32], epoch=epoch,
                          recovery_epoch=phase_epoch, config=config, provenance=provenance,
                          model_state_dict=cpu_model.state_dict(), train_examples=45000)
        atomic_save(checkpoint, run/f'epoch_{epoch:03d}.pt')
        atomic_save(checkpoint, run/'best.pt')
        healthy = dict(epoch=epoch, config=config, data=data, provenance=provenance,
                       model_state_dict=cpu_model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                       replay_buffer=buffer.cpu(), history=result['history'],
                       parent_history=result['parent_history'], torch_rng_state=torch.get_rng_state(),
                       cuda_rng_state=torch.cuda.get_rng_state_all(), shuffle_rng_state=rng.get_state())
        atomic_save(healthy, run/'healthy_last.pt')
        result.update(selected_epoch=phase_epoch, completed_epochs=len(result['history']))
        write_results(result, run/'results.json')
        print(json.dumps(dict(epoch=epoch, **{k:v for k,v in row.items() if k!='epoch'})), flush=True)
    result.update(completed=True)
    write_results(result, run/'results.json')
    print('Completed GPU continuation.', flush=True)


if __name__ == '__main__':
    main()
