"""Train NCF and then the conditional latent diffusion on Train1000."""
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import centers, conditions, dump, label, label_fingerprint, read_json, sha, source_fingerprint, stage
from .model import Diffusion, condition_batch, make_models

DEFAULTS = dict(latent=256, siren_width=512, siren_layers=8, omega=50., widths=[64, 128, 256, 512],
                ncf_epochs=500, diffusion_epochs=5000, ncf_batch=16, diffusion_batch=256,
                points=4096, inner_rate=.01, ncf_rate=3e-6, diffusion_rate=2e-4, diffusion_steps=1000,
                recon_weight=0., seed=20261215)
SMOKE = dict(DEFAULTS, latent=16, widths=[8, 16, 24, 32], siren_width=16, siren_layers=3,
             ncf_epochs=1, diffusion_epochs=1, ncf_batch=2, diffusion_batch=2,
             diffusion_steps=4, points=64)


def save_weights(path, value):
    tmp = Path(path).with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def load_weights(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)


def require_identity(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f'Inputs or configuration changed for {path.parent}; use a fresh output directory')
    if not path.exists():
        dump(path, value)


def rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def batches(count, size, *, seed=None):
    order = torch.arange(count) if seed is None else torch.randperm(count, generator=rng('cpu', seed))
    return order.split(size)


def fit(output, stage_name, model, rate, epochs, train_epoch):
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    latest = output / f'{stage_name}.resume.pt'
    history = []
    if latest.exists():
        state = load_weights(latest)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history = state['history']
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.perf_counter()
        model.train()
        training = train_epoch(optimizer, epoch)
        if not np.isfinite(training):
            raise RuntimeError(f'{stage_name} produced a non-finite loss at epoch {epoch}')
        history.append(dict(epoch=epoch, loss=training, seconds=time.perf_counter() - start))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            save_weights(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history))
            print(f'{stage_name} epoch {epoch}/{epochs}: {training:.6g}', flush=True)
    model.eval()
    save_weights(output / f'{stage_name}.pt', dict(model=model.state_dict(), epoch=epochs))
    dump(output / f'{stage_name}_history.json', history)


def run_training(output, rows, config, device, *, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(config=config, smoke=smoke,
                    source_sha256=source_fingerprint(), train_sha256=label_fingerprint(rows),
                    device=str(device), torch=str(torch.__version__))
    require_identity(output / 'training_inputs.json', identity)
    root = stage(rows, 'train', output / 'physical')
    train_x = torch.tensor(np.stack([label(row) for row in rows]), device=device)
    train_inputs = [conditions(row, root) for row in rows]
    seed = config['seed']
    torch.manual_seed(seed)
    coord = torch.as_tensor(centers(64, 64), device=device)
    points = torch.randperm(len(coord), generator=rng('cpu', seed + 1))[:config['points']].to(device)
    included = coord[points]
    ncf, network = make_models(config, device)
    batch_size = config['ncf_batch']

    def latent(target, *, meta=False):
        return ncf.encode(included, target[:, points], config['inner_rate'], meta_gradient=meta)

    def ncf_epoch(optimizer, epoch):
        total = 0.
        for ix in batches(len(train_x), batch_size, seed=seed + epoch):
            target = train_x[ix]
            optimizer.zero_grad(set_to_none=True)
            estimate = ncf(included, latent(target, meta=True))
            loss = F.mse_loss(estimate, target[:, points])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ix)
        return total / len(train_x)

    fit(output, 'ncf', ncf, config['ncf_rate'], config['ncf_epochs'], ncf_epoch)
    ncf.requires_grad_(False)
    train_z = torch.cat([latent(train_x[ix]) for ix in batches(len(train_x), batch_size)])
    save_weights(output / 'training_latents.pt', dict(task_keys=[r['task_key'] for r in rows],
                 group_ids=[r['group_id'] for r in rows], z=train_z.cpu(), ncf_sha256=sha(output / 'ncf.pt')))

    schedule = Diffusion(config['diffusion_steps'], device)
    diffusion_batch = config['diffusion_batch']

    def diffusion_loss(ix, z, inputs, target, generator):
        features = condition_batch([inputs[i] for i in ix.tolist()], device)
        t = torch.randint(schedule.steps, (len(ix),), device=device, generator=generator)
        alpha_bar = schedule.bar[t, None]
        noise = torch.randn(z[ix].shape, device=device, generator=generator)
        noisy = alpha_bar.sqrt() * z[ix] + (1 - alpha_bar).sqrt() * noise
        estimate = network(noisy, t, network.condition(*features))
        error = (estimate - noise).square()
        weight = config['recon_weight']
        if weight:
            predicted_z = (noisy - (1 - alpha_bar).sqrt() * estimate) / alpha_bar.sqrt()
            prediction = ncf(included, predicted_z)
            topology_error = (prediction - target[ix][:, points]).square()
            return (alpha_bar * error).mean() + weight * (alpha_bar * topology_error).mean()
        return error.mean()

    def diffusion_epoch(optimizer, epoch):
        total = 0.
        generator = rng(device, seed + 100000 + epoch)
        for ix in batches(len(train_z), diffusion_batch, seed=seed + 200000 + epoch):
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion_loss(ix, train_z, train_inputs, train_x, generator)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ix)
        return total / len(train_z)

    fit(output, 'diffusion', network, config['diffusion_rate'], config['diffusion_epochs'], diffusion_epoch)
    artifact = dict(config=config, ncf=ncf.state_dict(), network=network.state_dict(),
                    training_identity=identity, deployable=not smoke and len(rows) == 1000)
    save_weights(output / 'model.pt', artifact)
    dump(output / 'FROZEN.json', dict(model_sha256=sha(output / 'model.pt'),
         deployable=artifact['deployable'], training=identity, config=config))
