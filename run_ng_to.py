"""Train and evaluate the standalone NG-TO reproduction in InitSkill-Research."""
import argparse
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import torch

from ng_to.data import datasets, label, read_json, sha
from ng_to.evaluate import run_split
from ng_to.train import DEFAULTS, SMOKE, run_training
from locking import LOCK_EX, LOCK_NB, flock

def count(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return parsed


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest='action', required=True)
    verify = sub.add_parser('verify', help='check the fixed Train1000 and three test splits')
    verify.add_argument('--labels', action='store_true', help='also open and verify all 1000 Uniform label files')

    def execution(name, description):
        command = sub.add_parser(name, help=description)
        command.add_argument('--out', type=Path, required=True)
        command.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        command.add_argument('--threads', type=count, default=1, help='PyTorch CPU threads')
        return command

    train = execution('train', 'fit NCF and conditional diffusion on all Train1000')
    for key in ('ncf_epochs', 'diffusion_epochs', 'ncf_batch', 'diffusion_batch', 'points', 'diffusion_steps', 'seed'):
        train.add_argument('--' + key.replace('_', '-'), type=count, default=DEFAULTS[key])
    train.add_argument('--recon-weight', type=float, default=0.,
                     help='optional decoded topology loss; zero selects the original noise-only NG-TO')

    def evaluation_options(command, *, smoke=False):
        command.add_argument('--split', choices=('id', 'ood', 'cr', 'all'), default='id' if smoke else 'all')
        command.add_argument('--cr-solver', choices=('cholmod', 'superlu'), default='superlu' if smoke else 'cholmod')
        command.add_argument('--fixed-controls', action='store_true', help='also run COARSE30 and EqualMean')

    evaluation = execution('evaluate', 'evaluate the frozen model with the C04 500-step protocol')
    evaluation.add_argument('--model', type=Path, required=True)
    evaluation_options(evaluation)

    smoke = execution('smoke', 'run a tiny model and one real task per chosen split')
    evaluation_options(smoke, smoke=True)
    return root


def main():
    root = parser()
    args = root.parse_args()
    splits = datasets()
    if args.action == 'verify':
        print({key: len(rows) for key, rows in splits.items()})
        if args.labels:
            for row in splits['train']:
                label(row)
            print('Verified 1000 Uniform labels against the manifest and assets')
        return
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        root.error('CUDA was requested but is unavailable')
    torch.set_num_threads(args.threads)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        execute(root, args, splits, device, out)


def execute(root, args, splits, device, out):
    if args.action == 'train':
        config = {key: getattr(args, key, default) for key, default in DEFAULTS.items()}
        if not 1 <= config['points'] <= 4096 or config['diffusion_steps'] < 2:
            root.error('points must be in 1..4096; diffusion requires at least two steps')
        if not 0 <= config['recon_weight'] < float('inf'):
            root.error('recon-weight must be finite and nonnegative')
        run_training(out, splits['train'], config, device)
        return
    smoke = args.action == 'smoke'
    if smoke:
        run_training(out / 'fit', splits['train'][:6], SMOKE, device, smoke=True)
        model = out / 'fit/model.pt'
    else:
        model = args.model
        frozen = read_json(model.with_name('FROZEN.json'))
        if not frozen['deployable'] or frozen['model_sha256'] != sha(model):
            root.error('evaluate requires an intact, deployable model.pt paired with FROZEN.json')
    selected = ('id', 'ood', 'cr') if args.split == 'all' else (args.split,)
    for split in selected:
        rows = splits[split][:1] if smoke else splits[split]
        cap = 10 if smoke else 500
        run_split(model, rows, split, out / split, device, cap=cap,
                  fixed_controls=args.fixed_controls, solver=args.cr_solver, smoke=smoke)


if __name__ == '__main__':
    main()
