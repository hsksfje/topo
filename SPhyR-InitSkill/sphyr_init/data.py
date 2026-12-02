"""Validated physical-only META64 bundle, read without unpacking files to disk."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from .locking import atomic_replace

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SPLITS = {'test_id300': 300, 'train1000': 1000, 'test_ood300': 300, 'valid100': 100}
ASSETS = ('forces', 'normals', 'target_vf')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    atomic_replace(tmp,path)


def cases(split):
    path = DATA / f'{split}.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    if len(rows) != SPLITS[split] or len({r['source_task_id'] for r in rows}) != len(rows):
        raise ValueError(f'Invalid manifest: {split}')
    return rows


def physical(row, archive=None):
    if archive is None:
        with ZipFile(DATA/'physical.zip') as local:
            return physical(row, local)
    arrays = {}
    for key in ASSETS:
        asset = row['assets'][key]
        data = archive.read(asset['path'])
        if hashlib.sha256(data).hexdigest() != asset['sha256']:
            raise ValueError(f'Physical asset mismatch: {row["source_task_id"]}/{key}')
        arrays[key] = np.load(io.BytesIO(data), allow_pickle=False)
    nx, ny = row['nx'], row['ny']
    force, fixed = arrays['forces'], arrays['normals']
    volume = float(arrays['target_vf'].item())
    if (nx,ny) != (64,64) or force.shape != fixed.shape or force.shape != (nx+1, ny+1, 2):
        raise ValueError('Expected native META64 nodal arrays')
    if abs(volume-row['volume_fraction']) > 1e-12:
        raise ValueError('Target volume fraction mismatch')
    li = np.argwhere(np.any(force != 0, axis=2))
    si = np.argwhere(np.any(fixed != 0, axis=2))
    p = dict(elements_xy=[nx,ny], volume_fraction=volume,
             load_xy=(li/[nx,ny]).tolist(), forces=force[li[:,0],li[:,1]].tolist(),
             support_xy=(si/[nx,ny]).tolist(),
             support_axes=fixed[si[:,0],si[:,1]].astype(int).tolist())
    return p, force[:,::-1,:].reshape(-1), np.flatnonzero(fixed[:,::-1,:].reshape(-1))


def identity(row):
    return {key: row['assets'][key]['sha256'] for key in ASSETS}
