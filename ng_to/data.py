"""The fixed C04 datasets, physical inputs and Uniform design labels."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
STANDALONE = RESEARCH / 'standalone'
CAMPAIGN = STANDALONE / 'InitSkill-Multiref-Campaign' / 'data'
CR = STANDALONE / 'InitSkill-C04-CR300'
ID = STANDALONE / 'InitSkill-Multiref-ID300'
LABELS = STANDALONE / 'InitSkill-Benchmark' / 'results' / 'labels' / 'train1000'
ASSETS = ('forces', 'normals', 'target_vf')
TESTS = {'id': 'test_id300', 'ood': 'test_ood300', 'cr': 'test_cr300'}

# Select one bundled implementation of the common C04 kernel in this process.
NITO = Path(__file__).resolve().parents[1] / 'NITO_Public'
sys.path[:0] = [str(CR), str(CR / 'src'), str(NITO)]

from initskill.methods.report07_complete_v1.common import dump, sha
from initskill.methods.report07_complete_v1.data import physical
from initskill.physics import mesh


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_manifest(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def physical_identity(row):
    return (row['task_key'], row['group_id'], row['nx'], row['ny'],
            *(row['assets'][key]['sha256'] for key in ASSETS))


def datasets():
    splits = {key: read_manifest(CAMPAIGN / 'manifests' / f'{name}.jsonl')
              for key, name in {'train': 'train1000', **TESTS}.items()}
    seen = set()
    for key, rows in splits.items():
        size = 1000 if key == 'train' else 300
        width = 256 if key == 'cr' else 64
        groups = {row['group_id'] for row in rows}
        names = {row['task_key'] for row in rows}
        if (len(rows) != size or len(groups) != size or len(names) != size or seen & groups
                or any((row['nx'], row['ny']) != (width, width) for row in rows)):
            raise ValueError(f'Invalid dataset size, groups or shape for {key}')
        seen.update(groups)
    for key, path in (
        ('id', ID / 'data/test_id300.jsonl'),
        ('ood', ID / 'data/ood300/test_ood300.jsonl'),
        ('cr', CR / 'data/test_cr300.jsonl'),
    ):
        if {physical_identity(r) for r in read_manifest(path)} != {physical_identity(r) for r in splits[key]}:
            raise ValueError(f'{key} differs from the corresponding C04 bundle')
    return splits


def label(row):
    base = LABELS / row['source_task_id']
    meta = read_json(base.with_suffix('.json'))
    path = base.with_suffix('.npz')
    if (meta['task_key'] != row['task_key'] or meta['group_id'] != row['group_id']
            or any(meta['physical_inputs'][k] != row['assets'][k]['sha256'] for k in ASSETS)
            or sha(path) != meta['sha256']):
        raise ValueError(f'Uniform label identity changed: {row["task_key"]}')
    with np.load(path, allow_pickle=False) as archive:
        x = archive['x'].astype(np.float32)
    if x.shape != (row['nx'] * row['ny'],) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError(f'Invalid Uniform label values: {row["task_key"]}')
    return x


def stage(rows, split, output):
    """Only extract the three public physical inputs used by the optimizer."""
    source = {
        'train': CAMPAIGN / 'physical.zip',
        'id': ID / 'data/physical.zip',
        'ood': ID / 'data/ood300/physical.zip',
        'cr': CR / 'data/cr300.zip',
    }[split]
    if split == 'train' and (CAMPAIGN / 'raw/train').is_dir():
        if all((CAMPAIGN / r['assets'][k]['path']).is_file() for r in rows for k in ASSETS):
            return CAMPAIGN
    output = Path(output)
    with ZipFile(source) as archive:
        for row in rows:
            for key in ASSETS:
                asset = row['assets'][key]
                member = PurePosixPath(asset['path'])
                if member.is_absolute() or '..' in member.parts:
                    raise ValueError(f'Invalid asset path: {member}')
                path = output.joinpath(*member.parts)
                if path.is_file() and sha(path) == asset['sha256']:
                    continue
                content = archive.read(str(member))
                if hashlib.sha256(content).hexdigest() != asset['sha256']:
                    raise ValueError(f'Asset hash mismatch: {member}')
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix('.tmp')
                temp.write_bytes(content)
                temp.replace(path)
    return output


def centers(nx, ny):
    # The label and the initializer both use the C04 mesh's element ordering.
    return (mesh(nx, ny)[2] / [nx, ny]).astype(np.float32) * 2 - 1


def conditions(row, root):
    p = physical(row, dataset_root=root)
    loads = np.column_stack([2 * np.asarray(p['load_xy']) - 1, p['forces']]).astype(np.float32)
    # The FE kernel constrains every nonzero entry, independent of its sign.
    support = np.column_stack([2 * np.asarray(p['support_xy']) - 1,
                               np.asarray(p['support_axes']) != 0]).astype(np.float32)
    if not len(loads) or not len(support) or not np.isfinite(loads).all():
        raise ValueError(f'Invalid load or support set: {row["task_key"]}')
    return loads, support, float(p['volume_fraction'])


def label_fingerprint(rows):
    return fingerprint([(physical_identity(r), read_json(LABELS / (r['source_task_id'] + '.json'))['sha256'])
                        for r in rows])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_fingerprint():
    sources = sorted(Path(__file__).parent.glob('*.py'))
    sources += [NITO / 'NITO/nn.py', CR / 'numerics.py', CR / 'run_cr300.py']
    sources += sorted((CR / 'src/initskill/methods/report07_complete_v1').glob('*.py'))
    sources += [CR / 'src/initskill/methods/evidence_skill_pilot_v1/core.py',
                CR / 'src/initskill/methods/trajectory_corpus50_v1/solver.py',
                CR / 'src/initskill/physics.py']
    return fingerprint([(path.name, sha(path)) for path in sources])
