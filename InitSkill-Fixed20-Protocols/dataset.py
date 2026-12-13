"""Verify bundled splits and materialize physical inputs from checked ZIP members."""
from pathlib import PurePosixPath
from zipfile import ZipFile
import hashlib
import re

from initskill.methods.report07_complete_v1.common import read, rows, sha
from locking import atomic_replace

KEYS = ('forces', 'normals', 'target_vf')
COUNTS = {'train1000': 1000, 'valid100': 100, 'test_id300': 300}
HEX = re.compile(r'[0-9a-f]{64}')


def identities(cases):
    return (
        {r['group_id'] for r in cases},
        {tuple(r['assets'][key]['sha256'] for key in KEYS) for r in cases},
        {r['source_task_id'] for r in cases},
    )


def manifest(file, size):
    cases = rows(file)
    for r in cases:
        case_id = r['source_task_id']
        if (not re.fullmatch(r'problem_[0-9]+', case_id)
                or r['task_key'].split('/')[-1] != case_id
                or (r['nx'], r['ny']) != (64, 64) or not r['group_id']):
            raise ValueError(f'Unsupported META64 record in {file}: {case_id}')
        for key in KEYS:
            asset = r['assets'][key]
            member = PurePosixPath(asset['path'])
            if (member.is_absolute() or '..' in member.parts
                    or any(c in asset['path'] for c in ('\\', ':'))
                    or member.name != f'{case_id}_{key}.npy' or not HEX.fullmatch(asset['sha256'])):
                raise ValueError(f'Invalid physical asset: {asset}')
    if len(cases) != size or any(len(items) != size for items in identities(cases)):
        raise ValueError(f'{file} must have {size} unique cases, groups and inputs')
    return cases


def disjoint(left, right, label):
    for a, b, key in zip(identities(left), identities(right),
                         ('group', 'physical input', 'case ID')):
        if a & b:
            raise ValueError(f'{label} overlaps a prior split by {key}')


def materialize(cases, archive, destination):
    members = {r['assets'][key]['path']: r['assets'][key]['sha256']
               for r in cases for key in KEYS}
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or not members.keys() <= set(names):
            raise ValueError(f'Missing or ambiguous physical inputs in {archive}')
        for name, expected in members.items():
            target = destination / name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Asset path escapes data root: {name}')
            if target.is_file() and sha(target) == expected:
                continue
            blob = z.read(name)
            if hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError(f'Physical input hash mismatch: {name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix('.part')
            tmp.write_bytes(blob)
            atomic_replace(tmp, target)


def bundled(data):
    for relative, expected in read(data/'SHA256.json').items():
        if sha(data/relative) != expected:
            raise ValueError(f'Bundled asset changed: {relative}')
    splits = {name: manifest(data/'manifests'/f'{name}.jsonl', size)
              for name, size in COUNTS.items()}
    disjoint(splits['train1000'], splits['valid100'], 'Valid100')
    disjoint(splits['train1000'] + splits['valid100'], splits['test_id300'], 'historical ID300')
    return splits


def install_reference_cache(splits, archive, out, protocol):
    """Restore bundled references for matching physical inputs and solver protocol."""
    from initskill.physics import SolverConfig
    from initskill.methods.report07_complete_v1.common import dump
    import json

    restored = 0
    with ZipFile(archive) as bundle:
        entries = json.loads(bundle.read('index.json'))
        for stage, cases in splits.items():
            for row in cases:
                case_id = row['source_task_id']
                entry = entries.get(case_id)
                if not entry:
                    continue
                expected = dict(task_key=row['task_key'],
                                assets={k: row['assets'][k]['sha256'] for k in KEYS},
                                solver=vars(SolverConfig(rmin=2.5 * row['nx'] / 64)),
                                protocol=protocol.json())
                if entry['identity'] != expected:
                    continue
                target = out/stage/'cases'/case_id/'references'
                record = target/'reference.json'
                if record.is_file():
                    continue
                fields = bundle.read(f'{case_id}/fields.npz')
                ref = entry['reference']
                if hashlib.sha256(fields).hexdigest() != ref['sha256']:
                    raise ValueError(f'Bundled reference checksum mismatch: {case_id}')
                target.mkdir(parents=True, exist_ok=True)
                tmp = target/'fields.npz.part'
                tmp.write_bytes(fields)
                atomic_replace(tmp, target/'fields.npz')
                dump(record, ref)
                restored += 1
    return restored
