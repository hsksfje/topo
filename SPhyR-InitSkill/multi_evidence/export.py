"""Pack fixed-method Train-Evidence trajectories into a portable teaching corpus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sphyr_init.data import DATA, ROOT, cases, identity, physical
from sphyr_init.evolution_rules import case_id, partition, stable_json

CHECKPOINTS = (0, 10, 30, 50, 100, 200, 500)
FIELDS = ('status', 'steps', 'Cfinal', 'curve', 'x0_16x16')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def verify_inputs(source, rows):
    with ZipFile(source/'physical_inputs.zip') as old, ZipFile(DATA/'physical.zip') as current:
        for row in rows:
            key = row['source_task_id']
            member = f'inputs/META64_{key}/task_input.json'
            archived = json.loads(old.read(member))
            p, forces, fixed = physical(row, current)
            expected = [[int(i), float(forces[i])] for i in np.flatnonzero(forces)]
            if (archived['elements_xy'] != p['elements_xy'] or archived['group_id'] != row['group_id']
                    or abs(archived['volume_fraction']-p['volume_fraction']) >= 1e-12
                    or archived['fixed_dofs'] != fixed.tolist()
                    or not np.allclose(archived['forces_sparse'], expected, rtol=0, atol=1e-14)):
                raise ValueError(f'Historical physical inputs differ for {key}')


def pack_method(job):
    source, method, evidence, expected_digest = job
    tag = method['method']
    with (source/method['archive']).open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected_digest:
            raise ValueError(f'Historical archive hash differs for {tag}')
    rows = csv_rows(source/'by_method'/tag/'results.csv')
    found = {}
    with ZipFile(source/method['archive']) as archive:
        for row in rows:
            task = row['task_id']
            if task not in evidence:
                continue
            history = json.loads(archive.read(row['history_member']))
            steps = int(row['stop_step'])
            if len(history) != steps+1 or history[-1]['step'] != steps:
                raise ValueError(f'Invalid history identity for {task}/{tag}')
            sampled = [float(history[min(k,steps)]['compliance']) for k in CHECKPOINTS]
            if not np.isclose(sampled[-1], float(row['C500']), rtol=1e-10, atol=1e-12):
                raise ValueError(f'Invalid C500 for {task}/{tag}')
            result = json.loads(archive.read(row['record_member']))
            if any(result[field] != row[field] for field in ('task_id','method','status','source_history_sha256')):
                raise ValueError(f'Invalid trajectory index for {task}/{tag}')
            initial = next((item for item in result['snapshot_manifest'] if item['step']==0), None)
            layout = None
            if initial is not None:
                raw = archive.read(initial['member'])
                if sha256(raw).hexdigest() != initial['sha256']:
                    raise ValueError(f'Initial snapshot digest differs for {task}/{tag}')
                with np.load(io.BytesIO(raw), allow_pickle=False) as state:
                    density = state['density'].reshape((64,64), order='F')
                    if not np.isfinite(density).all() or density.min() < -1e-8 or density.max() > 1+1e-8:
                        raise ValueError(f'Invalid initial density for {task}/{tag}')
                    pooled = density.reshape(16,4,16,4).mean(axis=(1,3))
                    layout = [''.join(map(str, line)) for line in np.rint(pooled.clip(0,1)*9).astype(int)]
            status = row['status']
            if status not in ('converged','max_steps') or (status=='max_steps' and steps != 500):
                raise ValueError(f'Unexpected historical state: {task}/{tag}/{status}')
            found[task] = [status, steps, float(row['Cfinal']) if status=='converged' else None, sampled, layout]
    if set(found) != evidence:
        raise ValueError(f'Missing fixed-method trajectories: {tag}')
    print(f'{tag}: {len(found)} cases, {sum(v[-1] is not None for v in found.values())} initial snapshots',flush=True)
    return tag, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path,default=ROOT/'data'/'fixed20_evidence.jsonl.gz')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    audit_bytes = (args.source/'AUDIT.json').read_bytes()
    audit = json.loads(audit_bytes)
    for name in ('methods.csv','physical_inputs.zip'):
        with (args.source/name).open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != audit['metadata_sha256'][name]:
                raise ValueError(f'Historical metadata hash differs for {name}')
    rows, _, _ = partition(cases('train1000'))
    verify_inputs(args.source, rows)
    evidence = {'META64_'+row['source_task_id'] for row in rows}
    methods = csv_rows(args.source/'methods.csv')
    if len(methods)!=20 or {m['method'] for m in methods if m['method']=='U'} != {'U'}:
        raise ValueError('Expected fixed20 archive including U')
    catalog = {m['method']: m['description'] for m in methods}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [(args.source, method, evidence, audit['archive_sha256'][method['method']]) for method in methods]
        values = dict(executor.map(pack_method, jobs))
    meta = dict(schema='fixed20-evidence-v1', cap=500, checkpoints=CHECKPOINTS, fields=FIELDS,
                methods=catalog, task_count=len(rows),
                source_audit_sha256=sha256(audit_bytes).hexdigest())
    path = args.output
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as destination:
        with gzip.GzipFile(fileobj=destination,mode='wb',mtime=0,filename='') as packed:
            packed.write((stable_json(meta)+'\n').encode())
            for row in rows:
                old = 'META64_'+row['source_task_id']
                value = dict(case=case_id(row), physical_sha256=identity(row),
                             methods={method: values[method][old] for method in catalog})
                packed.write((stable_json(value)+'\n').encode())
    path.with_suffix('.tmp').replace(path)
    print(f'{path}: {path.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
