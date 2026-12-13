"""Prepare tracked training evidence from the existing Fixed20 archive (zero API or FE)."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from csv import DictReader
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import gzip
import json

import numpy as np


PAIRS = (
    ('COARSE80_MPC','COARSE30_MPC'), ('PG2','PG1'), ('PG3','PG1'), ('PG4','PG1'),
    ('STRESS_RIDGE_B025','STRESS_TRAJ_B025'), ('MIX_PG1_H4','PG1'),
    ('MIX_PG2_H9','PG2'), ('H4_B020','H4_B010'), ('GUIDED9_B025','H9_B010'),
)


def pack(source, destination):
    with (source/'results.csv').open(encoding='utf-8-sig') as stream:
        results = list(DictReader(stream))
    if len(results) != 20000 or len({(r['task_id'],r['method']) for r in results}) != 20000:
        raise ValueError('Expected the complete Fixed20 × Train1000 archive')
    destination.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(dict)
    curves = defaultdict(dict)
    examples = defaultdict(dict)
    with ExitStack() as stack:
        zips = {name:stack.enter_context(ZipFile(source/name)) for name in sorted({r['archive'] for r in results})}
        for r in results:
            key = r['task_id'].removeprefix('META64_')
            method = r['method']
            h = json.loads(zips[r['archive']].read(r['history_member']))
            if len(h) != int(r['stop_step']) + 1 or any(x['step'] != i for i,x in enumerate(h)):
                raise ValueError(f'Incomplete OC history: {key}/{method}')
            curves[method][key] = np.array([x['compliance'] for x in h],dtype=np.float64)
            grouped[key][method] = dict(status='censored' if r['status']=='max_steps' else r['status'],
                stop_step=int(r['stop_step']), Ccap=float(r['C500']),
                C0=h[0]['compliance'], C10=h[min(10,len(h)-1)]['compliance'],
                C20=h[min(20,len(h)-1)]['compliance'], C30=h[min(30,len(h)-1)]['compliance'],
                source_history_sha256=r['source_history_sha256'])
        source_rows = {(r['task_id'].removeprefix('META64_'),r['method']):r for r in results}
        for left,right in PAIRS:
            classes = Counter()
            for key,outcomes in sorted(grouped.items()):
                a,b = outcomes[left],outcomes[right]
                if a['status'] == b['status'] == 'converged':
                    label = (np.sign(a['stop_step']-b['stop_step']),
                             np.sign(a['Ccap']/b['Ccap']-1) if abs(a['Ccap']/b['Ccap']-1) >= .001 else 0)
                else:
                    label = (a['status'],b['status'])
                if classes[label] >= 3:
                    continue
                classes[label] += 1
                for method in (left,right):
                    if method in examples[key]:
                        continue
                    row = source_rows[key, method]
                    member = row['history_member'].replace('history.json','states/state_0000.npz')
                    try:
                        with np.load(BytesIO(zips[row['archive']].read(member)),allow_pickle=False) as state:
                            values = state['rho'] if 'rho' in state.files else state['x']
                        grid = values.reshape((64,64),order='F')[::-1]
                        examples[key][method] = grid.reshape(8,8,8,8).mean(axis=(1,3)).round(4).tolist()
                    except KeyError:
                        pass
    for method, trajectories in sorted(curves.items()):
        (destination/'curves').mkdir(exist_ok=True)
        np.savez_compressed(destination/'curves'/f'{method}.npz',**trajectories)
    for name,data in [('fixed20.json.gz',grouped),('representative_density0.json.gz',examples)]:
        with (destination/name).open('wb') as file:
            with gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as compressed:
                compressed.write(json.dumps(data,sort_keys=True,separators=(',',':')).encode())
    (destination/'PROVENANCE.json').write_text(json.dumps(dict(
        source='InitSkill-Research/output/train1000_cap500_20fixed_20261201',
        results_sha256=sha256((source/'results.csv').read_bytes()).hexdigest(),
        tasks=len(grouped), trajectories=len(results), representative_cases=len(examples),
        curves='index 0 is initial compliance; array index is OC step',
        density_summary='8x8 density from archived state_0000; rows bottom to top; offline only'), indent=2)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    pack(args.source,args.destination)
