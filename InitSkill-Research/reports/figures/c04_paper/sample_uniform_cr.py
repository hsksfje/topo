"""Recompute only the pictured CR cases using the project's CR300 solver."""
import json
import os
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
R = P.parents[2]
sys.path.insert(0, str(R / 'standalone/InitSkill-C04-CR300'))
import run_cr300 as solver

out = Path(os.environ.get('C04_UNIFORM_CR', R / 'output/c04_sample_uniform_cr'))
data = out / 'd'

def solve(row):
    solver.configure_worker(data, out)
    solver.run_numeric(row, data, out, 'uniform', 500)
    result = solver.read(solver.result_path(out, row, 'uniform', 1))
    print(row['task_key'], result['status'], result['stop_step'], flush=True)
    if result['status'] != 'converged':
        raise ValueError('Uniform did not converge for ' + row['task_key'])

if __name__ == '__main__':
    keys = {r['case'] for r in json.loads((P/'sample_cases.json').read_text())
            if r['dataset'] == 'CR300'}
    manifest = (solver.DATA / 'test_cr300.jsonl').read_text().splitlines()
    rows = [r for r in map(json.loads, manifest) if r['task_key'] in keys]
    assert len(rows) == len(keys) == 3
    with solver.ZipFile(solver.DATA / 'cr300.zip') as archive:
        for row in rows:
            for asset in row['assets'].values():
                f = data / asset['path']
                f.parent.mkdir(exist_ok=True, parents=True)
                f.write_bytes(archive.read(asset['path']))
                if solver.sha(f) != asset['sha256']:
                    raise ValueError('Physical digest mismatch')
    with solver.ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(solve, rows))
