"""Pack and restore the ID300 numerical controls independently of model runs."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/'src'))
from dataset import KEYS, bundled
from locking import atomic_replace
from initskill.methods.report07_complete_v1.common import dump, read, sha
from initskill.physics import SolverConfig
from numerics import CAP, PROTOCOL

ARMS = ('uniform','coarse30','equal_mean')
REFERENCES = {'PG1','COARSE30_MPC','STRESS_TRAJ_B025'}
ARCHIVE = 'id300_numeric.zip'
CHECKSUM = 'id300_numeric.sha256'


def identity(row):
    return dict(task_key=row['task_key'],
                assets={key:row['assets'][key]['sha256'] for key in KEYS},
                solver=vars(SolverConfig(rmin=2.5*row['nx']/64)),protocol=PROTOCOL.json())


def check_record(result, row, arm):
    if (result['case'],result['arm'],result['cap']) != (row['task_key'],arm,CAP):
        raise ValueError(f'ID300 result identity mismatch: {row["task_key"]} / {arm}')
    status, step = result['status'],result['stop_step']
    if ((status not in ('converged','censored')) or not isinstance(step,int) or not 0 <= step <= CAP
            or (status=='censored' and step!=CAP) or not result['C_cap'] or not result['C_at_501']):
        raise ValueError(f'Incomplete ID300 terminal result: {row["task_key"]} / {arm}')


def pack(cases, data, source):
    import numpy as np
    from experiment import equivalent, measured
    from initskill.methods.report07_complete_v1.common import digest

    archive = data/ARCHIVE
    tmp = archive.with_suffix('.part')
    index = {}
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as bundle:
        for row in cases:
            name = row['source_task_id']
            case = source/name
            expected = identity(row)
            refdir = case/'references'
            reference = read(refdir/'reference.json')
            fields = (refdir/'fields.npz').read_bytes()
            if (read(refdir/'task_identity.json')!=expected or sha256(fields).hexdigest()!=reference['sha256']
                    or set(reference['payload']['reference_fields'])!=REFERENCES):
                raise ValueError(f'ID300 reference identity mismatch: {name}')
            with np.load(BytesIO(fields),allow_pickle=False) as arrays:
                coarse = digest(arrays['COARSE30_MPC'].tolist())
            index[name] = dict(identity=expected,reference=reference)
            bundle.writestr(f'{name}/fields.npz',fields)
            for arm in ARMS:
                result = read(case/arm/'result.json')
                check_record(result,row,arm)
                key = result['candidates'][0]['design']
                path = case/'paths'/key
                with np.load(path/'design.npz',allow_pickle=False) as design:
                    same_design = key==digest(design['x'].tolist())
                if (read(path/'task_identity.json')!=expected or not same_design
                        or (arm=='coarse30' and key!=coarse)):
                    raise ValueError(f'ID300 baseline path identity mismatch: {name} / {arm}')
                setup = {'uniform':0.,'coarse30':equivalent(reference['methods']['COARSE30_MPC']['events']),
                         'equal_mean':equivalent(reference['FE_by_kind'])}[arm]
                result_from_path = measured(read(path/f'final_{CAP}.json'),setup)
                if any(result[field]!=value for field,value in result_from_path.items()):
                    raise ValueError(f'ID300 outcome or FE ledger mismatch: {name} / {arm}')
                bundle.writestr(f'{name}/{arm}.json',json.dumps(result,allow_nan=False))
        bundle.writestr('index.json',json.dumps(index,allow_nan=False))
    atomic_replace(tmp,archive)
    (data/CHECKSUM).write_text(sha(archive)+'\n',encoding='ascii')


def restore(cases, data, shared):
    """Install validated fields and controls in the matrix's shared cache."""
    archive = data/ARCHIVE
    expected_sha = (data/CHECKSUM).read_text(encoding='ascii').strip()
    if sha(archive)!=expected_sha:
        raise ValueError('Bundled ID300 numerical cache checksum mismatch')
    restored = dict(reference_fields=0,**{arm:0 for arm in ARMS})
    with ZipFile(archive) as bundle:
        index = json.loads(bundle.read('index.json'))
        if set(index) != {row['source_task_id'] for row in cases}:
            raise ValueError('Bundled ID300 numerical cache must contain the entire test split')
        for row in cases:
            name = row['source_task_id']
            entry = index[name]
            if entry['identity']!=identity(row):
                raise ValueError(f'Bundled ID300 physical or solver identity mismatch: {name}')
            folder = shared/'three'/'id300'/'cases'/name/'references'
            record = folder/'reference.json'
            fields = bundle.read(f'{name}/fields.npz') if not record.is_file() else None
            reference = entry['reference']
            if fields is not None:
                if sha256(fields).hexdigest()!=reference['sha256']:
                    raise ValueError(f'Bundled ID300 density checksum mismatch: {name}')
                folder.mkdir(parents=True,exist_ok=True)
                tmp = folder/'fields.npz.part'
                tmp.write_bytes(fields)
                atomic_replace(tmp,folder/'fields.npz')
                dump(record,reference)
                restored['reference_fields'] += 1
            for arm in ARMS:
                target = shared/'common'/'id300'/'cases'/name/arm/'result.json'
                if not target.is_file():
                    outcome = json.loads(bundle.read(f'{name}/{arm}.json'))
                    check_record(outcome,row,arm)
                    dump(target,outcome)
                    restored[arm] += 1
    return restored


if __name__=='__main__':
    # Use the same BLAS threading policy as the worker process for archive checks.
    for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[variable] = '1'
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--source-cases',type=Path,required=True)
    args = cli.parse_args()
    data = Path(__file__).resolve().parent/'data'
    pack(bundled(data)['test_id300'], data, args.source_cases)
