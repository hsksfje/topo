"""Restore the frozen workspace data and the compact cross-device checkpoint."""
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tarfile import open as open_tar
from zipfile import ZipFile

from initskill.methods.report07_complete_v1.common import dump, read, rows, sha
from locking import atomic_replace

PHYSICAL_SPLITS = {'train1000':1000, 'valid100':100, 'test_id300':300}
PHYSICAL_KEYS = ('forces','normals','target_vf')
RESUME_DIRS = {'paths','references','requests','recovery_events','smoke','pilot','train'}
RESUME_FILES = {'LIVE_PROBE.json','CAMPAIGN.json','RULES.json','FROZEN.json'}


def safe_destination(root, name):
    path = PurePosixPath(name)
    if (path.is_absolute() or not path.parts or '..' in path.parts
            or '\\' in name or ':' in name):
        raise ValueError('Unexpected archive member path')
    target = root.joinpath(*path.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Archive member escapes its destination')
    return target


def prepare_dataset(data):
    info = read(data/'BUNDLE.json')
    for relative, expected in info['sha256'].items():
        if sha(data/relative)!=expected:
            raise ValueError(f'Data identity changed: {relative}')
    bundle = data/'physical.zip'
    assets = {}
    for split, size in PHYSICAL_SPLITS.items():
        cases = rows(data/'manifests'/f'{split}.jsonl')
        if len(cases)!=size or len({r['task_key'] for r in cases})!=size:
            raise ValueError(f'Incorrect case count for {split}')
        for row in cases:
            for key in PHYSICAL_KEYS:
                item = row['assets'][key]
                assets[item['path']] = item['sha256']
    with ZipFile(bundle) as archive:
        if len(archive.namelist())!=len(assets) or set(archive.namelist())!=set(assets):
            raise ValueError('Bundled physical arrays differ from the split manifests')
        for member, expected in assets.items():
            target = safe_destination(data,member)
            if target.is_file() and sha(target)==expected:
                continue
            target.parent.mkdir(exist_ok=True,parents=True)
            temporary=target.with_suffix('.part')
            temporary.write_bytes(archive.read(member))
            if sha(temporary)!=expected:
                raise ValueError(f'Physical input hash changed: {member}')
            atomic_replace(temporary,target)
    return info


def restore_resume(package, out):
    source = package/'resume'
    meta = read(source/'SNAPSHOT.json')
    archive=source/meta['archive']
    marker=out/('RESTORED_'+meta['sha256'][:16]+'.json')
    if marker.is_file():
        return read(marker)
    if sha(archive)!=meta['sha256']:
        raise ValueError('Resume archive digest mismatch')
    count=0
    with open_tar(archive,'r:gz') as snapshot:
        for member in snapshot:
            target = safe_destination(out,member.name)
            top = PurePosixPath(member.name).parts[0]
            if not member.isfile() or (top not in RESUME_DIRS and top not in RESUME_FILES):
                raise ValueError('Unexpected resume archive member')
            if target.exists():
                # Importing is restartable and never overwrites newer results.
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(target.suffix+'.part')
            with snapshot.extractfile(member) as original, temporary.open('wb') as dest:
                copyfileobj(original,dest)
            atomic_replace(temporary,target)
            count+=1
    result=dict(**meta,files_restored=count)
    dump(marker,result)
    return result
