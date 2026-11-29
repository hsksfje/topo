"""Split verified return archives, leaving credentials and raw inputs out."""
import hashlib
import json
import time
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def export(out,part_mb=512):
    assert (out/'config.json').exists(),'Run output not found'
    dest=ROOT/'exports'/(out.name+'_return_'+time.strftime('%Y%m%d_%H%M%S'));dest.mkdir(parents=True,exist_ok=False)
    sources=[]
    for folder in ['parents','proposals','requests','tasks','reports']:
        path=out/folder
        if path.exists():sources.extend(p for p in path.rglob('*') if p.is_file() and not p.name.startswith('.') and p.suffix in ('.json','.npz','.csv','.md'))
    for name in ('config.json','progress.json','LATEST_SESSION.json','budget_status.json','api_retry_state.json','API_STOP_REQUESTED.json'):
        if (out/name).is_file():sources.append(out/name)
    files={};parts=[];archive=None;current=None
    try:
        for path in sorted(sources):
            if archive is None:
                current=dest/f'part{len(parts)+1:03d}.zip';archive=zipfile.ZipFile(current,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True);parts.append(current)
            rel='run01/'+path.relative_to(out).as_posix();b=path.read_bytes();h=hashlib.sha256(b).hexdigest();archive.writestr(rel,b);files[rel]=dict(sha256=h,part=current.name,bytes=len(b))
            if archive.fp.tell()>=part_mb*1024*1024:archive.close();archive=None
    finally:
        if archive is not None:archive.close()
    hashes={}
    for path in parts:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        hashes[path.name]=h.hexdigest();path.with_suffix('.zip.sha256').write_text(h.hexdigest()+'  '+path.name+'\n')
    manifest=dict(schema='META64-paper-init-return-v1',files=files,parts=hashes,config_sha256=hashlib.sha256((out/'config.json').read_bytes()).hexdigest(),package_manifest_sha256=hashlib.sha256((ROOT/'PACKAGE_MANIFEST.json').read_bytes()).hexdigest(),scope='Fresh PG2/C80 parent experiment; no reuse of historical teacher trajectories')
    (dest/'RETURN_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (dest/'EXPORT_COMPLETE.json').write_text(json.dumps(dict(parts=len(parts),files=len(files),manifest_sha256=hashlib.sha256((dest/'RETURN_MANIFEST.json').read_bytes()).hexdigest()),indent=2)+'\n')
    print('COPY THE ENTIRE DIRECTORY BACK:',dest,flush=True)
