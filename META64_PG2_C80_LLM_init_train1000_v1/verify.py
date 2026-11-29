import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    files=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text())
    for name,h in files.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise SystemExit('Changed file: '+name)
    print('Package verified; no API/FE.')
