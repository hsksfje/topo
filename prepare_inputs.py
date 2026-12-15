"""Install the local C04 input archive and the pinned NITO encoder."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
NITO = 'https://raw.githubusercontent.com/ahnobari/NITO_Public/48bb051d5b63e44dbb471d88ab058835eb2e9c79/'


def write_verified(destination, payload, checksum):
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f'Unexpected SHA-256: {destination}')
    if destination.is_file():
        if destination.read_bytes() == payload:
            return
        raise FileExistsError(f'Existing file differs: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    temporary.write_bytes(payload)
    temporary.replace(destination)


def materialize(root, name, payload, checksum):
    member = PurePosixPath(name)
    if member.is_absolute() or '..' in member.parts:
        raise ValueError(f'Unsafe input path: {name}')
    path = root.joinpath(*member.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Input path leaves checkout: {name}')
    write_verified(path, payload, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='NGTO-C04-inputs.zip')
    parser.add_argument('--nito-source', type=Path, help='optional local checkout of the pinned NITO source')
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        expected = json.loads((ROOT / 'inputs.sha256.json').read_text(encoding='utf-8'))
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError('Input archive does not match the expected file list')
        for name, checksum in expected.items():
            materialize(ROOT, name, archive.read(name), checksum)
    sources = json.loads((ROOT / 'nito_sources.json').read_text(encoding='utf-8'))
    for name, checksum in sources.items():
        destination = ROOT / 'NITO_Public' / name
        if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == checksum:
            continue
        if args.nito_source:
            payload = (args.nito_source / name).read_bytes()
        else:
            with urlopen(NITO + name, timeout=30) as response:
                payload = response.read()
        materialize(ROOT / 'NITO_Public', name, payload, checksum)
    print(f'Installed {len(expected)} verified C04 input files and {len(sources)} NITO source files')


if __name__ == '__main__':
    main()
