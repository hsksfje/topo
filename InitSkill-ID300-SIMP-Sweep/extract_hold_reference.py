"""Create the compact part-specific reference from the previous sweep return ZIP."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run import BUNDLE, load_data
from hold_report import load_reference, profile_ids

FIELDS = ('C50_launch', 'source_sha256', 'status', 'stop_step', 'C500',
          'C_total_eqFE501', 'total_eqFE')
ARCHIVE = 'results_package_20261206/sweep_ID300-SIMP-Sweep/'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('--part', choices=('A', 'B'), required=True)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    cases, profiles, meta = load_data()
    output = (args.output or BUNDLE/f'hold_{args.part.lower()}.json.gz').resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='hold-reference-', dir=output.parent) as directory:
        temp = Path(directory)
        database = temp/'sweep.sqlite'
        with ZipFile(args.archive) as archive:
            config = json.loads(archive.read(ARCHIVE+'CONFIG.json'))
            if (config['dataset'] != meta or config['cap'] != 500
                    or config['prefix_rule'] != 'initial-50-update-launch-then-common'):
                raise ValueError('Archive is not the original 50-step switch sweep')
            with archive.open(ARCHIVE+'sweep.sqlite') as source, database.open('wb') as target:
                shutil.copyfileobj(source, target, 1024*1024)
        outcomes = {}
        db = sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)
        try:
            for profile in profile_ids(profiles, args.part):
                rows = {}
                for index, arm, result in db.execute('SELECT idx,arm,result FROM outcomes WHERE profile=?', (profile,)):
                    original = json.loads(result)
                    case_id = cases[index]['case_id']
                    rows.setdefault(case_id, {})[arm] = {key: original[key] for key in FIELDS}
                outcomes[profile] = rows
        finally:
            db.close()
        candidate = temp/'reference.json.gz'
        with gzip.open(candidate, 'wt', encoding='utf-8', compresslevel=6) as target:
            json.dump(dict(part=args.part, dataset=meta, outcomes=outcomes), target,
                      separators=(',', ':'), allow_nan=False)
        load_reference(candidate, args.part, cases, profiles, meta)
        os.replace(candidate, output)
    print(f'{output} · {len(outcomes)} profiles, {len(outcomes)*len(cases)*2} old trajectories')


if __name__ == '__main__':
    main()
