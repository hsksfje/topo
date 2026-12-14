"""Export only the physical/experiment artifacts used by the C04 ablation."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_id300 import ROOT, dump, read, rows, sha
BUNDLE = ROOT/'data'/'c04'
ORIGINAL = ROOT/'runs'/'trajectory_v1_api_formal_20261210'
UNIFORM = ROOT.parent/'InitSkill-TrajectorySkill'/'runs'/'c18_id300_resume_20261210'/'test_id300'/'cases'
FIXED = ('Skill.json', 'FROZEN.json', 'DATA_AUDIT.json', 'TEACHER_EVIDENCE.json',
         'id300/CONFIG.json')
PATH_FILES = ('design.npz', 'prefix.json', 'checkpoint.json', 'FE_attempts.jsonl',
              'task_identity.json', 'state_0030.npz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ORIGINAL)
    parser.add_argument('--uniform', type=Path, default=UNIFORM)
    parser.add_argument('--bundle', type=Path, default=BUNDLE)
    args = parser.parse_args()
    target = args.bundle
    target.mkdir(parents=True, exist_ok=True)
    original = args.original
    files = {}
    for source in FIXED:
        file = original/source
        name = 'ORIGINAL_CONFIG.json' if source.endswith('/CONFIG.json') else source
        # The frozen Skill's source field describes a local filesystem path.
        # Preserve its digest for historical provenance; use a portable copy.
        if name == 'Skill.json':
            skill = read(file)
            skill['source'] = 'Train1000 historical archive (Evidence800/Dev200)'
            dump(target/name, skill)
        else:
            (target/name).write_bytes(file.read_bytes())
        files[name] = sha(target/name)
    sources = rows(ROOT/'data/test_id300.jsonl')
    uniform = {}
    for start in range(0, len(sources), 50):
        name = f'seed_{start//50+1:02}.zip'
        with ZipFile(target/name, 'w', ZIP_DEFLATED, compresslevel=4) as archive:
            for row in sources[start:start+50]:
                key = row['source_task_id']
                case = original/'id300'/'cases'/key
                record = read(case/'feedback/result.json')
                u = read(args.uniform/key/'uniform/result.json')
                if record['case'] != row['task_key'] or u['case'] != row['task_key']:
                    raise ValueError(f'Case identity mismatch: {key}')
                uniform[key] = {field:u.get(field) for field in
                                ('case','status','stop_step','C_cap','C_at_501','budget_converged','total_eqfe')}
                request = case/'feedback/result.json'
                for file in (request, case/'references/reference.json', case/'references/fields.npz'):
                    archive.write(file, Path(key)/file.relative_to(case))
                for design in sorted({c['design'] for c in record['candidates']}):
                    folder = case/'paths'/design
                    checkpoint = read(folder/'checkpoint.json')
                    names = set(PATH_FILES) | {checkpoint['file']}
                    if (folder/'final_500.json').is_file():
                        names.add('final_500.json')
                    for file in sorted(names):
                        archive.write(folder/file, Path(key)/'paths'/design/file)
        files[name] = sha(target/name)
        print(f'{name}: {(target/name).stat().st_size/1024**2:.2f} MiB', flush=True)
    dump(target/'uniform.json', uniform)
    files['uniform.json'] = sha(target/'uniform.json')
    dump(target/'MANIFEST.json', dict(cases=[r['source_task_id'] for r in sources],sha256=files))


if __name__ == '__main__':
    main()
