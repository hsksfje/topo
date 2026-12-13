"""Restore a returned experiment and recompute winners without regenerating its candidates."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import re

from experiment import measured, missing, shortlist_losing_fe, shortlist_winner
from initskill.methods.report07_complete_v1.common import dump, read, sha
from migration import case_identity
from numerics import PREFIX, PROTOCOL, path


def archive_sha(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def archive_configuration(file):
    with ZipFile(file) as archive:
        roots = [name.removesuffix('RUN.json') for name in archive.namelist()
                 if name.count('/') == 1 and name.endswith('/RUN.json')]
        if len(roots) != 1:
            raise ValueError('Expected exactly one returned run')
        return roots[0], json.loads(archive.read(roots[0]+'RUN.json'))


def restore_return(flow, source, cache=None):
    out = flow.out
    cap = flow.config['cap']
    marker = out/'RETURN_RESUME.json'
    root, config = archive_configuration(source)
    identity = dict(source=str(source), archive_sha256=archive_sha(source),
                    selection_step=flow.config['selection_step'])
    if marker.exists():
        saved = read(marker)
        if saved['identity'] != identity:
            raise ValueError('Resume source changed')
        return
    if config.get('fixture') or any(config.get(k) != flow.config[k] for k in
                                    ('protocol', 'bundle', 'model', 'language', 'seed', 'cap')):
        raise ValueError('Returned run does not match this solver, model, or dataset')

    with ZipFile(source) as archive:
        names = set(archive.namelist())

        def archived(name):
            return json.loads(archive.read(root+name))

        def copy(name):
            target = out/name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix+'.import')
                temporary.write_bytes(archive.read(root+name))
                temporary.replace(target)
            return target

        variants = {}
        for name in sorted(names):
            match = re.fullmatch(re.escape(root)+r'versions/([pr]\d+_[12])/VERSION\.json', name)
            if not match:
                continue
            version = match[1]
            folder = f'versions/{version}'
            info = archived(folder+'/VERSION.json')
            if info['name'] != version or sha(copy(folder+'/Skill.md')) != info['sha256']:
                raise ValueError(f'Changed Skill in return: {version}')
            rendered = flow.version(version, info['rules'])
            if rendered['sha256'] != info['sha256']:
                raise ValueError(f'Skill did not reproduce from returned rules: {version}')
            variants[version] = info['sha256']
            for filename in ('PATCH.json', 'Skill.diff'):
                rel = f'{folder}/{filename}'
                if root+rel in names:
                    copy(rel)
        s0 = archived('versions/s0/VERSION.json')
        if sha(copy('versions/s0/Skill.md')) != s0['sha256']:
            raise ValueError('Changed S0 in return')
        flow.version('s0', s0['rules'])

        frozen = archived('skill/FROZEN.json')
        frozen_name = frozen['version']
        if (variants.get(frozen_name) != frozen['skill_sha256']
                or hashlib.sha256(archive.read(root+f'versions/{frozen_name}/GATE.json')).hexdigest()
                != frozen['gate_sha256'] or not archived(f'versions/{frozen_name}/GATE.json')['passed']):
            raise ValueError('Returned frozen Skill or evaluation changed')

        files_by_path = {}
        for name in names:
            rel = name.removeprefix(root)
            match = re.fullmatch(
                r'((?:valid|train)/cases/problem_\d+/paths/[a-f0-9]{64})/[A-Za-z0-9_.-]+', rel)
            if match:
                files_by_path.setdefault(match[1], []).append(rel)
        counts, changed, jobs, results = {}, {}, {}, []
        existing = 0
        for split, rows in (('valid', flow.valid), ('train', flow.panel)):
            for row in rows:
                case_id = row['source_task_id']
                base = f'{split}/cases/{case_id}'
                target = out/base
                expected = case_identity(row, PROTOCOL.json())
                ref = archived(base+'/references/reference.json')
                if (archived(base+'/references/task_identity.json') != expected
                        or sha(target/'references/fields.npz') != ref['sha256']
                        or read(target/'references/reference.json')['payload'] != ref['payload']):
                    raise ValueError(f'Returned reference fields differ: {split}/{case_id}')

                def old_history(design):
                    return archived(f'{base}/paths/{design}/checkpoint.json')['history']

                for arm in ('uniform', 'llm_fe', 's0', *variants):
                    rel = f'{base}/{arm}/result.json'
                    file = out/rel
                    if root+rel not in names:
                        continue
                    if file.is_file():
                        existing += 1
                        continue
                    previous = archived(rel)
                    if (previous['case'], previous['arm'], previous.get('cap')) != (row['task_key'], arm, cap):
                        raise ValueError(f'Returned result has wrong identity: {rel}')
                    key = f'{split}/{arm}'
                    counts[key] = counts.get(key, 0)+1
                    if arm == 'uniform':
                        dump(file, previous)
                        continue
                    candidates = previous['candidates']
                    old, _ = shortlist_winner(candidates, config.get('selection_step', PREFIX), old_history)
                    if (old['index'] if old else None) != previous['winner']:
                        raise ValueError(f'Could not reproduce original winner: {rel}')
                    winner, valid = shortlist_winner(candidates, identity['selection_step'], old_history)
                    index = winner['index'] if winner else None
                    loss, _ = shortlist_losing_fe(candidates, winner)
                    outcome = dict(previous, winner=index, selection_step=identity['selection_step'],
                                   valid_prefixes=valid)
                    for design in {c['design'] for c in candidates if c.get('prefix', {}).get('status') == 'valid'}:
                        folder = f'{base}/paths/{design}'
                        if archived(folder+'/task_identity.json') != expected:
                            raise ValueError(f'Changed path identity: {folder}')
                        for name in files_by_path[folder]:
                            copy(name)
                    if index == previous['winner']:
                        dump(file, outcome)
                        continue
                    changed[key] = changed.get(key, 0)+1
                    if winner is None:
                        outcome.update(missing(previous['reference_eqfe'], 'No valid 30-step candidate', loss))
                        dump(file, outcome)
                        continue
                    design = winner['design']
                    directory = target/'paths'/design
                    final = directory/f'final_{cap}.json'
                    alternate = cache/'cases'/case_id/'paths'/design if cache and split == 'valid' else None
                    if not final.exists() and alternate and (alternate/final.name).is_file():
                        if (read(alternate/'task_identity.json') == expected
                                and sha(alternate/'design.npz') == sha(directory/'design.npz')):
                            dump(final, read(alternate/final.name))
                    path_key = split, case_id, design
                    if path_key not in jobs and not final.is_file():
                        jobs[path_key] = flow.cpu_pool.submit(path, row, flow.bundled_data, target, design, cap)
                    results.append((file, outcome, loss, path_key, final))

    print(f'Return cache: {sum(counts.values())} archived rows, {existing} already restored; '
          f'{len(jobs)} winner continuations to compute.', flush=True)
    for index, (file, outcome, loss, key, final) in enumerate(results, 1):
        numeric = jobs[key].result() if key in jobs else read(final)
        outcome.update(measured(numeric, outcome['reference_eqfe'], loss))
        dump(file, outcome)
        if index % 25 == 0 or index == len(results):
            print(f'Reselected archived winners: {index}/{len(results)}', flush=True)
    dump(marker, dict(identity=identity, versions=variants, restored=counts, changed=changed))
