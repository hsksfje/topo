"""Combine archived fixed-method comparisons and fresh SPhyR trajectories."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import re
from statistics import median

from sphyr_init.data import DATA, dump, identity
from sphyr_init.evolution_rules import case_id, evidence_row, representatives, summary
from sphyr_init.evolution_run import patch_rules, rules_from

CORPUS = DATA/'fixed20_evidence.jsonl.gz'
HEADER = """
Historical fixed configurations are passive offline evidence with a 500-step budget.
Fresh SPhyR OC also has a 500-step budget. Treat historical solver protocol as separate.
The historical curve contains checkpoints [0, 10, 30, 50, 100, 200, 500]; after convergence it holds the final value.
Historical x0_16x16 is pooled physical density, top row first, digits 0–9, with 9 meaning about full material.
Unrecorded x0 is null. Later densities are not used as initial-density evidence.
Infer transferable spatial actions from same-case contrasts and repeat observations across physical groups.
Rule text must express spatial conditions and density actions using only the current test case.
Do not name, select, execute or reproduce specific fixed initializers, copy historical matrices,
or require offline method scores/extra FE at inference. Preserving layout clues is the goal.
"""


class FixedEvidence:
    def __init__(self, rows, path=CORPUS):
        self.path = path
        self.sha256 = sha256(path.read_bytes()).hexdigest()
        expected = {case_id(row): identity(row) for row in rows}
        with gzip.open(path, 'rt',encoding='utf-8') as stream:
            self.meta = json.loads(next(stream))
            if (self.meta['schema'] != 'fixed20-evidence-v1' or self.meta['cap'] != 500
                or self.meta['checkpoints'] != [0,10,30,50,100,200,500]
                or self.meta['fields'] != ['status','steps','Cfinal','curve','x0_16x16']
                or len(self.meta['methods']) != 20 or 'U' not in self.meta['methods']):
                raise ValueError('Unexpected fixed20 evidence format')
            self.tasks = {}
            for line in stream:
                row = json.loads(line)
                key = row['case']
                if (key in self.tasks or expected.get(key) != row['physical_sha256']
                    or row['methods'].keys() != self.meta['methods'].keys()):
                    raise ValueError(f'Invalid fixed20 identity or membership: {key}')
                self.tasks[key] = row['methods']
        if self.tasks.keys() != expected.keys() or len(self.tasks)!=self.meta['task_count']:
            raise ValueError('Fixed20 evidence must cover exactly the original Train-Evidence partition')
        tags = '|'.join(re.escape(m) for m in self.meta['methods'] if m != 'U')
        self.identifiers = re.compile(rf'(?<![\w])(?:{tags})(?![\w])',re.IGNORECASE)

    def outcome(self, row, ref):
        status, steps, final, curve, layout = row
        gain500 = 100*(ref[3][-1]-curve[-1])/ref[3][-1]
        paired = status==ref[0]=='converged'
        gain = 100*(ref[2]-final)/ref[2] if paired else None
        saved = ref[1]-steps if paired else None
        return dict(status=status, steps=steps, Cfinal=final, curve=curve, x0_16x16=layout,
                    I500=gain500, I_final=gain, saved=saved,
                    win=paired and saved>0 and gain>0, similar=paired and saved>0 and abs(gain)<1)

    def aggregate(self, keys):
        result = {}
        for method in self.meta['methods']:
            all_rows = [self.outcome(self.tasks[k][method], self.tasks[k]['U']) for k in keys]
            result[method] = dict(n=len(keys), converged=sum(r['status']=='converged' for r in all_rows),
                                  x0=sum(r['x0_16x16'] is not None for r in all_rows),
                                  wins=sum(r['win'] for r in all_rows), similar=sum(r['similar'] for r in all_rows),
                                  median_I500=round(median(r['I500'] for r in all_rows), 3))
        return result

    def contrasts(self, key):
        task = self.tasks[key]
        ref = task['U']
        variants = {m:self.outcome(row,ref) for m,row in task.items() if m!='U' and row[-1] is not None}
        chosen = {}
        for subset, score in [
            ({m:r for m,r in variants.items() if r['win']}, lambda r:-r['saved']),
            ({m:r for m,r in variants.items() if r['similar']}, lambda r:-r['saved']),
            (variants,lambda r:-r['I500']),
            (variants,lambda r:r['I500']),
        ]:
            available = [m for m in subset if m not in chosen]
            if available:
                method = min(available, key=lambda m:(score(subset[m]),m))
                chosen[method] = subset[method]
        return {'U': self.outcome(ref,ref), **chosen}

    def checked(self, rules):
        for rule in rules:
            if any(self.identifiers.search(rule[field]) for field in ('id','when','layout','avoid')):
                raise ValueError('Keep fixed method IDs in the offline evidence only')
        return rules


def initial(runner, rows, meta, base, fixed):
    by_category = defaultdict(list)
    for row in rows:
        by_category[meta[case_id(row)]['category']].append(row)
    categories = sorted(by_category)
    merged, cited = [], set()
    root = runner.output/'distillation'
    for cat, group in sorted(by_category.items()):
        picked = representatives(group, meta, base['B'], base['U'], 10)
        keys = {case_id(row) for row in picked}
        if len({meta[k]['physical_group'] for k in keys})<2:
            continue
        serialized = []
        for row in picked:
            item = evidence_row(row,meta,base,{m:runner.folder(row,m) for m in base})
            item['fixed500'] = fixed.contrasts(case_id(row))
            serialized.append(item)
        group_ids = [case_id(row) for row in group]
        payload = dict(category=cat, fixed_method_counts=fixed.aggregate(group_ids),
                       bare_counts=summary({k:base['B'][k] for k in group_ids},base['U']), cases=serialized)
        folder = root/cat.replace('/','_')
        dump(folder/'evidence.json',payload)
        findings = runner.teacher(
            folder/'analysis',HEADER+'\nReturn {"rules": [...]} or {"rules": []}. Compare a spatial advantage '
            'with a weaker layout and consider whether B already expresses it. Stay in the supplied category.',
            payload,lambda v:fixed.checked(rules_from(v,[cat],meta,keys)))
        merged.extend(findings)
        cited |= keys
    if not merged:
        return []
    return runner.teacher(root/'merge',HEADER+'\nMerge, narrow and order the group rules. '
                          'Return {"rules": [...]} with unique IDs. Preserve support and counterexamples.',
                          dict(categories=categories, group_rules=merged),
                          lambda v:fixed.checked(rules_from(v,categories,meta,cited)))


def revise(runner, folder, rows, meta, current, library, evaluation, fixed):
    groups = defaultdict(list)
    for row in rows:
        groups[meta[case_id(row)]['category']].append(row)
    serialized, outcomes, keys = [], {}, set()
    for cat, group in sorted(groups.items()):
        group_keys = {case_id(row) for row in group}
        outcomes[cat] = {m:summary({k:values[k] for k in sorted(group_keys & values.keys())},evaluation['U'])
                         for m,values in evaluation.items() if group_keys & values.keys()}
        for row in representatives(group,meta,evaluation[current],evaluation['U'],5):
            key = case_id(row)
            keys.add(key)
            item = evidence_row(row,meta,evaluation,{m:runner.folder(row,m) for m in evaluation})
            item['fixed500'] = fixed.contrasts(key)
            serialized.append(item)
    categories = sorted({m['category'] for m in meta.values()})
    historical = {k for rule in library for field in ('supports','counterexamples') for k in rule[field]}
    payload = dict(current=current,rules=library,categories=categories,outcomes=outcomes,new_cases=serialized)
    dump(folder/'evidence.json',payload)

    def validate(value):
        updated = patch_rules(value,library,categories,meta,historical | keys,keys)
        return dict(rules=fixed.checked(updated), patches=value['patches'])

    return runner.teacher(folder/'teacher',HEADER+'\nUse fresh current Skill versus B/U execution as the '
                          'basis for changes. The archive supplies context. Distinguish rule not rendered in the '
                          'new layout from a rendered rule that fails downstream in OC. Return {"patches": [...]} '
                          'or {"patches": []} if new evidence is insufficient. Each patch uses op (add, replace, remove), id, '
                          'new_evidence (case IDs) and for add/replace the entire rule object.',
                          payload,validate)
