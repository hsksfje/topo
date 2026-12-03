"""One Markdown row per case, with both density images and same-case outcomes."""
from collections import Counter
import csv
import os
from statistics import median

from .data import read
from .locking import atomic_replace


def fmt(value, decimal='.5g'):
    return '—' if value is None else format(value,decimal)


def picture(split_dir, case, label):
    path = f'cases/{case}/{label}.png'
    return f'[![{case} {label}]({path})]({path})' if (split_dir/path).is_file() else '—'


def compare(skill_dir, bare_dir):
    configs = [read(folder/'CONFIG.json') for folder in (skill_dir, bare_dir)]
    if not configs[0].pop('skill_sha256', None) or configs[0] != configs[1]:
        raise ValueError('Expected a Skill run and a no-Skill run with the same benchmark settings')
    outcomes = []
    for folder in (skill_dir, bare_dir):
        with (folder/'results.csv').open(encoding='utf-8', newline='') as handle:
            outcomes.append({row['case']: row for row in csv.DictReader(handle)})
    skill, bare = outcomes
    if len(skill) != 300 or skill.keys() != bare.keys() or any(
            row['status'] == 'pending' for outcome in outcomes for row in outcome.values()):
        raise ValueError('Both runs must have outcomes for the same 300 cases')

    def counts(outcome):
        values = outcome.values()
        return dict(converged=sum(row['status'] == 'converged' for row in values),
                    unusable=sum(row['status'] in {'reply_failed', 'physics_failed'} for row in values),
                    double_win_vs_uniform=sum(row['double_win'] == 'True' for row in values),
                    near_equal_acceleration_vs_uniform=sum(
                        row['near_equal_acceleration'] == 'True' for row in values))

    q, p = counts(skill), counts(bare)
    c500 = [100*(1-float(row['C500'])/float(bare[case]['C500']))
            for case, row in skill.items() if row['C500'] and bare[case]['C500']
            and row['status'] in {'converged', 'censored'} and bare[case]['status'] in {'converged', 'censored'}]
    return dict(skill=q, bare=p, delta={key: q[key]-p[key] for key in q},
                paired_C500_cases=len(c500), median_C500_improvement_percent=median(c500) if c500 else None)


def report(split_dir, manifest, cap, grid=64, skilled=False):
    cases = []
    for row in manifest:
        case = row['source_task_id']
        folder = split_dir/'cases'/case
        result = read(folder/'result.json') if (folder/'result.json').exists() else dict(status='pending')
        uniform = result.get('uniform', {})
        pair = result['status'] == uniform.get('status') == 'converged'
        gain = 100*(1-result['Cfinal']/uniform['Cfinal']) if pair else None
        saved = uniform['stop_step']-result['stop_step'] if pair else None
        c500 = result.get('C500')
        uniform_c500 = uniform.get('C500')
        cases.append(dict(case=case, status=result['status'], target_vf=row['volume_fraction'],
                          C0=result.get('C0'), C500=result.get('C500'), final_C=result.get('Cfinal'),
                          stop_step=result.get('stop_step'), uniform_status=uniform.get('status'),
                          uniform_final_C=uniform.get('Cfinal'), uniform_steps=uniform.get('stop_step'),
                          uniform_C500=uniform_c500, gain_percent=gain, steps_saved=saved,
                          C500_gain_percent=100*(1-c500/uniform_c500)
                              if result['status'] in {'converged', 'censored'}
                              and c500 is not None and uniform_c500 else None,
                          double_win=pair and saved > 0 and gain > 0,
                          near_equal_acceleration=pair and saved > 0 and abs(gain) < 1,
                          direct_vs_uniform_converged=(100*(1-result['C0']/uniform['Cfinal'])
                              if result.get('C0') is not None and uniform.get('status')=='converged' else None)))
    counts = Counter(row['status'] for row in cases)
    true_pairs = [row for row in cases if row['gain_percent'] is not None]
    budget_pairs = [row['C500_gain_percent'] for row in cases if row['C500_gain_percent'] is not None]
    layout = ('加 Skill' if skilled else '无 Skill') + f' · {grid}×{grid}'
    mapping = '，双线性映射到 64×64' if grid != 64 else ''
    title = [
        f'# {split_dir.name} · SPhyR {layout} 与 Uniform 收敛对照',
        '',
        f'DeepSeek 4.1 Flash low 生成 {grid}×{grid} 密度{mapping}。初态图为校准体积后的物理密度。每组 OC 上限 {cap:,} 步。'
        'ID300 可复用已验证的同物理工况 Uniform 归档；没有可复用参照时执行同配置 Uniform OC。',
        '',
        f'共 {len(cases)} 题。真收敛 {counts["converged"]}，截尾 {counts["censored"]}，'
        f'物理失败 {counts["physics_failed"]}，答复或 API 失败 {counts["reply_failed"]}，待完成 {counts["pending"]}。',
        '',
        f'有效收敛对 {len(true_pairs)}。更低柔度 {sum(r["gain_percent"]>0 for r in true_pairs)} 题，'
        f'双赢 {sum(r["double_win"] for r in true_pairs)} 题，'
        f'近等柔度加速 {sum(r["near_equal_acceleration"] for r in true_pairs)} 题。'
        + (f' 收敛改善率中位数 {median(r["gain_percent"] for r in true_pairs):+.2f}%。' if true_pairs else ''),
        '',
        (f'C500 有效配对 {len(budget_pairs)} 题，改善率中位数 {median(budget_pairs):+.2f}%。'
         if budget_pairs else '暂无 C500 有效配对。'),
        '',
        '正改善率表示生成组柔度更低。截尾只显示最后有效解，收敛改善率留空。CSV 保留直接生成结构对 Uniform 收敛解的比较。',
        '',
        '| 工况 | 状态 | 初态 | 收敛 / 截尾图 | C0 | C500 | 终态柔度 | 步数 | Uniform 收敛柔度 | Uniform 步数 | 收敛改善率 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in cases:
        case = r['case']
        final_ref = r['uniform_final_C'] if r['uniform_status']=='converged' else None
        n_ref = r['uniform_steps'] if r['uniform_status']=='converged' else None
        gain = fmt(r['gain_percent'], '+.2f')+'%' if r['gain_percent'] is not None else '—'
        status = f'[{r["status"]}](cases/{case}/result.json)' if (split_dir/'cases'/case/'result.json').exists() else r['status']
        title.append(f'| {case} | {status} | {picture(split_dir,case,"initial")} | {picture(split_dir,case,"final")} | '
                     f'{fmt(r["C0"])} | {fmt(r["C500"])} | {fmt(r["final_C"])} | {fmt(r["stop_step"],"d")} | '
                     f'{fmt(final_ref)} | {fmt(n_ref,"d")} | {gain} |')
    dest = split_dir/'REPORT_zh.md'
    tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text('\n'.join(title)+'\n', encoding='utf-8')
    atomic_replace(tmp,dest)
    dest = split_dir/'results.csv'
    tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    atomic_replace(tmp,dest)
    print(split_dir.name, dict(counts), flush=True)
