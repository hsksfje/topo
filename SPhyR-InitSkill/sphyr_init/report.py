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


def report(split_dir, manifest, cap):
    cases = []
    for row in manifest:
        case = row['source_task_id']
        folder = split_dir/'cases'/case
        result = read(folder/'result.json') if (folder/'result.json').exists() else dict(status='pending')
        uniform = result.get('uniform', {})
        pair = result['status'] == uniform.get('status') == 'converged'
        gain = 100*(1-result['Cfinal']/uniform['Cfinal']) if pair else None
        saved = uniform['stop_step']-result['stop_step'] if pair else None
        cases.append(dict(case=case, status=result['status'], target_vf=row['volume_fraction'],
                          C0=result.get('C0'), C500=result.get('C500'), final_C=result.get('Cfinal'),
                          stop_step=result.get('stop_step'), uniform_status=uniform.get('status'),
                          uniform_final_C=uniform.get('Cfinal'), uniform_steps=uniform.get('stop_step'),
                          gain_percent=gain, steps_saved=saved,
                          direct_vs_uniform_converged=(100*(1-result['C0']/uniform['Cfinal'])
                              if result.get('C0') is not None and uniform.get('status')=='converged' else None)))
    counts = Counter(row['status'] for row in cases)
    true_pairs = [row for row in cases if row['gain_percent'] is not None]
    title = [
        f'# {split_dir.name} · SPhyR 64×64 初态与 Uniform 收敛对照',
        '',
        f'DeepSeek 4.1 Flash low 生成原生 64×64 密度。初态图为校准体积后的物理密度。每组 OC 上限 {cap:,} 步。'
        'ID300 可复用已验证的同物理工况 Uniform 归档；没有可复用参照时执行同配置 Uniform OC。',
        '',
        f'共 {len(cases)} 题。真收敛 {counts["converged"]}，截尾 {counts["censored"]}，'
        f'物理失败 {counts["physics_failed"]}，答复或 API 失败 {counts["reply_failed"]}，待完成 {counts["pending"]}。',
        '',
        f'有效收敛对 {len(true_pairs)}。更低柔度 {sum(r["gain_percent"]>0 for r in true_pairs)} 题，'
        f'同时更低柔度与更少步数 {sum(r["gain_percent"]>0 and r["steps_saved"]>0 for r in true_pairs)} 题。'
        + (f' 收敛改善率中位数 {median(r["gain_percent"] for r in true_pairs):+.2f}%。' if true_pairs else ''),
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
