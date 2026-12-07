"""Nominate three of the original fixed20 methods using the frozen selection Skill."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import partial
import math
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from threading import Semaphore

from run_id300 import ROOT, unpack, workers_available

import numpy as np

from initskill.methods.report07_complete_v1.actions import FIXED, fixed
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, npz, read, sha
from initskill.methods.report07_complete_v1.data import online_features, physical
from initskill.methods.report07_complete_v1.engine import context
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from numerics import CAP, COARSE_WEIGHT, NUMERICAL_ERRORS, PREFIX, PROTOCOL, path
from provider import Ark

BASELINES = ('Uniform', 'COARSE80', 'Skill 直选', '旧固定三选一')
COARSE = ('COARSE30_MPC', 'COARSE80_MPC')
FEATURES = ('elements_xy', 'volume_fraction', 'load_xy', 'forces', 'support_xy', 'support_axes')
PROMPT = (
    '从给定的固定拓扑初始化方法中按优先级提名恰好三种不同方法。'
    '结合当前工况的载荷、支承、网格、体积分数和已匹配的选法Skill。'
    '用规则时只在规则声明的方法对内应用优先级。三种方法将独立运行30步，按有效柔度最小者续算。'
    '不要生成密度或修改方法参数；不能使用其他ID。只返回一个JSON对象，如'
    '{"candidates":["COARSE80_MPC","COARSE30_MPC","PG1"]}。'
)


def locked_inputs(file, rows, manifest):
    data = read(file)
    if data['manifest_sha256'] != manifest['source_manifest_sha256']:
        raise ValueError('The fixed20 inputs use a different ID300 manifest')
    if tuple(c['id'] for c in data['cards']) != FIXED[:20]:
        raise ValueError('The original fixed20 candidate menu changed')
    if [r['id'] for r in data['rules']] != ['Rc5046cbc', 'R4c7c52f6', 'R93f49d0e']:
        raise ValueError('The original frozen v2 Skill changed')
    if set(data['baselines']) != set(BASELINES):
        raise ValueError('Missing historical paired controls')
    for control in data['baselines'].values():
        if set(control) != {r['task_key'] for r in rows}:
            raise ValueError('Expected every ID300 case in each paired baseline')
    return data


def coarse_compatible(q):
    nx, ny = (n//2 for n in q['elements_xy'])
    slots = []
    for (u,v), axes in zip(q['support_xy'],q['support_axes']):
        x,y = u*nx,v*ny
        ix,iy = min(int(x),nx-1),min(int(y),ny-1)
        a,b = x-ix,y-iy
        for axis, fixed_axis in enumerate(axes):
            if fixed_axis:
                slots.append({(ix+dx,iy+dy,axis): w for dx,dy,w in
                              ((0,0,(1-a)*(1-b)),(1,0,a*(1-b)),(0,1,(1-a)*b),(1,1,a*b))
                              if w>1e-15})
    nodes=sorted({node for row in slots for node in row})
    if not slots or len(nodes)<len(slots):
        return False
    return np.linalg.matrix_rank([[row.get(n,0.) for n in nodes] for row in slots]) == len(slots)


def nomination_input(row, data, cards, rules):
    query = physical(row, dataset_root=data)
    features = online_features(query)
    allowed = cards if coarse_compatible(query) else [c for c in cards if c['id'] not in COARSE]
    ids = {c['id'] for c in allowed}

    def condition(cond):
        value = features[cond['feature']]
        return value <= cond['value'] if cond['op']=='<=' else value >= cond['value']

    matched = [r for r in rules if r['method'] in ids and r['against'] in ids
               and all(condition(c) for c in r['conditions'])
               and not any(condition(c) for c in r['exceptions'])]
    skill = '\n'.join(
        f"{r['id']} {r['conditions'][0]['feature']} {r['conditions'][0]['op']} "
        f"{r['conditions'][0]['value']:.8g} 时，比较 {r['method']} 与 {r['against']} 可优先考虑 {r['method']}。"
        for r in matched)
    return dict(current_case={k:query[k] for k in FEATURES}, features=features,
                method_cards=allowed, skill=skill)


def eq_cost(ledger):
    return ledger['total_FE'] - (1-COARSE_WEIGHT)*ledger['FE_by_kind'].get('coarse_initialization',0)


def trial(row, data, case, method):
    folder = case/'candidates'/method
    meta = folder/'initialization.json'
    if meta.is_file():
        initial = read(meta)
    else:
        model, query, ledger, _ = context(row, folder/'initializer', PROTOCOL, dataset_root=data)
        model.cost_kind = 'baseline_initial'
        initial = {}
        try:
            x = model.initial() if method=='U' else fixed(model, query, method)[0]
            key = digest(x.tolist())
            npz(folder/'paths'/key/'design.npz', x=x)
            initial['design'] = key
        except NUMERICAL_ERRORS as exc:
            initial['error'] = str(exc)
        initial.update(ledger.summary())
        dump(meta,initial)
    score = path(row,data,folder,initial['design'],PREFIX) if 'design' in initial else {}
    return dict(method=method, initialization=initial, prefix=score,
                cost=eq_cost(initial)+(eq_cost(score) if score else 0.))


def evaluate_case(row, data, out, cap, pool, api, slots, cards, rules):
    case = out/'cases'/row['source_task_id']
    target = case/'result.json'
    if target.is_file():
        return
    payload = nomination_input(row, data, cards, rules)
    allowed = [card['id'] for card in payload['method_cards']]

    def check(item):
        if not isinstance(item,str) or item not in allowed:
            raise ValueError('Expected an eligible fixed method ID')
        return item

    if api is None:
        proposed = [m for m in ('COARSE80_MPC','PG1','STRESS_TRAJ_B025','U') if m in allowed][:3]
        result = dict(status='fixture',recipes=proposed,attempts=0,input_tokens=0,output_tokens=0)
        dump(case/'smoke_request.json', payload)
    else:
        with slots:
            result = api.request_candidates(case,'screen30',payload,3,PROMPT,check,
                                            budget=1800,strict_distinct=True,retry_budget=4500)
    candidates = result['recipes'] if result['status'] in ('ok','fixture') else []
    futures = [pool.submit(trial,row,data,case,m) for m in candidates]
    prefixes = [f.result() for f in futures]
    usable = [p for p in prefixes if p['prefix'].get('status')=='valid']
    best = min(usable,key=lambda p:p['prefix']['C30']) if usable else None
    losing = sum(p['cost'] for p in prefixes if p is not best)
    final, winning, budget_values = {}, 0., []
    if best:
        work = case/'candidates'/best['method']
        final = pool.submit(path,row,data,work,best['initialization']['design'],cap).result()
        initialization = eq_cost(best['initialization'])
        winning = initialization+eq_cost(final)
        budget_values = [h['compliance'] for h in final['history'] if h['fe']+losing+initialization<=501]
    total = winning+losing
    status = final.get('status','no_usable_candidate')
    report = dict(case=row['task_key'], status=status, nominations=candidates, prefixes=prefixes,
                  winner=best['method'] if best else None, C_cap=final.get('C500'),
                  C_at_501=budget_values[-1] if budget_values and status!='failed' else None,
                  stop_step=final.get('stop_step'), budget_converged=status=='converged' and total<=501,
                  total_eqfe=total, losing_eqfe=losing, model_cost=result)
    dump(target, report)


def make_report(out, rows, baselines, cap):
    records={}
    for row in rows:
        p=out/'cases'/row['source_task_id']/'result.json'
        if p.is_file():
            records[row['task_key']]=read(p)
    states=Counter(r['status'] for r in records.values())
    costs=[r['total_eqfe'] for r in records.values()]
    comparisons={}
    average_cost=f'{mean(costs):.2f}' if costs else '—'
    covered=sum(r['C_at_501'] is not None for r in records.values())
    def rate(count):
        return f'{count} ({100*count/len(rows):.1f}%)'

    lines=['# 固定20 Skill 三选一 · ID300', '',
           f'已结算 {len(records)} / {len(rows)} 题。真收敛 {rate(states["converged"])}，'
           f'501 等效 FE 内真收敛 {rate(sum(r["budget_converged"] for r in records.values()))}。'
           f'平均总等效 FE {average_cost}，501 等效 FE 柔度覆盖 {covered} 题。', '',
           '| 同题对照 | C500 有效数 | 平均 I500 | 同真收敛 | 更快 | 双赢 | 更快且改善 >1% | 更快且差异 <1% | 同真收敛平均柔度改善 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, baseline in baselines.items():
        gains=[]
        converged_gains=[]
        count=Counter()
        for k,v in records.items():
            u=baseline[k]
            if not v['C_cap'] or not u['C_cap']:
                continue
            gain=100*(1-v['C_cap']/u['C_cap'])
            gains.append(gain)
            if v['status']==u['status']=='converged':
                count['shared']+=1
                converged_gains.append(gain)
                if v['stop_step'] < u['stop_step']:
                    count['faster']+=1
                    count['win']+=gain>0
                    count['strong']+=gain>1
                    count['near']+=abs(gain)<1
        average=mean(gains) if gains else None
        converged_average=mean(converged_gains) if converged_gains else None
        comparisons[name]=dict(pairs=len(gains), mean_I500=average,
                               mean_converged_gain=converged_average, **count)
        quality=f'{average:+.3f}%' if average is not None else '—'
        converged_quality=f'{converged_average:+.3f}%' if converged_average is not None else '—'
        cells=[name, str(len(gains)), quality]
        cells.extend(rate(count[k]) for k in ('shared','faster','win','strong','near'))
        lines.append('| '+' | '.join([*cells, converged_quality])+' |')
    dump(out/'SUMMARY.json',dict(complete=len(records),expected=len(rows),cap=cap,states=states,
         budget_converged=sum(r['budget_converged'] for r in records.values()),
         C_at_501_coverage=covered, mean_total_eqfe=mean(costs) if costs else None, comparisons=comparisons))
    keys=('case','status','winner','stop_step','C_cap','C_at_501','budget_converged','total_eqfe','losing_eqfe')
    tmp=out/'results.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records.values())
    atomic_replace(tmp,out/'results.csv')
    tmp=out/'COMPARISON.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_replace(tmp,out/'COMPARISON.md')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('verify','smoke','run'))
    cli.add_argument('--inputs',type=Path,default=ROOT/'data/fixed20_skill_screen_inputs.json')
    cli.add_argument('--env-file',type=Path,default=ROOT/'.env.zj')
    cli.add_argument('--output',type=Path)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=workers_available())
    cli.add_argument('--api-workers',type=int,default=4)
    cli.add_argument('--api-interval',type=float,default=8.)
    args=cli.parse_args()
    if (args.workers<1 or (os.name=='nt' and args.workers>61) or args.api_workers<1
            or not math.isfinite(args.api_interval) or args.api_interval<0
            or (args.limit is not None and not 1<=args.limit<=300)):
        cli.error('Invalid limit, worker count or API interval')
    smoke=args.command=='smoke'
    out=(args.output or ROOT/('smoke_fixed20_skill' if smoke else 'results_fixed20_skill')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    data=out/'dataset'
    with (out/'RUN.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        rows, manifest=unpack(data)
        bundle=locked_inputs(args.inputs,rows,manifest)
        print(f'Verified {len(rows)} ID300 cases and original fixed20 Skill',flush=True)
        if args.command=='verify':
            return
        cap=35 if smoke else CAP
        identity=dict(cap=cap,prefix=PREFIX,model='fixture' if smoke else MODEL, effort='low',
                      data=manifest,inputs=sha(args.inputs),
                      code={f:sha(ROOT/f) for f in
                            ('run_fixed20_skill_screen30.py','run_id300.py','numerics.py','provider.py')})
        config=out/'CONFIG.json'
        if config.is_file() and read(config)!=identity:
            cli.error('Output identity changed. Use another output directory.')
        dump(config,identity)
        selected=rows[:args.limit or (3 if smoke else len(rows))]
        api=None if smoke else Ark(args.env_file,args.api_interval)
        baselines={} if smoke else bundle['baselines']
        try:
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                run=partial(evaluate_case,data=data,out=out,cap=cap,pool=pool,api=api,
                            slots=Semaphore(args.api_workers),cards=bundle['cards'],rules=bundle['rules'])
                with ThreadPoolExecutor(max_workers=max(args.workers,2*args.api_workers)) as coordinator:
                    pending=[coordinator.submit(run,row) for row in selected]
                    for i,f in enumerate(as_completed(pending),1):
                        f.result()
                        print(f'{i}/{len(selected)} recorded',flush=True)
                        if i%10==0:
                            make_report(out,selected,baselines,cap)
            make_report(out,selected,baselines,cap)
        finally:
            if api is not None:
                api.close()


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
