"""Export paired ID300 results from a completed or partial sweep."""
import csv
import json
from math import floor
from statistics import mean, median
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from locking import atomic_replace
from storage import dump
from sweep_kernel import BUDGET, COARSE_WEIGHT

BASELINE = 'S063'


def archived_record(case,arm):
    x=case['baseline'][arm]
    seq=x['compliance_history']
    setup=x['setup_fine_FE']+COARSE_WEIGHT*x['setup_coarse_FE']
    limit=floor(BUDGET-setup+1e-9)-1
    goal=1.01*case['baseline']['U']['C500']
    hit=next((i+1 for i,c in enumerate(seq) if c<=goal),None)
    return dict(status=x['status'],stop_step=x['step'],C500=x['C500'],C_FE501=x['C500'],
                C_total_eqFE501=seq[min(limit,len(seq)-1)] if limit>=0 else None,
                FE=x['FE'],total_eqFE=x['FE']+setup,setup_eqFE=setup,
                goal_FE=hit,archived_end_to_end_seconds=x['archived_end_to_end_seconds'],
                archived_policy_seconds=x['policy_seconds'],actual_method=x['method'],
                source_sha256=x['source_x_sha256'],model_switch_FE=0)


def gain(challenger,baseline,metric):
    a,b=challenger.get(metric),baseline.get(metric)
    return (100*(1-a/b)) if a is not None and b else None


def paired_row(case,profile,u,s,ub,sb):
    result=dict(case=case['case_id'],group=case['group_id'],profile=profile,
                skill_method=case['baseline']['S']['method'],VF=case['VF'])
    for name,value in (('U',u),('Skill',s)):
        for key in ('status','stop_step','C500','C_FE501','C_total_eqFE501','FE','total_eqFE',
                    'solver_seconds','goal_seconds','goal_FE','model_switch_FE','solver_reused'):
            result[name+'_'+key]=value.get(key)
        result[name+'_launch_volume_repair']=value.get('launch_repair',{}).get('max_abs_delta')
        result[name+'_switch_volume_repair']=value.get('switch_repair',{}).get('max_abs_delta')
    for label,metric in (('C500','C500'),('FE501','C_FE501'),('totalFE501','C_total_eqFE501')):
        a=gain(s,u,metric)
        b=gain(sb,ub,metric)
        result['init_gain_'+label]=a
        result['fixed_init_gain_'+label]=b
        result['interaction_'+label]=a-b if a is not None and b is not None else None
        result['U_tuning_gain_'+label]=gain(u,ub,metric)
        result['Skill_tuning_gain_'+label]=gain(s,sb,metric)
    jointly=u['status']==s['status']=='converged'
    result['both_converged']=jointly
    result['steps_saved']=u['stop_step']-s['stop_step'] if jointly else None
    result['double_win']=bool(jointly and result['steps_saved']>0 and result['init_gain_C500']>0)
    result['strong_double_win']=bool(jointly and result['steps_saved']>0 and result['init_gain_C500']>1)
    return result


def values(rows,key):
    return [r[key] for r in rows if r[key] is not None]


def summarize(profiles,cohort):
    rows=cohort
    summary=dict(profiles)
    summary['settled_pair_count']=len(rows)
    for name in ('U','Skill'):
        statuses=[r[name+'_status'] for r in rows]
        summary[name+'_converged']=statuses.count('converged')
        summary[name+'_censored']=statuses.count('censored')
        summary[name+'_failed']=statuses.count('failed')
        for key in ('FE','total_eqFE','solver_seconds','goal_seconds','goal_FE'):
            v=values(rows,name+'_'+key)
            summary[name+'_mean_'+key]=mean(v) if v else None
        summary[name+'_goal_reached']=len(values(rows,name+'_goal_FE'))
    for label in ('C500','FE501','totalFE501'):
        g=values(rows,'init_gain_'+label)
        interaction=values(rows,'interaction_'+label)
        summary[f'paired_{label}']=len(g)
        summary[f'init_mean_{label}']=mean(g) if g else None
        summary[f'init_median_{label}']=median(g) if g else None
        summary[f'init_wins_gt1_{label}']=sum(x>1 for x in g)
        summary[f'init_losses_gt1_{label}']=sum(x<-1 for x in g)
        summary[f'init_loss_rate_gt1_{label}']=sum(x<-1 for x in g)/len(g) if g else None
        summary[f'interaction_pairs_{label}']=len(interaction)
        summary[f'interaction_mean_{label}']=mean(interaction) if interaction else None
        for name in ('U','Skill'):
            a=values(rows,name+'_tuning_gain_'+label)
            summary[f'{name}_tuning_mean_{label}']=mean(a) if a else None
    primary=np.asarray(values(rows,'interaction_FE501'))
    if len(primary)>1:
        rng=np.random.default_rng(20261204)
        boots=primary[rng.integers(len(primary),size=(1500,len(primary)))].mean(axis=1)
        lower,upper=np.quantile(boots,[.025,.975])
        summary.update(interaction_FE501_ci95_low=float(lower),interaction_FE501_ci95_high=float(upper))
    else:
        summary.update(interaction_FE501_ci95_low=None,interaction_FE501_ci95_high=None)
    summary['both_converged']=len(values(rows,'steps_saved'))
    summary['double_wins']=sum(r['double_win'] for r in rows)
    summary['strong_double_wins']=sum(r['strong_double_win'] for r in rows)
    return summary


def write_csv(path,records):
    with NamedTemporaryFile('w',newline='',encoding='utf-8-sig',dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        if records:
            notes=csv.DictWriter(f,fieldnames=list(records[0]))
            notes.writeheader()
            notes.writerows(records)
    atomic_replace(temp,path)


def publish(out,db,cases,profiles,cap):
    sql={p['id']:{} for p in profiles}
    for profile,index,arm,result in db.execute('SELECT profile,idx,arm,result FROM outcomes'):
        sql[profile].setdefault(index,{})[arm]=json.loads(result)
    if cap!=500:
        dump(out/'SMOKE_SUMMARY.json',dict(validation_only=True,cap=cap,profiles={
            name:dict(trajectories=sum(len(v) for v in group.values()),
                      failed=sum(a['status']=='failed' for arms in group.values() for a in arms.values()))
            for name,group in sql.items() if group}))
        return
    archived=[(archived_record(c,'U'),archived_record(c,'S')) for c in cases]
    details,summary,by_method=[],[],[]
    for profile in profiles:
        name=profile['id']
        rows=[]
        if name==BASELINE:
            iterator=((i,{'U':u,'S':s}) for i,(u,s) in enumerate(archived))
        else:
            iterator=sql[name].items()
        for i,arms in iterator:
            if 'U' not in arms or 'S' not in arms:
                continue
            rows.append(paired_row(cases[i],name,arms['U'],arms['S'],*archived[i]))
        group=dict(profile=name,launch_penal=profile['penal'],launch_rmin=profile['rmin'],
                   launch_move=profile['move'],scope=profile['scope'],legacy_profile=profile['legacy_profile'])
        summary.append(summarize(group,rows))
        details.extend(rows)
        for method in sorted({r['skill_method'] for r in rows}):
            by_method.append(summarize(dict(**group,skill_method=method),
                                       [r for r in rows if r['skill_method']==method]))
    write_csv(out/'profiles_summary.csv',summary)
    write_csv(out/'paired_id300.csv',details)
    write_csv(out/'profiles_by_selected_method.csv',by_method)
