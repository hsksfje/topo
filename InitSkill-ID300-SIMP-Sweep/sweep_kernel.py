"""Fixed ID300 starts and a 50-update SIMP launch followed by the common solver."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import signal
import time
import zlib

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from physics import SolverConfig
from solver import SIMP
from storage import save_npz

COMMON = SolverConfig()
C, VOL, RES, DX, DC, FE, SECONDS = range(7)
TOLERANCE = 1e-8
FILTER_GRID = None
CASES = []
STARTS = {}
ROOT = None
BUDGET = 501
COARSE_WEIGHT = .13555687293003843


def worker_init(bundle, output):
    # Only the parent handles Ctrl+C. Workers finish their current FE and checkpoint.
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    global CASES, STARTS, ROOT
    with gzip.open(bundle/'cases.json.gz','rt',encoding='utf-8') as f:
        CASES=json.load(f)
    with np.load(bundle/'starts.npz',allow_pickle=False) as fields:
        STARTS={a:fields[a] for a in ('U','S')}
    ROOT=output


def digest_x(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@lru_cache(maxsize=6)
def filter_grid(radius):
    tree = cKDTree(FILTER_GRID)
    pairs = tree.sparse_distance_matrix(tree,radius,output_type='coo_matrix')
    n=len(FILTER_GRID)
    H=sparse.coo_matrix((np.maximum(0.,radius-pairs.data),(pairs.row,pairs.col)),shape=(n,n)).tocsr()
    Hs=np.asarray(H.sum(axis=1)).ravel()
    return H,Hs,np.asarray(H.T @ (np.ones(n)/Hs)).ravel()


def shared_filter(centers,radius):
    global FILTER_GRID
    if FILTER_GRID is None:
        FILTER_GRID=centers
    return filter_grid(radius)


@lru_cache(maxsize=2)
def model_at(index,radius):
    return SIMP(ROOT/'inputs'/CASES[index]['case_id'],replace(COMMON,rmin=radius),
                filter_factory=shared_filter)


def model_for(index,profile,common):
    config=COMMON if common else replace(COMMON,penal=profile['penal'],rmin=profile['rmin'],move=profile['move'])
    model=model_at(index,config.rmin)
    model.config=config
    return model


def repair_volume(model,x):
    """Recreate the existing cross20 additive shift and clipping."""
    old=float(model.physical(x).mean())
    if abs(old-model.target)<=TOLERANCE:
        return x,dict(applied=False,old_volume=old,new_volume=old,max_abs_delta=0.)
    lo,hi=-1.,1.
    for _ in range(100):
        shift=(lo+hi)/2
        y=np.clip(x+shift,model.config.xmin,1.)
        volume=float(model.physical(y).mean())
        if abs(volume-model.target)<=1e-11:
            return y,dict(applied=True,old_volume=old,new_volume=volume,shift=shift,
                          max_abs_delta=float(np.max(abs(y-x))))
        if volume>model.target:
            hi=shift
        else:
            lo=shift
    raise RuntimeError('Physical volume repair did not converge')


def certifies(history,step,common_from,target):
    if step<60 or step-common_from<10:
        return False
    tail=history[step-9:step+1]
    costs=history[step-10:step+1,C]
    return (tail[:,DX].max()<=.01 and tail[:,DC].max()<=1e-4
            and (costs.max()-costs.min())/abs(costs[-1])<=5e-4
            and np.max(np.abs(tail[:,VOL]-target))<=TOLERANCE
            and tail[:,RES].max()<COMMON.residual_tolerance)


def budget_cost(history,step,common_from,budget,cold=0):
    if step<common_from:
        return None
    eligible=history[common_from:step+1]
    ok=eligible[eligible[:,FE]<=budget-cold+1e-9,C]
    return float(ok[-1]) if len(ok) else None


def solve(index,arm,profile,cap,interval,expected_c50=None):
    case=CASES[index]
    frozen_x=STARTS[arm][index]
    identity=case['baseline'][arm]['source_x_sha256']
    if digest_x(frozen_x)!=identity:
        raise ValueError('Frozen design density SHA-256 mismatch')
    started=time.perf_counter()
    elapsed=0.
    launch=profile['launch_updates']
    hold=profile.get('hold', False)
    first_common_metric=0 if hold or (profile['penal'],profile['rmin'])==(COMMON.penal,COMMON.rmin) else launch
    common=(launch==0 and not hold)
    model=model_for(index,profile,common)
    point=ROOT/'checkpoints'/profile['id']/f"{case['case_id']}_{arm}.npz"
    history=np.empty((cap+1,7),dtype=np.float64)
    fe=0
    step=-1
    meta=dict(source_sha256=identity,model_switch_FE=0)
    error=None
    setup=case['baseline'][arm]
    cold=setup['setup_fine_FE']+COARSE_WEIGHT*setup['setup_coarse_FE']
    budget_step=int(np.floor(BUDGET-cold+1e-9))-1
    budget_x=None

    def clock():
        return elapsed+time.perf_counter()-started

    def evaluate(design,oldx=None,oldc=None):
        nonlocal fe
        fe+=1
        ev=model.evaluate(design)
        if (not np.isfinite(ev['compliance']) or ev['compliance']<=0
                or abs(ev['volume']-model.target)>TOLERANCE
                or not 0<=ev['residual']<COMMON.residual_tolerance):
            raise ValueError('Infeasible volume or FE solution')
        entry=(ev['compliance'],ev['volume'],ev['residual'],
               np.max(np.abs(design-oldx)) if oldx is not None else 0.,
               abs(ev['compliance']-oldc)/max(abs(oldc),1e-30) if oldc is not None else 0.,fe,clock())
        return ev['gradient'],entry

    def save():
        state=dict(x=x,gradient=g,history=history[:step+1],step=step,fe=fe,common=common,
                   elapsed=clock(),meta=json.dumps(meta))
        if budget_x is not None:
            state['budget_x']=budget_x
        save_npz(point,**state)

    try:
        if point.is_file():
            with np.load(point,allow_pickle=False) as saved:
                x,g=saved['x'],saved['gradient']
                step,fe,elapsed=int(saved['step']),int(saved['fe']),float(saved['elapsed'])
                common=bool(saved['common'])
                meta=json.loads(str(saved['meta']))
                history[:step+1]=saved['history']
                if 'budget_x' in saved:
                    budget_x=saved['budget_x']
            if meta['source_sha256']!=identity:
                raise ValueError('Checkpoint source identity differs')
            model=model_for(index,profile,common)
        else:
            x,meta['launch_repair']=repair_volume(model,frozen_x)
            meta['launch_sha256']=digest_x(x)
            g,history[0]=evaluate(x)
            step=0
        while True:
            if hold and step==launch and 'C50_launch' not in meta:
                actual=float(history[step,C])
                difference=abs(actual/expected_c50-1)
                if difference>1e-7:
                    raise ArithmeticError(f'Archived C50 mismatch for {profile["id"]}/{case["case_id"]}/{arm}: {actual} vs {expected_c50}')
                meta.update(C50_launch=actual,C50_reference=expected_c50,
                            C50_relative_error=difference,step50_source='replayed_verified')
                save()
            if step==launch and not common and not hold:
                meta['C50_launch']=float(history[step,C])
                model=model_for(index,profile,True)
                x,meta['switch_repair']=repair_volume(model,x)
                changed=profile['penal']!=COMMON.penal or profile['rmin']!=COMMON.rmin or meta['switch_repair']['applied']
                if changed:
                    g,history[step]=evaluate(x)
                    meta['model_switch_FE']=1
                history[step,DX:DC+1]=0.
                meta['C50_common']=float(history[step,C])
                common=True
                save()
            if hold and step==budget_step:
                budget_x=x.copy()
            if (common or hold) and certifies(history,step,0 if hold else launch,model.target):
                status='converged'
                break
            if step>=cap:
                status='censored'
                break
            if step%10==0 and (ROOT/'PAUSE_REQUESTED').is_file():
                save()
                return None,None
            old_x,old_C=x,float(history[step,C])
            x=model.update(old_x,{'gradient':g})
            g,history[step+1]=evaluate(x,old_x,old_C)
            step+=1
            if step%interval==0 and step!=launch:
                save()
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
        error=str(exc)
        status='failed'
    final=float(history[step,C]) if step>=0 and not error else None
    goal=1.01*case['baseline']['U']['C500']
    comparable=(common or first_common_metric==0) and not error
    eligible=history[first_common_metric:step+1] if comparable else np.empty((0,7))
    hit=eligible[eligible[:,C]<=goal] if not hold else np.empty((0,7))
    result=dict(status=status,stop_step=step,error=error,C500=final,C0=float(history[0,C]) if step>=0 else None,
                common_metrics_from=first_common_metric,
                C_FE501=budget_cost(history,step,first_common_metric,BUDGET) if comparable else None,
                C_total_eqFE501=budget_cost(history,step,first_common_metric,BUDGET,cold) if comparable else None,
                goal_seconds=float(hit[0,SECONDS]) if len(hit) else None,
                goal_FE=int(hit[0,FE]) if len(hit) else None,
                FE=fe,solver_seconds=clock(),setup_eqFE=cold,total_eqFE=fe+cold,
                archived_policy_seconds=setup['policy_seconds'],actual_method=setup['method'],**meta)
    if hold:
        result.update(hold=True,launch_replay_FE=min(fe,51),comparison_FE=0,
                      C500_common_eval=None,C_total_eqFE501_common_eval=None)
        if not error:
            common_model=model_for(index,profile,True)

            def rescore(design):
                repaired, correction=repair_volume(common_model,design)
                result['comparison_FE']+=1
                evaluation=common_model.evaluate(repaired)
                score=float(evaluation['compliance'])
                if (not np.isfinite(score) or score<=0
                        or abs(evaluation['volume']-common_model.target)>TOLERANCE
                        or not 0<=evaluation['residual']<COMMON.residual_tolerance):
                    raise ValueError('Invalid common-parameter diagnostic FE')
                return score, correction['max_abs_delta']

            try:
                score, delta=rescore(x)
                result.update(C500_common_eval=score,common_final_volume_adjustment=delta)
                if step<=budget_step:
                    result['C_total_eqFE501_common_eval']=score
                elif budget_x is not None:
                    result['C_total_eqFE501_common_eval']=rescore(budget_x)[0]
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                result['comparison_error']=str(exc)
    return result,zlib.compress(history[:step+1].astype('<f8').tobytes(),3)


def run_job(index,arm,profile,cap,interval,expected_c50=None):
    result,curve=solve(index,arm,profile,cap,interval,expected_c50)
    return index,arm,profile['id'],result,curve
