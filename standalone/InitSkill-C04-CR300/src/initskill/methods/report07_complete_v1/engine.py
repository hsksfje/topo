"""Common FE/OC lifecycle, P1 observation, K-candidate prefix reuse and budgets."""
from pathlib import Path
import time

import numpy as np

from initskill.physics import mesh,SolverConfig
from initskill.methods.trajectory_corpus50_v1.solver import SIMP
from initskill.methods.evidence_skill_pilot_v1.core import converged,metrics
from .common import DATA,read,rows,dump,append,sha,digest
from .data import physical,online_features
from .actions import initialize,validate


class BudgetExceeded(RuntimeError):pass


class Ledger:
    def __init__(self,folder,limit):self.path=Path(folder)/'FE_attempts.jsonl';self.limit=limit;self.events=rows(self.path) if self.path.exists() else []
    def charge(self,kind,step=None,grid=None):
        if len(self.events)>=self.limit:raise BudgetExceeded('Total FE budget exhausted')
        e=dict(attempt=len(self.events)+1,kind=kind,step=step,grid=grid,started_unix=time.time());append(self.path,e);self.events.append(e)
    def summary(self):
        from collections import Counter
        return dict(total_FE=len(self.events),FE_by_kind=dict(Counter(e['kind'] for e in self.events)))


def observation(model,ev):
    weights=(model.config.emin+(model.config.emax-model.config.emin)*ev['density']**model.config.penal)*ev['energy']
    share=weights/max(float(weights.sum()),1e-30);n=len(share)
    entropy=float(-np.sum(share*np.log(np.maximum(share,1e-30)))/np.log(n))
    top=float(np.sort(share)[-max(1,int(np.ceil(n*.1))):].sum())
    from .vendor_extra import stress
    sig=stress(model,ev);vm=np.sqrt(np.maximum(sig[:,0]**2-sig[:,0]*sig[:,1]+sig[:,1]**2+3*sig[:,2]**2,0))
    high=float(np.percentile(vm,95)/max(float(vm.mean()),1e-30))
    ix=np.minimum((model.centers[:,0]/model.nx*8).astype(int),7);iy=np.minimum(((1-model.centers[:,1]/model.ny)*8).astype(int),7)
    grid=np.zeros((8,8));np.add.at(grid,(iy,ix),share)
    features=dict(energy_entropy=entropy,energy_top10_share=top,stress_vm_p95_over_mean=high)
    return dict(features=features,vector=[entropy,top,high,*grid.ravel().tolist()],energy_share_grid=grid.tolist(),reference_compliance=ev['compliance'])


def context(row,folder,protocol, *, dataset_root=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=physical(row, dataset_root=dataset_root) if dataset_root is not None else physical(row)
    root = DATA if dataset_root is None else Path(dataset_root)
    identity=dict(task_key=row['task_key'],assets={k:row['assets'][k]['sha256'] for k in ('forces','normals','target_vf')},
                  solver=vars(SolverConfig(rmin=2.5*row['nx']/64)),protocol=protocol.json())
    if (folder/'task_identity.json').exists() and read(folder/'task_identity.json')!=identity:raise ValueError('Physics/protocol identity changed')
    dump(folder/'task_identity.json',identity)
    nx,ny=row['nx'],row['ny'];dump(folder/'task.json',dict(schema='initskill-isotropic-task-v1',task_id='META64_'+row['source_task_id'],elements_xy=[nx,ny],volume_fraction=p['volume_fraction']))
    if not (folder/'domain.npz').exists():np.savez_compressed(folder/'domain.npz',**dict(zip(('nodes','cells','centers'),mesh(nx,ny))))
    f=np.load(root/row['assets']['forces']['path'],allow_pickle=False)[:,::-1,:].reshape(-1)
    b=np.load(root/row['assets']['normals']['path'],allow_pickle=False)[:,::-1,:].reshape(-1)
    p.update(task_id='META64_'+row['source_task_id'],forces_sparse=[[int(i),float(f[i])] for i in np.flatnonzero(f)],fixed_dofs=np.flatnonzero(b).astype(int).tolist())
    if not (folder/'boundary_conditions.npz').exists():np.savez_compressed(folder/'boundary_conditions.npz',force=f,fixed_dofs=np.flatnonzero(b))
    model=SIMP(folder,SolverConfig(rmin=2.5*nx/64));ledger=Ledger(folder,protocol.total_FE);raw=model.evaluate
    model.cost_kind='fine_OC';model.cost_step=None
    def evaluate(x):
        ledger.charge(model.cost_kind,model.cost_step,[nx,ny]);return raw(x)
    model.evaluate=evaluate
    def coarse_hook(event):
        if event=='start':ledger.charge('coarse_initialization',None,[nx//2,ny//2])
    model.coarse_audit_hook=coarse_hook
    obs=None
    if protocol.information=='P1':
        if (folder/'reference.npz').exists():
            with np.load(folder/'reference.npz',allow_pickle=False) as a:ev={k:a[k].copy() if a[k].ndim else a[k].item() for k in a.files}
        else:
            model.cost_kind='uniform_reference';ev=model.evaluate(model.initial());np.savez_compressed(folder/'reference.npz',**ev)
        obs=observation(model,ev);dump(folder/'observation.json',obs);model.reference_evaluation=ev
    model.cost_kind='fine_OC';p['features']=online_features(p,obs)
    return model,p,ledger,obs


def _record(step,ev,x=None,oldx=None,oldc=None):
    r=dict(step=step,**{k:float(ev[k]) for k in ('compliance','volume','residual','grayness')},seconds=time.time())
    if oldx is not None:r.update(max_design_change=float(np.max(abs(x-oldx))),relative_compliance_change=abs(ev['compliance']-oldc)/max(abs(oldc),1e-30))
    return r


def run(row,actions,library,folder,protocol,llm_grid=None):
    folder=Path(folder);identity=dict(action_list=actions,library=library.manifest['version'],protocol=protocol.json(),task=row['task_key'],
        physical_assets={k:row['assets'][k]['sha256'] for k in ('forces','normals','target_vf')},grid=[row['nx'],row['ny']],VF=row['volume_fraction'])
    if (folder/'run_identity.json').exists() and read(folder/'run_identity.json')!=identity:raise ValueError('Action identity changed')
    dump(folder/'run_identity.json',identity)
    if (folder/'result.json').exists():return read(folder/'result.json')
    started=time.monotonic();model=None;history=[];ledger=None;selected=None;previous_seconds=0.
    def record(*args):
        value=_record(*args);value['processing_seconds']=previous_seconds+time.monotonic()-started;return value
    try:
        if not isinstance(actions,list) or not 1<=len(actions)<=protocol.candidates:raise ValueError('Candidate budget')
        model,p,ledger,obs=context(row,folder,protocol)
        if (folder/'checkpoint.json').exists():
            saved=read(folder/'checkpoint.json');state=folder/saved['state_file']
            if sha(state)!=saved['sha256']:raise ValueError('Checkpoint changed')
            x=np.load(state,allow_pickle=False)['x'];history=saved['history'];selected=saved['selected'];previous_seconds=saved['seconds']
            model.cost_kind='recovery';model.cost_step=history[-1]['step'];ev=model.evaluate(x)
            if abs(ev['compliance']/history[-1]['compliance']-1)>1e-8:raise ValueError('Recovery FE mismatch')
        else:
            options=[];failures=[]
            for i,a in enumerate(actions):
                try:
                    before=len(ledger.events);model.cost_kind='initialization';c=initialize(model,p,a,library,protocol.information,llm_grid)
                    model.cost_kind='candidate_initial_FE';model.cost_step=0;ev0,diagnostics=validate(c,model)
                    h=[record(0,ev0)];x=c.x.copy();ev=ev0
                    np.savez_compressed(folder/f'candidate_{i}_state_0000.npz',x=x,density=ev['density'],step=0)
                    for step in range(1,protocol.trial_steps+1):
                        oldx=x.copy();oldc=ev['compliance'];x=model.update(x,ev);model.cost_kind='candidate_trial';model.cost_step=step;ev=model.evaluate(x)
                        h.append(record(step,ev,x,oldx,oldc))
                        np.savez_compressed(folder/f'candidate_{i}_state_{step:04d}.npz',x=x,density=ev['density'],step=step)
                    dump(folder/f'candidate_{i}.json',dict(action=a,metadata=c.metadata,diagnostics=diagnostics,history=h,FE_used=len(ledger.events)-before))
                    options.append((ev['compliance'],i,x,ev,h))
                except BudgetExceeded:raise
                except Exception as exc:
                    from .client import APIRequestError
                    if isinstance(exc,APIRequestError):raise
                    failures.append(dict(index=i,error=type(exc).__name__+': '+str(exc),action=a));dump(folder/'candidate_failures.json',failures)
            if not options:raise ValueError('No valid candidate; no baseline substitution')
            # Frozen selector: minimum compliance after the same preset prefix.
            _,selected,x,ev,history=min(options,key=lambda o:(o[0],o[1]));np.savez_compressed(folder/'state_0000.npz',**dict(np.load(folder/f'candidate_{selected}_state_0000.npz',allow_pickle=False)))
            dump(folder/'selected.json',dict(index=selected,action=actions[selected],prefix_step=history[-1]['step'],candidate_count=len(actions),selection_seconds=previous_seconds+time.monotonic()-started))
            for t in (5,10):
                source=folder/f'candidate_{selected}_state_{t:04d}.npz'
                if source.exists():(folder/f'state_{t:04d}.npz').write_bytes(source.read_bytes())
        model.cost_kind='fine_OC';step=history[-1]['step']
        while step<protocol.cap and not converged(history,model.target):
            oldx=x.copy();oldc=ev['compliance'];x=model.update(x,ev);step+=1;model.cost_step=step;ev=model.evaluate(x)
            if abs(ev['volume']-model.target)>1e-8:raise ValueError('Physical volume violation')
            history.append(record(step,ev,x,oldx,oldc))
            if step in (5,10,20,30,50,100,200,500):np.savez_compressed(folder/f'state_{step:04d}.npz',x=x,density=ev['density'],step=step)
            if step%25==0:
                state=folder/f'checkpoint_{(step//25)%2}.npz';np.savez_compressed(state,x=x)
                dump(folder/'checkpoint.json',dict(state_file=state.name,sha256=sha(state),history=history,selected=selected,seconds=previous_seconds+time.monotonic()-started))
        np.savez_compressed(folder/'state_final.npz',x=x,density=ev['density'],step=step)
        values=metrics(history,model.target,protocol.cap)
        result=dict(task_key=row['task_key'],**values,C100=history[100]['compliance'] if len(history)>100 else None,
                    selected_action=actions[selected],selected_index=selected,**ledger.summary(),budget_exceeded=False,seconds=previous_seconds+time.monotonic()-started)
    except Exception as exc:
        from .client import APIRequestError
        if isinstance(exc,APIRequestError):
            dump(folder/'API_BLOCKED.json',dict(reason='Unsettled or rejected model call; no hidden retry',partial_cost=ledger.summary() if ledger else {}));raise
        if ledger is None and (folder/'FE_attempts.jsonl').exists():ledger=Ledger(folder,protocol.total_FE)
        result=dict(task_key=row['task_key'],status='censored' if isinstance(exc,BudgetExceeded) and history else 'failed',Nconv=None,Cfinal=None,Ccap=history[-1]['compliance'] if history else None,
                    stop_step=history[-1]['step'] if history else None,error=type(exc).__name__+': '+str(exc),
                    budget_exceeded=isinstance(exc,BudgetExceeded),**(ledger.summary() if ledger else dict(total_FE=0,FE_by_kind={})),seconds=previous_seconds+time.monotonic()-started)
    dump(folder/'history.json',history);dump(folder/'result.json',result)
    return result


def budget_deliverable(folder,total_FE):
    """Protocol B uses actual event order, including discarded candidates/ref/coarse."""
    folder=Path(folder);events=rows(folder/'FE_attempts.jsonl');history=read(folder/'history.json');selected=read(folder/'selected.json')
    feasible=[]
    # For K>1 the selected path is known only after ALL candidate trials finish.
    initialization_end=max((i+1 for i,e in enumerate(events) if e['kind'] in ('initialization','uniform_reference','candidate_initial_FE','candidate_trial','coarse_initialization')),default=0)
    if total_FE<initialization_end:return dict(status='not_deliverable',total_FE=total_FE,Ccap=None,Nconv=None,Cfinal=None)
    for r in history:
        indices=[i+1 for i,e in enumerate(events) if e['step']==r['step'] and e['kind'] in ('fine_OC','candidate_initial_FE','candidate_trial','recovery')]
        ready=max(initialization_end,indices[-1] if indices else initialization_end)
        if ready<=total_FE:feasible.append(r)
    if not feasible:return dict(status='not_deliverable',total_FE=total_FE,Ccap=None,Nconv=None,Cfinal=None)
    result=read(folder/'result.json');last=feasible[-1];conv=result['status']=='converged' and result['Nconv']<=last['step']
    return dict(status='converged' if conv else 'budget_endpoint',total_FE=total_FE,step=last['step'],Ccap=last['compliance'],
                Nconv=result['Nconv'] if conv else None,Cfinal=result['Cfinal'] if conv else None)


budget_endpoint=budget_deliverable


def wall_deliverable(folder,seconds):
    folder=Path(folder);history=read(folder/'history.json');selection=read(folder/'selected.json');result=read(folder/'result.json')
    pre=read(folder/'predecision_cost.json')['seconds'] if (folder/'predecision_cost.json').exists() else 0.
    if 'selection_seconds' not in selection or any('processing_seconds' not in r for r in history):
        return dict(status='unknown_timing',Ccap=None,Nconv=None,Cfinal=None)
    available=[r for r in history if pre+max(selection['selection_seconds'],r['processing_seconds'])<=seconds]
    if not available:return dict(status='not_deliverable',Ccap=None,Nconv=None,Cfinal=None)
    last=available[-1];conv=result['status']=='converged' and result['Nconv']<=last['step']
    return dict(status='converged' if conv else 'budget_endpoint',seconds=seconds,step=last['step'],Ccap=last['compliance'],
                Nconv=result['Nconv'] if conv else None,Cfinal=result['Cfinal'] if conv else None)
