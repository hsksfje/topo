"""Frozen parent preparation, initialization and common fine OC execution."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json
import time
import traceback
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/vendor')]
import numpy as np
import methods as mt
from initskill.io import dump, save_npz, sha, digest
from initskill.physics import SolverConfig
from llm_six import SIMP
import continuation as cont
import portable_lock


def model(record,protocol):return SIMP(ROOT/'data'/record['path'],SolverConfig(**protocol['solver']))
def parent_for(method):
    if method in mt.BASELINES:return {'U':'U','PG2':'PG2','COARSE80_MPC':'C80'}[method]
    return method.rsplit('_',1)[-1]
def proposal_for(method):
    if method.startswith('D_GRID_RAW_'):return method.replace('D_GRID_RAW_','D_GRID_REPAIR_')
    return method if method in mt.LLM_METHODS else None
def parent_dir(out,task,parent):return Path(out)/'parents'/task/parent


def prepare_task(record,out_s,protocol,identity,parents=('U','PG2','C80')):
    out=Path(out_s);task=record['task_id'];m=model(record,protocol);available=[];errors={}
    for parent in parents:
        folder=parent_dir(out,task,parent);folder.mkdir(parents=True,exist_ok=True)
        try:
            if (folder/'READY.json').exists():
                ready=mt.read(folder/'READY.json');assert ready['identity']==identity
                assert sha(folder/'parent.npz')==ready['state_sha256']
                available.append(parent);continue
            if (out/'PAUSE_REQUESTED').exists():break
            before=m.fe_calls;started=time.monotonic()
            if parent=='U':x=m.initial();meta=dict(method='U')
            elif parent=='PG2':
                task_input=mt.read(m.root/'task_input.json');x,meta=mt.decode(m,task_input,mt.teacher_pool(task_input)['PG2'])
            else:x,meta=mt.extra.generate(m,'COARSE80_MPC')
            initialization_fine=m.fe_calls-before
            ev=m.evaluate(x)
            assert abs(ev['volume']-m.target)<1e-8
            meta.update(parent=parent,task_id=task,current_task_only=True,initialization_fine_FE=initialization_fine,observation_fine_FE=1,preparation_seconds=time.monotonic()-started,solver_identity=identity)
            mt.save_parent(folder,x,ev,meta,m)
            dump(folder/'READY.json',dict(identity=identity,state_sha256=sha(folder/'parent.npz')))
            available.append(parent)
        except Exception as exc:
            errors[parent]=dict(error=str(exc),traceback=traceback.format_exc())
            dump(folder/'failure.json',errors[parent])
    return dict(task_id=task,available=available,errors=errors)


def generate(record,method,out_s,protocol,client,identity,retry_invalid=False,fake=False):
    out=Path(out_s);folder=out/'proposals'/record['task_id']/method;folder.mkdir(parents=True,exist_ok=True)
    state=folder/'generation.json';revision=0
    if state.exists():
        old=mt.read(state);assert old['identity']==identity
        if old['status']=='valid':
            assert sha(folder/'proposal.json')==old['proposal_sha256'];return old
        if not retry_invalid:return old
        old_request=out/'requests'/old.get('request_id','_none')
        if (old_request/'attempt.json').exists() and not (old_request/'receipt.json').exists():
            raise RuntimeError('Unsettled request: inspect provider outcome before another billed call')
        revision=int(old.get('revision',0))+1
        dump(folder/f'previous_generation_{revision:03d}.json',old)
        if (folder/'proposal.json').exists():(folder/'proposal.json').replace(folder/f'previous_proposal_{revision:03d}.json')
    request_id=record['task_id']+'_'+method+f'_r{revision:03d}'
    try:
        if not fake:client._check_pause()
        m=model(record,protocol);parent=parent_for(method)
        x,ev,vm,energy=mt.load_parent(parent_dir(out,record['task_id'],parent))
        family=method[0];messages,response=mt.prompt(m,x,ev,vm,energy,family)
        if fake:
            control={'S':'S_RULE_','I':'I_HOTSPOT_','D':'D_RULE_REPAIR_'}[family]+parent
            proposal=mt.control_proposal(m,x,ev,vm,energy,control)
        else:proposal=client.call(request_id,messages,response)
        if not isinstance(proposal,dict):raise ValueError('No complete JSON proposal; see request finish reason')
        candidate,meta=mt.decode_method(m,x,ev,vm,energy,method,proposal)
        if abs(m.physical(candidate).mean()-m.target)>1e-8:raise ValueError('Decoded proposal physical volume failed')
        dump(folder/'proposal.json',proposal)
        result=dict(status='valid',identity=identity,method=method,task_id=record['task_id'],revision=revision,request_id=request_id,proposal_sha256=sha(folder/'proposal.json'),diagnostic_only=fake)
    except InterruptedError:raise
    except Exception as exc:
        result=dict(status='invalid',identity=identity,method=method,task_id=record['task_id'],revision=revision,request_id=request_id,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),diagnostic_only=fake)
    dump(state,result);return result


def run_numeric(record,method,out_s,protocol,identity,max_step=500):
    if not 50<=max_step<=500:raise ValueError('Hard 500 fine-OC-update limit')
    out=Path(out_s);task=record['task_id'];folder=out/'tasks'/task/method;folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'.job.lock').open('a+b');portable_lock.flock(lock,portable_lock.LOCK_EX|portable_lock.LOCK_NB)
    start=time.monotonic();history=[]
    try:
        if (folder/'result.json').exists():
            old=mt.read(folder/'result.json')
            if old['status'] in ('converged','max_steps'):
                assert old['identity']==identity and old['max_step']==max_step
                return old
        m=model(record,protocol);parent=parent_for(method);pdir=parent_dir(out,task,parent)
        px,pev,vm,energy=mt.load_parent(pdir)
        counter=dict(new_fine_FE=0,recovery_FE=0)
        cp=folder/'checkpoint.npz'
        def evaluate(x,recovery=False):
            counter['new_fine_FE']+=1;counter['recovery_FE']+=int(recovery)
            ev=m.evaluate(x)
            if abs(ev['volume']-m.target)>1e-8:raise ValueError('Physical volume failed')
            return ev
        if cp.exists():
            with np.load(cp,allow_pickle=False) as a:
                assert str(a['identity'])==identity
                x=a['x'].copy();history=json.loads(str(a['history_json']));counter=json.loads(str(a['counter_json']))
            ev=evaluate(x,True)
            if abs(ev['compliance']/history[-1]['compliance']-1)>1e-8:raise ValueError('Checkpoint compliance mismatch')
        else:
            if method in mt.BASELINES:
                x=px.copy();ev=pev;meta=dict(parent=parent,initial_evaluation_reused_from_parent_cache=True)
            else:
                prop_method=proposal_for(method);proposal=None
                if prop_method:
                    gen=mt.read(out/'proposals'/task/prop_method/'generation.json')
                    if gen['status']!='valid':raise ValueError('No valid LLM proposal; no fallback')
                    assert gen['identity']==identity,'Proposal belongs to another frozen run'
                    proposal_path=out/'proposals'/task/prop_method/'proposal.json'
                    assert sha(proposal_path)==gen['proposal_sha256'],'Proposal file changed'
                    if gen.get('diagnostic_only') and max_step==500:raise ValueError('Simulated proposal cannot enter production results')
                    proposal=mt.read(proposal_path)
                x,meta=mt.decode_method(m,px,pev,vm,energy,method,proposal)
                ev=evaluate(x)
                if method.startswith('S_'):
                    ids=mt.block_ids(m);mask=mt.mask_blocks(m,px,pev,energy);assert np.array_equal(x[~np.isin(ids,mask)],px[~np.isin(ids,mask)])
            meta.update(method=method,parent=parent,actual_parent_sha256=sha(pdir/'parent.npz'),L1_design_change=float(np.mean(np.abs(x-px))),max_design_change_from_parent=float(np.max(np.abs(x-px))),all_cells_free_in_OC=True)
            dump(folder/'initializer.json',meta)
            history=[dict(step=0,**{k:float(ev[k]) for k in mt.SCALARS})]
            save_npz(folder/'state_0000.npz',x=x,density=ev['density'],u=ev['u'])
        def save():
            save_npz(cp,x=x,history_json=json.dumps(history),counter_json=json.dumps(counter),identity=identity)
            dump(folder/'history.json',history)
            dump(folder/'progress.json',dict(task_id=task,method=method,step=history[-1]['step'],compliance=ev['compliance'],updated_unix=time.time(),pid=os.getpid()))
        def converged():return history[-1]['step']>=60 and cont.converged(history,protocol)
        save()
        while history[-1]['step']<max_step and not converged():
            if (out/'PAUSE_REQUESTED').exists():save();return dict(task_id=task,method=method,status='paused')
            oldx,oldc=x,ev['compliance'];x=m.update(x,ev);ev=evaluate(x)
            history.append(dict(step=history[-1]['step']+1,**{k:float(ev[k]) for k in mt.SCALARS},max_design_change=float(np.max(np.abs(x-oldx))),relative_compliance_change=abs(ev['compliance']-oldc)/max(abs(oldc),1e-30)))
            if history[-1]['step']%10==0:save()
            if history[-1]['step'] in (50,100,200,500):save_npz(folder/f'state_{history[-1]["step"]:04d}.npz',x=x,density=ev['density'])
        save();save_npz(folder/'state_final.npz',x=x,density=ev['density'],u=ev['u'])
        result=dict(task_id=task,method=method,parent=parent,status='converged' if converged() else 'max_steps',step=history[-1]['step'],C0=history[0]['compliance'],C50=history[50]['compliance'],Cend=ev['compliance'],identity=identity,max_step=max_step,cost=counter,seconds_this_invocation=time.monotonic()-start,preparation_cost_reference=str((pdir/'parent.json').relative_to(out)),is_LLM=proposal_for(method) is not None,diagnostic_only=max_step!=500)
        dump(folder/'result.json',result);return result
    except Exception as exc:
        result=dict(task_id=task,method=method,status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),identity=identity)
        dump(folder/'result.json',result);return result
    finally:lock.close()
