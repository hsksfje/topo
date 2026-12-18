"""Generate the frozen starting fields before any endpoint is observed."""
import json
from pathlib import Path
import numpy as np
from initskill.methods.report07_complete_v1.actions import project,fixed
from initskill.methods.report07_complete_v1.common import digest,read,dump
from numerics import PROTOCOL,context,NUMERICAL_ERRORS
from fusion import C30,STRESS
from contract import JointArk
import policy

HOME=Path(__file__).resolve().parent
CFG=read(HOME/'formula.json')
BASE=['PG1',C30,STRESS]
ARMS=['F + LLM','F + skill']
SKILL=(HOME/'skill.md').read_text(encoding='utf8')
COMMON=SKILL[:SKILL.index('## Diagnose F')]
EXEC=SKILL[SKILL.index('## Execution'):]
GUIDE="""
The host accepts a single candidate. Put the chosen object inside the candidates array as required by the transport. The input contains only initial descriptors. Solid votes count supporting reference fields. Corridor and force/path bridge shares are geometric proxies, not stress measures. Enhanced share measures previous reinforcement. Return no explanation."""
def prompt(arm,missing):
    extra=SKILL[SKILL.index('## Diagnose F'):SKILL.index('## Execution')] if arm==ARMS[1] else ''
    header=COMMON
    if missing:
        header=header.replace('F already includes geometric, coarse and stress references and prior reinforcement.',
            'Missing references: '+', '.join(missing)+'. Remaining weights are normalized.')
    return header+extra+EXEC+GUIDE

def generate(row,root,data):
    policy.SIDE=row['nx']
    m,p,ledger,_=context(row,root/'input',PROTOCOL,dataset_root=data)
    fields={}
    errors={}
    for name in BASE:
        try:
            fields[name]=fixed(m,p,name)[0]
        except NUMERICAL_ERRORS as exc:
            errors[name]=str(exc)
    available=[k for k in BASE if k in fields]
    fields['U']=m.initial()
    if not available:
        return m,p,fields,errors,None,None,None
    fields['equal']=project(m,np.mean([fields[k] for k in available],axis=0))
    form=CFG['formula'].copy()
    form['a']=[form['a'][BASE.index(k)] for k in available]
    X=np.stack([fields[k] for k in available])
    refs=np.stack([policy.physical_density(m,x) for x in X])
    shape=policy.shape_fields(p,refs)
    x=policy.design(m,X,refs,shape,CFG['table'],form)
    fields['F']=x
    d,masks=policy.describe(m,p,x,refs,form,None)
    assert not any(k in json.dumps(d) for k in ('problem_','task_key','Ccap','stop_step','group_id'))
    return m,p,fields,errors,refs,d,masks

def decide(arm,root,env,m,p,fields,errors,refs,d,masks):
    folder=root/('blind' if arm==ARMS[0] else 'guided')
    previous=folder/'requests/edit/decision.json'
    if previous.exists() and read(previous)['status'] in ('api_failed','model_mismatch'):
        import uuid
        previous.parent.rename(previous.parent.with_name('failed_'+uuid.uuid4().hex))
    api=JointArk(env,1)
    try:
        res=api.request_candidates(folder,'edit',d,1,prompt(arm,list(errors)),
            lambda item:policy.validate_choice(item,d),budget=4400,retry_budget=6800)
    finally:api.close()
    if res['status'] in ('api_failed','model_mismatch'):
        raise RuntimeError('API failure: inspect '+str(folder)+' before retrying')
    item=res['recipes'][0]
    x=fields['F']
    y=x
    note=dict(proposal=item,action='keep' if item else 'invalid',moved=0,attempts=res['attempts'],
              input_tokens=res['input_tokens'],output_tokens=res['output_tokens'],api_seconds=res['seconds'])
    if item and item['action']!='keep':
        try:
            y,moved,scale=policy.edit(m,p,x,refs,d,masks,item)
            note.update(action=item['action'] if moved>0 else 'rejected',moved=moved)
        except ValueError as e:
            note.update(action='rejected',reason=str(e))
    fields[arm]=y
    return note
