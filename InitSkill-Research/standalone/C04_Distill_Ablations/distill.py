"""Training-only inputs. No teacher reads validation or test scores."""
import json,uuid
import prompts as pr
import policy
from common import keys,number,read,dump,digest
from fields import DATA,ROOT
from contract import JointArk

TOPICS=('diagnosis','contrast','repair','location','transfer','dose')
WINS='diagnosis mechanism evidence proposed_action falsification_test'.split()
REVIEW='supported contradicted paired_evidence revised_action boundary uncertainty'.split()
LABELS=['Diagnose F','Global contrast','Local reinforcement','Target selection','Material transfer','Choose one action','Protect the design']
source=(ROOT/'skill.md').read_text(encoding='utf8')
HEADER=source[:source.index('## Diagnose F')]
FOOTER=source[source.index('## Execution'):]
TAIL="""
The host accepts a single candidate. Put the chosen object inside the candidates array as required by the transport. The input contains only initial descriptors. Solid votes count supporting reference fields. Corridor and force/path bridge shares are geometric proxies, not stress measures. Enhanced share measures previous reinforcement. Return no explanation."""

def recover(root,label,teacher=False):
    folder=root/'requests'/label
    cache=folder/'decision.json'
    if cache.exists() and (read(cache)['status'] in ('api_failed','model_mismatch') or (teacher and read(cache)['status']!='ok')):
        folder.rename(folder.with_name('failed_'+label+'_'+uuid.uuid4().hex))

def request(api,root,label,data,prompt,validate,budget=7600):
    recover(root,label,teacher=True)
    ans=api.request_candidates(root,label,data,1,prompt,validate,budget=budget,
                               retry_budget=16000 if budget==6500 else 11500)
    if ans['status']!='ok':
        raise RuntimeError(f"Teacher {label}: {ans['status']}. Inspect {root}/requests/{label}")
    return validate(ans['recipes'][0])

def formula_input(j,blind):
    r=read(DATA/f'branch{j}.json')
    p=read(DATA/'grammar.json')
    if blind:
        r={k:r[k] for k in ['branch','direction']}
        p=p.replace('learned solidity table','estimated solidity table')
        p=p.replace('"reason":','"table":['+','.join(['0.5']*16)+'],"reason":')
        p+=' No historical evidence is available. Also supply a top-level table alongside formula and reason in the candidate: 16 probabilities in [0,1], in increasing bin-index order, estimated from physical reasoning only. Do not report measured outcomes.'
    return r,p

def propose(api,out,label,j,blind,previous):
    d,p=formula_input(j,blind)
    def validate(o):
        keys(o,['formula','reason']+(['table'] if blind else []))
        f=policy.formula(o['formula'])
        table=o['table'] if blind else d['evidence']['probability']
        if not isinstance(table,list) or len(table)!=16:raise ValueError('Expected a 16-value table')
        for v in table:number(v,0,1)
        if any(policy.canonical(z['formula'])==policy.canonical(f) for z in previous):
            raise ValueError('Duplicate formula. Use a distinct design for this direction.')
        return o
    o=request(api,out,label,d,p,validate,6500)
    return dict(formula=o['formula'],table=o['table'] if blind else d['evidence']['probability'])

def stage1(api,out,single):
    configs={}
    if single:
        # Locked before validation. This independent call sees no other candidate.
        configs['single']=[propose(api,out,'single',3,False,[])]
    for name in ['no_history','history']:
        arr=[]
        for j in range(1,4):
            arr.append(propose(api,out,name+str(j),j,name=='no_history',arr))
        configs[name]=arr
    return configs

def strings(fields):
    def validate(o):
        keys(o,fields)
        for k in fields:
            if not isinstance(o[k],str) or not o[k].strip():raise ValueError('Empty paragraph '+k)
        return o
    return validate

def render(o):
    return HEADER+''.join('## '+title+'\n\n'+o[k].strip()+'\n\n' for title,k in zip(LABELS,pr.SECTIONS))+FOOTER

def stage2(api,out):
    def ask(label,d,p,fields):
        return request(api,out,label,d,p,strings(fields))
    synthesis=pr.BASE+pr.FIELDS+"""
Write seven short English guide paragraphs for the online agent based solely on the information supplied. Do not report study results, example identifiers, numerical outcome claims or action slot codes. No trial solves or future information. Use only legal roles and doses. Return a single JSON candidate with exactly seven nonempty string fields diagnose, contrast, reinforce, target, transfer, choose, protect. Each under 75 words. The host supplies the objective and execution constraints."""
    guides={}
    def synth(name,d):
        result=ask(name,d,synthesis,pr.SECTIONS)
        guides[name]=render(result)
        (out/(name+'.md')).write_text(guides[name],encoding='utf8')
    synth('no_actions',{})
    wins={}
    for topic in TOPICS:
        k=topic+'_wins'
        d=read(DATA/(k+'.json'))
        keys(d,['task','wins'])
        if len(d['wins'])!=16 or any(q['outcome'][0]<=0 or set(q)-{'action','dose','id','initial','target','donor','outcome'} for q in d['wins']):
            raise ValueError('Unexpected win packet')
        wins[topic]=ask(k,d,pr.INDUCE,WINS)
    synth('positive_only',dict(hypotheses=wins))
    checked={}
    for topic in TOPICS:
        k=topic+'_review'
        d=read(DATA/(k+'.json'))
        d['hypothesis']=wins[topic]
        checked[topic]=ask(k,d,pr.REVIEW,REVIEW)
    synth('reviewed',dict(reviews=checked,stats=read(DATA/'statistics.json')))
    return guides

def online(api,root,name,d,guide,m,p,x,refs,masks):
    recover(root,name)
    ans=api.request_candidates(root,name,d,1,guide+TAIL,lambda o:policy.validate_choice(o,d),
                               budget=4400,retry_budget=6800)
    if ans['status'] in ('api_failed','model_mismatch'):
        raise RuntimeError('Provider failure '+str(root)+' '+name)
    item=ans['recipes'][0]
    info=dict(action='keep' if item else 'invalid',moved=0,attempts=ans['attempts'],
              input_tokens=ans['input_tokens'],output_tokens=ans['output_tokens'],prompt_hash=digest(guide))
    y=x
    if item and item['action']!='keep':
        try:
            y,mv,_=policy.edit(m,p,x,refs,d,masks,item)
            info.update(action=item['action'] if mv else 'rejected',moved=mv)
        except ValueError as e:
            info.update(action='rejected',reason=str(e))
    return y,info
