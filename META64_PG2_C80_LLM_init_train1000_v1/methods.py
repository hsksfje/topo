"""Local paper-inspired initializers. No external repository code is copied.

Only x0 is changed; all subsequent design cells remain free under common OC.
"""
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label, convolve
from scipy.special import expit, logit
from initskill.initializers import calibrate
from initskill.io import dump, save_npz
from initskill.methods.trajectory_skill50_v1.geometry import decode, teacher_pool
from llm_six import SIMP, explicit_task, schema
import extra_initializers as extra

PARENTS = ('PG2', 'C80')
BASELINES = ('U', 'PG2', 'COARSE80_MPC')
LLM_METHODS = tuple(f'{family}_{parent}' for parent in PARENTS for family in ('S_MASK','I_SOFT','D_GRID_REPAIR'))
MAIN = BASELINES + LLM_METHODS
CONTROLS = tuple(f'{family}_{parent}' for parent in PARENTS for family in ('S_RULE','S_RANDOM','I_HOTSPOT','I_RANDOM','D_GRID_RAW','D_RULE_REPAIR','D_RANDOM_REPAIR'))
ALL = MAIN + CONTROLS
G = 16
SCALARS = ('compliance','volume','residual','grayness')
ARRAYS = ('density','gradient','energy','u')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rng(task,method):
    seed=int(hashlib.sha256((task+'|'+method+'|paper-init-v1').encode()).hexdigest()[:16],16)
    return np.random.default_rng(seed)


def block_ids(m):
    col=np.clip((m.centers[:,0]/m.nx*G).astype(int),0,G-1)
    row=np.clip(((1-m.centers[:,1]/m.ny)*G).astype(int),0,G-1)
    return row*G+col


def block_mean(m,values):
    ids=block_ids(m)
    return (np.bincount(ids,weights=values,minlength=G*G)/np.bincount(ids,minlength=G*G)).reshape(G,G)


def terminals(m):
    def cell(node):
        x,y=m.nodes[int(node)]
        return min(G-1,max(0,int((1-y/m.ny)*G)))*G+min(G-1,max(0,int(x/m.nx*G)))
    supports=sorted({cell(n) for n in m.fixed//2})
    loads=sorted({cell(n) for n in np.flatnonzero(m.force)//2})
    return supports,loads


def fields(m,ev):
    ue=ev['u'][m.edof];dx=np.array([-.5,.5,.5,-.5]);dy=np.array([-.5,-.5,.5,.5])
    strain=np.c_[ue[:,0::2]@dx,ue[:,1::2]@dy,ue[:,0::2]@dy+ue[:,1::2]@dx]
    c=m.config;D=np.array([[1,c.nu,0],[c.nu,1,0],[0,0,(1-c.nu)/2]])/(1-c.nu*c.nu)
    modulus=c.emin+(c.emax-c.emin)*ev['density']**c.penal
    stress=(strain@D.T)*modulus[:,None]
    vm=np.sqrt(np.maximum(0,stress[:,0]**2+stress[:,1]**2-stress[:,0]*stress[:,1]+3*stress[:,2]**2))
    energy=modulus*ev['energy']
    return vm,energy


def save_parent(folder,x,ev,meta,m):
    vm,energy=fields(m,ev)
    save_npz(folder/'parent.npz',x=x,scalars=np.array([ev[k] for k in SCALARS]),vm=vm,contribution=energy,**{k:ev[k] for k in ARRAYS})
    dump(folder/'parent.json',meta)


def load_parent(folder):
    with np.load(folder/'parent.npz',allow_pickle=False) as a:
        x=a['x'].copy();ev={k:a[k].copy() for k in ARRAYS};ev.update(zip(SCALARS,map(float,a['scalars'])))
        return x,ev,a['vm'].copy(),a['contribution'].copy()


def mask_blocks(m,x,ev,energy):
    rho=block_mean(m,x).ravel();e=block_mean(m,energy).ravel();s,l=terminals(m)
    protected=set(s+l);allowed=[i for i in range(G*G) if i not in protected]
    # Half the edit set targets energy-carrying grey regions, half provides
    # legal compensation material. This rule is identical for all S methods.
    first=sorted(allowed,key=lambda i:(-e[i]*4*rho[i]*(1-rho[i]),i))[:32]
    other=sorted([i for i in allowed if i not in first],key=lambda i:(-rho[i]/max(e[i],1e-30),i))[:32]
    return sorted(first+other)


def masked_decode(m,parent,mask,values):
    values=np.asarray(values,float)
    if values.shape!=(len(mask),) or not np.isfinite(values).all() or ((values<0)|(values>1)).any():raise ValueError('Invalid masked densities')
    ids=block_ids(m);editable=np.isin(ids,mask);w=m.dv/len(parent)
    base_grid=block_mean(m,parent).ravel()
    delta=np.zeros(G*G);delta[mask]=np.clip(logit(np.clip(values,.01,.99))-logit(np.clip(base_grid[mask],.01,.99)),-1.,1.)
    f=logit(np.clip((parent-m.config.xmin)/(1-m.config.xmin),1e-12,1-1e-12))+delta[ids]
    target=m.target-float(w[~editable]@parent[~editable])
    if not m.config.xmin*w[editable].sum()-1e-12<=target<=w[editable].sum()+1e-12:raise ValueError('Masked volume infeasible')
    lo,hi=-80.,80.
    result=parent.copy()
    for _ in range(160):
        shift=(lo+hi)/2
        result[editable]=m.config.xmin+(1-m.config.xmin)*expit(f[editable]+shift)
        volume=float(w@result)
        if abs(volume-m.target)<1e-11:break
        if volume>m.target:hi=shift
        else:lo=shift
    if not np.array_equal(result[~editable],parent[~editable]):raise AssertionError('Visible densities changed')
    return result,dict(mask_blocks=mask,mask_cells=int(editable.sum()),max_block_logit_edit=1.,outside_mask_exactly_preserved=True)


def seed_decode(m,parent,actions):
    if not isinstance(actions,list) or not 1<=len(actions)<=3:raise ValueError('Expected 1..3 soft seed actions')
    field=np.zeros_like(parent)
    for a in actions:
        if set(a)!={'u','v','radius','amplitude'}:raise ValueError('Unknown action fields')
        u,v,r,amp=[float(a[k]) for k in ['u','v','radius','amplitude']]
        if not all(np.isfinite([u,v,r,amp])) or not (0<=u<=1 and 0<=v<=1 and .04<=r<=.14 and -1<=amp<=1):raise ValueError('Soft seed outside bounds')
        distance=(m.centers[:,0]/m.nx-u)**2+(m.centers[:,1]/m.ny-v)**2
        field+=amp*np.exp(-distance/(2*r*r))
    field=np.clip(field,-1.,1.)
    base=logit(np.clip((parent-m.config.xmin)/(1-m.config.xmin),1e-12,1-1e-12))
    return calibrate(m,base+field),dict(actions=actions,max_logit_edit=1.,frozen_material=False,global_volume_recalibration=True)


def binary_parent(m,x):
    g=block_mean(m,x).ravel();count=max(1,int(round(m.target*G*G)))
    a=np.zeros(G*G,dtype=int);a[np.argsort(-g,kind='stable')[:count]]=1
    s,l=terminals(m);a[s+l]=1
    return a.reshape(G,G)


def connected(a,term):
    labels,_=label(a)
    vals={int(labels.ravel()[i]) for i in term}
    return len(vals)==1 and 0 not in vals


def repair_binary(m,raw,parent):
    a=np.array(raw,dtype=int,copy=True);s,l=terminals(m);term=sorted(set(s+l));a.ravel()[term]=1
    weights=block_mean(m,parent).ravel();target=max(len(term),int(round(m.target*G*G)))
    before=int(a.sum())
    # Connect each required terminal to an anchored support through cheap
    # existing material, with deterministic costs and no FE/objective oracle.
    anchor=s[0]
    for terminal in term:
        if connected(a,[anchor,terminal]):continue
        dist={anchor:0.};previous={};heap=[(0.,anchor)]
        while heap:
            cost,node=heapq.heappop(heap)
            if cost!=dist[node]:continue
            if node==terminal:break
            row,col=divmod(node,G)
            for rr,cc in [(row-1,col),(row+1,col),(row,col-1),(row,col+1)]:
                if not(0<=rr<G and 0<=cc<G):continue
                nxt=rr*G+cc;new=cost+1+(0 if a.ravel()[nxt] else 3)+.1*(1-weights[nxt])
                if new<dist.get(nxt,float('inf')):
                    dist[nxt]=new;previous[nxt]=node;heapq.heappush(heap,(new,nxt))
        node=terminal
        while node!=anchor:a.ravel()[node]=1;node=previous[node]
    labels,_=label(a);keep={int(labels.ravel()[i]) for i in term};a=np.isin(labels,list(keep))&(labels!=0)
    # One local smoothing/thickening proposal, accepted only if it preserves
    # terminals/connectivity and reduces this explicit geometry penalty.
    def score(z):
        components=label(z)[1]
        tv=float(np.abs(np.diff(z.astype(float),axis=0)).sum()+np.abs(np.diff(z.astype(float),axis=1)).sum())
        return -abs(int(z.sum())-target)-.05*tv-10*max(0,components-1)
    neighbour=convolve(a.astype(int),np.ones((3,3),int),mode='constant',cval=0)
    candidate=neighbour>=5;candidate.ravel()[term]=1
    if connected(candidate,term) and score(candidate)>score(a):a=candidate
    # Remove low-prior boundary cells only when terminal connectivity survives.
    protected=set(term)
    for i in sorted(np.flatnonzero(a.ravel()),key=lambda i:(weights[i],int(i))):
        if a.sum()<=target:break
        if i in protected:continue
        b=a.copy();b.ravel()[i]=False
        if connected(b,term) and label(b)[1]<=label(a)[1]:a=b
    assert connected(a,term)
    return a.astype(int),dict(before_cells=before,after_cells=int(a.sum()),target_binary_cells=target,all_terminal_blocks_connected=True,connectivity='4-neighbour',rule_Q='-abs(material_cells-target)-0.05*TV-10*extra_components',native_paper_reproduction=False)


def grid_decode(m,parent,proposal,repair):
    a=np.asarray(proposal)
    if a.shape!=(G,G) or not np.isfinite(a.astype(float)).all() or not np.isin(a,[0,1]).all():raise ValueError('Expected binary16x16 grid')
    base=binary_parent(m,parent);flips=int(np.count_nonzero(a!=base))
    if flips>64:raise ValueError('Binary proposal exceeded 64-cell edit budget')
    s,l=terminals(m);a=a.astype(int);a.ravel()[s+l]=1
    meta=dict(proposal_flips=flips,protected_terminal_blocks=s+l,repair=repair)
    if repair:a,z=repair_binary(m,a,parent);meta.update(z)
    # Soft material/void mapping, then common physical volume calibration.
    field=np.where(a.ravel()[block_ids(m)]>0,2.,-2.)
    return calibrate(m,field),meta


def prompt(m,parent,ev,vm,energy,family):
    grid=block_mean(m,parent);e=block_mean(m,energy);v=block_mean(m,vm)
    task=explicit_task(read(m.root/'physical_input.json'))
    payload=dict(task=task,parent_design_density_16=np.round(grid,4).tolist(),parent_FE=dict(C0=float(ev['compliance']),normalized_compliance_contribution_16=np.round(e/max(float(e.mean()),1e-30),4).tolist(),normalized_von_mises_16=np.round(v/max(float(np.max(v)),1e-30),4).tolist()),coordinate_convention='Grid row0 TOP; column0 LEFT. Physical u=x/W, v=y/H upwards. Parent is CURRENT TASK step-zero fine FE, no optimized reference labels.',objective='Propose ONE initial field modification for lower compliance and faster stable convergence under the SAME volume and 500-step fine OC budget. Never alter forces, supports, volume target, solver settings or passive cells.')
    if family=='S':
        mask=mask_blocks(m,parent,ev,energy);payload['editable_blocks_row_col']=[list(divmod(i,G)) for i in mask]
        instruction='Return values for ONLY the listed editable blocks in EXACT listed order. Each is a suggested design density in [0,1]. Host bounds per-block logit change to ±1 and calibrates volume only inside mask; everything outside stays fixed in x0, but later OC may optimize all cells. Return JSON {values:[...]} without prose.'
        response=schema(dict(values=dict(type='array',minItems=len(mask),maxItems=len(mask),items=dict(type='number',minimum=0,maximum=1))))
    elif family=='I':
        instruction='Return 1..3 soft Gaussian logit-edit regions. u,v in [0,1]; radius in H units [.04,.14]; amplitude in [-1,1]. Positive adds local material bias, negative compensates it. Host clips combined field to ±1 and globally recalibrates physical volume. These are NOT frozen solids. Return JSON {actions:[{u,v,radius,amplitude}]} without prose.'
        action=dict(type='object',properties={k:dict(type='number',minimum=lo,maximum=hi) for k,lo,hi in [('u',0,1),('v',0,1),('radius',.04,.14),('amplitude',-1,1)]},required=['u','v','radius','amplitude'],additionalProperties=False)
        response=schema(dict(actions=dict(type='array',minItems=1,maxItems=3,items=action)))
    else:
        payload['parent_binary_16']=binary_parent(m,parent).tolist();s,l=terminals(m);payload['terminal_blocks']=[list(divmod(i,G)) for i in sorted(set(s+l))]
        instruction='Return a complete binary16x16 grid, row0 TOP. Modify at most64 cells of the supplied parent_binary_16. Preserve terminal blocks as1, improve load paths. Host will apply a fixed deterministic connectivity repair and exact physical-volume soft mapping. Return JSON {grid:[[0,1,...],...]} without prose.'
        response=schema(dict(grid=dict(type='array',minItems=G,maxItems=G,items=dict(type='array',minItems=G,maxItems=G,items=dict(type='integer',enum=[0,1])))))
    return [dict(role='system',content=instruction),dict(role='user',content=json.dumps(payload,ensure_ascii=False,separators=(',',':')))],response


def control_proposal(m,parent,ev,vm,energy,method):
    task=m.task['task_id'];random=rng(task,method)
    if method.startswith('S_'):
        mask=mask_blocks(m,parent,ev,energy);base=block_mean(m,parent).ravel();e=block_mean(m,energy).ravel()
        delta=random.uniform(-1.,1.,len(mask)) if method.startswith('S_RANDOM') else np.where(e[mask]>=np.median(e[mask]),.5,-.5)
        return dict(values=expit(logit(np.clip(base[mask],.01,.99))+delta).tolist())
    if method.startswith('I_'):
        if method.startswith('I_RANDOM'):centers=random.uniform(.05,.95,(2,2))
        else:
            eligible=np.where(ev['density']>=max(.05,.5*m.target))[0]
            high=int(eligible[np.argmax(vm[eligible])]);low=int(eligible[np.argmin(energy[eligible])])
            centers=m.centers[[high,low]]/[m.nx,m.ny]
        return dict(actions=[dict(u=float(p[0]),v=float(p[1]),radius=r,amplitude=a) for p,r,a in zip(centers,[.08,.12],[.7,-.35])])
    a=binary_parent(m,parent)
    if method.startswith('D_RANDOM'):
        s,l=terminals(m);ids=[i for i in range(G*G) if i not in set(s+l)]
        flip=random.choice(ids,size=min(64,len(ids)),replace=False);a.ravel()[flip]=1-a.ravel()[flip]
    return dict(grid=a.tolist())


def decode_method(m,parent,ev,vm,energy,method,proposal=None):
    if proposal is None:proposal=control_proposal(m,parent,ev,vm,energy,method)
    if method.startswith('S_'):
        return masked_decode(m,parent,mask_blocks(m,parent,ev,energy),proposal['values'])
    if method.startswith('I_'):return seed_decode(m,parent,proposal['actions'])
    return grid_decode(m,parent,proposal['grid'],repair=not method.startswith('D_GRID_RAW'))
