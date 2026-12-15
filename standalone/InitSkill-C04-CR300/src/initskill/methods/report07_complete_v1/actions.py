"""A/B/C/D strategy executor: fixed, combine, transfer/edit, parametric generation."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label
from scipy.special import expit,logit

from initskill.initializers import calibrate,decode as decode_shape
from initskill.methods.trajectory_skill50_v1.geometry import teacher_pool,decode as decode_fixed
from .common import number,digest,append
from .data import TRANSFORMS,transform_field

FIXED=('U','H4_B010','H4_B020','H9_B010','PG1','PG2','PG3','PG4','R4_B020','MIX_PG1_H4','MIX_PG2_H9',
       'GUIDED9_B025','SMOOTH_NOISE05','SMOOTH_NOISE10','STRESS_TRAJ_B025','STRESS_RIDGE_B025','COARSE30_MPC','COARSE80_MPC','HC1_B020','RAND_IID_S03','A1','A3','B1')
P1_FIXED={'GUIDED9_B025','STRESS_TRAJ_B025','STRESS_RIDGE_B025','B1'}
ACTIONS=('select_fixed','combine','transfer','transfer_edit','edit','generate')


def check_action(a,protocol='P0',depth=0):
    if not isinstance(a,dict) or depth>2 or a.get('action') not in ACTIONS:raise ValueError('Unregistered/recursive action')
    kind=a['action'];p=a.get('parameters',{})
    if not isinstance(p,dict):raise ValueError('Parameters object required')
    allowed={'action','parameters'}
    if kind=='select_fixed':
        allowed|={'method'}
        if a.get('method') not in FIXED or p:raise ValueError('Unknown fixed method/parameters')
        if protocol=='P0' and a['method'] in P1_FIXED:raise ValueError('P1 method in P0 experiment')
    elif kind in ('transfer','transfer_edit'):
        allowed|={'asset_id','transform','selector','stage','donor_key','donor_method'}
        if not isinstance(a.get('asset_id'),str) or a.get('transform','identity') not in TRANSFORMS:raise ValueError('Invalid snapshot/transform')
        if kind=='transfer' and p:raise ValueError('Raw transfer cannot edit')
        if kind=='transfer_edit':check_edit(p)
    elif kind=='edit':
        allowed|={'base'};check_action(a.get('base'),protocol,depth+1);check_edit(p)
    elif kind=='combine':
        allowed|={'sources'}
        if not isinstance(a.get('sources'),list) or len(a['sources'])!=2:raise ValueError('Exactly two combination sources')
        for source in a['sources']:check_action(source,protocol,depth+1)
        if set(p)-{'alpha','region'} or p.get('alpha') not in (.25,.5,.75):raise ValueError('Unregistered blend weight')
        if 'region' in p:
            r=p['region']
            if set(r)!={'u','v','radius'}:raise ValueError('Region fields')
            number(r['u'],0,1);number(r['v'],0,1);number(r['radius'],.05,.5)
    elif kind=='generate':
        if set(p)!={'representation','geometry'} or p['representation'] not in ('components','holes','skeleton'):raise ValueError('Bounded parametric geometry required')
        if p['representation']=='skeleton':
            g=p['geometry']
            if set(g)!={'nodes','edges','width_H'} or not 2<=len(g['nodes'])<=16 or not 1<=len(g['edges'])<=24:raise ValueError('Skeleton bounds')
            number(g['width_H'],.02,.25)
            for xy in g['nodes']:
                if len(xy)!=2:raise ValueError('2D nodes required')
                for v in xy:number(v,0,1)
            for e in g['edges']:
                if len(e)!=2 or any(type(i)!=int or not 0<=i<len(g['nodes']) for i in e) or e[0]==e[1]:raise ValueError('Invalid skeleton edge')
        elif set(p['geometry'])-{'items','alpha','transition'}:raise ValueError('Invalid shape fields')
    if set(a)-allowed:raise ValueError('Unexpected action fields')
    return a


def check_edit(p):
    if set(p)-{'blend_uniform','patches','max_logit_change'}:raise ValueError('Unknown edit parameter')
    number(p.get('blend_uniform',0),0,.5);number(p.get('max_logit_change',.2),0,.2)
    patches=p.get('patches',[])
    if not isinstance(patches,list) or len(patches)>4:raise ValueError('At most four Gaussian patches')
    for q in patches:
        if set(q)=={'u','v','radius','amplitude'}:number(q['u'],0,1);number(q['v'],0,1)
        elif set(q)=={'anchor','radius','amplitude'}:
            if q['anchor'] not in ('load_centroid','support_centroid','load_support_midpoint'):raise ValueError('Unknown patch anchor')
        else:raise ValueError('Patch fields')
        number(q['radius'],.03,.4);number(q['amplitude'],-.2,.2)


@dataclass
class Candidate:
    x:np.ndarray
    density:np.ndarray
    metadata:dict


def adapt_grid(x,nx,ny,model):
    if (nx,ny)==(model.nx,model.ny):return np.asarray(x).copy()
    a=np.asarray(x).reshape((ny,nx),order='F')
    interp=RegularGridInterpolator(((np.arange(ny)+.5)/ny,(np.arange(nx)+.5)/nx),a,bounds_error=False,fill_value=None)
    coordinates=np.c_[1-model.centers[:,1]/model.ny,model.centers[:,0]/model.nx]
    return np.clip(interp(coordinates),model.config.xmin,1.)


def project(model,x):
    return calibrate(model,logit(np.clip(np.asarray(x),model.config.xmin,1-model.config.xmin)))


def reference(model):
    """A shared reference is charged once on this cold-start task, never free."""
    if not hasattr(model,'_report07_reference'):
        model._report07_reference=model.reference_evaluation if hasattr(model,'reference_evaluation') else model.evaluate(model.initial())
    return model._report07_reference


def fixed(model,task,method,llm_grid=None):
    if method in ('A1','A3','B1'):
        if llm_grid is None:raise ValueError('Historical LLM baseline requires explicit model grid calls')
        values=np.asarray(llm_grid(method,task,reference(model) if method=='B1' else None))
        if values.shape!=(10,20) or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):raise ValueError('Invalid historical 10x20 grid')
        interp=RegularGridInterpolator((np.linspace(0,1,10),np.linspace(0,1,20)),logit(np.clip(values,.01,.99)))
        x=calibrate(model,interp(np.c_[1-model.centers[:,1]/model.ny,model.centers[:,0]/model.nx]));return x,dict(method=method)
    if method in ('HC1_B020','RAND_IID_S03'):
        from .vendor_random import generate
        return generate(model,method)
    if method in FIXED and method not in ('GUIDED9_B025','SMOOTH_NOISE05','SMOOTH_NOISE10','STRESS_TRAJ_B025','STRESS_RIDGE_B025','COARSE30_MPC','COARSE80_MPC'):
        pool=teacher_pool(task)
        return decode_fixed(model,task,pool[method])
    from .vendor_extra import generate
    # P1 vendor methods perform their own reference solve. The actual evaluate
    # wrapper counts these attempts; no claimed free/cache cost is subtracted.
    original=model.evaluate
    if hasattr(model,'reference_evaluation'):
        def cached_uniform(x):
            if np.array_equal(np.asarray(x),model.initial()):return model.reference_evaluation
            return original(x)
        model.evaluate=cached_uniform
    try:return generate(model,method)
    finally:model.evaluate=original


def apply_edit(model,x,p):
    check_edit(p);blend=p.get('blend_uniform',0)
    base=(1-blend)*x+blend*model.initial();u=model.centers[:,0]/model.nx;v=model.centers[:,1]/model.ny
    delta=np.zeros_like(base)
    realized=[]
    for q in p.get('patches',[]):
        if 'anchor' in q:
            force=model.force.reshape(-1,2);weights=np.linalg.norm(force,axis=1);loaded=weights>0
            lc=np.average(model.nodes[loaded],axis=0,weights=weights[loaded])/np.array([model.nx,model.ny])
            sc=model.nodes[np.unique(model.fixed//2)].mean(0)/np.array([model.nx,model.ny])
            xy=lc if q['anchor']=='load_centroid' else sc if q['anchor']=='support_centroid' else (lc+sc)/2
            patch=dict(u=float(xy[0]),v=float(xy[1]),radius=q['radius'],amplitude=q['amplitude'])
        else:patch=q
        realized.append(patch);delta+=patch['amplitude']*np.exp(-((u-patch['u'])**2+(v-patch['v'])**2)/(2*patch['radius']**2))
    delta=np.clip(delta,-p.get('max_logit_change',.2),p.get('max_logit_change',.2))
    edited=calibrate(model,logit(np.clip(base,model.config.xmin,1-model.config.xmin))+delta)
    return edited,dict(blend_uniform=blend,realized_patches=realized,raw_logit_delta_max=float(abs(delta).max()),post_projection_density_change=float(abs(edited-base).max()),
                       note='physical-volume projection may add a global logit shift; the local perturbation is bounded before projection')


def initialize(model,task,action,library,protocol='P0',llm_grid=None):
    check_action(action,protocol);kind=action['action'];p=action.get('parameters',{});meta=dict(action=action,library_version=library.manifest['version'])
    if kind=='select_fixed':x,z=fixed(model,task,action['method'],llm_grid);meta['fixed']=z
    elif kind in ('transfer','transfer_edit'):
        x,a=library.load(action['asset_id'],task)
        for field,actual in [('donor_key',a['donor_key']),('donor_method',a['method']),('stage',a['stage'])]:
            if field in action and action[field]!=actual:raise ValueError('Claimed donor/stage differs from actual snapshot')
        for field,actual in [('donor_key',a['donor_key']),('stage',a['stage']),('donor_method',a['method'])]:
            if field in action and action[field]!=actual:raise ValueError('Snapshot/action provenance mismatch')
        x=transform_field(x,a['nx'],a['ny'],action.get('transform','identity'));x=adapt_grid(x,a['nx'],a['ny'],model)
        meta['donor']=a;meta['transform']=action.get('transform','identity')
        if kind=='transfer_edit':x,z=apply_edit(model,project(model,x),p);meta['edit']=z
    elif kind=='edit':
        parent=initialize(model,task,action['base'],library,protocol,llm_grid);x,z=apply_edit(model,parent.x,p);meta.update(parent=parent.metadata,edit=z)
    elif kind=='combine':
        parents=[initialize(model,task,a,library,protocol,llm_grid) for a in action['sources']]
        alpha=p['alpha']
        if 'region' in p:
            r=p['region'];u=model.centers[:,0]/model.nx;v=model.centers[:,1]/model.ny
            alpha=alpha*np.exp(-((u-r['u'])**2+(v-r['v'])**2)/(2*r['radius']**2))
        x=alpha*parents[0].x+(1-alpha)*parents[1].x;meta['sources']=[a.metadata for a in parents]
    else:
        representation=p['representation'];g=p['geometry']
        if representation=='skeleton':
            from initskill.methods.trajectory_skill50_v1.geometry import path_field
            paths=[dict(width_H=g['width_H'],points=[g['nodes'][e[0]],g['nodes'][e[1]]]) for e in g['edges']]
            x=calibrate(model,path_field(model,paths))
        else:x=decode_shape(model,dict(representation=representation,parameters=g))
    x=project(model,x)
    return Candidate(x=x,density=model.physical(x),metadata=meta)


def validate(candidate,model):
    x=candidate.x;rho=model.physical(x)
    if x.shape!=(model.nx*model.ny,) or not np.isfinite(x).all() or np.any(x<model.config.xmin) or np.any(x>1):raise ValueError('Invalid design density')
    if abs(rho.mean()-model.target)>1e-8:raise ValueError('Physical volume constraint failed')
    if not np.allclose(candidate.density,rho,atol=1e-12,rtol=0):raise ValueError('Physical/design density mismatch')
    connected,n=label((rho>.5).reshape((model.ny,model.nx),order='F'))
    diag=dict(grayness=float(np.mean(4*rho*(1-rho))),solid_components=int(n),volume=float(rho.mean()),
              structural_diagnostics_only=True)
    ev=model.evaluate(x)
    diag.update(C0=ev['compliance'],residual=ev['residual'])
    return ev,diag
