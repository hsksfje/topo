"""Training-only structure library, P0/P1 block retrieval and actual gain memory."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import DATA,ROOT,read,rows,dump,digest,sha,append,number

TRANSFORMS=('identity','r90','r180','r270','mirror_x','mirror_y','transpose','antitranspose')
MATRICES=(np.eye(2),np.array([[0,-1],[1,0]]),-np.eye(2),np.array([[0,1],[-1,0]]),
          np.diag([-1,1]),np.diag([1,-1]),np.array([[0,1],[1,0]]),np.array([[0,-1],[-1,0]]))


def physical(row, *, dataset_root=None):
    root = DATA if dataset_root is None else Path(dataset_root)
    arrays={}
    for k in ('forces','normals','target_vf'):
        p=root/row['assets'][k]['path']
        if sha(p)!=row['assets'][k]['sha256']:raise ValueError('Physical asset changed')
        arrays[k]=np.load(p,allow_pickle=False)
    f,b=arrays['forces'],arrays['normals'];nx,ny=row['nx'],row['ny']
    if f.shape!=b.shape or f.shape!=(nx+1,ny+1,2):raise ValueError('Unsupported physical array dimensions')
    li=np.argwhere(np.any(f!=0,axis=2));si=np.argwhere(np.any(b!=0,axis=2))
    vf=float(arrays['target_vf'].item())
    if abs(vf-row['volume_fraction'])>1e-12:raise ValueError('Volume manifest mismatch')
    return dict(task_key=row['task_key'],group_id=row['group_id'],role=row['role'],elements_xy=[nx,ny],
                volume_fraction=vf,load_xy=(li/np.array([nx,ny])).tolist(),forces=f[li[:,0],li[:,1]].tolist(),
                support_xy=(si/np.array([nx,ny])).tolist(),support_axes=b[si[:,0],si[:,1]].astype(int).tolist())


def transform_physics(p,name):
    if name not in TRANSFORMS:raise ValueError('Unregistered transform')
    m=MATRICES[TRANSFORMS.index(name)];result=dict(p)
    for k in ('load_xy','support_xy'):result[k]=((np.asarray(p[k])-.5)@m.T+.5).tolist()
    result['forces']=(np.asarray(p['forces'])@m.T).tolist()
    result['support_axes']=(np.asarray(p['support_axes'])@np.abs(m).T).astype(int).tolist()
    return result


def transform_field(x,nx,ny,name):
    if name not in TRANSFORMS:raise ValueError('Unregistered field transform')
    if nx!=ny and name not in ('identity','mirror_x','mirror_y','r180'):raise ValueError('Axis exchange requires square domain')
    a=np.asarray(x).reshape((ny,nx),order='F')
    fn=dict(identity=lambda a:a,r90=lambda a:np.rot90(a),r180=lambda a:np.rot90(a,2),r270=lambda a:np.rot90(a,3),
            mirror_x=lambda a:a[:,::-1],mirror_y=lambda a:a[::-1,:],transpose=lambda a:a[::-1,::-1].T,
            antitranspose=lambda a:a.T)
    return fn[name](a).copy().ravel(order='F')


def feature_blocks(p,mechanics=None):
    xy=np.asarray(p['load_xy']);f=np.asarray(p['forces'],float);sx=np.asarray(p['support_xy']);axes=np.asarray(p['support_axes'],float)
    weights=np.linalg.norm(f,axis=1);total=weights.sum();f=f/max(total,1e-30);w=weights/max(total,1e-30)
    lc=np.sum(xy*w[:,None],axis=0);sc=sx.mean(axis=0);arm=xy-sc;delta=lc-sc
    def moments(points,weight):
        c=(points*weight[:,None]).sum(0);d=points-c
        return [*c,*np.sum(d*d*weight[:,None],axis=0),float(np.sum(d[:,0]*d[:,1]*weight))]
    support=[]
    for axis in range(2):
        pts=sx[axes[:,axis]!=0]
        support += [len(pts),*(moments(pts,np.full(len(pts),1/len(pts))) if len(pts) else [0.]*5)]
    relation=[*delta,float(np.linalg.norm(xy[:,None]-sx[None],axis=2).min()),
              float(np.linalg.norm(sx[:,None]-sx[None],axis=2).max()),float(np.sum(arm[:,0]*f[:,1]-arm[:,1]*f[:,0]))]
    blocks=dict(load=np.array([len(xy),*moments(xy,w),*f.sum(0),*np.sum(f*f,axis=0),np.sum(f[:,0]*f[:,1])]),
                support=np.array(support,float),relation=np.array(relation),vf=np.array([p['volume_fraction']]))
    if mechanics is not None:blocks['mechanics']=np.asarray(mechanics['vector'],float)
    return blocks


def online_features(p,mechanics=None):
    b=feature_blocks(p);f=np.asarray(p['forces']);sx=np.asarray(p['support_xy']);xy=np.asarray(p['load_xy']);arm=xy-sx.mean(0)
    result=dict(volume_fraction=p['volume_fraction'],load_nodes=len(xy),support_nodes=len(sx),
                load_support_nearest=b['relation'][2],support_diameter=b['relation'][3],
                force_horizontal_share=float(np.sum(f[:,0]**2)/np.sum(f*f)),
                normalized_net_moment_abs=float(abs(np.sum(arm[:,0]*f[:,1]-arm[:,1]*f[:,0]))/np.linalg.norm(f,axis=1).sum()))
    if mechanics is not None:result.update(mechanics['features'])
    return result


class Library:
    def __init__(self,path):
        self.path=Path(path);self.manifest=read(self.path/'manifest.json');self.tasks=read(self.path/'tasks.json');self.assets=read(self.path/'assets.json')
        for n in ('tasks.json','assets.json'):
            if sha(self.path/n)!=self.manifest['sha256'][n]:raise ValueError('Library modified')
    @classmethod
    def build(cls,path,allowed_groups=None):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        if (path/'manifest.json').exists():
            lib=cls(path)
            if allowed_groups is not None and set(lib.tasks)!=set(r['task_key'] for r in rows(DATA/'manifests/train1000.jsonl') if r['group_id'] in allowed_groups):raise ValueError('Fold library mismatch')
            return lib
        allrows=rows(DATA/'manifests/train1000.jsonl');selected=[r for r in allrows if allowed_groups is None or r['group_id'] in allowed_groups]
        if not selected:raise ValueError('Empty training library')
        tasks={r['task_key']:dict(physical=physical(r),row=r) for r in selected}
        catalog={r['task_id']:r for r in rows(ROOT/'catalog/trajectory_index.jsonl') if r['variant']=='default' and r['method']=='U'}
        assets={}
        for key,t in tasks.items():
            r=catalog.get('META64_'+t['row']['source_task_id'])
            if not r or not r.get('history'):continue
            hpath=ROOT/r['history']
            if not hpath.is_file():continue
            h=read(hpath)
            if not h or h[-1]['step']!=r['stop_step']:continue
            for stage,field in (('x0','state0'),('x50','state50'),('end','final_state')):
                rel=r.get(field)
                if not rel or not (ROOT/rel).is_file():continue
                with np.load(ROOT/rel,allow_pickle=False) as a:
                    if 'x' not in a or a['x'].shape!=(4096,) or not np.isfinite(a['x']).all():continue
                step=0 if stage=='x0' else 50 if stage=='x50' else r['stop_step']
                aid=digest([key,'default','U',stage,rel])[:24]
                assets[aid]=dict(id=aid,donor_key=key,group_id=t['physical']['group_id'],method='U',stage=stage,step=step,
                    status=r['status'] if stage=='end' else 'intermediate',source_run='default/'+str(r.get('source')),
                    history=r['history'],history_sha256=sha(hpath),path=rel,sha256=sha(ROOT/rel),nx=64,ny=64,density_kind='design_x',
                    coordinate_order='x-major; row0 top; y-up physical coordinates',offline_updates=step)
        dump(path/'tasks.json',tasks);dump(path/'assets.json',assets)
        dump(path/'manifest.json',dict(version=digest([sorted(tasks),assets]),training_tasks=len(tasks),
             sha256={n:sha(path/n) for n in ('tasks.json','assets.json')},source_index_sha256=sha(ROOT/'catalog/trajectory_index.jsonl')))
        return cls(path)
    def eligible(self,excluded_keys=(),excluded_groups=(),stages=('x50','end')):
        banned=set(excluded_keys);groups=set(excluded_groups);by=defaultdict(set)
        for a in self.assets.values():
            if a['donor_key'] not in banned and a['group_id'] not in groups:by[a['donor_key'],a['source_run']].add(a['stage'])
        keys={k for k,ss in by.items() if set(stages)<=ss}
        return [a for a in self.assets.values() if (a['donor_key'],a['source_run']) in keys and a['stage'] in stages]
    def extend(self,path,training_runs):
        """Create a NEW immutable library version from actual saved early states."""
        path=Path(path);assets=dict(self.assets)
        for key,folder in training_runs.items():
            if key not in self.tasks:raise ValueError('Only training donors can extend library')
            folder=Path(folder);result=read(folder/'result.json');history=read(folder/'history.json')
            if not history or history[-1]['step']!=result['stop_step']:raise ValueError('Donor endpoint identity mismatch')
            nx,ny=self.tasks[key]['physical']['elements_xy'];source=str(folder.resolve())
            for stage,step in [(f'x{s}',s) for s in (0,5,10,20,30,50)]+[('end',result['stop_step'])]:
                file=folder/('state_final.npz' if stage=='end' else f'state_{step:04d}.npz')
                if not file.exists():continue
                with np.load(file,allow_pickle=False) as a:
                    if 'x' not in a or a['x'].shape!=(nx*ny,) or 'step' not in a or int(a['step'])!=step:raise ValueError('Checkpoint does not contain the declared real step')
                ident=digest([key,source,stage,sha(file)])[:24]
                assets[ident]=dict(id=ident,donor_key=key,group_id=self.tasks[key]['physical']['group_id'],method='U',stage=stage,step=step,
                    status=result['status'] if stage=='end' else 'intermediate',source_run=source,path=str(file.resolve()),sha256=sha(file),
                    history=str((folder/'history.json').resolve()),history_sha256=sha(folder/'history.json'),nx=nx,ny=ny,density_kind='design_x',
                    coordinate_order='x-major; row0 top; y-up physical coordinates',offline_updates=result['stop_step'])
        path.mkdir(parents=True,exist_ok=True);dump(path/'tasks.json',self.tasks);dump(path/'assets.json',assets)
        dump(path/'manifest.json',dict(version=digest([sorted(self.tasks),assets]),training_tasks=len(self.tasks),parent=self.manifest['version'],
             sha256={n:sha(path/n) for n in ('tasks.json','assets.json')}))
        return Library(path)
    def load(self,asset_id,receiver):
        if asset_id not in self.assets:raise ValueError('Unknown snapshot')
        a=self.assets[asset_id]
        if a['donor_key']==receiver['task_key'] or a['group_id']==receiver['group_id']:raise ValueError('Same-task/group donor prohibited')
        if sha(ROOT/a['path'])!=a['sha256']:raise ValueError('Snapshot modified')
        with np.load(ROOT/a['path'],allow_pickle=False) as d:x=d['x'].copy()
        return x,a


class Retriever:
    def __init__(self,library,mechanics=None):
        self.library=library;self.mechanics=mechanics or {};self.scale={};self._blocks={}
        bs=[feature_blocks(t['physical'],self.mechanics.get(k)) for k,t in library.tasks.items()]
        for block in bs[0]:
            if all(block in b for b in bs):self.scale[block]=np.maximum(np.std([b[block] for b in bs],axis=0),1e-8)
    def retrieve(self,query,k=3,protocol='P0',observation=None,excluded_keys=(),excluded_groups=(),selector='nearest',align=True,seed=0):
        if protocol not in ('P0','P1') or protocol=='P1' and observation is None:raise ValueError('Missing P1 observation')
        assets=self.library.eligible([query['task_key'],*excluded_keys],[query['group_id'],*excluded_groups])
        qualified={(a['donor_key'],a['source_run']) for a in assets}
        assets=[a for a in self.library.assets.values() if (a['donor_key'],a['source_run']) in qualified and a['stage'] in ('x5','x10','x20','x30','x50','end')]
        keys=sorted({a['donor_key'] for a in assets});qb=feature_blocks(query,observation if protocol=='P1' else None);found=[]
        for key in keys:
            p=self.library.tasks[key]['physical'];best=None
            for tr in TRANSFORMS if align and protocol=='P0' else ('identity',):
                cache_key=(key,tr,protocol)
                if cache_key not in self._blocks:self._blocks[cache_key]=feature_blocks(transform_physics(p,tr),self.mechanics.get(key) if protocol=='P1' else None)
                b=self._blocks[cache_key]
                if protocol=='P1' and 'mechanics' not in b:continue
                pieces={n:float(np.mean(((qb[n]-b[n])/self.scale[n])**2)) for n in qb if n in self.scale and n in b}
                if protocol=='P1' and 'mechanics' not in pieces:continue
                dist=sum(pieces.values())/max(len(pieces),1)
                candidate=dict(donor_key=key,distance=dist,transform=tr,blocks=pieces,assets=[a['id'] for a in assets if a['donor_key']==key])
                if best is None or dist<best['distance']:best=candidate
            if best:found.append(best)
        if selector=='vf_random':
            pool=sorted(found,key=lambda a:(abs(self.library.tasks[a['donor_key']]['physical']['volume_fraction']-query['volume_fraction']),a['donor_key']))[:max(10,k)]
            rng=np.random.default_rng(seed);rng.shuffle(pool);return pool[:k]
        if selector!='nearest':raise ValueError('Unknown retrieval selector')
        return sorted(found,key=lambda a:(a['distance'],a['donor_key']))[:k]


class GainMemory:
    def __init__(self,path,library):
        self.path=Path(path);self.library=library
        blocks=[feature_blocks(t['physical']) for t in library.tasks.values()]
        self.scale={k:np.maximum(np.std([b[k] for b in blocks],axis=0),1e-8) for k in blocks[0]} if blocks else {}
    def records(self):return rows(self.path) if self.path.exists() else []
    def family(self,action):
        value={k:action.get(k) for k in ('action','stage','transform','selector','parameters','donor_method')}
        asset=self.library.assets.get(action.get('asset_id'))
        if asset is not None:value.update(source_run=asset['source_run'],checkpoint_step=asset['step'])
        return value
    def add(self,record):
        if record['receiver_key'] not in self.library.tasks or record['donor_key'] not in self.library.tasks:raise ValueError('Non-training gain record')
        if record['receiver_key']==record['donor_key'] or self.library.tasks[record['receiver_key']]['physical']['group_id']==self.library.tasks[record['donor_key']]['physical']['group_id']:raise ValueError('Gain task leakage')
        if record['candidate']['status']!='converged' and record['candidate'].get('Cfinal') is not None:raise ValueError('Censored Cfinal')
        old={r['id']:r for r in self.records()}
        if record['id'] in old:
            if digest(record)!=digest(old[record['id']]):raise ValueError('Changed transfer outcome')
            return
        append(self.path,record)
    def estimate(self,query,action,allowed_groups=None):
        # Stage alone is never an action identity. Full transform/edit/policy
        # family and donor method are preserved; donor distance also enters weights.
        family=self.family(action)
        rr=[r for r in self.records() if r['action_family']==family]
        if allowed_groups is not None:rr=[r for r in rr if r['receiver_group'] in allowed_groups and r['donor_group'] in allowed_groups]
        if not rr:return dict(status='unknown',support=0)
        group_counts=defaultdict(int)
        for r in rr:group_counts[r['receiver_group']]+=1
        q=feature_blocks(query);vals=[]
        for r in rr:
            b=feature_blocks(self.library.tasks[r['receiver_key']]['physical'])
            d=sum(float(np.mean(((q[k]-b[k])/self.scale[k])**2)) for k in q)
            donor=action.get('donor_key')
            if donor in self.library.tasks:
                db=feature_blocks(self.library.tasks[donor]['physical']);rb=feature_blocks(self.library.tasks[r['donor_key']]['physical'])
                d+=sum(float(np.mean(((db[k]-rb[k])/self.scale[k])**2)) for k in db)
            vals.append((-d-np.log(group_counts[r['receiver_group']]),r))
        weights=np.array([w for w,r in vals]);weights=np.exp(weights-weights.max());weights/=weights.sum()
        paired=[(w,r) for w,r in vals if r['comparison']['both_converged']]
        result=dict(status='estimated',support=len(rr),independent_support=len(group_counts),convergence_probability=float(sum(w*(r['candidate']['status']=='converged') for w,(_,r) in zip(weights,vals))),
                    failure_probability=float(sum(w*(r['candidate']['status']=='failed') for w,(_,r) in zip(weights,vals))),
                    censored_probability=float(sum(w*(r['candidate']['status']=='censored') for w,(_,r) in zip(weights,vals))),support_ids=[r['id'] for _,r in vals])
        for field in ('delta_Nconv','gain_Cfinal_pct'):
            if not paired:result[field]=None;continue
            ws=np.array([w for w,r in paired]);ws=np.exp(ws-ws.max());ws/=ws.sum();x=np.array([r['comparison'][field] for w,r in paired]);mean=float(ws@x)
            grouped=defaultdict(list)
            for w,(_,r),value in zip(ws,paired,x):grouped[r['receiver_group']].append((w,value))
            gw=np.array([sum(w for w,v in g) for g in grouped.values()]);gx=np.array([sum(w*v for w,v in g)/sum(w for w,v in g) for g in grouped.values()])
            neff=1/float(gw@gw);result[field]=mean
            result[field+'_standard_error']=float(np.sqrt(gw@((gx-mean)**2))*np.sqrt(gw@gw)) if neff>=2 else None
            result[field+'_effective_tasks']=neff
        result['paired_support']=len(paired)
        result['paired_independent_support']=len({r['receiver_group'] for w,r in paired})
        return result
