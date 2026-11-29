"""Audited feasible-side OC, JSON schema and physical task description."""
import numpy as np
from initskill.physics import SIMP as BaseSIMP


class SIMP(BaseSIMP):
    def update(self,x,ev):
        c=self.config;dc=np.minimum(ev['gradient'],0.)
        lo,hi,feasible=0.,1e9,None
        for _ in range(250):
            mid=.5*(lo+hi)
            new=np.clip(x*np.sqrt(-dc/self.dv/mid),np.maximum(c.xmin,x-c.move),np.minimum(1.,x+c.move))
            if self.physical(new).mean()>self.target:lo=mid
            else:hi,feasible=mid,new
            if (hi-lo)/(hi+lo)<=1e-8 and feasible is not None:return feasible
        raise RuntimeError('Feasible-side OC bisection failed')

def schema(properties):
    return dict(type='json_schema',json_schema=dict(name='initialization',strict=True,
        schema=dict(type='object',properties=properties,required=list(properties),additionalProperties=False)))

def explicit_task(task):
    task=dict(task)
    nx,ny=task['elements_xy']
    def position(node):
        return dict(u=(node//(ny+1))/nx,v=(ny-node%(ny+1))/ny)
    loads={}
    for dof,value in task['forces_sparse']:
        node=int(dof)//2
        loads.setdefault(node,dict(**position(node),fx=0.,fy=0.))['fx' if int(dof)%2==0 else 'fy']+=float(value)
    supports={}
    for dof in task['fixed_dofs']:
        node=int(dof)//2
        supports.setdefault(node,dict(**position(node),ux_fixed=False,uy_fixed=False))['ux_fixed' if int(dof)%2==0 else 'uy_fixed']=True
    task['explicit_loaded_nodes']=list(loads.values())
    task['explicit_support_nodes']=list(supports.values())
    task['dof_definition']='forces_sparse and fixed_dofs use DOF indices, NOT node indices. dof=2*node+axis; axis0=horizontal,axis1=vertical. node=x_index*(ny+1)+row_from_top. Prefer the explicit normalized coordinate lists supplied here.'
    return task
