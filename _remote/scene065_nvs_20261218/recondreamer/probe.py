"""Local CPU interface, gradient isolation, pose-bypass and exact replay tests."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from s1_residual import S1Residual, Support, loss, select_rows

HERE=Path(__file__).resolve().parent
MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
def read(name):
    return json.loads((HERE/name).read_bytes())

def require(b,msg):
    if not b:raise RuntimeError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Fixture:
    """One 3D sample per pixel. Only the expected S1 renderer interface is exercised."""
    def __init__(self,scale):
        self.scale=scale
        self.xyz=torch.rand(12,3)*scale*25
        self.rgb=torch.rand(12,3)*.5+.2
        self.static,self.dynamic=self.rows(0,10),self.rows(10,12)
    def rows(self,a,b):
        q=self.xyz[a:b]
        f=torch.zeros(len(q),23)
        f[:,-2]=q[:,2]
        f[:,-1]=1
        return dict(means3D=q,colors_precomp=self.rgb[a:b],features=f)
    def states(self,cam):
        return self.static,self.dynamic
    def env(self,x):
        return torch.zeros_like(x)
    def _pass(self,cam,merged):
        rgb=merged['colors_precomp'].T.reshape(3,3,4)
        z=merged['features'][:,-2].reshape(1,3,4)
        require(torch.allclose(z.flatten(),merged['means3D'][:,2]),'stale camera z')
        return rgb,None,z,torch.ones_like(z),None,None,None
    def render(self,cam,aux=False):
        rgb,_,z,a,*_=self._pass(cam,merge(*self.states(cam)))
        return dict(render=rgb,depth=z,alpha=a)


def merge(s,d):
    return {k:torch.cat([s[k],d[k]]) for k in s}


def modules_grad(net):
    return [sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
            for m in (net.position,net.color)]


def check_rows(cam,scale):
    xyz=torch.tensor([[0.,0.,2.],[2.,0.,2.],[4.,0.,2.],[6.,0.,2.],[8.,0.,2.]])*scale
    rig={}
    for name in ('front','front_left','front_right'):
        r=dict(camera=name,raw=cam.raw,K=torch.eye(3),valid=torch.ones((1,5),dtype=torch.bool),
               z_m=torch.full((1,5),2.),forbid=torch.zeros(1,5,dtype=torch.bool),
               ground=torch.zeros(1,5,dtype=torch.bool))
        r['ground'][0,0]=True
        r['forbid'][0,2]=name=='front_right'
        r['z_m'][0,4]=12.
        rig[name]=(cam,r)
    rows=select_rows(xyz,scale,rig,[1],torch.ones(len(xyz),dtype=torch.bool))
    require(rows.static.tolist()==[True,True,False,True,False] and
            rows.geometric.tolist()==[False,False,False,True,False],'inconsistent tri-view rows')
    require(not select_rows(xyz,scale,rig,[1]).geometric.any(),'failed to freeze unclassified ground')


def main():
    torch.manual_seed(77)
    torch.set_num_threads(1)
    inv,depth=read('counts.json'),read('support.json')
    require(inv["checkpoint"]==MODEL==depth["model"] and len(depth['rows'])==12,'scene binding')
    require(all(r['masked_depth_overlap_px']==0 for r in depth['rows']),"invalid static masks")
    require(all(r['ped31_veto_xyxy_exclusive'] for r in depth['rows'] if r['camera']=='front' and
                r['raw'] in [51,58]),"pedestrian mask")
    fixture=Fixture(inv['model_scale'])
    cam=SimpleNamespace(raw=58,world_view_transform=torch.eye(4),
                        get_world_directions=lambda _:torch.zeros(3,3,4))
    check_rows(cam,fixture.scale)
    support=Support(torch.arange(10)<8,torch.arange(10)<4,(torch.arange(10)>=4)&(torch.arange(10)<8))
    mask=(torch.arange(12)<10).reshape(3,4)
    blocked=~mask
    geom=dict(valid=mask,ground=(torch.arange(12)<4).reshape(3,4),forbid=blocked,
              z_m=fixture.xyz[:,2].reshape(3,4)/fixture.scale+.20)
    rgb=fixture.rgb.T.reshape(3,3,4)+.03
    base=fixture.render(cam)
    delta=[0.,-1.,0.]
    def check_bypass():
        cur=net.render(fixture,cam,merge,support,[0,0,0],58,'eval')
        require(all(torch.equal(cur[k],base[k]) for k in base),'bypass')
    net=S1Residual()
    first=net.render(fixture,cam,merge,support,delta,58,'eval')
    require(all(torch.equal(first[k],base[k]) for k in base),'initial equality')
    opt=torch.optim.Adam(net.parameters(),lr=1.e-3)
    def run_step():
        costs={}
        for r in ('depth','rgb'):
            opt.zero_grad(set_to_none=True)
            out=net.render(fixture,cam,merge,support,delta,58,r)
            cost=loss(out,fixture.scale,r,geom,rgb,mask)
            cost.backward()
            g=modules_grad(net)
            require(g[0]>0 and g[1]==0 if r=='depth' else g[0]==0 and g[1]>0,'cross-gradient')
            costs[r]=dict(loss=float(cost.detach()),grad_l1_xyz_color=g)
            opt.step()
        return costs
    first_step=run_step()
    saved=copy.deepcopy((net.state_dict(),opt.state_dict()))
    step=run_step()
    final=copy.deepcopy(net.state_dict())
    net=S1Residual()
    net.load_state_dict(saved[0])
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    opt.load_state_dict(saved[1])
    require(step==run_step() and all(torch.equal(v,final[k]) for k,v in net.state_dict().items()),
            "non-deterministic replay")
    check_bypass()
    out=net.render(fixture,cam,merge,support,delta,58,'eval')
    changed=(out['render']!=base['render']).any(0).flatten()
    moved=(out['depth']!=base['depth']).flatten()
    require(changed[:8].all() and not changed[8:].any() and moved[4:8].all()
            and not moved[:4].any() and not moved[8:].any(),'row leakage')
    rejected=[]
    for key,approved in [('empty',mask&False),('absent',None),('dynamic',blocked)]:
        try:loss(out,fixture.scale,'rgb',geom,rgb,approved)
        except ValueError:rejected.append(key)
    require(len(rejected)==3,'teacher accepted without independent support')
    return dict(adapter_sha256=sha(HERE/'s1_residual.py'),checkpoint=MODEL,torch=str(torch.__version__),
                scope='PyTorch CPU fixture, synthetic tensors with S1 renderer interface and real 35K scale.',
                actual_s1_gpu_render=False,official_reproduction=False,production_updates=0,
                step1=first_step,step2=step,zero_initial_delta=True,logged_pose_exact=True,
                xyz_road_changes=0,untrusted_changes=0,dynamic_changes=0,
                row_policy_veto=True,unknown_geometry_frozen=True,
                no_cross_gradient=True,adam_replay_exact=True,rejected=rejected,source_receipts={
                    k:sha(HERE/k) for k in ('counts.json','support.json')})

if __name__=='__main__':
    print(json.dumps(main(),indent=1))
