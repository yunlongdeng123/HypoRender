"""Read source, JSON and text logs only. Run a synthetic CPU fixture of the native size check.
CUDA_VISIBLE_DEVICES='' /root/autodl-tmp/envs/drivingeditor/bin/python -B audit.py
"""
from pathlib import Path
from collections import Counter
import ast, json, hashlib, re, os, math
root=Path(__file__).resolve().parent
A=root.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
B=W/'s1_surface_20261226/D'
R=B/'runtime'
D=W/'s1_d_scale_20261227'
H=W/'s1_d_hires_20261227'
j=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lines=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
build=j(B/'build.json')
cfg=j(R/'config_C.json')
hi=A/H.name
pre=j(hi/'records/preflight.json')
assert all(sha(R/k)==v for k,v in build['files'].items())
assert sha(B/'build.json')==pre['bind']['build'] and sha(R/'config_C.json')==pre['bind']['config']
assert sha(hi/'dual.py')==pre['sources']['dual.py']
out=dict(source=sha(Path(__file__)),build=sha(B/'build.json'),config=sha(R/'config_C.json'),
         sources={k:sha(R/k) for k in ['engine/scene/gaussian_model.py','engine/scene/paper_sgcm.py','base_code/train_pair.py',
                  'base_code/front3_data.py','base_code/confidence.py','code/route.py','code/train.py','code/models.py']},
         dual=sha(hi/'dual.py'),steps={},resets={})
cap=j(B/'job/formal_R/capture_box_initialization.json')
road=j(R/'evidence/road_initialization_latest.json')
with (R/'inputs/points3d.ply').open('rb') as f:
    n=int(re.search(rb'element vertex (\d+)',f.read(300)).group(1))
out['init']={**{k:cap[k] for k in ('rows_before','removed','rows_after','roads_retained')},
             'ply_rows':n,**{k:road[k] for k in ('original_static_kept','original_static_excluded','observed_road_seeds')}}
raw=out['init']; raw['after_dynamic_distance']=raw['original_static_kept']+raw['original_static_excluded']
assert raw['original_static_kept']+raw['observed_road_seeds']==raw['rows_before'] and raw['removed']+raw['rows_after']==raw['rows_before']
def summary(tag,p,log,begin,end,initial):
    rows=lines(p/'steps.jsonl')
    assert [r['step'] for r in rows]==list(range(begin,end+1))
    if begin>5000:assert sha(p/'steps.jsonl')==j(p.parent/'complete.json')['log']
    generic={r['step']:r for r in map(json.loads,re.findall(r'TOPOLOGY (\{.*?\})',log.read_text(errors='replace'))) if r['branch']=='static'}
    sg={r['step']:r for r in lines(p/'sgcm.jsonl')}
    assert list(generic)==[t for t in range(begin,end+1) if 500<t<15000 and t%100==0]
    assert list(sg)==[t for t in range(begin,end+1) if 500<=t<15000 and t%100==50]
    count=initial
    extra=0
    for r in rows:
        t=r['step']
        if t in generic:
            assert count==generic[t]['before']; count=generic[t]['after']
        if t in sg:
            assert count==sg[t]['points_before']
            assert sg[t]['points_after']>=r['static_points']
            extra+=sg[t]['points_after']-r['static_points']
            count=r['static_points']
        assert count==r['static_points']
        assert r['raw']%5!=4 and not r['stats'].get('surface_free_loss')
    by_cam={}
    for cam in sorted(set(r['camera_name'] for r in rows)):
        obs=[r for r in rows if r['camera_name']==cam]
        stats=[r['stats'] for r in obs]
        by_cam[cam]=dict(steps=len(obs),raw=len(set(r['raw'] for r in obs)),
                         surface_updates=sum(s.get('surface_target',0)>0 for s in stats),
                         added_pixels=sum(s.get('road_added_pixels',0) for s in stats),
                         surface_targets=sum(s.get('surface_target',0) for s in stats),
                         front_road_updates=sum('road_front_occupancy' in s for s in stats),
                         static_depth_updates=sum('static_depth_loss' in s for s in stats),
                         free_space_updates=sum(bool(s.get('surface_free_loss')) for s in stats),
                         around_044={i:sum(r['raw']==i for r in obs) for i in range(40,49)})
    s={k:sum(r[k] for r in sg.values()) for k in ('cloned','split_parents','pruned')}
    net=sum(r['after']-r['before'] for r in generic.values())
    assert initial+net+s['cloned']+s['split_parents']-s['pruned']-extra==count
    out['steps'][tag]=dict(initial=initial,final=count,first=begin,last=end,steps_sha=sha(p/'steps.jsonl'),
        log_sha=sha(log),sgcm_sha=sha(p/'sgcm.jsonl'),generic_events=len(generic),generic_net=net,
        generic_screen_check_calls=sum(t>3000 for t in generic),sgcm_events=len(sg),sgcm=s,
        post_sgcm_tiny_opacity_removed=extra,by_camera=by_cam)
    return count
n2=summary('common_2k',B/'job/formal_R',B/'job/formal_R/run.log',1,2000,raw['rows_after'])
n5=summary('common_5k',B/'job/formal_SH',B/'job/formal_SH/run.log',2001,5000,n2)
n10=summary('common_10k',D/'10k/job/formal_SH',D/'10k/job/10k.log',5001,10000,n5)
for k,w in [('D15',D),('H15',H)]:
    summary(k,w/'15k/job/formal_SH',w/'15k/job/15k.log',10001,15000,n10)
    ev=j(hi/'records/H15/training.json')['events'][k]
    out['resets'][k]=[{n:s[n] for n in ('stage','step','max_opacity','static')} for s in ev if s['step']==12000]
print(out['init'])
for l,r in out['steps'].items(): print(l,{k:v for k,v in r.items() if k!='by_camera' and not k.endswith('sha')})
print(out['steps']['H15']['by_camera'])
# Import only the relevant source bodies. No scene states or training environment are loaded.
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch
from torch import nn
torch.set_num_threads(1)
torch.manual_seed(0)
net=R/'engine/scene/gaussian_model.py'
code=net.read_text().replace("device='cuda'","device='cpu'").replace('device="cuda"','device="cpu"').replace('torch.cuda.empty_cache()', 'pass')
cls=next(n for n in ast.parse(code).body if isinstance(n,ast.ClassDef) and n.name=='GaussianModel')
names='get_xyz get_scaling get_scaling_t get_inst_velocity get_opacity get_t _prune_optimizer cat_tensors_to_optimizer prune_points densification_postfix densify_and_clone densify_and_split densify_and_prune'.split()
cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(cls.body)==len(names)
# Zero motion, unit quaternion and no optional per-row lineage, cameras, actor or birth guards.
def build_rotation(q):
    return torch.eye(3)[None].repeat(len(q),1,1)
def lineage_after_append(*args): pass
def lineage_after_prune(*args): pass
exec(compile(ast.Module(body=[cls],type_ignores=[]),str(net),'exec'))
@torch.no_grad()
def probe(prune_only):
    m=GaussianModel()
    m.t_grad=False
    m.no_time_split=True
    m.contract=cfg['contract']
    m.percent_dense=cfg['percent_dense']
    m.big_point_threshold=cfg['big_point_threshold']
    m.scaling_activation=m.scaling_t_activation=torch.exp
    m.scaling_inverse_activation=m.scaling_t_inverse_activation=torch.log
    m.opacity_activation=torch.sigmoid
    m.velocity_decay=0.
    m.T=1.
    params=dict(xyz=torch.zeros((5,3)),f_dc=torch.arange(5.)[:,None,None],
        f_rest=torch.zeros((5,1,1)),opacity=torch.logit(torch.tensor([.5,.5,.002,.5,.5]))[:,None],
        scaling=torch.log(torch.tensor([.002,.002,.002,.12,.002])[:,None].repeat(1,3)),
        rotation=torch.tensor([[1.,0,0,0]]).repeat(5,1),t=torch.zeros((5,1)),scaling_t=torch.zeros((5,1)),velocity=torch.zeros((5,3)))
    groups=[]
    for n,v in params.items():
        p=nn.Parameter(v)
        p.grad=torch.ones_like(p)
        setattr(m,dict(f_dc='_features_dc',f_rest='_features_rest').get(n,'_'+n),p)
        groups.append(dict(name=n,params=[p]))
    m.optimizer=torch.optim.Adam(groups,lr=.001)
    m.xyz_gradient_accum=torch.tensor([[0.],[0.],[0.],[0.],[.001]])
    m.t_gradient_accum=torch.zeros((5,1))
    m.denom=torch.ones((5,1))
    m.max_radii2D=torch.tensor([50.,2.,2.,2.,2.])
    threshold=cfg['size_threshold']//cfg['resolution_scales'][0]
    m.densify_and_prune(cfg['densify_grad_threshold'],cfg['thresh_opa_prune'],1.,threshold,cfg['densify_grad_t_threshold'],prune_only=prune_only)
    ids=m._features_dc[:,0,0].tolist()
    return dict(surviving_tags=ids,radii=m.max_radii2D.tolist(),grad_is_none=m._xyz.grad is None)
standard=probe(False)
control=probe(True)
assert standard['surviving_tags']==[0,1,4,4] and control['surviving_tags']==[1,4]
out['cpu_radius_probe']={'standard':standard,'prune_only_counterfactual':control,'screen_limit_px':5,
    'tags':{'0':'50px radius, ordinary world size','1':'small','2':'opacity 0.002','3':'world sigma 0.12','4':'clone candidate'},
    'scope':'Synthetic CPU probe of GaussianModel source with identity rotations and disabled lineage hooks. No checkpoint or scene updates.'}
print(out['cpu_radius_probe'])
(root/'training.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')

