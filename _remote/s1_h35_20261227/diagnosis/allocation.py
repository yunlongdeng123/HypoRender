"""CPU-only allocation and canonical support audit. Exports histograms and scalars, not parameters."""
from pathlib import Path
import gzip,io,gc,hashlib,sys,os,json,subprocess
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'scale_z/views'))
import bindings as b
from bindings import read,save,sha,W,J
import torch
import numpy as np
from scipy.special import expit
from scipy.spatial import cKDTree
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
p='/root/autodl-tmp/envs/hyporender-cpu/bin/python'
om=W/'scene065_consistency_20261221/omni'
tracks=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065/instances/instances_info.json'
job=J/'coord/trials/z1/job'
fac=np.linalg.norm(np.loadtxt(b.R/'inputs/transform_matrix.txt')[:3,0])
links={'a3':('FDoqPvKui7wiOzIdTqqYiw',4),'a17':('YvA59bBZRRmPjWGrqz0zGg',18)}
inst=read(tracks)
def init():
    verify=here/'surface/surface.py'
    local=np.load(io.BytesIO(subprocess.check_output([p,'-Bu',str(verify),'--source'])))
    targets={}
    for alias,(track,t) in links.items():
        item,=[(int(i),val['frame_annotations']) for i,val in inst.items() if val['id']==track]
        ident,ann=item
        points={}
        for m in b.idx['rows']:
            if not (m['actor']==alias and m['usable']>=30):continue
            assert m['tag']==t
            raw=m['raw'];idx=ann['frame_idx'].index(raw)
            a=np.array(ann['obj_to_world'][idx])
            d=read(b.C/'scene/observations/observations'/f'{raw:03}.json')
            q,=[x for x in d['boxes'] if x['track']==track]
            mat=np.array(q['world_from_actor']).reshape(4,4)
            mat[2,3]-=read(b.OFFSET)['dz_m'][raw]
            assert abs(a-mat).max()<1.e-6
            points[m['name']]=local[m['name']]
        targets[alias]=(t,ident,np.vstack(list(points.values())))
    return targets
def path(step):
    return {2000:job/'formal_R',5000:job/'formal_SH'}.get(step,J/'scale_z'/str(step)/'run')
def topo(step):
    files=[path(n)/'steps.jsonl' for n in [2000,*range(5000,step+1,5000)]]
    logs=[r for f in files for r in map(json.loads,f.open())]
    assert len(logs)==step and all(i==r['step'] for i,r in enumerate(logs,1))
    ev=[(i+1,r['dynamic_points']) for i,r in enumerate(logs) if i==0 or logs[i-1]['dynamic_points']!=r['dynamic_points']]
    assert ev[-1]==(1200,997952)
    sig=job/'formal_R.log'
    log=[json.loads(l.split('TOPOLOGY ')[-1]) for l in sig.open() if 'TOPOLOGY {' in l and '"branch": "dynamic"' in l]
    assert [(r['step'],r['after']) for r in log]==ev[1:]
    fit=b.R/'base_code/train_pair.py';src=fit.read_text()
    assert 'step<until and len(model.get_xyz)<cap' in src
    assert 'args.dynamic_densify_until_num_points=1000000-2048' in (b.R/'code/train.py').read_text()
    ids=read(b.R/'config_C.json')['dynamic_actor_ids']
    def count(t):
        f=b.R/'inputs'/('points3d_dynamic_%03d.ply'%t)
        with f.open('rb') as g:
            for line in g:
                if line.startswith(b'element vertex '):return int(line.split()[2])
        raise ValueError(t)
    initial={f'a{t-1}':count(t) for t in ids}
    assert sum(initial.values())==ev[0][1]
    return dict(timeline=ev,initial=initial,source=sha(fit),train=sha(b.R/'code/train.py'),logs=[sha(f) for f in files],formal=sha(sig))
def quant(x):
    return np.round(np.percentile(x,[10,50,90]),5).tolist() if len(x) else None
def hist(x,w=None):
    # Top-down summary, 10 cm per bin. No point or beam sequence exported.
    h=np.histogram2d(x[:,1],x[:,0],bins=(26,54),range=((-1.3,1.3),(-2.7,2.7)),weights=w)[0]
    return np.round(h[::-1],1).tolist()
def density(x,op,sd,gt):
    sel=op>=1./255
    radii=sd.max(1)
    out=dict(total=len(x),active=int(sel.sum()),alpha_mass=round(float(op.sum()),3),opacity=quant(op),radius_cm=quant(radii[sel]*100),
         occupied=int((histogram(x[sel])>0).sum()),weight=hist(x,op.astype(float)),near={})
    for limit in (1./255,.05,.25,.5):
        use=op>=limit
        if not use.any():continue
        tree=cKDTree(x[use]);dist,which=tree.query(gt)
        close=cKDTree(gt).query(x[use])[0]<=.10
        out['near'][str(limit)]=dict(n=int(use.sum()),within10=int(close.sum()),near_centres_radius_cm=quant(radii[use][close]*100),
          nearest_cm=quant(dist*100),lidar_within5=int((dist<=.05).sum()),lidar_within10=int((dist<=.10).sum()))
    return out
def histogram(x):return np.asarray(hist(x))
def omni(targets):
    m=om/'full_040000.pt'
    digest=sha(m)
    assert digest==read(om/'plan.json')['checkpoint']==read(W/b.B7.name/'omni/complete.json')['sources']['checkpoint']
    z=torch.load(str(m),map_location='cpu',mmap=True,weights_only=False)
    d=z['model']['models']['RigidNodes']
    assert z['next_step']==40001
    tags=d['points_ids'].view(-1).numpy()
    out={}
    for a,(t,i,g) in targets.items():
        j,=[v['model_instance'] for v in z['roster']['RigidNodes'] if v['true_instance']==i]
        sel=tags==j
        x=d['_means'].numpy()[sel]
        op=expit(d['_opacities'].numpy().ravel()[sel])
        sd=np.exp(d['_scales'].numpy()[sel])
        assert x.shape==sd.shape
        out[a]=density(x,op,sd,g)
    cfg=z['config']['model']['RigidNodes']
    return dict(checkpoint=digest,model='RigidNodes',count=len(tags),config=cfg['ctrl'],actors=out)
def trial(n,targets,identity):
    m=path(n)/f'complete_{n:06d}.pt'
    digest=sha(m)
    assert digest==read(str(m)+'.json')['sha256']
    with open(m,'rb') as f:compressed=f.read(2)==b'\x1f\x8b'
    with (gzip.open(m,'rb') if compressed else open(m,'rb')) as f:
        z=torch.load(f,map_location='cpu',weights_only=False)
    assert z['step']==n
    v=z['dynamic']
    tags=v[18].detach().numpy().ravel()
    assert len(tags)==997952
    tid=hashlib.sha256(tags.tobytes()).hexdigest()
    if identity:assert identity==tid
    out={}
    for a,(t,i,g) in targets.items():
        sel=tags==t
        x=v[1].detach().numpy()[sel]/fac
        op=expit(v[6].detach().numpy().ravel()[sel])
        sd=np.exp(v[4].detach().numpy()[sel])/fac
        assert x.shape==sd.shape
        out[a]=density(x,op,sd,g)
    return dict(checkpoint=digest,count=len(tags),identities=tid,actors=out)
def run(step):
    prev=here/'allocation_20000.json'
    base=read(prev) if step>20000 else None
    inputs=dict(source=sha(__file__),reference=sha(b.REF),tracks=sha(tracks),offset=sha(b.OFFSET),units=sha(b.R/'inputs/transform_matrix.txt'))
    targets=init()
    index={a:dict(n=len(g),top=hist(g),instance=i,tag=t) for a,(t,i,g) in targets.items()}
    if base:
        assert base['input']==inputs and base['lidar']==index
        data=base['stages']
    else:data={}
    timeline=topo(step)
    tid=None
    for n in [2000,*range(5000,step+1,5000)]:
        name=str(n)
        if name not in data:data[name]=trial(n,targets,tid)
        tid=data[name]['identities']
        gc.collect()
    if 'Omni' not in data:data['Omni']=omni(targets)
    for k,s in data.items():
        print(k,[(v['total'],v['active'],v['near'].get('0.05',{}).get('nearest_cm'),v['near'].get('0.05',{}).get('near_centres_radius_cm')) for v in s['actors'].values()])
    save(here/f'allocation_{step}.json',dict(input=inputs,lidar=index,timeline=timeline,stages=data))
if __name__=='__main__':run(int(sys.argv[1]))

