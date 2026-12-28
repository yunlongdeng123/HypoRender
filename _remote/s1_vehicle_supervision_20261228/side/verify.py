"""Read back only sealed sparse labels and independently check native and road supervision."""
from pathlib import Path
import io,sys,os,hashlib,json,resource
from collections import Counter
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
resource.setrlimit(resource.RLIMIT_AS,(1280<<20,resource.getrlimit(resource.RLIMIT_AS)[1]))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
import cv2,numpy as np
cv2.setNumThreads(1)
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
here=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
cache=W/here.parent.name/'side'
scene=W/'s1_h35_20261227/coord'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path,h):
    assert sha(path)==h,path
    if Path(path).suffix=='.json':return json.loads(Path(path).read_bytes())
    return np.load(path,allow_pickle=False)
h=sha(here/'manifest.json')
meta=load(cache/'manifest.json',h)
for k,v in meta['pins'].items():assert sha(k)==v,k
road=load(here.parents[1]/'s1_side_audit_20261225/records/road.json','3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb')
surface=load(scene/'targets/records/targets.json','e33fb6ee89ed627513bd8f5a42ec5c76ef6b3cc106bd284457437362e197e9d9')
config=json.loads((scene/'D/runtime/config_C.json').read_bytes())
raws=[r for r in range(199) if r%5!=4]
assert raws==meta['training_raw']
rows={(v['raw'],v['camera']):v for v in load(config['front3_views'],'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b')}
names=['CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
assert set(meta['files'])=={p.name for p in cache.glob('*.npz')}=={f'{r:03}_{c}.npz' for c in names for r in raws}
ids=config['dynamic_actor_ids']
assert set(map(str,ids))==set(meta['actors'])
offset=(np.arange(-1,2)[:,None]*480+np.arange(-1,2)).ravel()
def summary(x):
    return np.percentile(x,[0,10,50,90,100]).tolist() if len(x) else []
def check(c):
    out=Counter();groups={}
    for i,raw in enumerate(raws):
        row=rows[raw,c]
        for k in ('instance','semantic','valid','depth'):
            assert sha(row[k])==row['input_sha256'][k]
        instance=cv2.imread(row['instance'],-1)
        valid=cv2.imread(row['valid'],-1)>0
        sem=np.load(row['semantic'],allow_pickle=False)
        with np.load(row['depth'],allow_pickle=False) as data:
            source=data['depth'].astype(np.float32)
        vehicle=valid&np.isin(instance,ids)&np.isin(sem,[13,14,15,16,17,18])
        background=valid&(instance==0)&(sem<=10)
        fname=f'{raw:03}_{c}'
        key=fname+'.npz'
        with load(cache/key,meta['files'][key]) as d:
            assert set(d.files)=={'pix','old','actor','z'}
            p,old,a,z=[d[k] for k in ('pix','old','actor','z')]
        assert p.ndim==1 and p.shape==old.shape==a.shape==z.shape
        assert p.dtype==a.dtype==np.int64 and old.dtype==z.dtype==np.float32
        assert (np.diff(p)>0).all() and ((p%480>0)&(p%480<479)&(p>=480)&(p<319*480)).all()
        nb=p[:,None]+offset
        assert vehicle.flat[nb].all() and (instance.flat[nb]==a[:,None]).all()
        assert not background.flat[p].any()
        assert np.array_equal(old,source.flat[p]) and np.isfinite(z).all()
        assert ((z>1)&(z<80)).all()
        assert ((old==0)|(old>z+.15+.025*z)).all()
        rd=fname+'.npy'
        road_rgb=np.unpackbits(load(Path(road['folder'])/rd,road['masks'][rd]))
        assert road_rgb.size==480*320 and not road_rgb[p].any()
        depth_pixels=[]
        if c=='CAM_FRONT_RIGHT':
            row=surface['rows'][rd]
            pairs=load(Path(surface['folder'])/rd,row['sha'])
            depth_pixels=pairs[:,0].astype(int)
            assert road_rgb[depth_pixels].all() and not np.intersect1d(depth_pixels,p).size
        out.update(views=1,targets=len(p),far=int((old>0).sum()),empty=int((old==0).sum()),
                   road_rgb=int(road_rgb.sum()),road_depth=len(depth_pixels),overlap_rgb=0,overlap_depth=0,
                   background_unchanged=int(background.sum()),positive_background=int((background&(source>0)).sum()))
        assert [raw,len(p),int((old==0).sum()),int((old>0).sum())]==meta['cameras'][c]['per_raw'][i]
        for actor in np.unique(a):
            focus=(a==actor)
            m=groups.setdefault(meta['actors'][str(actor)],dict(n=0,views=0,measured_m=[],gap_m=[]))
            m['n']+=int(focus.sum());m['views']+=1
            m['measured_m'].append(z[focus])
            m['gap_m'].append((old-z)[focus&(old>0)])
    for k in ['targets','empty','far','background_unchanged']:
        assert out[k]==meta['cameras'][c]['counts'][k]
    for k,record in groups.items():
        expected=meta['cameras'][c]['actors'][k]
        assert expected['targets']==record['n'] and expected['views']==record['views']
        for field in ('gap_m','measured_m'):
            vals=np.concatenate(record[field])
            assert len(vals)==expected['far' if field=='gap_m' else 'targets']
            record[field]=summary(vals)
    return dict(counts=out,actors=groups)
summary_by_camera={name:check(name) for name in names}
out=dict(files=len(meta['files']),cache_manifest=h,verifier=sha(__file__),cameras=summary_by_camera,
         quantiles=[0,10,50,90,100],gap_m='Previous depth minus measured depth on far conflicts only.')
p=here/'verified.json'
s=(json.dumps(out,allow_nan=False,indent=1)+'\n').encode()
if p.exists():assert p.read_bytes()==s
else:p.write_bytes(s)
print(sha(p))
for name in names:print(name,summary_by_camera[name]['counts'])

