"""Reproject the immutable B6 road prior per timestamp and check historical parity."""
import hashlib, json, os, shutil
from pathlib import Path
import numpy as np
W=Path('/root/autodl-tmp/_wsjob')
D=W/'s1_h35_20261227/coord/D/runtime'
J=W/'s1_vehicle_full_20261230'
R=J/'runtime'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def same(f,m):
 with np.load(f,allow_pickle=False) as z:
    return set(m)==set(z.files) and all(np.array_equal(z[k],v) for k,v in m.items())
def calc(road,c):
 x=road['xyz']
 p=x@c['w2c'][:3,:3].T+c['w2c'][:3,3]
 z=p[:,2]
 uv=p@c['k'].T
 xy=np.floor(uv[:,:2]/np.maximum(z[:,None],1e-12)).astype(np.int64)
 ids=np.flatnonzero((z>0)&(xy[:,0]>=0)&(xy[:,0]<480)&(xy[:,1]>=0)&(xy[:,1]<320))
 xy=xy[ids];z=z[ids]
 label=c['labels'][xy[:,1],xy[:,0]]
 measured=c['depth'][0,xy[:,1],xy[:,0]]
 scale=float(road['scale'])
 visible=(label==0)&~c['sky'][xy[:,1],xy[:,0]]&(measured>0)&(abs(z-measured)<(.30+.02*z/scale)*scale)
 hidden=(label>0)&(measured>0)&(z>measured+.30*scale)&(road['views'][ids]>=2)&(road['rmse_m'][ids]<.12)
 take=visible|hidden
 key=xy[take,1]*480+xy[take,0]
 order=np.lexsort((z[take],key))
 keep=order[np.unique(key[order],return_index=True)[1]]
 return {k:v[take][keep] for k,v in dict(ids=ids,xy=xy,visible=visible,hidden=hidden).items()}
def read(f):
 with np.load(f,allow_pickle=False) as n:return {k:n[k] for k in n.files}
def patch(file,a,b):
 p=R/'code'/file
 s=(D/'code'/file).read_text()
 assert s.count(a)==1 and not p.is_symlink() and p.resolve()==p
 new=s.replace(a,b)
 assert p.read_text() in (s,new),file
 if p.read_text()!=new:p.write_text(new)
def main():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and R.resolve()==R and R!=D
 assert (J/'data_fixed.json').is_file() and shutil.disk_usage(R).free>15000000000
 assert sha(R/'cache/road_map.npz')==sha(D/'cache/road_map.npz')
 road=read(R/'cache/road_map.npz')
 assert len(road['xyz'])==75328
 report={}
 for i in range(199):
    name=f'cache/camera_{i:03}.npz'
    out=f'cache/road_target_{i:03}.npz'
    ref=read(D/name)
    if i%5!=4:assert same(D/out,calc(road,ref)),i
    c=read(R/name)
    assert all(np.array_equal(ref[k],c[k]) for k in ('depth','w2c','k','sky'))
    m=calc(road,c)
    assert (R/out).resolve()==R/out
    if not (R/out).exists():
        with (R/out).open('xb') as fp:np.savez_compressed(fp,**m)
    assert same(R/out,m)
    report[i]=dict(prior_160=i%5!=4,changed_labels=int((ref['labels']!=c['labels']).sum()),
                visible=int(m['visible'].sum()),hidden=int(m['hidden'].sum()),sha256=sha(R/out),camera=sha(R/name))
 # The active SH/domain path uses the pre-existing 199 geometric envelopes and
 # calibrated B6 light. No new handoff targets or pseudo-images are introduced.
 paths=['cache/shadow_reference.npz','evidence/shadow_evidence.json']+[f'cache/shadow_domains/{i:03}.npz' for i in range(199)]
 pins={}
 for rel in paths:
    new=R/rel
    assert new.resolve()==new
    new.parent.mkdir(exist_ok=True)
    if not new.exists():shutil.copyfile(D/rel,new)
    pins[rel]=sha(new)
    assert pins[rel]==sha(D/rel)
 patch('route.py',"ARM=Path(__file__).resolve().parents[2].name","ARM='D'  # preserve the B6 right-road routing rule")
 patch('surface_loss.py',' and raw%5!=4 and len(ix)',' and len(ix)')
 receipt=dict(source=sha(Path(__file__)),points=len(road['xyz']),init_source_times=160,prior=sha(R/'cache/road_map.npz'),
    projected=199,parity_before_mask_repair=160,road=report,shadow=pins)
 p=J/'road_all.json'
 text=json.dumps(receipt,separators=(',',':'))
 if p.exists():assert p.read_text()==text
 else:p.write_text(text)
 print('projected and verified',len(report),'new visible',sum(v['visible'] for v in report.values() if not v['prior_160']),'mask changes',sum(v['changed_labels'] for v in report.values()),len(pins),sha(p))
if __name__=='__main__':main()
