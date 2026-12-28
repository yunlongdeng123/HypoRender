"""Z20 scene065. Read-only CPU audit, training entries only. No rendering or parameters."""
import os,sys,hashlib,json,math,collections
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
B=out.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
J=W/B.name
C=J/'coord'
S=C/'scene'
D=C/'D/runtime'
base=D/'base_code'
IN=D/'inputs'
job=C/'trials/z1/job'
LR=job/'formal_R'
HR=B.parent/'s1_d_hires_20261227'
MV=W/'s1_multiview_a9_20261204'
CAM={'F':'CAM_FRONT','R':'CAM_FRONT_RIGHT','L':'CAM_FRONT_LEFT'}
codes={v:k for k,v in CAM.items()}
read=lambda p:json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for s in iter(lambda:f.read(1024*1024),b''): h.update(s)
    return h.hexdigest()
cfg=read(D/'config_C.json')
scale=read(S/'plane.json')['scale']
actors=cfg['dynamic_actor_ids']
aliases=read(B.parent/'scene065_edit_20261213/candidates.json')['aliases']
roster=read(D/'evidence/actor_roster.json')
names={a:next(k for k,v in aliases.items() if v==roster[str(a)]) for a in actors}
assert names[4]=='a3' and names[18]=='a17'
focal={4:[69,74,79,84,89,94],18:[39,44,49,54]}
def near(i,raws):
    return any(0<abs(i-r)<=2 for r in raws)
sets={a:[i for i in range(199) if i%5!=4 and near(i,rs)] for a,rs in focal.items()}
paths=[LR,job/'formal_SH']+[J/f'scale_z/{step}/run' for step in (10000,15000,20000)]
def logs():
    hist=collections.defaultdict(list)
    nd=[];high=[];shift=0;idx=0;hashes={}
    for p in paths:
        assert (p/'training_confidence.pt').samefile(LR/'training_confidence.pt')
        src=p/'steps.jsonl'
        hashes[str(src)]=sha(src)
        for line in src.open():
            row=json.loads(line)
            idx+=1
            raw=row['raw'];c=codes[row['camera_name']]
            assert idx==row['step'] and raw%5!=4 and row['observation_id']==f'{raw:03}/'+CAM[c]
            hist[raw,c].append(idx)
            nd.append(row['dynamic_points'])
            high.append(row['stats'].get('rgb_width')==960)
            shift+=row['time_shift'] is not None
    assert idx==20000 and high==[False]*10000+[True]*10000
    cap=997952
    first=nd.index(cap)+1
    summary=dict(log_sha256=hashes,steps=idx,time_shifts=shift,cap=cap,first_cap=first,later_below=sum(v<cap for v in nd[first:]),peak=max(nd),
        dynamic_points_step={i:nd[i-1] for i in (1,500,600,700,800,900,1000,1100,1200,1300,1500,2000,5000,10000,15000,20000)},
        sample_counts={},focus_obs_by_step1200={})
    for st in (500,1200,2000,5000,10000,15000,20000):
        sm={}
        for c in CAM:
            for a,mask in [(0,range(199)),*sets.items()]:
                counts=[sum(s<=st for s in hist[i,c]) for i in mask if i%5!=4]
                sm[f'{names.get(a,"all")}_{c}']=[sum(counts),sum(n>0 for n in counts),min(counts),max(counts)]
        summary['sample_counts'][st]=sm
    for a,mask in sets.items():
        summary['focus_obs_by_step1200'][names[a]]={i:{c:[s for s in hist[i,c] if s<=1200] for c in ('F','R')} for i in mask}
    return hist,summary

if __name__=='__main__':
    hist,summary=logs()
    print({k:v for k,v in summary.items() if k not in ('sample_counts','focus_obs_by_step1200','log_sha256')})
    for st,count in summary['sample_counts'].items(): print(st,count)
    print(names)
    print({i:{c:hist[i,c][:3] for c in 'FR'} for i in (40,45,53)})

