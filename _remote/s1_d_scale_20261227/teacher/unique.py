"""One RGB array per target, independent of its neighbor. Same 6 source indices for all.
Primary: 10 non-source targets, whose own residual is never a guide. Secondary: self-including
identity projection at six source positions, diagnostic only. No student updates or image files.
"""
import os,sys,time,resource
from pathlib import Path
t0=time.monotonic()
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'s1_surface_20261226/distill'
sys.path.insert(0,str(OLD))
import projection as p
from projection import np,read,sha
src=p.DATA/'A01'
q=src/'query'
teacher=src/'output'
pins=dict(done=sha(src/'done.json'),query=sha(q/'manifest.json'),teacher=sha(teacher/'receipt.json'),projection=sha(OLD/'projection.py'))
assert pins==dict(done='a7a15e08e07532f6c3527aabb878f7812d1b35733c36a29609a4c89d0c8103ec',
 query='cb7f49973b887222d70756de443ce93ac69ae78569baf119bdac41f89972bf5f',
 teacher='a350a6d2a9ad396d5e6b9ed291e6a797cbc3f96387fb419a844f2998ff270976',
 projection='27f6767ca121a32d45cffd16b41211d44c803f1a672df7605c4c487fb06fd62f')
done=read(src/'done.json');m=read(q/'manifest.json');rc=read(teacher/'receipt.json')
assert m['checkpoint_sha256']==done['student']['checkpoint']==p.A_SHA
assert m['raw']==77 and m['step']==5000 and m['edited']==[] and m['source']=='frozen_student_render_only'
assert done['teacher_receipt']==pins['teacher'] and done['student']['manifest_sha256']==pins['query']
assert sha(src/'refresh.json')==done['refresh'] and sha(src/'replay.json')==done['replay']
assert m['teacher_camera']=='CAM_FRONT' and len(m['frames'])==16
V=[]
for i,f in enumerate(m['frames']):
    assert i==f['index'] and sha(q/f['file'])==f['sha256']
    assert f['teacher_sha256']==sha(q/'teacher'/f'{i:03}.png')
    assert all(set(x['trajectory_raws'])<={77,78} for x in f['views'].values())
    with np.load(q/f['file'],allow_pickle=False) as d:v=dict(d)
    for k in ('K','T_source_world_from_camera'):np.testing.assert_array_equal(v[k],f['views']['front'][k])
    V.append(p.enrich(v,p.valuecheck(rc,i,q/'teacher',teacher)))
G=p.GUIDES
for i in range(16):p.compose(V,i)
ref=done['metrics']['correspondence']['accept']
repro=p.compare(V,'accept')
assert repro==ref
assert sum(int(a['accept'].sum()) for a in V)==done['metrics']['sample_counts']['accept']
from hashlib import sha256
def digest(x):return sha256(x.tobytes(order='C')).hexdigest()
def fixed(k):
    # Freeze the previous conservative >=3 *other* support mask. A self sample never creates coverage.
    a=V[k]
    mask=a['accept']
    assert (a['guide'][mask]).all()
    n=np.zeros_like(mask,dtype=np.int32)
    total=np.zeros((320,480,3),dtype='d')
    for j in G:
        if j==k:continue
        b=V[j]
        y,x,w=p.project(a,b,a['guide'],b['guide'])
        n[y,x]+=1;total[y,x]+=w(b['detail'])
    np.testing.assert_array_equal(n>=3,mask)
    def correct():
        out=a['rgb'].copy()
        out[mask]=np.rint((out[mask]+total[mask]/n[mask,None]).clip(0.,255.)).astype('B')
        return out
    np.testing.assert_array_equal(correct(),a['output'])
    if k in G:
        # Same source/target pose: identity resampling without a subpixel transform.
        total[mask]+=a['detail'][mask];n[mask]+=1
    rgb=correct()
    assert np.array_equal(rgb[~mask],a['rgb'][~mask])
    assert not (mask & a['vehicle']).any()
    if k not in G:assert np.array_equal(rgb,a['output'])
    rgb.flags.writeable=False
    a['fixed']=rgb
    changed=np.any(rgb!=a['rgb'],axis=-1)
    return dict(index=k,offset_m=m['frames'][k]['right_m'],has_own_guide=k in G,
        eligible=int(a['eligible'].sum()),admitted=int(a['admit'].sum()),accepted=int(mask.sum()),
        changed=int(changed.sum()),RGB_uint8_HWC=digest(rgb),accept_mask=digest(mask))
records=[fixed(k) for k in range(16)]
def pair(i,j):
    metrics=[];counts=[];admit_counts=[]
    for u,v in [(i,j),(j,i)]:
        a,b=V[u],V[v]
        y,x,sample=p.project(a,b,a['accept'],b['accept'])
        assert len(y)>0
        counts.append(len(y))
        admit_counts.append(len(p.project(a,b,a['admit'],b['admit'])[0]))
        metrics.append([float(np.abs(a[key][y,x]-sample(b[key])).mean(1).mean())
                             for key in ('rgb','teacher','output','fixed')])
    mean=np.mean(metrics,0)
    if j==i+1:
        np.testing.assert_array_equal(mean[:3],np.asarray(ref['pairs'][i]['mae'])[[0,1,4]])
        assert counts==ref['pairs'][i]['pixels']
    if i not in G and j not in G:assert mean[-1]==mean[-2]
    return dict(pair=[i,j],gap=j-i,delta_m=records[j]['offset_m']-records[i]['offset_m'],
        mae=mean.tolist(),directed=metrics,accepted_samples=counts,admitted_samples=admit_counts)
def aggregate(rows):
    values=np.asarray([r['mae'] for r in rows])
    v=values.mean(0)
    n=sum(sum(r['accepted_samples']) for r in rows)
    d=sum(sum(r['admitted_samples']) for r in rows)
    return dict(pairs=len(rows),mae=v.tolist(),ratio_to_student=(v/v[0]).tolist(),
          better_than_student=int((values[:,3]<values[:,0]).sum()),
          better_than_previous=int((values[:,3]<values[:,2]).sum()),
          accepted_samples=n,admitted_samples=d,sample_ratio=n/d)
def score(indices):
    rows=[pair(i,j) for i,j in zip(indices,indices[1:])]
    pixels={name:sum(records[i][name] for i in indices) for name in ('eligible','admitted','accepted','changed')}
    pixels['crop']=len(indices)*480*270
    pixels['accept_per_admitted']=pixels['accepted']/pixels['admitted']
    pixels['accept_per_crop']=pixels['accepted']/pixels['crop']
    pixels['changed_per_crop']=pixels['changed']/pixels['crop']
    groups={f'gap_{g}':aggregate([r for r in rows if r['gap']==g]) for g in sorted(set(r['gap'] for r in rows))}
    return dict(targets=indices,contains_own_guide=any(i in G for i in indices),pixels=pixels,
          all=aggregate(rows),by_gap=groups,rows=rows)
primary=score([i for i in range(16) if i not in G])
self_inc=score(list(range(16)))
assert not primary['contains_own_guide'] and primary['all']['pairs']==9 and self_inc['contains_own_guide']
assert all(r['RGB_uint8_HWC']==digest(V[i]['fixed']) for i,r in enumerate(records))
result=dict(pins=pins,code=sha(__file__),source='s1_surface_20261226/distill/A01',raw=77,
 guides=G,original_identical=True,student=p.A_SHA,routes=['A','teacher','previous','unique'],
 primary=primary,self_leakage_only=self_inc,images=records,
 matching='Fixed original >=3 non-self witnesses. Same directional intersections. Equal directions then adjacent targets equal.',
 scope='One immutable image per target. Primary is a subset of previous outputs, not new improvement. Fixed six source indices with visibility filtering. Same clip, target-specific SSIM eligibility; not independent held-out NVS. Full sequence includes self and cannot validate NVS.',
 optimizer_steps=0,teacher_calls=0,seconds=time.monotonic()-t0,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
p.save(HERE/'unique.json',result)
for a in [primary,self_inc]:print(a['all'],a['by_gap'],a['pixels'])
print(result['seconds'],result['max_rss_kib'])
