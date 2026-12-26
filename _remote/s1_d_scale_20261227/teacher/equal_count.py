"""Matched-cardinality controls. For each anchor-adjacent pair compare the same five
anchors to all five choices with one different guide. No tuning or self references."""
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
def matched(i,j,g):
    # Use original implementation, changing only the guide list.
    out=V.copy()
    for k in (i,j):out[k]=V[k].copy()
    p.GUIDES=g
    try:
        for k in (i,j):
            p.compose(out,k)
            assert not (out[k]['accept']&~V[k]['accept']).any()
            if k in G or g==G:
                for name in ('output','accept'):assert np.array_equal(out[k][name],V[k][name])
    finally:p.GUIDES=G
    return out
rows=[]
for i in range(15):
    if i not in G and i+1 not in G:continue
    a,b=(i,i+1) if i in G else (i+1,i)
    # A always omits itself. Vary B's omitted guide exhaustively, excluding no outcomes.
    A,B=V[a],V[b]
    choices=[a]+[k for k in G if k!=a]
    variants=[]
    valid=np.ones_like(B['guide'])
    for omitted in choices:
        g=tuple(k for k in G if k!=omitted)
        assert len(g)==5 and b not in g
        v=V.copy();v[b]=B.copy()
        p.GUIDES=g
        try:p.compose(v,b)
        finally:p.GUIDES=G
        variants.append(v[b])
        y,x,_=p.project(B,V[omitted],B['guide'],V[omitted]['guide'])
        keep=np.zeros_like(B['guide']);keep[y,x]=True
        valid&=keep
    common=np.logical_and.reduce([v['accept'] for v in variants])
    assert not (common&~B['accept']).any() and not (valid&~common).any()
    aa=[A['rgb'],A['output']]+6*[A['output']]
    bb=[B['rgb'],B['output']]+[v['output'] for v in variants]
    def assess(mask):
        means=[];counts=[]
        for u,w,m,n,src,dst in [(A,B,A['accept'],mask,aa,bb),(B,A,mask,A['accept'],bb,aa)]:
            y,x,sample=p.project(u,w,m,n)
            counts.append(len(y))
            if not len(y):return dict(counts=counts,empty_direction=True)
            means.append([float(np.abs(z[y,x]-sample(t)).mean(1).mean()) for z,t in zip(src,dst)])
        mean=np.mean(means,0)
        return dict(counts=counts,empty_direction=False,student=float(mean[0]),original=float(mean[1]),
          fixed=float(mean[2]),switch_mean=float(mean[3:].mean()),switch=mean[3:].tolist())
    rows.append(dict(anchor=a,neighbor=b,control_omits=choices[1:],all_variants=assess(common),five_valid=assess(valid)))
def aggregate(name):
    vv=[row[name] for row in rows if not row[name]['empty_direction']]
    if not vv:return None
    result={k:np.mean([x[k] for x in vv]).item() for k in ('student','original','fixed','switch_mean')}
    result.update(n=len(vv),samples=sum(sum(r['counts']) for r in vv),
       wins_pair_mean=sum(r['fixed']<r['switch_mean'] for r in vv),
       wins_all_comparisons=sum(r['fixed']<s for r in vv for s in r['switch']),
       total_comparisons=len(vv)*5,relative_to_switched=result['fixed']/result['switch_mean'])
    return result
result=dict(pins=pins,code=sha(__file__),source='s1_surface_20261226/distill/A01',raw=77,
   treatment='both endpoints select the same five global anchors, neither endpoint in its own source list',
   control='one endpoint keeps the adjacent anchor and omits each of the five others in turn; average MAE of five predictions',
   all_variants='same masks for all seven comparisons, each projection has >=3 contributing guides',
   five_valid='subset where changed endpoint sees all six guides before exclusion so all five alternatives use exactly five',
   scope='same 10 anchor-touching pairs as before; the 5 non-anchor pairs are excluded; diagnostic only',
   groups={name:aggregate(name) for name in ['all_variants','five_valid']},pairs=rows,
   optimizer_steps=0,teacher_calls=0,seconds=time.monotonic()-t0,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
p.save(HERE/'equal_count.json',result)
print(result['groups'],result['seconds'],result['max_rss_kib'])
