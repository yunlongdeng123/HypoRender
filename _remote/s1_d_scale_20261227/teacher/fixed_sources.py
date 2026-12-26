"""A01 raw077. Diagnostic only: leave BOTH endpoints out of a shared source pool for each pair.
No teacher inference, model write or training. The target can be different in two adjacent pairs.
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
    j=i+1
    g=tuple(k for k in G if k not in (i,j))
    F=matched(i,j,g)
    metrics=[];counts=[]
    for a,b in [(i,j),(j,i)]:
        u,w=V[a],V[b]
        y,x,sample=p.project(u,w,u['accept']&F[a]['accept'],w['accept']&F[b]['accept'])
        assert len(y)>0
        counts.append(len(y))
        variants=[(u['rgb'],w['rgb']),(u['teacher'],w['teacher']),(u['output'],w['output']),(F[a]['output'],F[b]['output'])]
        metrics.append([float(np.abs(z[y,x]-sample(t)).mean(1).mean()) for z,t in variants])
    mean=np.mean(metrics,0)
    orig=ref['pairs'][i]
    if g==G:
        assert mean[2]==mean[3] and counts==orig['pixels']
    assert all(0<x<=o for x,o in zip(counts,orig['pixels']))
    rows.append(dict(pair=[i,j],involves_anchor=g!=G,shared_pool=g,original_pixels=orig['pixels'],
                     common_pixels=counts,mae=mean.tolist(),directed_mae=metrics))
def stats(group):
    a=np.array([s['mae'] for s in group])
    v=a.mean(0)
    before=sum(sum(s['original_pixels']) for s in group)
    after=sum(sum(s['common_pixels']) for s in group)
    return dict(n=len(group),mae=v.tolist(),ratio_to_student=(v/v[0]).tolist(),old_to_fixed=float(v[-1]/v[-2]),
                original_samples=before,shared_samples=after,sample_retention=after/before,
                improved_vs_previous=int((a[:,3]<a[:,2]).sum()),improved_vs_student=int((a[:,3]<a[:,0]).sum()))
groups=dict(all=stats(rows),touch_anchor=stats([s for s in rows if s['involves_anchor']]),
            neither_anchor=stats([s for s in rows if not s['involves_anchor']]))
result=dict(pins=pins,code=sha(__file__),source='s1_surface_20261226/distill/A01',raw=77,
 original_identical=True,old_original_support=ref['all'],routes=['A','teacher','old_per_target','pair_fixed_no_self'],
 matching='same directional intersections; two directions equal, then adjacent pairs equal',
 treatment='remove both endpoints from the guide pool, still >=3 valid sources per pixel',
 scope='pairwise diagnostic, not a single coherent target sequence; no real RGB ground truth',
 groups=groups,pairs=rows,optimizer_steps=0,teacher_calls=0,seconds=time.monotonic()-t0,
 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
p.save(HERE/'fixed_sources.json',result)
print(groups,result['seconds'],result['max_rss_kib'])

