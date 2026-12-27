"""CPU-only, affected RGB in the raw039..054 clip. One physical 480 cell per sample."""
from pathlib import Path
import sys,os,json,hashlib,io
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np,cv2
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'s1_a3_visibility_20261225'))
from pre import g,s
CLIP=g.W/HERE.parent.name/'clip'
proof=g.read(CLIP/'manifest.json')
assert proof['restored_exact'] and proof['optimizer_updates']==0 and proof['stage']=='clip' and proof['order']==['H15','suppressed']
labels=('road','poles_lights_signs','vehicle','other')
def mean(a):return round(float(a.mean(dtype='d')),6) if a.size else None
def report(arr):
    a,b,x,y,r=arr
    ok=a>=.5;ok1=b>=.5;both=ok&ok1
    e0=abs(x-r);e1=abs(y-r)
    t=.15+.025*r
    h=ok&(e0<=t);j=ok1&(e1<=t)
    return dict(n=len(r),joint=int(both.sum()),mae=[mean(e[both]) for e in (e0,e1)],
        better_1cm=int((both&(e1+.01<e0)).sum()),worse_1cm=int((both&(e1>e0+.01)).sum()),
        better_10cm=int((both&(e1+.10<e0)).sum()),worse_10cm=int((both&(e1>e0+.10)).sum()),
        covered=[int(f.sum()) for f in (ok,ok1)],weak=[int((f<.1).sum()) for f in (a,b)],
        pass_z=[int(f.sum()) for f in (h,j)],gain=int((~h&j).sum()),lost=int((h&~j).sum()))
def stats(arr):
    return {label:report(arr[:5,arr[5]==j]) for j,label in enumerate(labels)}
def hist(a):
    return {str(int(k)):int(v) for k,v in zip(*np.unique(a,return_counts=True))}
def local(fine,dyn,depth,sem,valid):
    a,b=fine['alpha']
    bad=(a>.9)&(b<.5)
    y,x=np.nonzero(bad)
    assert len(x)==43
    even=bad[::2,::2]
    hit=even&(depth>0)
    def desc(array):
        return [dict(mean=mean(t[bad]),min=float(t[bad].min()),max=float(t[bad].max())) for t in array]
    core=cv2.connectedComponentsWithStats(bad.astype('B'),8)[2][1:,4].tolist()
    loc=[]
    for j,k in zip(*np.nonzero(hit|((dyn>0)&even))):
        loc.append(dict(x=2*int(k),y=2*int(j),semantic=int(sem[j,k]),static_ref=float(depth[j,k]),moving_ref=float(dyn[j,k]),
            alpha=fine['alpha'][:,2*j,2*k].tolist(),z=fine['z'][:,2*j,2*k].tolist()))
    return dict(raw=45,camera='CAM_FRONT_LEFT',lost=len(x),components=core,
        box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],coarse_semantic_proxy=hist(sem[y//2,x//2]),
        even=int(even.sum()),even_valid=int((even&valid).sum()),even_semantic=hist(sem[even]),
        even_reference=loc,alpha=desc(fine['alpha']),z=desc(fine['z']),static=desc(fine['static']),
        a11=desc(fine['a11']),new_weak=int((bad&(b<.1)).sum()))
def main():
    assert __debug__
    groups={k:[] for k in ('primary','held','top_cp','geometry_only','vehicle_bg')}
    support=[];frames=[];count=0
    for i,f in s.op.records(*s.op.SOURCES['065']):
        if i not in range(39,55):continue
        xyz,cp,beam,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            if c.name not in g.CAM:continue
            name=g.CAM[c.name]
            v=g.V[i,name]
            sem=g.support(v,'semantic')
            instance=g.support(v,'instance')
            valid=g.support(v,'valid')>0
            depth=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
            # The five-LiDAR map explicitly excludes moving boxes. Rebuild TOP
            # first returns for dynamic targets and a matched-source check.
            ids,x,y,z,_=s.pre_mask(i,f,c,xyz,cp,t,vel)
            pix=y*480+x
            ix=np.lexsort((z,pix))
            ix=ix[np.r_[True,np.diff(pix[ix])!=0]]
            cpZ=np.zeros_like(depth,dtype='d')
            own=np.zeros_like(depth,dtype='i')
            cpZ[y[ix],x[ix]]=z[ix]
            own[y[ix],x[ix]]=owner[ids[ix]]
            vehicle=np.isin(sem,range(13,19))
            group=np.select([sem==0,np.isin(sem,[5,6,7]),vehicle],[0,1,2],default=3)
            dyn=np.where(vehicle&(own>0)&(own==instance),cpZ,0)
            ref=np.where(vehicle,dyn,depth)
            cp_ref=np.where(vehicle,dyn,np.where(own==0,cpZ,0))
            filename=f'{i:03}_{name}.npz'
            with np.load(io.BytesIO(g.check(CLIP/filename,proof['files'][filename]['sha256']))) as p:
                fine={k:p[k] for k in ('alpha','z','rgb','static','a11')}
            if i==45 and c.name==2:detail=local(fine,dyn,depth,sem,valid)
            rgb=fine['rgb'][:,::2,::2]
            a,b=fine['alpha'][:,::2,::2]
            u,w=fine['z'][:,::2,::2]
            changed=np.any(rgb[0]!=rgb[1],axis=2)&valid
            geo=((abs(u-w)>.01)|(abs(a-b)>.001))&valid
            aa,bb=fine['alpha'];count+=int(((aa>.9)&(bb<.5)).sum())
            for k,m,r in [('primary',changed,ref),('held',changed&(i%5==4),ref),('top_cp',changed,cp_ref),
                         ('vehicle_bg',changed&vehicle,depth),('geometry_only',geo,ref)]:
                ok=m&(r>0)
                groups[k].append(np.array([d[ok] for d in (a,b,u,w,r,group)]))
            support.append(np.array([d[changed] for d in (a,b,group)]))
            frames.append(dict(raw=i,name=name,n=int(changed.sum()),supported=int((changed&(ref>0)).sum())))
        print(i,sum(r['supported'] for r in frames),flush=True)
    assert len(frames)==48
    stats_all={k:stats(np.hstack(z)) for k,z in groups.items()}
    a,b,grp=np.hstack(support)
    coverage={}
    for j,label in enumerate(labels):
        q=grp==j
        coverage[label]=dict(n=int(q.sum()),covered=[int((q&(v>=.5)).sum()) for v in (a,b)],
            weak=[int((q&(v<.1)).sum()) for v in (a,b)],lost90=int((q&(a>.90)&(b<.5)).sum()),
            lost50=int((q&(a>=.5)&(b<.5)).sum()),gain50=int((q&(a<.5)&(b>=.5)).sum()))
    result=dict(source=g.sha(Path(__file__).read_bytes()),manifest=g.sha((CLIP/'manifest.json').read_bytes()),
        clip_views=len(frames),mask=proof['mask_sha256'],top_source=g.SOURCE,labels=proof['order'],
        native_lost90=count,raw045=detail,coverage=coverage,metrics=stats_all,
        protocol=['Valid 480 sensor cells indexed at 960 even x,y. primary requires any calibrated 8-bit RGB channel change. held restricts to raw 039,044,049,054.',
        'Road trainId 0, poles/lights/signs 5 through 7, vehicles 13 through 18. Remaining labels count as other. Semantic labels are proxies.',
        'Primary depth uses the nearest static five-LiDAR return (boxes excluded). Vehicle surfaces use the corrected nearest visible TOP first-return projection with matching tracked owner, box and vehicle semantic.',
        'top_cp uses only visible TOP first returns for all classes. vehicle_bg uses static returns behind semantic vehicles as a background diagnostic, never vehicle surface truth.',
        'geometry_only selects depth changes above 1 cm or alpha changes above 0.001 independent of RGB. Depth MAE and paired error changes require alpha >= .5 for both. Pass requires alpha >= .5 and absolute Z error <= 0.15 + 0.025 Z m. Weak alpha < .1.',
        'Coverage is on all affected even pixels. raw045.coarse_semantic_proxy repeats parent labels over all fine children, only even_reference directly matches the reference grid.'])
    (HERE/'clip_depth.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
    print(json.dumps([detail,coverage,stats_all['primary'],stats_all['top_cp']]))
if __name__=='__main__':main()
