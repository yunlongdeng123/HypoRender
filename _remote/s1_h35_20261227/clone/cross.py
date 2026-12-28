"""Check centers, not Gaussian footprints. Not a deletion rule."""
from audit import *
from scipy.spatial.distance import pdist
import resource
S=ROOT.parent.parent/'s1_nearfield_20261227/lidar/score.py'
code=S.read_text()
assert sha(S)==read(S.parent/'summary.json')['script']
exec(code[code.index('def slabs('):code.index('def group(')])
exec(code[code.index('def screen('):code.index('def pct(')])
def scan(f,pos):
    with np.load(f) as s:
        o=s['origin'].astype(float);d=s['unit'].astype(float);r=s['r'];r2=s['r2']
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        rr=np.where(r2>0,np.minimum(r,r2),r)
        ego=s['ego'];boxes=s['boxes'];good=s['allow']&(rr>2.9)
    ctr=o.mean(0)
    o,d,rr=o[good],d[good],rr[good]
    envelope=np.linalg.norm(o-ctr,axis=1).max()+.060001
    v=pos-ctr
    rho=np.linalg.norm(v,axis=1)
    inc=np.where((rho>=2.5-envelope)&(rho<=35+envelope))[0]
    result=np.zeros(len(pos),int)
    if not len(inc):return result,ctr
    assert np.all(rho[inc]>envelope)
    tree=cKDTree(d)
    for j in range(0,len(inc),64):
        ix=inc[j:j+64]
        rad=2*np.sin(.5*np.arcsin(envelope/rho[ix]))
        hits=tree.query_ball_point(v[ix]/rho[ix,None],r=rad,workers=1)
        i=np.repeat(ix,[len(t) for t in hits])
        if not len(i):continue
        k=np.concatenate(hits).astype(int)
        rel=pos[i]-o[k];t=np.einsum('ij,ij->i',rel,d[k])
        perp2=np.einsum('ij,ij->i',rel,rel)-t*t
        use=(t>=2.5)&(t<=35)&(t+.4<rr[k])&(perp2<=.06**2)
        if not use.any():continue
        i,k,t=i[use],k[use],t[use]
        u,inverse=np.unique(k,return_inverse=True)
        ok=t+.4<slabs(o[u],d[u],ego,boxes)[inverse]
        result+=np.bincount(i[ok],minlength=len(pos))
    return result,ctr
def main():
    test_slabs()
    t=time.time()
    d=select();g=flags(d)
    meta=read(M/'sweeps.json')
    rng=np.random.default_rng(6527)
    controls={'road_near':g['road_9x9_abs10cm']&g['road_9x9_supported'],'pole_near':g['strict_pole']&(d['near']>=2)}
    choose=g['high_and_wide'].copy()
    for name,k in controls.items():
        sample=np.zeros(len(k),bool)
        sample[rng.choice(np.where(k)[0],min(k.sum(),256),replace=False)]=True
        g[name]=sample
        choose|=sample
    pos=d['xyz'][choose]-meta['anchor']
    print('centres',len(pos))
    rows=[]
    for j,m in enumerate(meta['frames']):
        i=m['raw']
        file=M/'top'/f'{i:03}.npz'
        assert sha(file)==m['sha']
        rows.append(scan(file,pos))
        if not j%20:print(i,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    count,org=map(np.stack,zip(*rows))
    count=np.where(abs(np.array(train)[:,None]-d['raw'][choose])>=5,count,0)
    np.savez(O/'cross.npz',choose=choose,count=count,org=org)
    ok,good,spread,angle,bins=screen(count,pos,org)
    target=(d['ids'][choose]==394304).argmax()
    out=dict(sha=sha(S),method='Center only. Skip |raw difference| <5. Zero scale used for free-space test. No occupancy deletion. Controls are random with seed 6527.',
       target=dict(overall=bool(ok[target]),beams=int(count[:,target].sum()),good_frames=int(good[target]),baseline_m=float(spread[target]),angle=float(angle[target]),by_frame={str(f):int(count[i,target]) for i,f in enumerate(train) if count[i,target]}),groups={})
    for name in ('high_and_wide','loose','review','strongrule','road_near','pole_near'):
        k=g[name][choose]
        out['groups'][name]=dict(n=int(k.sum()),passed=int((ok&k).sum()),any_beam=int((k&(count.sum(0)>0)).sum()))
    print(out)
    save(ROOT/'cross.json',out)
if __name__=='__main__':main()
