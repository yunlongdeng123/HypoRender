"""Physical three-view RGB, calibrated projections and actual joint depth, frozen mask."""
from registration import *
from fixed import CAMS
from types import SimpleNamespace
@__import__('functools').lru_cache(None)
def get_physical_valid(c):
    q=read(W/'s1_multiview_a9_20261204/data/calibration.json')[c]
    k=np.array(q['K'])
    x,y=cv2.initUndistortRectifyMap(np.diag([4.,4.,1.])@k,np.array(q['source_distortion']),None,np.diag([2.,2.,1.])@k,(960,640),cv2.CV_32FC1)
    return (x>=0)&(x<1919)&(y>=0)&(y<1279)
from functools import lru_cache
here=Path(__file__).resolve().parent;job=W/here.name
proofs={k:read(job/k/'manifest.json') for k in ('probe','clip','road') if (job/k/'manifest.json').is_file()}
res=here/'records';fig=job/'figures';fig.mkdir(exist_ok=True)
assert sha(job/'mask.npz')==read(res/'trace.json')['mask']
def get(i,c,phase='probe'):
    name=f'{i:03}_{c}.npz';f=job/phase/name
    assert sha(f)==proofs[phase]['files'][name]['sha256']
    return np.load(f)
def gt(i,c):
    f=('holdout' if i%5==4 else 'train')+f'/physical/{i:03}_{c}.u8'
    assert sha(G/'rgb'/f)==files[f]
    return np.fromfile(G/'rgb'/f,dtype='B').reshape(640,960,3)
def sample(i,side=2):
    st=f'{i:03}_LF_a11';vv=[]
    for j in (1,side):
        c=m.CAM[j]
        with np.load(O/'ref'/f'{st}_{j}.npz') as s,get(i,c) as h:
            v=s['valid'];uv=s['uv'][v];r=s['z'][v]
            x,y=np.floor(uv+.5).astype(int).T
            z=h['z'][:,y,x];ok=h['alpha'][:,y,x]>=.5
            with np.load(O/'H15'/f'{st}_{j}.npz') as old:
                for key,prev in [('static','static'),('z','z'),('a11','owner')]:
                    np.testing.assert_allclose(h[key][0,y,x],old[prev][v,0],atol=.0005)
                solo=abs(old['solo_z'][v,0]-r).mean()
            dz=z-r;err=abs(dz)
            vv.append(dict(cam=c,gt_z=float(r.mean()),solo_error=float(solo),z=z.mean(1).tolist(),
                alpha=h['alpha'][:,y,x].mean(1).tolist(),a11=h['a11'][:,y,x].mean(1).tolist(),
                static=h['static'][:,y,x].mean(1).tolist(),owner_count=(h['a11'][:,y,x]>=.5).sum(1).tolist(),
                mae=err.mean(1).tolist(),pass_z=((err<=.15+.025*r)&ok).sum(1).tolist(),
                coords=uv.tolist()))
            if j==1:good=ok&(err<=.15+.025*r);prev_dz=dz
            else:good&=ok&(err<=.15+.025*r)
    return dict(raw=i,n=len(r),views=vv,dual=good.sum(1).tolist(),bias_gap=abs(prev_dz-dz).mean(1).tolist())
def compare(i,phase):
    ims={};photo=[]
    for j,c in enumerate(CAMS,1):
        real=gt(i,c)
        with get(i,c,phase) as h:
            rgb=h['rgb'];valid=get_physical_valid(c)
            ims[j]=[canvas(z[:,:,::-1].copy()) for z in [real,*rgb]]
            loss=np.abs(rgb.astype('f')-real).mean(3)
            owner=h['a11'];change=np.any(rgb[0]!=rgb[1],2)&valid
            bad=(loss[1]>loss[0]+10)&valid;better=(loss[1]+10<loss[0])&valid
            mv=(owner[1]>.1)&valid
            diff=loss[1]-loss[0];r=diff[change]
            photo.append(dict(raw=i,camera=c,changed=int(change.sum()),worse=int(bad.sum()),improved=int(better.sum()),
              a11=owner.sum((1,2)).tolist(),mae=loss[:,valid].mean(1).tolist(),change_mae=loss[:,change].mean(1).tolist() if change.any() else None,
              vehicle_mae=loss[:,mv].mean(1).tolist() if mv.any() else None,
              delta_max=float(r.max()) if len(r) else None,delta_min=float(r.min()) if len(r) else None,
              current=phase))
    pairs=[]
    with np.load(m.Z/f'motion/{i:03}.npz') as f:
        for side,pair in m.SIDES.items():
            p=f[pair]
            if not len(p): continue
            x,y=p[:,:2],p[:,2:4]
            d=np.stack([m.interp(u,x)-m.interp(v,y) for u,v in zip(ims[1],ims[side])],1)
            for tag in np.unique(p[:,4]):
                sel=p[:,4]==tag
                if sel.sum()<30:continue
                actor=m.aliases.get(int(tag),'static')
                shift=None
                if actor!='static':
                    z=m.shifts(ims,side,p,sel)
                    if 'estimates' in z:shift=[r['px'] if r['ok'] else None for r in z['estimates']]
                pairs.append(dict(raw=i,pair=pair,actor=actor,n=int(sel.sum()),px=shift,residual=abs(d[sel,1:]-d[sel,:1]).mean((0,2)).tolist()))
    return photo,pairs
def main():
    all4=[39,44,49,54];photo=[];pairs=[];stable=[]
    for i in range(39,55):
        if 'clip' not in proofs and i not in all4:continue
        phase='probe' if i in all4 else 'clip'
        rows,pp=compare(i,phase);photo+=rows;pairs+=pp
        for j,c in enumerate(CAMS):
            with get(i,c,phase) as q:
                if i in all4 and 'clip' in proofs:
                    with get(i,c,'clip') as h:
                        assert all(np.array_equal(h[k],q[k]) for k in q.files)
                a=q['alpha'];loss=(a[0]>.9)&(a[1]<.5)
                v=get_physical_valid(c)
                if loss.any():
                    y,x=np.nonzero(loss)
                    rows[j].update(lost=int(loss.sum()),lostvalid=int((loss&v).sum()),box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())])
        print(i,[(t['camera'],t['changed'],t.get('lost',0),round(t['mae'][1]-t['mae'][0],3)) for t in rows if t['changed']],[(a['n'],a['px']) for a in pp if a['actor']=='a11'])
    sets=[sample(i) for i in all4]
    for k in sets:
        print(k['raw'],k['dual'],[r['mae'] for r in k['views']])
    assert all(v['restored_exact'] and v['optimizer_updates']==0 for v in proofs.values())
    info={k:dict({s:u for s,u in v.items() if s!='files'},receipt=sha(job/k/'manifest.json'),replay_max=max(e['max'] for r in v['files'].values() for e in r['prior_rgb_replay'].values())) for k,v in proofs.items()}
    save(res/'comparison.json',dict(samples=sets,photo=photo,pairs=pairs,source=sha(__file__),capture=info,ref=sha(O/'ref/index.json'),data_order=['H15','suppressed'],px_order=['real','H15','suppressed']))
if __name__=='__main__':main()
