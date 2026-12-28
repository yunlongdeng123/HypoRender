"""Recompute only audit scalars for the D arm on the original support mask after joint coordinate change."""
from entrances import *
import cv2
cv2.setNumThreads(1)
A=ROOT.parent.parent
pix=A/'s1_directed_split_20261226/pixel.py'
target=A/'s1_directed_split_20261226/records/targets.json'
mfile=A/'s1_side_audit_20261225/records/road.json'
rfile=A/'s1_visibility_loss_20261225/records/rays.json'
f=W/'s1_a3_visibility_20261225/world_support.npz'
spec=read(target)
assert sha(pix)==spec['algorithm'] and sha(mfile)==spec['masks'] and sha(rfile)==spec['rays'] and sha(f)==spec['world']
s=SimpleNamespace(tol=lambda z:.15+.025*z)
text=pix.read_text()
exec(text[text.index('def targets'):text.index('def score')])
def summary(a):
    return dict(n=len(a),correct=int((a[:,0]<=a[:,1]).sum()),mae_m=round(float(a[:,0].mean()),7),p95_m=round(float(np.quantile(a[:,0],.95)),7))
def main():
    t=time.time()
    masks=read(mfile);signals=read(rfile)
    with np.load(f) as d:
        xyz=d['xyz'].astype(float);raws=d['raws']
    xyz[:,2]+=shift[raws]
    views={q['raw']:q for q in read(cfg['front3_views']) if q['camera']==spec['camera']}
    paired=[[],[]];allrows=[[],[]];counts=[];changes=[]
    for i in train:
        v=views[i];key=f"{i:03}_{v['camera']}.npy"
        m=Path(masks['folder'])/key
        assert sha(m)==masks['masks'][key]
        owner=cv2.imread(v['instance'],-1)
        area=(np.unpackbits(np.load(m)).reshape(320,480)>0)&(owner==4)
        assert area.sum()==spec['rows'][key]['mask']
        if not area.any():continue
        C=np.array(v['T_source_world_from_camera']);C[2,3]+=shift[i]
        _,m=targets(xyz,raws,i,dict(v,T_source_world_from_camera=C.tolist()),0.)
        m=np.where(area,m,0).ravel().astype('f')
        p=Path(spec['folder'])/key
        assert sha(p)==spec['rows'][key]['sha']
        ind,z=np.load(p).T
        original=np.zeros_like(m);original[ind.astype(int)]=z
        p=Path(signals['folder'])/key
        assert sha(p)==signals['rows'][key]['sha']
        a=np.load(p);r=a[a[:,1]==2]
        uv=r[:,0].astype(int);gt=r[:,2]
        both=(original>0)&(m>0)
        changes.append(abs(m[both]-original[both]))
        for j,y in enumerate([original,m]):
            e=abs(y[uv]-gt);tol=s.tol(gt);q=np.stack([e,tol],1)
            paired[j].append(q[both[uv]])
            allrows[j].append(q[y[uv]>0])
        counts.append([len(ind),(m>0).sum(),both.sum(),len(gt)])
        if not len(counts)%30:print(i,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    dif=np.concatenate(changes)
    v=np.sum(counts,axis=0)
    out=dict(target_sha=sha(target),offsets=sha(ROOT/'space.json'),active=len(counts),old_new_common_audit=v.tolist(),paired=[summary(np.concatenate(x)) for x in paired],all=[summary(np.concatenate(x)) for x in allrows],common_dz_above15cm=int((dif>.15).sum()),common_dz_q50_95=np.quantile(dif,[.5,.95]).tolist(),method='Existing D median rule reprojected onto original immutable RGB mask, same raw translation for beams and camera. Training-only other-source selection. Direct training-frame LiDAR is for auditing and never selects targets. No arrays persisted.')
    print(out)
    assert int(v[0])==spec['totals']['n'] and out['all'][0]['correct']==spec['totals']['correct']
    save(ROOT/'median_shift.json',out)
if __name__=='__main__':main()
