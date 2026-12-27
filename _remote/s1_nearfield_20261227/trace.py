"""Track one seed across independent states. Use only the measured UID intersection to infer motion."""
from fixed import *
import numpy as np
from scipy.special import expit
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
job=W/here.name
seed=394304
cfg=read(R/'config_C.json')
T=np.loadtxt(R/'inputs/transform_matrix.txt')
inv=np.linalg.inv(T);fac=np.linalg.norm(T[:3,0])
world=lambda x:x@inv[:3,:3].T+inv[:3,3]
orig=np.load(cfg['capture_box_mask'])
assert not orig['remove'][seed]
pt=world(orig['xyz_model'][seed])
r0='044_LF_a11_2'
ref=np.load(W/'s1_registration_20261227/ref'/(r0+'.npz'))
p=np.floor(ref['uv'][ref['valid']]+.5)
v=next(r for r in read(cfg['front3_views']) if r['raw']==44 and r['camera']==CAMS[1])
pose=T@v['T_source_world_from_camera'];pose[:3,:3]/=fac
K=np.diag([2.,2.,1])@v['K'];f=np.diag(K)[:2]
def projected(x,sd,q,op):
    # This seed alone. Per-ray extinction is permutation invariant.
    zcam=(x-pose[:3,3])@pose[:3,:3]/fac
    use=(zcam[:,2]>.2)&(zcam[:,2]<=10)
    out=np.zeros((len(x),len(p)),float)
    if use.any():
        z=zcam[use,2];d=zcam[use,:2]/z[:,None];screen=d*f+K[:2,2]-.5
        lim=1.3*np.array([480,320])/f
        J=np.concatenate([np.tile(np.eye(2),(len(z),1,1)),-np.clip(d,-lim,lim)[:,:,None]],-1)*(f[None,:,None]/z[:,None,None])
        rot=Rotation.from_quat(q[use][:,[1,2,3,0]]).as_matrix()
        L=J@((pose[:3,:3].T@rot)*sd[use,None,:])
        diff=p[None]-screen[:,None]
        a=np.minimum(.99,op[use,None]*np.exp(-.5*np.einsum('kbi,kij,kbj->kb',diff,np.linalg.inv(L@L.transpose(0,2,1)+np.eye(2)*.3),diff)))
        out[use]=np.where(a>=1/255,a,0)
    return out
def quant(x):return np.percentile(x,[0,50,95,100]).tolist() if len(x) else None
def dist(x):return np.linalg.norm(x,axis=1)
def main():
    rec={};prior={};focus=np.load(job/'rays'/(r0+'.npz'))
    evidence=np.load(job/'lidar/evidence.npz')
    flagged=evidence['uid'][evidence['remove']]
    for k,parent in [('D02',None),('D05','D02'),('D10','D05'),('D15','D10'),('H14','D10'),('H15','H14')]:
        a=np.load(job/(k+'.npz'));lin=a['lineage'];i=lin==seed
        uid,x,sd,q,op,b,bk=[a[s][i] for s in ['uid','xyz','sd','q','op','birth','blocked']]
        op=expit(op);sd=np.exp(sd)/fac
        pos=world(x);w=projected(x,sd,q,op);hit=w.max(1)>0
        assert (uid==seed).sum()==1
        count=np.bincount(lin);r=dict(sha=str(a['digest']),n=len(uid),total=len(lin),rank=1+int((count>len(uid)).sum()),
            hit=int(hit.sum()),extinction=float((1-np.prod(1-w,0)).mean()),birth_sgcm=int((b%100==50).sum()),blocked=int(bk.sum()),
            orig_shift=dist(pos[uid==seed]-pt).item(),orig_z=float(pos[uid==seed,2][0]),displ=quant(dist(pos-pt)),z=quant(pos[:,2]-pt[2]),alpha=quant(op),surface=int((abs(pos[:,2]-pt[2])<.2).sum()))
        if parent:
            u0,p0=prior[parent]
            _,ii,jj=np.intersect1d(uid,u0,return_indices=True)
            shift=dist(pos[ii]-p0[jj]);same=hit[ii]
            r.update(parent=parent,survive=len(ii),new=len(uid)-len(ii),lost=len(u0)-len(ii),shift=quant(shift),hit_shared=int(same.sum()),hit_shift=quant(shift[same]))
        prior[k]=uid,pos;rec[k]=r
        print(k,r['n'],r['rank'],r['hit'],round(r['extinction'],4),round(r['orig_shift'],4),r['birth_sgcm'],r.get('hit_shift'))
    fid=focus['uid'];idx=np.searchsorted(a['uid'],fid)
    assert np.array_equal(a['uid'][idx],fid) and np.array_equal(np.sort(fid[lin[idx]==seed]),uid[hit])
    assert len(fid)==589 and hit.sum()==588
    table=[]
    for j in np.argsort(-focus['mass'])[:5]:
        h=int(np.where(evidence['uid']==fid[j])[0][0])
        table.append(dict(uid=int(fid[j]),seed=int(lin[idx[j]]),birth=int(a['birth'][idx[j]]),alpha=float(expit(a['op'][idx[j]])),z=float(focus['depth'][j]),mass=float(focus['mass'][j]),free=int(evidence['free_frames'][h]),beams=int(evidence['free_beams'][h]),nearest=float(evidence['nearest_m'][h]),mute=bool(evidence['remove'][h])))
    mask=set();cases={}
    for path in sorted((job/'rays').glob('*.npz')):
        q0=np.load(path);u=q0['uid'];family=lin[np.searchsorted(a['uid'],u)]==seed
        mass=float(q0['mass'][family].sum())
        if mass>=.1:mask.update(u[family&np.isin(u,flagged)].tolist())
        cases[path.stem]=dict(n=len(u),family=int(family.sum()),mass=mass,cross=int(np.isin(u,flagged).sum()))
    chosen=np.array(sorted(mask),dtype='i8');assert len(chosen)>0
    np.savez(job/'mask.npz',uid=chosen)
    for name,c in cases.items():
        q0=np.load(job/'rays'/(name+'.npz'));used=np.isin(q0['uid'],chosen)
        c.update(mute=int(used.sum()),estimate_after=float((1-np.prod(1-q0['w'][~used],axis=0)).mean()),before=float(q0['cuda'].mean()))
    print(cases)
    bins,n=np.unique(b[hit],return_counts=True)
    focus_stats=dict(n=len(fid),rays=len(p),per_ray=quant((focus['w']>0).sum(0)),opacity=quant(expit(a['op'][idx])),major_px=quant(focus['sd_px'][:,1]),depth=quant(focus['depth']),offset=quant(dist(pos[hit]-pt)),dz=quant(pos[hit,2]-pt[2]),birth=dict(zip(map(str,bins),map(int,n))),after_reset=int((b[hit]>12000).sum()),top=table)
    print(len(chosen),focus_stats)
    (here/'records').mkdir(exist_ok=True)
    save(here/'records/trace.json',dict(states=rec,quantiles=[0,50,95,100],seed=seed,initial=pt.tolist(),focus=focus_stats,views=cases,mask_count=len(chosen),
        policy='One lineage only. Sum of visible weights on a11 >=0.10 per view at least once. Within qualifying views, only participating UIDs individually passing 6 cm multi-frame TOP free-space and no surface/column veto. Same set in every camera and time.',
        mask=sha(job/'mask.npz'),uid_sha=hashlib.sha256(chosen.tobytes()).hexdigest(),laser=sha(job/'lidar/evidence.npz'),source=sha(__file__)))
if __name__=='__main__':main()
