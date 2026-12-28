"""Read-only CPU forward check. The vehicle LiDAR samples are labels only, never used to flag seeds."""
import os,sys,time,json,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit
from collections import defaultdict
A=Path(__file__).resolve().parent
Q=A.parents[2]
B=A.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
R=W/'s1_surface_20261226/D/runtime'
N=W/'s1_nearfield_20261227'
M=W/'s1_registration_20261227'
Z=W/B.name/'clone'
tags=['D02','D05','D10','H14','H15']
read=lambda p:json.loads(Path(p).read_bytes())
def save(name,v):
    (A/name).write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
cfg=read(R/'config_C.json')
T=np.loadtxt(R/'inputs/transform_matrix.txt')
inv=np.linalg.inv(T)
fac=np.linalg.norm(T[:3,0])
world=lambda xyz:xyz@inv[:3,:3].T+inv[:3,3]
views={(v['raw'],v['camera']):v for v in read(cfg['front3_views'])}
cams=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
target=394304
key='044_LF_a11_2'

def packet_groups():
    v=defaultdict(list)
    for p in sorted((M/'ref').glob('*.npz')):
        raw,pair,vehicle,cam=p.stem.split('_')
        assert int(raw)%5==4
        with np.load(p) as ref:
            keep=ref['valid']
            pts=np.floor(ref['uv'][keep]+.5)
            z=ref['z'][keep]
            if not len(z):
                assert p.stem in ('104_FR_a7_1','104_FR_a7_3')
                continue
            assert np.all(z>0)
            v[(int(raw),cams[int(cam)-1])].append((p.stem,vehicle,pts,z))
    return v

def project(pts,dist,xyz,sd,q,opacity,lineage,uid,k,v,zcam):
    # Center-only optical-depth selection. Each camera uses its own K and physical pose.
    # Same unfiltered conic as trace.py. Discard only splats unable to reach alpha >= 1/255.
    f=np.diag(k)[:2];lim=1.3*np.array([480,320])/f
    z=zcam[:,2];xy=zcam[:,:2]/z[:,None]
    screen=xy*f+k[:2,2]-.5
    d=np.clip(xy,-lim,lim)
    upper=(sd[v].max(1)*f.max()/z)**2*(1+np.sum(d*d,1))+.3
    radius=np.sqrt(2*np.maximum(0,np.log(255.*opacity[v].astype('d')))*upper)+1e-3
    ok=((screen+radius[:,None]>=pts.min(0))&(screen-radius[:,None]<=pts.max(0))).all(1)
    v=v[ok];z=z[ok];screen=screen[ok];d=d[ok]
    order=np.argsort(z);v=v[order];z=z[order];screen=screen[order];d=d[order]
    trans=np.ones(len(pts));root=defaultdict(float)
    hits=[];sel=[];masses=[]
    for i in range(0,len(z),640):
        ix=slice(i,i+640);idx=v[ix]
        rot=Rotation.from_quat(q[idx][:,[1,2,3,0]]).as_matrix()
        mat=(xyz.T@rot)*sd[idx,None,:]
        J=np.concatenate([np.broadcast_to(np.eye(2),(len(idx),2,2)),-d[ix,:,None]],-1)*(f[None,:,None]/z[ix,None,None])
        L=J@mat
        invcov=np.linalg.inv(L@L.transpose(0,2,1)+np.eye(2)*.3)
        diff=pts[None]-screen[ix,None]
        power=-.5*np.einsum('kbi,kij,kbj->kb',diff,invcov,diff)
        w=np.minimum(.99,opacity[idx,None]*np.exp(power))
        w[(w<1/255)|(2*z[ix,None]>dist[None,:])]=0
        mask=w.max(1)>0
        if not mask.any():continue
        w=w[mask];idx=idx[mask]
        cum=np.cumprod(1.-w,axis=0)
        coeff=w*np.vstack((trans,cum[:-1]*trans[None]))
        trans*=cum[-1]
        hits.extend(idx.tolist())
        masses.extend(coeff.mean(axis=1).tolist())
    for idx,m in zip(hits,masses):root[int(lineage[idx])]+=m
    assert abs(sum(root.values())-(1.-trans).mean())<1.e-6
    return root,np.array(hits,dtype=np.int64),np.array(masses),1.-trans

def evaluate(tag,groups):
    path=N/(tag+'.npz')
    with np.load(path) as state:
        assert str(state['digest'])==read(B/'families'/(tag+'.json'))['source']
        x,sd,q,op,root,uid=[state[k] for k in ('xyz','sd','q','op','lineage','uid')]
        opacity=expit(op);sd=np.exp(sd)/fac
    active=np.flatnonzero(opacity>=1./255)
    stats=[];all_mass=defaultdict(float)
    start=time.monotonic()
    for (raw,camera),packets in groups.items():
        view=views[raw,camera]
        pose=T@view['T_source_world_from_camera'];pose[:3,:3]/=fac
        K=np.diag([2.,2.,1])@view['K']
        r=pose[:3,:3]
        z=(x[:,0]*r[0,2]+x[:,1]*r[1,2]+x[:,2]*r[2,2]-pose[:3,3]@r[:,2])/fac
        sel=np.flatnonzero((z>.19)&(z<10.01)&(opacity>=1./255))
        zcam=(x[sel]-pose[:3,3])@r/fac
        keep=(zcam[:,2]>.2)&(zcam[:,2]<=10.)
        for name,vehicle,p,d in packets:
            mass,hits,co,att=project(p,d,r,sd,q,opacity,root,uid,K,sel[keep],zcam[keep])
            for k,v in mass.items():all_mass[k]+=v
            out=dict(name=name,vehicle=vehicle,n=len(d),min_z=float(d.min()),mass=float(att.mean()),n_hits=len(hits),
                n_roots=len(mass),above_half=int((att>.5).sum()),top=sorted(mass.items(),key=lambda u:-u[1])[:5])
            if name==key:
                old=read(B/'families'/(tag+'.json'))
                assert len(d)==51 and len(hits)==old['all_hit']
                assert abs(old['transmission_loss']-out['mass'])<1.e-6
                assert abs(old['stats']['focus']['mass']-mass.get(target,0))<1.e-6
                out['matched_family']=True
            if tag=='H15' and vehicle=='a11':
                with np.load(N/'rays'/(name+'.npz')) as ref:
                    ia=np.argsort(uid[hits]);ib=np.argsort(ref['uid'])
                    assert np.array_equal(uid[hits][ia],ref['uid'][ib])
                    assert np.allclose(co[ia],ref['mass'][ib],atol=2e-6)
                    out['h15_forward_absolute_error_max']=float(abs(att-(1.-np.prod(1-ref['w'],axis=0))).max())
            stats.append(out)
    total=sum(all_mass.values())
    print(tag,'rays',sum(v['n'] for v in stats),'loss',round(total/len(stats),5),'top',sorted(all_mass.items(),key=lambda u:-u[1])[:6],round(time.monotonic()-start,2),flush=True)
    return dict(snap=sha(path),records=stats,roots=sorted(all_mass.items(),key=lambda u:-u[1]))
def main():
    groups=packet_groups()
    assert sum(map(len,groups.values()))==106
    info=dict(source=sha(__file__),method='Physical 960x640. Equal weight on 106 nonempty (raw104 a7 both views omitted from 108) raw-pair-vehicle-camera groups, valid per-group LiDAR rays. Front-to-back expected alpha mass of static centers in (0.2, min(10, Z/2)] m. Projection diagnostics, not a visibility oracle. Controls at a11 use the earlier 51-ray reconstruction and eight H15 UID blocks.',tags={})
    for tag in tags:
        info['tags'][tag]=evaluate(tag,groups)
        save('probes.json',info)
if __name__=='__main__':main()
