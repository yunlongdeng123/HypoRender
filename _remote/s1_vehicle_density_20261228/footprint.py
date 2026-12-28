"""Shared sparse rasterizer under identical GT object pose. No world occluders, no fit."""
import os,sys,inspect,gc
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from contribution import here,r,base,sha,read,J,W,b,state,output
sys.path.insert(0,str(base/'diagnosis/pose'))
import common as cm
def one(o,car,pkt,raw,coord,gt):
    cam=np.array(pkt['T_omnire_from_camera']);K=np.diag([2.,2.,1.])@pkt['K']
    mat=o['label'][raw];rot=Rotation.from_matrix(mat[:3,:3]);bias=mat[:3,3]
    p=(rot.apply(car['x'])+bias-cam[:3,3])@cam[:3,:3]
    q=(rot*Rotation.from_quat(car['q'][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
    pix=np.floor(coord+.5).astype(int)
    idx,ray,alpha,tile,z=r.splats(dict(sd=car['sd'],op=car['op'],q=q),(p,K,cam[:3,:3]),pix)
    ray,idx,alpha,z=[x[tile] for x in [ray,idx,alpha,z]]
    w=np.zeros(len(idx))
    sl=np.r_[0,np.bincount(ray,minlength=len(gt)).cumsum()]
    for lo,hi in zip(sl,sl[1:]):
        if hi<=lo:continue
        a=np.cumprod(1.-alpha[lo:hi]);n=int((a>=.0001).sum())
        if n:w[lo:lo+n]=alpha[lo:lo+n]*np.r_[1.,a[:n-1]]
    a=np.bincount(ray,w,minlength=len(gt))
    depth=np.bincount(ray,z*w,minlength=len(gt))/a.clip(1e-6)
    good=(a>=.5)&(abs(depth-gt)<=.15+.025*gt)
    mass=np.bincount(idx,w,minlength=len(p));active=np.flatnonzero(mass>0)
    pc=p[active];sd=car['sd'][active]
    f=K.diagonal()[:2];lim=1.3*np.array([480,320])/f
    xy=(pc[:,:2]/pc[:,2,None]).clip(-lim,lim)
    Jac=np.concatenate([np.broadcast_to(np.eye(2),(len(pc),2,2)),-xy[:,:,None]],-1)*(f[None,:,None]/pc[:,2,None,None])
    V=cam[:3,:3].T@Rotation.from_quat(q[active][:,[1,2,3,0]]).as_matrix()*sd[:,None,:]
    M=Jac@V
    C=M@M.transpose(0,2,1)+np.eye(2)*.3
    sigma=np.sqrt(np.linalg.eigvalsh(C)[:,-1])
    return good,a,np.stack([mass[active],sigma,sd.max(1)*100,car['op'][active]],axis=1),int((w>0).sum())
def report(label,actors,cams,rows):
    if label=='Omni':carset=actors
    else:
        folder={'P05':W/here.name/'score/P05','A':J/'coord/eval/Z05','Z25':J/'scale_z/25000/eval'}[label]
        s,_=state(folder,25000 if label=='Z25' else 5000)
        carset={}
        for name,t in [('a3',4),('a17',18)]:
            a=s['dyn'][t]
            carset[name]=dict(a,x=a['x']/r.fac)
        del s
        gc.collect()
    ans={}
    for name in ('a3','a17'):
        pairs=hits=coverage=nb=0;mass=0.;data=[]
        for k,(row,x,_) in rows.items():
            if k not in cm.OBS['units'] or row['actor']!=name:continue
            raw=row['raw'];both=[];ok=[]
            for col,cam in enumerate((1,3)):
                pkt=cams[raw,b.CAM[cam-1]]
                success,a,v,n=one(actors[name],carset[name],pkt,raw,x['uv'][:,col],x['gt'][:,col])
                mass+=a.sum();nb+=n;data.append(v)
                both.append(a>=.5);ok.append(success)
            hits+=int(np.logical_and(*ok).sum());pairs+=len(a)
            coverage+=int(np.logical_and(*both).sum())
        w,sig,rad,op=np.vstack(data).T
        assert abs(w.sum()-mass)<1e-6
        def quant(x):
            order=x.argsort()
            return np.round(x[order][np.searchsorted(w[order].cumsum(),mass*np.array([.1,.5,.9]))],5).tolist()
        ans[name]=dict(pairs=pairs,hits=hits,covered=coverage,mean_terms=nb/(pairs*2),alpha=mass/(pairs*2),
          visible_sigma_px=quant(sig),visible_sigma_cm=quant(rad),visible_opacity=quant(op),above5_share=w[op>.05].sum()/mass)
        if label in ('Omni','Z25'):
            x='Omni_raw_label' if label=='Omni' else 'Z_raw_label'
            ref=read(cm.D/'common_raster_25000.json')['groups'][name]['modes'][x]
            assert (hits,coverage)==(ref['good'],ref['covered'])
    print(label,ans['a17'],flush=True)
    output(here/f'footprint_{label}.json',dict(source=sha(__file__),camera=sha(cm.D/'common.py'),rasterizer=sha(r.PROJECT),
     label=label,actors=ans,protocol='Identical unoptimized object pose, same K and 960x640 physical cameras. Single-car sparse replay at a3/a17 shared rays, not native full renders. Quantiles p10,50,90 weighted by per-view T*alpha. Largest projected standard deviation after .3px^2 blur, not raster tile radius.'))
if __name__=='__main__':
    rows,_,_=r.load(25000)
    actors,cams,_,_,_=cm.omni()
    for label in sys.argv[1:]:report(label,actors,cams,rows)
