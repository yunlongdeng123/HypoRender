"""Depth ordered projection for inspecting initial geometry. No training or CUDA."""
from pathlib import Path
import cv2,json
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from network import B, Bank, packet, matrices, sha

def project(bank,r,c):
    cam=packet(r,c,evaluation=True)
    v=cam['view'].numpy().astype('d')
    k=cam['K'].numpy().astype('d')
    state,active=bank.state(r,matrices(cam['view'],cam['K'])[2])
    x,rgb,s,op,q=[a.numpy() for a in state]
    xyz=x@v[:3,:3].T+v[:3,3]
    z=xyz[:,2]
    uv=(xyz@k.T)[:,:2]/np.maximum(.01,z[:,None])
    subset=np.flatnonzero(active.numpy()&(z>.35)&(uv>-14).all(1)&(uv<[494,334]).all(1))
    order=subset[np.argsort(z[subset],kind='stable')]
    image=np.zeros((320,480,3),'f')
    trans=np.ones((320,480),'f')
    person=np.zeros_like(trans)
    def draw(group):
        if not len(group):return
        U=uv[group]
        J=np.zeros((len(U),2,3))
        J[:,0,0]=k[0,0]
        J[:,1,1]=k[1,1]
        J[:,:,2]=k[:2,2]-U
        jacobian=J/z[group,None,None]@v[:3,:3]
        axis=Rotation.from_quat(q[group][:,[1,2,3,0]]).as_matrix()
        splat=(jacobian@axis)*s[group,None,:]
        cov=splat@splat.transpose(0,2,1)+.3*np.eye(2)
        conic=np.linalg.inv(cov)
        radius=np.minimum(13,np.ceil(3*np.sqrt(np.linalg.eigvalsh(cov)[:,1]))).astype(int)
        for ring in (2,4,7,13):
            lower={2:0,4:2,7:4,13:7}[ring]
            ids=np.flatnonzero((radius>lower)&(radius<=ring))
            if not len(ids):continue
            for a in range(0,len(ids),2048):
                take=ids[a:a+2048]
                for y in range(-ring,ring+1):
                    d=np.arange(-ring,ring+1)
                    xi=np.rint(U[take,0]).astype(int)[:,None]+d
                    yi=np.rint(U[take,1]).astype(int)[:,None]+y
                    dx,dy=xi-U[take,0,None],yi-U[take,1,None]
                    m=conic[take]
                    power=dx**2*m[:,0,0,None]+2*dx*dy*m[:,0,1,None]+dy**2*m[:,1,1,None]
                    alpha=op[group[take]]*np.exp(-.5*power)
                    i,j=np.nonzero((alpha>=1/255)&(xi>=0)&(xi<480)&(yi>=0)&(yi<320))
                    if len(i):parts.append((take[i],yi[i,0]*480+xi[i,j],alpha[i,j]))
        if not parts:return
        idx,pix,a=map(np.concatenate,zip(*parts))
        p=np.lexsort((idx,pix))
        pix,a,ids=pix[p],a[p],group[idx[p]]
        starts=np.r_[0,1+np.flatnonzero(np.diff(pix))]
        pixels=pix[starts]
        cumulative=np.r_[0,np.cumsum(np.log1p(-a))]
        w=np.exp(cumulative[:-1]-np.repeat(cumulative[starts],np.diff(np.r_[starts,len(a)])))*a
        old=trans.flat[pixels]
        image.reshape(-1,3)[pixels]+=old[:,None]*np.add.reduceat(w[:,None]*rgb[ids],starts,axis=0)
        person.flat[pixels]+=old*np.add.reduceat(w*(ids>=len(bank.initial)),starts)
        trans.flat[pixels]*=np.maximum(0,1-np.add.reduceat(w,starts))
    for i in range(0,len(order),4096):
        parts=[]
        draw(order[i:i+4096])
    photo=cam['rgb'].permute(1,2,0).numpy()
    mask=cam['mask'].numpy()
    coverage=np.stack([person*.3,person,person*.86],axis=-1)
    coverage[mask]=[1.,.63,.18]
    panel=np.hstack([photo,image,coverage])
    out=B/'upper_preview'/f'{r:03}_{c}.jpg'
    assert cv2.imwrite(str(out),np.uint8(np.clip(panel[:,:,::-1]*255,0,255)),[cv2.IMWRITE_JPEG_QUALITY,94])
    return dict(raw=r,camera=c,centres=len(order),mask_hits=int(mask.sum()),
        mass_at_hits=float(person[mask].mean()) if mask.any() else None,
        area=float(person.sum()),sha256=sha(out))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(692)
    bank=Bank()
    (B/'upper_preview').mkdir(exist_ok=True)
    result=[]
    with torch.no_grad():
        for r,c in [(70,0),(80,0),(90,0),(96,0),(120,0),(120,1),(150,1)]:
            result.append(project(bank,r,c))
            print(result[-1],flush=True)
    (B/'upper_projection.json').write_text(json.dumps(dict(kind='initial CPU sorted Gaussian splats with black environment and 13px footprint cap', samples=result),indent=2)+'\n')

