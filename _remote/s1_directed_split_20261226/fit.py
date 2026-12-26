"""Fit a fixed two-child decomposition of a3 with measured training road support.
No learner updates. No validation images, evaluation rays or evaluation masks are read."""
import sys,json,hashlib,io,ctypes as ct,time
from pathlib import Path
import numpy as np
import cv2
A=Path(__file__).resolve().parent
E=A.parent/'s1_a3_visibility_20261225'
L=A.parent/'s1_visibility_loss_20261225'
sys.path.insert(0,str(E))
import footprint as f
from anchor import sha,read,save,W,ROOT,H,PIN,CAM
D=W/A.name
REC=A/'records'
assert __debug__
assert sha(E/'footprint.py')=='e4ca6ae717ce5451619ff3c83c9d160487a2075ebf18be42be15345a1797bfbe'
assert sha(H/'local_a3.npz')=='0f357d709ecdb12694049ad678e8ac627101091627170bc0770905fa9162cec7'
assert sha(L/'records/rays.json')=='b5d724f892a3abf6deb22d19313f142e2185a8224c4c8e16a540f9754302b531'
assert sha(Path(f.arg['front3_views']))==f.arg['front3_views_sha256']
rays=read(L/'records/rays.json')
assert rays['actors'][2]==4 and rays['train_only'] and rays['top_first_only']
assert read(ROOT/'job/complete.json')['sha256']==PIN
FIT=[i for i in range(199) if i%5 in (0,1,2)]
CHECK=list(range(3,199,5))
assert len(FIT)==120 and len(CHECK)==40
cv2.setNumThreads(1)
def labels(i,k):
    assert i in FIT or i in CHECK
    v=f.V[i,CAM[k]]
    def source(kind):
        b=Path(v[kind]).read_bytes()
        assert hashlib.sha256(b).hexdigest()==v['input_sha256'][kind]
        if kind=='semantic':return np.load(io.BytesIO(b),allow_pickle=False)
        return cv2.imdecode(np.frombuffer(b,np.uint8),-1)
    inst=source('instance')
    return (inst==4)&np.isin(source('semantic'),np.arange(13,19))&(source('valid')>0)
def road(i):
    assert i in FIT or i in CHECK
    key=f'{i:03}_CAM_FRONT_RIGHT.npy'
    p=Path(rays['folder'])/key
    assert sha(p)==rays['rows'][key]['sha']
    q=np.load(p,allow_pickle=False)
    q=q[q[:,1]==2]
    pix=q[:,0].astype(int)
    assert np.all(np.diff(pix)>0)
    return pix//480,pix%480,q[:,2].astype('d')
def project(i,k,xyz,base):
    R,c,_,_,K=f.physical(i,k)
    p=(xyz/f.scale)@R.T+c
    z=np.maximum(.001,p[:,2:])
    fl=K.diagonal()[:2]
    xy=p[:,:2]/z
    limit=1.3*np.array([240,160])/fl
    J=(R@base)
    J=(J[:,:2]-J[:,2:]*np.clip(xy,-limit,limit)[:,:,None])*(fl/z)[:,:,None]
    xx=(J[:,0]**2).sum(1)+.3
    yy=(J[:,1]**2).sum(1)+.3
    xy01=(J[:,0]*J[:,1]).sum(1)
    mat=np.ascontiguousarray(np.c_[xy*fl+K[:2,2]-.5,xx,xy01,yy,p[:,2]],dtype='d')
    return mat,np.sqrt(xx*yy-xy01**2)
def thickness(mat,alpha,pix):
    op=ct.CDLL(str(D/'ellipse.so')).accumulate_road
    op.argtypes=[ct.c_int]+[ct.c_void_p]*6
    op.restype=None
    y,x,z=pix
    row=np.r_[0,np.cumsum(np.bincount(y,minlength=320))].astype('i')
    col=np.ascontiguousarray(x,dtype='i')
    depth=np.ascontiguousarray(z,dtype='d')
    out=np.zeros(len(mat),'d')
    assert alpha.shape==out.shape and mat.shape==(len(out),6) and len(row)==321
    assert np.all(np.isfinite(mat)) and alpha.dtype==mat.dtype==out.dtype and mat.flags.c_contiguous and alpha.flags.c_contiguous
    op(len(out),*(v.ctypes.data for v in (mat,alpha,row,col,depth,out)))
    return out
def centre(m,body):
    x,y=np.floor(m[:,:2]+.5).astype(int).T
    ok=(x>=0)&(x<480)&(y>=0)&(y<320)&(m[:,5]>.2)
    ok[ok]=body[y[ok],x[ok]]
    return ok
def run():
    assert not (D/'plan.npz').exists()
    tic=time.monotonic()
    a=f.a
    sel=np.flatnonzero(f.sigma.max(1)>=.20)
    xyz=a['xyz'][sel].astype('d')
    sigma=a['sigma'][sel].astype('d')
    q=f.Q[sel];opacity=a['opacity'][sel].astype('d')
    n=len(sel);eye=np.eye(3)
    axes=q.transpose(0,2,1)*sigma[:,:,None]
    # For each of the parent's axes consider two identical children at +/- 0.8 sigma.
    # This keeps the 3D centroid and full second central moment unchanged.
    child=xyz[:,None,None,:]+axes[:,:,None,:]*np.array([-0.8,0.8])[None,None,:,None]
    s=sigma[:,None,:]*(1.-.4*eye[None,:,:])
    limit=a['half_dims'][2]+f.scale*f.arg['editable_init_box_margin_m']
    valid=(abs(child)<=limit).all(axis=(2,3))
    p=np.column_stack([xyz,child.reshape(n,18)]).reshape(n*7,3)
    scale=np.concatenate([sigma[:,None,:],np.repeat(s,2,axis=1)],axis=1)
    base=(q[:,None,:,:]*scale[:,:,None,:]/f.scale).reshape(-1,3,3)
    area=np.zeros((n,7));seen=np.zeros(n,int)
    for i in FIT:
        for k in [1,3]:
            body=labels(i,k)
            if not body.any():continue
            mat,det=project(i,k,p,base)
            take=centre(mat[::7],body)
            area[take]+=det.reshape(n,7)[take];seen+=take
    # In 2D the integral of alpha*g above a raster cutoff t is
    # 2*pi*sqrt(det(C))*(alpha-t). Match that integral over body-centred views.
    tau=1/255
    ratio=area[:,:1]/np.maximum(1e-30,area[:,1:].reshape(n,3,2).sum(2))
    ca=tau+(opacity[:,None]-tau)*ratio
    alpha=np.column_stack([opacity,np.repeat(ca,2,axis=1)]).reshape(-1)
    mass=np.zeros((n,7));cross=np.zeros(n,int);total=0
    for i in FIT:
        pix=road(i)
        if not len(pix[0]):continue
        total+=len(pix[0])
        mat,_=project(i,3,p,base)
        w=thickness(mat,alpha,pix).reshape(n,7)
        take=centre(mat[::7],labels(i,3))
        cross+=take&(w[:,0]>0)
        mass+=w
    delta=mass[:,:1]-mass[:,1:].reshape(n,3,2).sum(2)
    delta[~valid]=-np.inf
    axis=np.argmax(delta,axis=1)
    best=delta[np.arange(n),axis]
    # A splat must actually spill from inside the vehicle on repeated timestamps.
    idx=np.flatnonzero((cross>=2)&(best>0))
    assert len(idx)>0 and np.all(seen[idx]>=2)
    axis=axis[idx]
    pos=child[idx,axis];sig=s[idx,axis]
    new_op=ca[idx,axis]
    assert np.all((new_op>tau)&(new_op<1))
    a0=xyz[idx];v=pos-a0[:,None]
    def cov(t):
        b=q[idx]*t[:,None,:]
        return b@b.transpose(0,2,1)
    e1=float(abs(pos.mean(1)-a0).max()/f.scale)
    e2=float(abs(cov(sigma[idx])-cov(sig)-v.transpose(0,2,1)@v/2).max()/f.scale**2)
    assert max(e1,e2)<1.e-10
    dest=D/'plan.npz'
    np.savez(dest,parent=a['ids'][sel[idx]].astype('int64'),parent_xyz=a0,parent_sigma=sigma[idx],
        parent_opacity=opacity[idx],xyz=pos,sigma=np.repeat(sig[:,None,:],2,axis=1),
        opacity=np.repeat(new_op[:,None],2,axis=1),axis=axis,train_cross=cross[idx])
    out=dict(checkpoint=PIN,actor='a3',plan=sha(dest),train_raws=FIT,check_raws=CHECK,train_rays=total,
        before=len(a['ids']),wide=n,recurring=int((cross>=2).sum()),chosen=len(idx),chosen_axis_counts=np.bincount(axis,minlength=3).tolist(),
        not_longest=int((axis!=sigma[idx].argmax(1)).sum()),training_thickness=[float(mass[:,0].sum()),float(mass[:,0].sum()-best[idx].sum())],
        opacity_ratio=np.percentile(new_op/opacity[idx],[0,50,100]).tolist(),moment_errors=[e1,e2],
        source={str(path):sha(path) for path in [Path(__file__),A/'ellipse.cpp',D/'ellipse.so',E/'footprint.py',L/'records/rays.json',H/'local_a3.npz']},seconds=time.monotonic()-tic)
    save(REC/'fit.json',out);print({k:v for k,v in out.items() if k not in ('train_raws','check_raws','source')})
if __name__=='__main__':run()
