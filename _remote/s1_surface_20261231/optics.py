"""Matched affine-projection moments. Camera Z and 3-D kernels are in metres."""
import numpy as np

def shape_stats(uvz,L,K):
    # L L^T is the camera covariance. Linearize perspective around the centre.
    u,v,z=uvz.T
    x=(u-K[0,2])/K[0,0];y=(v-K[1,2])/K[1,1]
    U=(L[:,0]-L[:,2]*x[:,None])*(K[0,0]/z)[:,None]
    V=(L[:,1]-L[:,2]*y[:,None])*(K[1,1]/z)[:,None]
    Z=L[:,2]
    def dot(a,b):return np.einsum('ij,ij->i',a,b)
    a=dot(U,U)+.3;b=dot(U,V);d=dot(V,V)+.3
    det=a*d-b*b
    assert det.min()>0
    p=dot(U,Z);q=dot(V,Z)
    dx=(p*d-q*b)/det;dy=(q*a-p*b)/det
    var=np.maximum(0.,dot(Z,Z)-dx*p-dy*q)
    sig=np.sort(np.linalg.norm(L,axis=1),axis=1)
    major=np.sqrt((a+d+np.hypot(a-d,2*b))/2)
    moments=dict(major_px=major,minor_px=np.sqrt(det)/major,short_cm=100*sig[:,0],
                 long_cm=100*sig[:,2],ratio=sig[:,0]/sig[:,2],conditional_cm=100*np.sqrt(var))
    return np.column_stack((a,d,d/det,-b/det,a/det)), (dx,dy,var), moments

def rays(A,cloud,body,cond,moments):
    # Each nonzero contains actual foreground compositing weight, including transmittance.
    mass=np.asarray(A.sum(1)).ravel()
    nnz=np.diff(A.indptr)
    row=np.repeat(np.arange(len(mass),dtype='i'),nnz)
    idx=A.indices
    w=A.data/mass[row]
    cy,cx=np.nonzero(body)
    u,v,z=cloud[:,:3].T
    dx,dy,var=cond
    mu=z[idx].astype('d')+(cx[row]-u[idx])*dx[idx]+(cy[row]-v[idx])*dy[idx]
    def reduce(x):return np.bincount(row,weights=x,minlength=len(mass))
    mean=reduce(w*mu)
    between=reduce(w*(mu-mean[row])**2)
    within=reduce(w*var[idx])
    peak=np.zeros(len(mass),'f')
    np.maximum.at(peak,row,w)
    out=dict(neff=1/np.maximum(reduce(w*w),1e-15),peak=peak,
             layer_cm=np.sqrt(between)*100,depth_cm=np.sqrt(between+within)*100,
             within_cm=np.sqrt(within)*100)
    # Per-pixel mean geometry under the same normalized contribution weights.
    for k,t in moments.items():out[k]=reduce(w*t[idx])
    return out,mean
def tighten(L,mode):
    if mode=='smaller':return L*.8
    assert mode=='thinner'
    out=L.copy()
    j=np.linalg.norm(L,axis=1).argmin(1)
    out[np.arange(len(j)),:,j]*=.5
    return out

def concentrate(A,colors):
    # Square and renormalize only nonzero visibility weights. Original total mass fixed.
    sq=A.multiply(A)
    mass=np.asarray(A.sum(1)).ravel()
    total=np.asarray(sq.sum(1)).ravel()
    return (sq@colors)*np.divide(mass,total,out=np.zeros_like(total),where=total>0)[:,None]
