"""Static view alignment for S1+Qwen+ReCam. No learned flow, RGB teacher or model calls."""
import cv2 as cv
import numpy as np


def grey(a):
    return cv.cvtColor(a, cv.COLOR_BGR2GRAY)


def flow(a,b):
    f=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f.setFinestScale(0)
    return f.calc(cv.GaussianBlur(a,(5,5),1),cv.GaussianBlur(b,(5,5),1),None)


def lock(condition, candidate, protected, depth):
    """Return a same-size candidate and diagnostic counts. Images at ReCam crop.
    Depth support is from other timestamps, for local support only. Never move protected pixels.
    """
    assert condition.shape==candidate.shape==(480,832,3)
    assert protected.shape==depth.shape==(480,832) and protected.dtype==bool
    a,b=grey(condition),grey(candidate)
    grid=np.indices(a.shape,dtype='f')[::-1].transpose(1,2,0)
    ab,ba=flow(a,b),flow(b,a)
    xy=grid+ab
    def sample(img,m=xy):
        return cv.remap(img,m,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
    fb=np.linalg.norm(ab+sample(ba),axis=2)
    length=np.linalg.norm(ab,axis=2)
    # Require a consistent textured patch and independent geometric support in the vicinity.
    def hp(im):
        t=im.astype('f')
        return cv.GaussianBlur(t,(5,5),1.2)-cv.GaussianBlur(t,(0,0),5.)
    def mean(im):
        return cv.blur(im,(11,11))
    x,y=hp(a),hp(b)
    def similarity(z):
        return mean(x*z)/np.sqrt((mean(x*x)+1)*(mean(z*z)+1))
    before,after=similarity(y),similarity(sample(y))
    static=cv.erode((~protected).astype('uint8'),np.ones((9,9),'uint8'))
    static[:4]=static[-4:]=0
    static[:,:4]=static[:,-4:]=0
    safe=(static>0)&(sample(static.astype('f'))>.999)
    near=cv.distanceTransform((depth<=0).astype('uint8'),cv.DIST_L2,3)<48.
    trusted=(fb<1.5)&(length<28)&(length>.35)&(after>.56)&(after>before+.012)&safe&near
    # Estimate a field on a coarse lattice. Suppress outliers relative to a broad first pass.
    def smooth(im,sigma):
        low=cv.resize(im,(104,60),interpolation=cv.INTER_AREA)
        return cv.resize(cv.GaussianBlur(low,(0,0),sigma),(832,480),interpolation=cv.INTER_CUBIC)
    def fit(w,sigma):
        return smooth(ab*w[:,:,None],sigma)/np.maximum(.035,smooth(w,sigma))[:,:,None]
    w=trusted.astype('f')
    first=fit(w,5.)
    w/=1+np.square(np.linalg.norm(ab-first,axis=2)/4.)
    disp=fit(w,4.5)
    # Slow taper to identity next to physical actors and the sensor boundary.
    # A distance-based bound keeps both the sample and the interpolating neighbours out of vetoes.
    distance=cv.distanceTransform(static,cv.DIST_L2,cv.DIST_MASK_PRECISE)
    t=np.clip(distance/(45+3*np.linalg.norm(disp,axis=2)),0.,1.)
    disp*=(t*t*(3.-2.*t))[:,:,None]
    def gradient(field):
        dy,dx=np.gradient(field,axis=(0,1))
        return np.sqrt(np.sum(dx**2+dy**2,axis=2))
    largest=float(gradient(disp).max())
    disp*=min(1.,.34/max(largest,1e-5))
    target=grid+disp
    assert np.all(sample(static.astype('f'),target)[np.linalg.norm(disp,axis=2)>.02]>.999)
    if np.any(gradient(disp)>.341):raise ValueError("local distortion")
    out=sample(candidate,target)
    changed=np.any(out!=candidate,axis=-1)
    assert not changed[protected].any()
    return out,dict(protected=int(protected.sum()),protected_changed=int(changed[protected].sum()),
                    trusted=int(trusted.sum()),moved=int(changed.sum()),near_depth=int(near.sum()),
                    max_flow_gradient=round(float(gradient(disp).max()),5),pixels=int(w.size))
