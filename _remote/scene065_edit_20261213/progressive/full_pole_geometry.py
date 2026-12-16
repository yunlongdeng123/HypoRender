"""CPU pole registration on a single rendered exposure. No frame IDs or history.

The frozen scene cylinder determines the search region and a contact bound,
not the target location. Two independent observations determine that location:
the 35K condition and its Qwen source. Resample the ReCam shaft texture. Fill
the disoccluded flank from the same exposure, matching local colour.
"""
import numpy as np
import cv2
from tri_observation import recam_K,require

Y=np.arange(480,dtype="f")
X=np.arange(832,dtype="f")


def project(row,fit):
    K=recam_K(np.array(row['K']))
    T=np.array(row["camera"])
    axis=np.asarray(fit["axis"])
    p=(axis[0]-T[:3,3])@T[:3,:3]
    r=axis[1]@T[:3,:3]
    q=(Y-K[1,2])/K[1,1]
    h=(p[1]-p[2]*q)/(r[2]*q-r[1])
    z=p[2]+r[2]*h
    u=(p[0]+h*r[0])/z
    x=K[0,0]*u+K[0,2]
    n=r/np.linalg.norm(r)
    def perp(a):
        return a-(a@n)[...,None]*n
    ex=perp(np.array([1.,0.,0.]))
    v=perp(np.column_stack([u,q,np.ones_like(q)]))
    width=K[0,0]*fit["diameter_m"]/z/np.sqrt(ex@ex-(v@ex)**2/(v*v).sum(1))
    return x,width,h,z

def soft(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)


def sample(a,x):
    return cv2.remap(a,np.asarray(x,dtype="f"),np.broadcast_to(Y[:,None],x.shape).astype("f"),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def line(val,ok):
    # Robust affine fit to parallel silhouette edges. Reject short occlusions.
    design=np.stack([np.ones(480),Y/240-1],axis=1)
    a=design[ok]
    b=val[ok]
    beta=np.linalg.lstsq(a,b,rcond=None)[0]
    for _ in range(5):
        w=1/np.maximum(abs(b-a@beta),.8)
        beta=np.linalg.lstsq(w[:,None]*a,w*b,rcond=None)[0]
    return design@beta


def local(val,valid,sigma):
    v=np.interp(Y,Y[valid],val[valid]).astype("f")
    return cv2.GaussianBlur(v[:,None],(1,0),sigma).ravel()


def measure(rgb,geom,generated):
    x,w,h,z=geom
    # High red reflectance plus a blue penalty isolates the neutral pole.
    mono=cv2.transform(rgb.astype("f"),np.array([[.78,.38,-.16]],dtype="f"))
    mono=cv2.GaussianBlur(mono,(5,3),.85)
    width=float(np.median(w))
    # Find the most persistent bilateral response over the whole shaft.
    offsets=np.arange(-int(width*2.55),int(width*2.55)+1) if generated else np.arange(-9,10)
    cx=x[:,None]+offsets
    def response(r):
        return sample(mono,cx+r*w[:,None])
    core=(response(0)+response(-.2)+response(.2))/3
    score=core-np.maximum(response(-.85),response(.85))
    valid=(h>-1.78)&(x>=0)&(x<=831)
    if valid.sum()<180:
        return None
    shift=offsets[np.median(score[valid],axis=0).argmax()]
    axis=x+shift
    # Estimate subpixel edges on both sides relative to a common interior.
    peak=sample(mono,axis[:,None]+np.array([-.13,0,.13])*w[:,None]).mean(1)
    def edge(sign):
        steps=np.arange(int(1.35*w.max()+2))
        profile=sample(mono,axis[:,None]+sign*steps)
        flank=sample(mono,axis[:,None]+sign*np.linspace(.76,1.03,5)*w[:,None]).mean(1)
        cut=.5*(peak+flank)
        j=np.argmax(profile<cut[:,None],axis=1)
        i=np.arange(480)
        high,low=profile[i,j-1],profile[i,j]
        loc=j-1+(high-cut)/np.maximum(.001,high-low)
        return axis+sign*loc,(j>=2)&(peak-flank>=16)
    left,vl=edge(-1)
    right,vr=edge(1)
    centre=.5*(left+right)
    width=right-left
    ok=valid & vl & vr & (peak>117) & (width>.52*w) & (width<1.52*w)
    if ok.sum()<.55*valid.sum():
        return None
    xx=line(centre,ok)
    ww=line(width,ok)
    ok &= (np.abs(centre-xx)<.42*w)&(np.abs(width-ww)<.46*w)
    if ok.sum()<.50*valid.sum():
        return None
    if generated:
        xx=xx+local(centre-xx,ok,3.0)
        ww=ww+local(width-ww,ok,4.5)
    return xx,ww,ok


def correct(geom,native,qwen,generated,owner):
    x,w,h,z=geom
    def skip(why):
        return generated,dict(reason=why,changed=0,owner_spill=0,exterior_spill=0)
    if np.min(z)<=0 or x[240]<0 or x[240]>=832 or not (6<=w[240]<=45):
        return skip("outside")
    traces=[measure(im,geom,k==2) for k,im in enumerate((native,qwen,generated))]
    if any(v is None for v in traces):
        return skip("weak_or_clipped")
    (a,wa,na),(b,wb,nb),(g,wg,ng)=traces
    if np.median(abs(a-b)/w)>.28 or np.median(abs(wa-wb)/w)>.30:
        return skip("anchors_disagree")
    target=.72*a+.28*b
    wt=.72*wa+.28*wb
    # Preserve a static buffer around every independently labelled actor.
    fg=cv2.dilate((owner!=0).astype("uint8"),np.ones((5,5),np.uint8))>0
    # Skip a frame when either silhouette includes a labelled actor.
    # A broken matte crossing the shaft would create a larger discontinuity.
    if np.any(fg & ((abs(X-target[:,None])<wt[:,None]+5) | (abs(X-g[:,None])<wg[:,None]+5)) & (h[:,None]>-1.98)):
        return skip("foreground_occlusion")
    force_free=~fg
    valid=(h>-1.98)[:,None]&force_free
    u=X-target[:,None]
    v=X-g[:,None]
    origin=abs(v)-.5*wg[:,None]
    goal=abs(u)-.5*wt[:,None]
    # Avoid pulling generated background into a shaft edge. Reconstruct the
    # antialiased boundary from its associated foreground and background.
    rel=np.clip(u/wt[:,None],-.305,.305)
    shaft=sample(generated,g[:,None]+rel*wg[:,None]).astype("f")
    support=sample((~force_free).astype("f"),g[:,None]+rel*wg[:,None])
    valid &= (support==0)
    # Constrain low-frequency luminance drift from the nearest anchor core.
    def tone(im,centre,width):
        band=centre[:,None]+width[:,None]*np.linspace(-.2,.2,7)
        return sample(im,band).mean(axis=1).astype("f")
    nq=tone(native,a,wa)
    sq=tone(qwen,b,wb)
    gg=tone(generated,g,wg)
    lo=.35*nq+.65*sq-gg
    # Trust the lighting correction only where both anchors agree.
    # Saturation disagreements cannot alter the frame's generated texture.
    confidence=1/(1+(np.mean(np.abs(nq-sq),1)/20)**2)
    shift=(.40+.60*confidence)[:,None]*lo
    shaft+=cv2.GaussianBlur(shift,(1,0),5).clip(-14,31)[:,None,:]
    # Remove the old ridge only where it was visible. Recover background
    # colour using the two same-view anchors, guided by nearby ReCam colours.
    background=.68*qwen.astype("f")+.32*native
    clear=((origin>6)&(goal>6)&force_free).astype("f")
    def blur(im):
        return cv2.GaussianBlur(im,(0,0),12,7)
    diff=blur((generated-background)*clear[:,:,None])/blur(clear).clip(.04)[:,:,None]
    background+=diff.clip(-24,24)
    # The anchors contain the shifted shaft. Exclude its support from the
    # reconstruction of the vacated area, extrapolating a few px at the edge.
    flank=target[:,None]+np.where(u>=0,1.,-1.)*np.maximum(abs(u),.5*wt[:,None]+5)
    fill=sample(background,flank)
    valid &= sample(fg.astype("f"),flank)==0
    erase=np.maximum(soft((7.0-origin)/5.0),soft((.48*wt[:,None]-goal)/(.36*wt[:,None])))*soft((h[:,None]+1.98)/.06)*valid
    matte=soft((1.8-goal)/3.6)*soft((h[:,None]+1.95)/.045)*valid
    updated=generated+(fill-generated)*erase[:,:,None]
    updated+=(shaft-updated)*matte[:,:,None]
    out=np.rint(updated).clip(0,255).astype("uint8")
    delta=np.any(out!=generated,axis=2)
    require(not delta[fg|~valid|((goal>=.48*wt[:,None])&(origin>=7.))].any(),"Outside pole support")
    return out,dict(reason="corrected",changed=int(delta.sum()),owner_spill=0,exterior_spill=0,
                    shift=float(target[240]-g[240]),target=float(target[240]),
                    target_width=float(wt[240]),support=int(((erase>0)|(matte>0)).sum()),
                    detected=[int(v.sum()) for v in (na,nb,ng)])
