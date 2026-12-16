"""Single-view pole correction using uncontaminated static side samples.
Reject the old (generated) and the target (35K, Qwen) edge-spread corridors
before filling. Reuse direct ReCam colours wherever the old shaft was absent.
No per-frame decisions, calibration changes or temporal sampling.
"""
from full_pole_geometry import measure,sample,soft,project,X
from tri_observation import require
import cv2
import numpy as np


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
    # Both target observations contain a dark halation band around the shaft.
    # Keep their high-frequency background information only where the rendered
    # point-spread functions cannot contaminate it. Widths are in display px.
    background=.66*qwen.astype('f')+.34*native
    clear=((origin>13)&(goal>10)&force_free).astype('f')
    def blur(im):
        return cv2.GaussianBlur(im,(0,0),15,5)
    diff=blur((generated-background)*clear[:,:,None])/blur(clear).clip(.035)[:,:,None]
    background+=diff.clip(-19,19)
    # Even reflection puts texture behind the narrow target fringe. Preserve
    # the texture of foliage and low railings without stretching a column.
    guard=8+.08*wt[:,None]
    dist=np.maximum(0.,guard-goal)
    side=np.where(u>=0,1.,-1.)
    flank=target[:,None]+side*(np.maximum(abs(u),.5*wt[:,None]+guard)+.60*dist)
    fill=sample(background,flank)
    valid &= sample(fg.astype('f'),flank)==0
    # Taper after the generated dark edge. The actual ReCam background on
    # the opposite side stays unchanged even if that side is near the target.
    skirt=8+.12*wg[:,None]
    edge=skirt+5
    erase=soft((edge-origin)/5)*soft((h[:,None]+1.98)/.06)*valid
    matte=soft((1.8-goal)/3.6)*soft((h[:,None]+1.95)/.045)*valid
    updated=generated+(fill-generated)*erase[:,:,None]
    updated+=(shaft-updated)*matte[:,:,None]
    out=np.rint(updated).clip(0,255).astype('uint8')
    delta=np.any(out!=generated,axis=2)
    require(not delta[fg|~valid|((goal>=1.8)&(origin>=edge))].any(),'Outside pole support')
    return out,dict(reason='corrected',changed=int(delta.sum()),owner_spill=0,exterior_spill=0,
                    shift=float(target[240]-g[240]),target=float(target[240]),
                    target_width=float(wt[240]),support=int(((erase>0)|(matte>0)).sum()),
                    detected=[int(v.sum()) for v in (na,nb,ng)])
