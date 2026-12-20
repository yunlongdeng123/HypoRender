"""CPU alarms for scene-065 front a17. Designed for rejection, never for establishing identity."""
import cv2
import numpy as np

cv2.setNumThreads(1)
# Thresholds are descriptive development checks, not held-out performance targets.
LIMITS = dict(min_global_ncc=.90, lamp_center_fraction=.08, single_lamp_fraction=.12,
              min_plate_luma=115, min_plate_contrast=26, min_plate_retention=.72,
              max_recovered_dark_fraction=.08, old_dark_luma=75, old_lift=30,
              max_visible_rgb_mae=24, max_residual_step=11, max_residual_bias=8,
              min_unclipped_luma_ncc=.58, min_detectable_red=8, red_fraction=.0025)


def gray(a):
    return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')


def ncc(a,b):
    x=a.astype('f'); y=b.astype('f')
    x-=x.mean(); y-=y.mean()
    return round(float((x*y).mean()/max(1e-8,np.sqrt((x*x).mean()*(y*y).mean()))),5)


def mae(a):
    return round(float(np.abs(a).mean()),3)


def box(m):
    return cv2.boundingRect(m.astype('uint8'))


def red(a,m):
    r,g,b=a.astype('int16').transpose(2,0,1)
    return m & (r-g>36) & (r-b>26) & (r>90)


def regions(m):
    n,_,s,c=cv2.connectedComponentsWithStats(m.astype('uint8'))
    return sorted([(int(s[k,4]),*c[k].tolist()) for k in range(1,n)],reverse=True)


def lamp_pair(a,m):
    _,_,w,_=box(m)
    peaks=[(n,x,y) for n,x,y in regions(red(a,m)) if n>=max(5,.0015*m.sum())]
    pairs=[]
    for k,(s,x,y) in enumerate(peaks):
        for t,u,v in peaks[k+1:]:
            if abs(x-u)>.25*w and abs(y-v)<.20*abs(x-u):
                pairs.append((s*t,sorted([(x,y),(u,v)])))
    return np.asarray(max(pairs)[1]) if pairs else None


def inspect_lamps(clean,after,m):
    limits=LIMITS
    a,b=lamp_pair(clean,m),lamp_pair(after,m)
    hits=red(clean,m)
    present=red(after,m)
    minimum=max(limits['min_detectable_red'],int(np.ceil(limits['red_fraction']*m.sum())))
    radius=max(2,.04*box(m)[2])
    distance=cv2.distanceTransform((~hits).astype('uint8'),cv2.DIST_L2,5)
    novel=present & (distance>radius)
    peaks=[p[0] for p in regions(novel) if p[0]>=minimum]
    out=dict(new_red_clusters=peaks,red_before=int(hits.sum()),red_after=int(present.sum()),
             pair_before=a is not None,pair_after=b is not None)
    faults=[]
    if peaks: faults.append('novel_red')
    if a is None:
        if b is not None and not hits.any(): faults.append('invented_pair')
        return out,faults
    gap=a[1,0]-a[0,0]
    if b is None:
        faults.append('missing_lamp_pair')
    else:
        center=float(np.linalg.norm((b-a).mean(0))/gap)
        single=float(np.max(np.linalg.norm(b-a,axis=1))/gap)
        out.update(pair_center_fraction=round(center,4),lamp_max_fraction=round(single,4))
        if center>=limits['lamp_center_fraction'] or single>=limits['single_lamp_fraction']:
            faults.append('lamp_geometry')
    # Estimate a visible bright patch between the tail lamps. It is a cue only; no plate OCR.
    cx,cy=a.mean(0)
    y,x=np.where(m)
    delta=abs(x-cx)/gap
    band=(y>cy+.028*gap)&(y<cy+.164*gap)
    mid=band&(delta<=.14)
    rim=band&(delta>=.20)&(delta<.30)
    if mid.sum()>=12 and rim.sum()>=8 and cy+.164*gap<m.shape[0]:
        def patch(im):
            g=gray(im)[y,x]
            return float(np.percentile(g[mid],95)),float(np.median(g[rim]))
        pv,r=patch(clean); qv,u=patch(after)
        active=pv>=limits['min_plate_luma'] and pv-r>=limits['min_plate_contrast']
        out.update(plate_check=bool(active),plate_p95_before=round(pv,1),plate_p95_after=round(qv,1),
                   plate_contrast_before=round(pv-r,1),plate_contrast_after=round(qv-u,1))
        if active and (qv<pv*limits['min_plate_retention'] or qv-u<.25*(pv-r)):
            faults.append('lost_bright_plate_cue')
    return out,faults


def old_footprint(native,clean,after,m):
    # All dark pixels repaired strongly by the road pass, outside the new vehicle.
    a,b,c=map(gray,(native,clean,after))
    zone=(~m)&(a<LIMITS['old_dark_luma'])&(b>=LIMITS['old_dark_luma'])&(b-a>=LIMITS['old_lift'])
    nb=int(zone.sum())
    bad=int(((c<LIMITS['old_dark_luma'])&zone).sum())
    fail=nb>=50 and bad/nb>LIMITS['max_recovered_dark_fraction']
    return dict(old_dark_support=nb,dark_returned=bad,
                luma_mae_vs_clean=mae((c-b)[zone]) if nb else None),(['old_footprint_dark'] if fail else [])


def frame(native,clean,source,after,m):
    marks,faults=inspect_lamps(clean,after,m)
    road,bad=old_footprint(native,clean,after,m)
    faults.extend(bad)
    change=after.astype('f')-source
    loss=mae(change[m])
    corr=ncc(after,source)
    actor=ncc(gray(after)[m],gray(source)[m])
    clipped=bool(m[-1].any())
    if corr<LIMITS['min_global_ncc']: faults.append('scene_mismatch')
    if loss>LIMITS['max_visible_rgb_mae']: faults.append('visible_rgb_drift')
    if not clipped and actor<LIMITS['min_unclipped_luma_ncc']: faults.append('vehicle_contrast_drift')
    return dict(a17_rgb_mae=loss,a17_luma_ncc=actor,background_mae=mae(change[~m]),
                rgb_ncc=corr,clipped=clipped,landmarks=marks,road=road,reject=faults)


def paired(clean,qwen,control,guided,m):
    # The only intervention is source replacement. Dot product is not an identity score.
    u=qwen.astype('f')-clean
    v=guided.astype('f')-control
    a,b=u[m].astype(float),v[m].astype(float)
    dot=float((a*b).sum())
    return dict(source_mae=mae(a),delta_recam_mae=mae(b),outside_delta_mae=mae(v[~m]),
                direction_cosine=round(dot/max(1e-8,np.linalg.norm(a)*np.linalg.norm(b)),4),
                projected_gain=round(dot/max(1e-8,(a*a).sum()),4))


def normalize(a,b,m):
    x,y,w,h=box(m)
    crop=np.s_[y:y+h,x:x+w]
    d=(a[crop].astype('f')-b[crop])*m[crop][...,None]
    return (cv2.resize(d,(80,48),interpolation=cv2.INTER_AREA),
            cv2.resize(m[crop].astype('f'),(80,48),interpolation=cv2.INTER_AREA)>.98)


def temporal(previous,current):
    # Equal-size crop residuals relative to the matched input image. No future frames.
    if previous is None: return dict(reject=[])
    p,pm=previous; c,cm=current
    mask=pm&cm
    if mask.sum()<300: return dict(reject=['insufficient_temporal_overlap'])
    delta=(c-p)[mask]
    step=mae(delta)
    bias=float(abs(delta.mean(axis=0)).max())
    fail=step>LIMITS['max_residual_step'] or bias>LIMITS['max_residual_bias']
    return dict(step_mae=step,step_rgb_bias=round(bias,3),reject=(['temporal_jump'] if fail else []))
