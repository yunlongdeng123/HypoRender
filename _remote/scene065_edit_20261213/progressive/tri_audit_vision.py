"""Image-only sanity checks for scene-065, against the same edited inputs.

The two adjacent camera pairs have a narrow shared field of view. A native
plane sweep finds tentative correspondences. Freeze these before evaluating
either ReCam or Qwen. A match provides no independent metric depth.
"""
import numpy as np

from schedule import CAM

SIDES = CAM[0], CAM[2]
LAGS = (-2, -1, 1, 2)

# Engineering alarms in 8-bit RGB. Set before evaluating the edited triplets.
# The temporal test abstains on weak motion. All frames also have exact
# per-camera timestamps, input hashes and window indices checked separately.
LIMITS = dict(min_static=48, max_static_excess=12., max_overall_excess=14.,
              max_overall_mae=24., min_dynamic=24, max_dynamic_excess=26.,
              camera_margin=5., max_same_camera_mae=28., min_lag_rms=3.,
              min_lag_pixels=75, lag_gain=.75, lag_ratio=.72)


def rounded(x):
    return round(float(x), 4)


def summary(values):
    return {k:rounded(v) for k,v in zip(("min","mean","p50","p95","max"),
            (np.min(values),np.mean(values),np.median(values),np.percentile(values,95),np.max(values)))}


def half(arr):
    h,w,c = arr.shape
    return arr.reshape(h//2,2,w//2,2,c).mean((1,3),dtype=np.float32)


def grid(K):
    # Geometric pixel-centre convention after 2x reduction.
    return np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]]) @ K


def overlaps(front, side, name):
    """Return coordinates of informative native patch pairs, independent of output."""
    # On scene-065 co-visible rays occupy < 42 columns in the half-size grid.
    x,y = np.meshgrid(np.arange(3,53,2), np.arange(16,237,3))
    x,y = x.ravel(),y.ravel()
    if name == "front_right":
        x = 415-x
    x = x[:,None]+[0,-2,2,0,0]
    y = y[:,None]+[0,0,0,-2,2]
    T = np.linalg.solve(side["T_map_camera"], front["T_map_camera"])
    # All projections use measured exposure poses, including vehicle motion.
    H = grid(side["K"]) @ T[:3,:3] @ np.linalg.inv(grid(front["K"]))
    d = grid(side["K"]) @ T[:3,3]
    inv = np.linspace(0.,1/3.,17,dtype=float)[:,None,None]
    X,Y,Z = [k[0]*x+k[1]*y+k[2]+a*inv for k,a in zip(H,d)]
    sx = np.rint(X/Z).astype(np.int32)
    sy = np.rint(Y/Z).astype(np.int32)
    ok = ((Z>0)&(sx>=0)&(sx<416)&(sy>=0)&(sy<240)).all(axis=-1)
    np.clip(sx,0,415,out=sx)
    np.clip(sy,0,239,out=sy)
    owner = front["owner"][y[:,0],x[:,0]]
    ok &= side["owner"][sy[:,:,0],sx[:,:,0]] == owner
    a,b = front["native"][y,x], side["native"][sy,sx]
    # Keep road pixels and textured patches. Exclude flat sky, unsupported
    # occlusions and patches with large native disagreement.
    texture = np.ptp(a,axis=1).max(axis=-1)
    ok &= (texture>=6) | (y[:,0]>=144)
    cost = np.abs(a-b).mean((-1,-2))
    cost[~ok] = np.inf
    j = np.argmin(cost,axis=0)
    good = np.flatnonzero(np.min(cost,axis=0)<=22.)
    return y[good], x[good], sy[j[good],good], sx[j[good],good], owner[good]


def pair_score(front, side, name, other, limits=LIMITS):
    y,x,sy,sx,tag = overlaps(front,side,name)
    failures = []
    if not len(tag):
        return dict(matches=0),["no_native_overlap"]
    d = {k:np.abs(front[k][y,x]-side[k][sy,sx]).mean((-2,-1)) for k in ("native","source","output")}
    def stats(mask):
        n=int(mask.sum())
        if not n:
            return dict(n=0)
        values = {k:rounded(v[mask].mean()) for k,v in d.items()}
        values.update(n=n,excess=rounded((d["output"]-d["native"])[mask].mean()),
                      p95=rounded(np.percentile(d["output"][mask],95)))
        return values
    all_matches, static, dynamic = stats(tag>=0),stats(tag==0),stats(tag!=0)
    if static["n"]<limits["min_static"]:
        failures.append("insufficient_static_support")
    elif static["excess"]>limits["max_static_excess"]:
        failures.append("static_overlap")
    if dynamic["n"]>=limits["min_dynamic"] and dynamic["excess"]>limits["max_dynamic_excess"]:
        failures.append("dynamic_overlap")
    if all_matches["excess"]>limits["max_overall_excess"] or all_matches["output"]>limits["max_overall_mae"]:
        failures.append("overall_overlap")
    opposite = np.abs(front["output"][y,x]-other["output"][sy,sx]).mean()
    scores=dict(matches=len(tag), all=all_matches, static=static, dynamic=dynamic, swapped_mae=rounded(opposite))
    return scores,failures


def camera_score(cam, src, dst, limits=LIMITS):
    mae={s:float(np.abs(src[s]-dst).mean()) for s in CAM}
    other=min((s for s in CAM if s!=cam), key=mae.get)
    failures=[]
    if mae[cam]>limits["max_same_camera_mae"]:
        failures.append("same_camera_residual")
    if mae[other]+limits["camera_margin"]<mae[cam]:
        failures.append("possible_camera_swap_"+other)
    return dict(mae=rounded(mae[cam]),other=other,other_mae=rounded(mae[other])),failures


def lag_score(source, image, i, limits=LIMITS):
    """Disambiguate lagged frames using only locations where inputs differ."""
    a=source[i]
    error=image-a
    candidates=[]
    for lag in LAGS:
        j=i+lag
        if j<0 or j>=len(source):
            continue
        delta=source[j]-a
        rms=float(np.sqrt(np.mean(delta*delta)))
        active=np.max(np.abs(delta),axis=2)>=12
        count=int(active.sum())
        if rms<limits["min_lag_rms"] or count<limits["min_lag_pixels"]:
            continue
        diff,resid=delta[active],error[active]
        gain=float(np.sum(diff*resid)/np.sum(diff*diff))
        ratio=float(np.mean(np.abs(resid-diff))/max(.001,float(np.mean(np.abs(resid)))))
        candidates.append(dict(lag=lag, active=count, rms=rounded(rms),gain=rounded(gain),
                               ratio=rounded(ratio),mismatch=bool(gain>limits["lag_gain"] and ratio<limits["lag_ratio"])))
    if not candidates:
        return None
    return min(candidates,key=lambda x:(not x["mismatch"],x["ratio"]))
