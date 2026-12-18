"""Four-timestamp S1 + released ReCam + measured static-support preflight.

Run on the existing AutoDL filesystem. CLI does NO network, model load, training,
or inference. The optional bind_s1() consumes a separately initialized S1 adapter.
"""
from pathlib import Path
import hashlib
import json
import resource

import numpy as np
from PIL import Image

from support import CASE, CAMS, FOUR, MODEL, SHAPE, geometry, fuse, pinned
from s1_stream import digest, require, load_json

HERE=Path(__file__).resolve().parent
RELEASE=CASE.parent/'full_guard01/tri/joint01'
AUDIT='d47b3c7efcc72f810bcaf95b3e14806b9d59c07dcd6d385865b145b0fa82b474'
COUNTS='3424ae5176e6e9106ca5683fc21f8a51c0611ee117e59ec0ec05a56dcdff982b'


def read_rgb(path,sha,size):
    with Image.open(pinned(path,sha)) as f:
        require(f.mode=='RGB' and f.size==size and f.format=='PNG','not the original RGB PNG')
        return np.asarray(f)


def native_grid(rgb):
    """ReCam maps 480x320 to 832x555, then removes 38 top and 37 bottom rows."""
    y,x=np.indices(SHAPE,dtype=np.float64)
    u=(x+.5)*832/480-.5
    v=(y+.5)*555/320-38.5
    inside=(u>=0)&(u<831)&(v>=0)&(v<479)
    i,j=np.nonzero(inside)
    u,v=u[inside],v[inside]
    a,b=np.floor(u).astype(int),np.floor(v).astype(int)
    dx,dy=(u-a)[:,None],(v-b)[:,None]
    aligned=np.zeros((*SHAPE,3),dtype=np.float32)
    aligned[i,j]=((1-dy)*((1-dx)*rgb[b,a]+dx*rgb[b,a+1])+
                  dy*((1-dx)*rgb[b+1,a]+dx*rgb[b+1,a+1]))/255.
    return aligned,inside


def packets(scene,raw):
    require(raw in FOUR,'four probes only')
    audit=load_json(pinned(RELEASE/'audit.json',AUDIT))
    require(audit["case"]=="right10" and audit["verified"] and audit["checkpoint"]==MODEL and
            audit["frames"]==199 and audit["timestamp_us"][raw]==scene[1][raw]["timestamp_us"] and
            audit["sync_pass"] and audit["cross_view_pass"],'not the signed engineering release')
    bank=load_json(pinned(HERE/'counts.json',COUNTS))
    require(bank['checkpoint']==MODEL,'wrong S1 bank')
    batch={}
    for name in CAMS:
        geo,counts=fuse(*scene,raw,name)
        folder=CASE/'native/right10'/name
        native=load_json(pinned(folder/'complete.json',scene[3]['receipts'][name]))['rows'][raw]
        base=folder/('raw%03d'%raw)
        a=read_rgb(base/'native.png',native['files']['native.png'],SHAPE[::-1])
        require(hashlib.sha256(a.tobytes()).hexdigest()==native['rgb'],'native pixel digest')
        r=load_json(pinned(RELEASE/name/'frames.json',audit["aligned"][name]))['rows'][raw]
        path=RELEASE/name/('raw%03d.png'%raw)
        require(r['raw']==raw and path==Path(r['path'])==path.resolve(strict=True),'ReCam frame binding')
        b,inside=native_grid(read_rgb(path,r['sha256'],(832,480)))
        scope=inside&geo['valid']&~geo['forbid']
        require(scope.any() and not (scope&geo['forbid']).any(),'unsafe supervision scope')
        # This pinned release is explicitly quarantined, regardless of MAE, alpha
        # or a local pixel mask. A new, independently qualified version is needed.
        blockers=['no_independent_per_pixel_approval','no_validated_driving_pair']
        if audit.get('visual_acceptance') is not True: blockers.append('no_visual_acceptance')
        if name=='front_right': blockers.append('right10_parallax_retention_0.723_near_peak')
        if name=='front' and 49<=raw<=60: blockers.append('pedestrian_31_visibility_at_risk')
        summary=dict(raw=raw,camera=name,stamp=audit["timestamp_us"][raw],native_sha256=native['files']['native.png'],
                     recam_sha256=r['sha256'],depth_support_px=counts['eligible_static_px'],
                     eligible_before_review_px=int(scope.sum()),unsupported_crop_px=int((~inside).sum()),
                     mae_8bit_diagnostic=round(float(np.mean(abs(b[scope]*255-a[scope]))),4),
                     rgb_allowed_px=0,blocked_by=blockers)
        batch[name]=dict(geometry=geo,native=a,candidate=b,scope=scope,summary=summary,
                         delta_m=scene[2][raw]['ego_delta_map_m'])
    return batch


def require_rgb(packet):
    require(not packet['summary']['blocked_by'],'rejected ReCam candidate')
    # This version only audits the known rejected release.
    raise ValueError('external supervision approval not implemented for a new release')


def bind_s1(adapter,batch,verified_non_ground=None):
    """Future differentiable entry. Supply native_adapter.Adapter(), after GPU startup.

    Returns frozen FullRenderer, exact camera triplet, row mask and S1 merge function.
    No forward pass and no parameter writes. Use the isolated original S1 runtime.
    """
    import torch
    import native_adapter as na
    from s1_residual import select_rows
    require(adapter.checkpoint==MODEL and set(batch)==set(CAMS),'missing 35K or camera')
    rt=adapter.native.rt
    bundle=rt.b
    require(bundle.step==35000 and bundle.shadow_enabled,'wrong S1 step')
    views={}
    with na.gpu._LOCK,torch.no_grad():
        for name,p in batch.items():
            g=p['geometry']
            c,k,t=adapter.rig._physical(g['raw'],'CAM_'+name.upper())
            u=np.eye(4)
            u[:3,3]=p['delta_m']
            require(np.allclose(g['K'],k,rtol=0,atol=1e-8) and
                    np.allclose(g['T'],u@t,rtol=0,atol=1e-8),'S1 camera error')
            views[name]=(na.native._Exposure(rt,c)._camera(u),g)
        rows=select_rows(bundle.static.get_xyz,float(bundle.scale),views,bundle.receivers,
                         verified_non_ground=verified_non_ground)
    return bundle,views,rows,rt.merge


if __name__=='__main__':
    scene=geometry()
    summaries=[]
    for raw in FOUR:
        for item in packets(scene,raw).values():
            try:require_rgb(item)
            except ValueError as exc:require(str(exc)=='rejected ReCam candidate','wrong fail-closed gate')
            else:raise RuntimeError('known defective release reached teacher stage')
            summaries.append(item['summary'])
    print(json.dumps(dict(checkpoint=MODEL,release_sha256=AUDIT,case='right10',probe_raw=FOUR,
            provenance='Original AutoDL 35K and joint01 PNG pairs, bilinear sampling at native pixel centers.',
            rows=summaries,total_candidate_px=sum(r['eligible_before_review_px'] for r in summaries),
            accepted_rgb_pixels=0,training_updates=0,forwards=0,stage='cpu_input_only',
            peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=1))
