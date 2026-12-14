"""Confidence for the static C residual, in source camera coordinates.

The unmodified static C result is an audit control. RGB never affects the roster.
The test below uses only the six existing probe PNGs and projected vehicle boxes.
The remote path additionally requires the actual visible static contribution.
"""
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import native_adapter as adapter
from schedule import CHECKS, require, sha

cv2.setNumThreads(1)


@lru_cache(maxsize=1)
def geometry():
    adapter.check()
    source = adapter.DATA / 'physics/map_tracks.json.gz'
    frames = json.loads(gzip.decompress(source.read_bytes()))['frames']
    views = {(v['raw'], v['camera']): v for v in adapter.source_views()}
    aliases = json.loads((adapter.ROOT/'candidates.json').read_bytes())['aliases']
    return frames, views, aliases


def support_geometry(raw, camera):
    """Exclude peer vehicles and their road contact, with a sunward margin.

    The per-frame map offset cancels between boxes and camera. The calibrated
    source exposure remains specific to each camera.
    """
    frames, views, aliases = geometry()
    view = views[raw,'CAM_'+camera.upper()]
    k = np.array(view['K'], float)
    k[:2,2] -= .5
    t = np.array(view['T_source_world_from_camera'], float)
    blocked = np.zeros((320,480), np.uint8)
    radius = None
    corners = np.array(list(product((-.5,.5), repeat=3)))
    for b in frames[raw]['boxes']:
        if b['type'] != 1:
            continue
        center = np.array(b['xyz']) - t[:3,3]
        z = center @ t[:3,2]
        if b['track_id'] == aliases['a3']:
            radius = float(np.clip(k[0,0]*1.18/max(1.,z), 6., 48.))
            continue
        if z < 1. or z > 110.:
            continue
        angle = b['yaw']
        c,s = np.cos(angle), np.sin(angle)
        points = corners * b['dimensions']
        # The ground face also protects contact and the left penumbra.
        ground = points[:,2] < 0.
        points[ground,0] += np.sign(points[ground,0])*.2
        points[ground,1] += np.where(points[ground,1]>0, .8, -.17)
        points[ground,2] -= .08
        cloud = (points @ [[c,s,0],[-s,c,0],[0,0,1]] + center) @ t[:3,:3]
        cloud = cloud[cloud[:,2]>.4]
        if len(cloud) < 3:
            continue
        uvz = cloud @ k.T
        uv = np.rint(uvz[:,:2]/uvz[:,2:]).astype(np.int32)
        cv2.fillConvexPoly(blocked, cv2.convexHull(uv), 1)
    require(radius is not None, 'Missing a3 position')
    return blocked.astype(bool), radius


def smooth(x):
    x = np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def gray(x):
    return x[...,0]*.2126 + x[...,1]*.7152 + x[...,2]*.0722


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0,0), sigma, borderType=cv2.BORDER_REPLICATE)


def lane_paint(level, changed, blocked):
    """Guard native ridges connected to bright, long lines in the original road."""
    anchor = (level>137.) & (changed==0) & ~blocked & (np.arange(320)[:,None] > 205)
    line = np.zeros_like(level)
    segments = cv2.HoughLinesP(anchor.astype(np.uint8),1,np.pi/360,28,
                               minLineLength=45,maxLineGap=8)
    if segments is not None:
        y,x = np.indices(level.shape)
        for x1,y1,x2,y2 in segments[:,0,:]:
            if x2-x1<30 or y2<=y1:
                continue
            m = (y2-y1)/(x2-x1)
            if abs(m)>1.5:
                continue
            v,u = np.where(anchor & (np.abs(y-y1-m*(x-x1))<2.5))
            if len(u)<50:
                continue
            m,b = np.polyfit(u,v,1)
            line = np.maximum(line,smooth((3.-np.abs(y-(x*m+b)))/1.5))
    return line.astype(np.float32)


def refine(base, native, proposal, blocked, radius, *, was=None, dynamic=None,
           edge=False, confidence=1.):
    """Retain the visible static correction only on plausible newly exposed road.

    proposal is the original W/alpha composite on the same raster. The same
    operation can be tested locally on the saved 8-bit composite. No base RGB
    is ever sampled as a donor. Only the difference support is used.
    """
    require(base.shape==native.shape==proposal.shape==(320,480,3) and
            blocked.shape==(320,480) and 0 < radius <= 48 and 0.<=confidence<=1., 'Invalid raster')
    changed = np.max(abs(base.astype(np.int16)-native), axis=-1)
    core = changed>=3
    if was is not None:
        core |= was
    if edge:
        core |= (changed>0) & (gray(native)<65.)
    reject = blocked.copy()
    if dynamic is not None:
        reject |= cv2.dilate(dynamic.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
    x = native.astype(np.float32)
    y = proposal.astype(np.float32)
    level = gray(x)
    guide = gray(y)
    dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    envelope = dist < radius
    # Estimate colour from an unchanged, mid-tone asphalt band. Limit change
    # per channel, so narrow edge views cannot force large global corrections.
    ring = ((dist>3) & (dist<radius+18) & ~reject & (changed==0)
            & (level>72) & (level<121) & (guide>68) & (guide<119)
            & (np.ptp(x,axis=-1)<30) & (np.ptp(y,axis=-1)<30))
    offset = np.zeros(3,np.float32)
    if ring.sum()>=96:
        offset = np.clip(np.median(x[ring]-y[ring],axis=0),-13.,13.)
    # Mask unconfirmed bright markings before spatial filtering. Never darken
    # existing bright road paint or write the bright candidate into a dark gap.
    plausible = (guide>=48) & (guide<128) & (np.ptp(y,axis=-1)<=46) & ~reject
    mass = plausible.astype(np.float32)
    premul = y*mass[...,None]
    road = blur(premul,1.1)/np.maximum(blur(mass,1.1)[...,None],1.e-5)
    wide = blur(mass,6.)
    replacement = blur(premul,6.)/np.maximum(wide[...,None],1.e-5)
    road = np.where(plausible[...,None],road,replacement) + offset
    delta = road-x
    loss = gray(delta)
    tint = np.ptp(delta,axis=-1)
    suspect = np.maximum(smooth((loss-4.)/13.),smooth((tint-8.)/15.))
    # Do not remove neutral lane markings or darken road shadows outside the
    # edit support. Permit a bounded shoulder only for connected discolouration.
    line = lane_paint(level,changed,reject)
    paint = (level>=205.) | ((changed==0)&(level>=130.))
    # Allow existing lines, only where the original static raster supports
    # them. Isolated or merely model-invented bright dashes remain suppressed.
    line_guard = line*smooth((level-95.)/20.)
    safe = (envelope & ~reject & ~paint & (wide>.13)
            & (gray(road)<132.) & (gray(road)>42.))
    shoulder = safe & ((loss>3.) | (tint>10.)) & (suspect>0)
    _, comps = cv2.connectedComponents(((core|shoulder)&safe).astype(np.uint8))
    ids = np.unique(comps[core & safe])
    linked = (comps>0) & np.isin(comps,ids)
    taper = smooth((radius-dist)/max(.31*radius,3.))
    strength = np.maximum(smooth((np.abs(loss)-3.)/13.),suspect)
    target = np.maximum(.78*smooth(1.-dist/10.),strength)*linked
    weight = np.maximum(target,blur(target,2.1))*safe*taper*(1.-line_guard)
    # Transition inside the old silhouette when the difference is a small
    # tone shift. Strong dark, tinted or specular remnants keep full strength.
    interior = cv2.distanceTransform(core.astype(np.uint8),cv2.DIST_L2,5)
    anomaly = np.maximum(suspect,smooth((level-113.)/15.))
    feather = blur(cv2.dilate(anomaly.astype(np.float32),np.ones((9,9),np.uint8)),2.7)
    weight *= np.maximum(smooth(interior/18.),np.maximum(feather,anomaly))
    weight *= smooth((205.-level)/10.)
    weight *= smooth(cv2.distanceTransform((~reject).astype(np.uint8),cv2.DIST_L2,5)/3.)
    weight = np.minimum(1., weight)*confidence
    result = np.rint(np.clip(x+weight[...,None]*delta,0.,255.)).astype(np.uint8)
    actual = (result!=native).any(axis=-1)
    require(np.isfinite(weight).all() and not np.any(actual & (~envelope | reject | paint)),
            'Correction outside admissible surface')
    check = (changed>0) if was is None or edge else was
    def summary(plane):
        return int(((plane.mean(axis=-1)<50)&check).sum())
    stats = dict(mask_pixels=int(check.sum()), changed=int(actual.sum()), protected=int(reject.sum()),
                 protected_changed=int((actual & reject).sum()), beyond_envelope=int((actual & ~envelope).sum()),
                 envelope_px=round(float(radius),3),dark_native=summary(native),dark_full=summary(proposal),
                 dark_refined=summary(result), outside_native_delta=int((actual & (changed==0)).sum()),
                 offset=[round(float(v),3) for v in offset],
                 added_bright_pixels=int((actual & (gray(result)>=135.) & (level<115.)).sum()))
    if edge or confidence!=1.:
        stats.update(edge=bool(edge),confidence=round(float(confidence),5),
                     mask="native_rgb_change" if edge else "source_a3_owner")
    return result,stats


def preview(dest):
    """Diagnostic on previously exported 8-bit composites. No owner maps or model calls."""
    from line_audit import measure
    root=CHECKS.parent/'gpu'
    doc=json.loads((root/'checks/a3_pair.json').read_bytes())
    results=[]
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
    for pair in doc['pairs']:
        i=pair['raw']
        for cam in ('front','front_right'):
            ref=pair[cam]
            names=['log_'+cam+f'_{i:03d}.png','delete_a3_'+cam+f'_{i:03d}.png',ref['qwen']['file']]
            images=[]
            for name,h in zip(names,[ref['log_sha256'],ref['native_sha256'],ref['qwen']['sha256']]):
                path=root/'media'/name
                require(sha(path)==h, 'Changed probe '+name)
                with Image.open(path) as im:
                    images.append(np.array(im))
            edited,stats=refine(*images,*support_geometry(i,cam))
            if cam=='front_right' and i==90:
                mask=measure(*images,return_mask=True)
                stats.update(original_white_band=int(mask.sum()),
                             retained_white_band=int((edited[mask]!=images[1][mask]).any(axis=-1).sum()))
            if dest:
                Image.fromarray(edited).save(dest/(cam+f'_{i:03d}.png'))
            results.append(dict(camera=cam,raw=i,**stats))
    return dict(preview=True,owner_maps=False,region='native RGB changed',results=results)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',type=Path)
    print(json.dumps(preview(parser.parse_args().preview),allow_nan=False))
