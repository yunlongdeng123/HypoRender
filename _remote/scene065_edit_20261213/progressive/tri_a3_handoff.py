"""Read-only border, shadow and handoff diagnostics on original PNGs.

python -B tri_a3_handoff.py gpu_runs/delete_a3_full01 [--refined]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tri_a3_audit import CASE, CAMERAS, inputs, sha, read, require, pixels, c, surface


def component_size(mask):
    if not mask.any():
        return 0
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return int(stats[1:,cv2.CC_STAT_AREA].max())


def metrics(base,native,owner,cam,raw):
    diff = np.abs(native.astype(np.int16)-base).max(axis=-1)
    changed = (diff>0)
    y,x = np.where(changed)
    if len(y)==0:
        return dict(changed=0)
    away = x if cam=="front_right" else (479-x)
    dark = (native.mean(axis=-1)<50) & changed
    blocked,_ = surface.support_geometry(raw,cam)
    orphan = dark & ~blocked & (owner==0)
    after_crop = (y>=22) & (y<298)
    return dict(changed=len(y),peak=int(diff.max()),p95=round(float(np.percentile(diff[changed],95)),3),
                mean=round(float(diff[changed].mean()),3),ge8=int((diff>=8).sum()),
                ge20=int((diff>=20).sum()),box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                max_distance_from_side=int(away.max()),after_crop=int(after_crop.sum()),
                dark=int(dark.sum()),dark_static=int(orphan.sum()),
                static_dark_component=component_size(orphan),
                dark_static_in_crop=int((orphan[y,x] & after_crop).sum()))


def temporal(previous,native,current):
    before,old = previous
    raw = native.astype(np.int16)-before
    edited = current.astype(np.int16)-old
    step = np.abs(edited-raw).max(axis=-1)
    high = step>=16
    excess = np.maximum(0,np.abs(edited)-np.abs(raw)).max(axis=-1)
    return dict(correction_step_mae=round(float(step.mean()),4),
                increased_step_mae=round(float(excess.mean()),4),
                changed_ge16=int(high.sum()),increased_ge16=int((excess>=16).sum()),
                peak_increase=int(excess.max()),largest_block=component_size(excess>=16))


def summary(rows):
    result = {}
    for cam in CAMERAS:
        group = [r for r in rows if r["camera"]==cam]
        tail = [r for r in group if r["changed"] and not r["before"]]
        fields = ["changed","ge8","ge20","peak","dark_static","static_dark_component",
                  "dark_static_in_crop","max_distance_from_side"]
        item = dict(frames=len(group),changed_no_owner=len(tail), maxima={k:max(
                    (r[k] for r in tail),default=0) for k in fields})
        cross = [r for r in group if r.get("owner_switch") or r.get("route_switch")]
        if cross:
            item["switch"] = cross
            item["top_steps"] = sorted([r for r in group if "temporal" in r],
                        key=lambda r:-r["temporal"]["increased_step_mae"])[:8]
        result[cam] = item
    return result


def run(root, sequence, refined=False):
    rows = []
    for cam in CAMERAS:
        targets = read(root/"outputs"/CASE/"qwen"/cam/"complete.json")["rows"] if refined else None
        previous = None
        for pair in sequence["pairs"]:
            i = pair["raw"]
            view = pair[cam]
            folder = root/"native"/CASE/cam/c.key(i)
            base,native,owner = [pixels(folder/file,mode) for file,mode in
                                 (("base.png","RGB"),("native.png","RGB"),("owner.png","L"))]
            item = dict(camera=cam,raw=i,before=view["before"],**metrics(base,native,owner,cam,i))
            require(item["changed"]==view["changed"],"Changed exposure")
            if refined:
                r = targets[i]
                path = Path(r["path"])
                require(r["raw"]==i and sha(path)==r["sha256"],"Changed refined output")
                edited = pixels(path,"RGB")
                item.update(route=r["route"],refined_changed=int((edited!=native).any(axis=-1).sum()))
                if item["changed"]:
                    blocked,_ = surface.support_geometry(i,cam)
                    dark = (edited.mean(axis=-1)<50) & (base!=native).any(axis=-1) & (owner==0) & ~blocked
                    item["refined_dark_static_in_crop"] = int(dark[22:298].sum())
                if previous is not None:
                    item.update(temporal=temporal(previous,native,edited),
                                owner_switch=bool(item["before"])!=bool(rows[-1]["before"]),
                                route_switch=item["route"]!=rows[-1]["route"])
                previous = native,edited
            rows.append(item)
    return dict(verified=True,case=CASE,checkpoint=sequence["checkpoint"],refined=refined,
                native_sha256=sequence["native_sha256"],summary=summary(rows),rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--refined",action="store_true")
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    seq,_,_ = inputs(root)
    print(json.dumps(run(root,seq,args.refined),allow_nan=False))

