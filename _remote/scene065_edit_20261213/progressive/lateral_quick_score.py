"""CPU screening of short, independently sampled left camera probes.

Use evaluate(root, "still") or evaluate(root, "clip"). No files are written.
The caller must verify sampler and seed identity. Thresholds screen candidates
for review, they do not imply acceptance of the long or three-camera run.
"""
from pathlib import Path
import numpy as np
import lateral_eval as ev
from lateral_assess import ROI, Y, tracks, morphology, rnd


GROUPS = {"still": (39,58,77,145), "clip": tuple(range(48,65))}
NAMES = ("reference","actual","warp")
ROOT = ev.HERE/"gpu_runs/right025_full01"


def pole(images,i):
    t = {k:tracks(im,ROI[i]) for k,im in images.items()}
    photo,w = t["photo"]
    target = t["target"][0]
    x = np.arange(832)
    old = (abs(x-photo[:,None]) < w[:,None]*.35) & (abs(x-target[:,None]) > w[:,None]*.60+2)
    def bright(im):
        r,g,b = im[Y].astype(float).transpose(2,0,1)
        return .9*r+.3*g-.2*b >= 145
    old &= bright(images["photo"]) & ~bright(images["target"])
    result = {}
    for name in (k for k in images if k not in ("photo","target")):
        pos,width = t[name]
        ok = np.isfinite(pos+target)
        entry = morphology(t[name])
        entry.update(axis_residual_px=rnd(np.nanmedian(pos-target)) if ok.any() else None,
            target_error_px=rnd(np.nanmedian(abs(pos-target))) if ok.any() else None,
            target_width_px=rnd(np.nanmedian(t["target"][1])),old_site_pixels=int(old.sum()),
            old_site_bright=rnd(bright(images[name])[old].mean()) if old.any() else None)
        result[name] = entry
    return result


def screen(rows,group,name):
    failures = []
    def check(ok,reason):
        if not ok:
            failures.append(reason)
    good = [r[name]["motion"] for r in rows if r[name].get("motion",{}).get("reliable")]
    ratio = ev.median(m["retention"] for m in good)
    s = dict(supported=len(good),displacement_ratio=ratio,median_epe=ev.median(m["epe_px"] for m in good))
    check(len(good)>=(1 if group=="still" else 6),"insufficient_motion_support")
    check(ratio is not None and .55<=ratio<=1.45,"displacement_outside_0.55_1.45")
    p = next(r["pole"][name] for r in rows if r["raw"]==58)
    s["pole58_error_px"] = p["target_error_px"]
    check(p["reliable"] and p["target_error_px"] is not None and p["target_error_px"]<=7,"raw058_axis_error_or_missing")
    check(p["width_px"] is not None and .65<=p["width_px"]/p["target_width_px"]<=1.4
          and p["p95_px"]<=4 and p["gap_px"]<=30,"raw058_shape")
    check(p["old_site_bright"] is not None and p["old_site_bright"]<=.3,"raw058_old_site_bright")
    if group=="still":
        last = rows[-1]
        check(last[name]["mae_photo"]<=last["actual"]["mae_photo"]+2,"raw145_photo_error")
        for actor in ("a1","a10"):
            score = last[name]["actors"].get(actor)
            base = last["actual"]["actors"].get(actor)
            check(score is not None and base is not None and score["mae"]<=base["mae"]+8
                  and score["cyan"]<=base["cyan"]+10,"raw145_"+actor+"_colour")
    else:
        jumps = []
        for a,b in zip(rows,rows[1:]):
            if "pole" in a and "pole" in b:
                u,v = a["pole"][name],b["pole"][name]
                if u["reliable"] and v["reliable"]:
                    jumps.append(rnd(abs(v["axis_residual_px"]-u["axis_residual_px"])))
        s["pole_jump_px"] = max(jumps,default=None)
        s["pole_pairs"] = len(jumps)
        s["temporal_mae"] = ev.median(r[name]["temporal_mae"] for r in rows[1:])
        s["jump_raw"] = [r["raw"] for r in rows[1:] if r[name]["temporal_mae"] >
                         2*max(r["actual"]["temporal_mae"],r["reference"]["temporal_mae"])+1]
        check(len(jumps)>=4 and max(jumps)<=6,"shaft_jump_or_missing")
        check(not s["jump_raw"],"frame_jump")
    return dict(s,candidate=not failures,reasons=failures)


def evaluate(root,group,extra=()):
    """Read only the requested probe panels, original inputs and physical 35K controls."""
    folder = Path(root)/group
    frames = GROUPS[group]
    rows,previous = [],{}
    index = ev.read(ROOT/"tri/front_left/stream.json")
    ev.require(index["verified"] and index["case"]=="right025" and index["camera"]=="front_left"
               and index["checkpoint"]==ev.MODEL,"Wrong control")
    for start in ([0,78] if group=="still" else [0]):
        base,_,_ = ev.baseline("front_left",start)
        window, = [r for r in index["windows"] if r["start"]==start]
        cond = ev.read(window["pair"],window["pair_sha256"])
        for i in frames:
            if start != (0 if i<99 else 78):
                continue
            a,b = base["rows"][i-start],cond["rows"][i-start]
            ev.require(a["raw"]==b["raw"]==i and b["condition"]==b["source"],"Control drift")
            n0,n1,photo = map(ev.rgb,(a["condition"],b["condition"],a["source"]))
            shifted = not np.array_equal(n0,n1)
            ev.require(shifted==(20<i<96),"Wrong physical camera")
            row = dict(raw=i,shifted=shifted)
            images = {}
            if i==145:
                d = ROOT/"native/right025/front_left/raw145"
                meta = ev.read(d/"receipt.json")
                scene = ev.Scene("right025")
                scene.calibration(i,"front_left",meta)
                owner = ev.processed(ev.png(d/"owner.png",meta["files"]["owner.png"],True,ev.NATIVE),True)
            for name in NAMES+tuple(extra):
                f = folder/name/f"raw{i:03d}.png"
                digest = ev.sha(f)
                img = images[name] = ev.png(f,digest)
                r = row[name] = dict(sha256=digest,mae_photo=ev.mae(img,photo),mae_target=ev.mae(img,n1))
                if shifted and name!="reference":
                    flow = ev.motion.evaluate(n0,n1,images["reference"],img,"front_left",i)
                    flow.pop("pole",None)
                    r["motion"] = flow
                if group=="clip" and name in previous:
                    r["temporal_mae"] = ev.mae(img,previous[name])
                if i==145:
                    r["actors"] = {}
                    for tag in ("a10","a1"):
                        mask = owner==scene.owner_ids[tag]
                        if mask.sum()>=80:
                            r["actors"][tag] = ev.actor(img,photo,mask)
            if i in ROI:
                row["pole"] = pole(dict(images,photo=photo,target=n1),i)
            rows.append(row)
            previous = images
    stats = {k:screen(rows,group,k) for k in ("actual","warp")+tuple(extra)}
    result = stats["warp"]
    return dict(group=group,case="right025",camera="front_left",checkpoint=ev.MODEL,
                code=ev.sha(__file__),count=len(rows),candidate=result["candidate"],advance=result["candidate"],
                reasons=result["reasons"],stats=stats,rows=rows,visual_acceptance=False,
                notes=["Physical reference is the native 35K displacement. Shifted RGB has no measured target.",
                       "raw145 checks return to original pose. Motion support can be sparse on raw039.",
                       "Pole jumps compare consecutive centre residuals against target on raw054-059 only."])
