"""Joint01. Signed same-exposure left ReCam pole correction before join01.

  CUDA_VISIBLE_DEVICES="" python -Bu full_overlap_joint.py full_guard01 all
  CUDA_VISIBLE_DEVICES="" python -Bu full_overlap_joint.py full_guard025_01 all
  For a new full_pole02 release add --pole full_pole02 --pole-sha256 HEX
  where HEX identifies full_pole02/full.json. The existing binding is
  checked on every reload. One pole version per run, without replacement.
  from full_overlap_joint import Observations
  packet = Observations("full_guard01")[58]

Only this private release consumes the pole result. Running full_overlap_join.py
still gives the separate join01 control. No temporal transport or video input.
"""
import argparse
import os
from pathlib import Path
import re

import numpy as np

import full_pole_eval as pole
from full_quarter_guard import private
from tri_audit import CAM, COUNT, MODEL, NATIVE, digest, png, read, require, sha, visual
from tri_run import HERE, immutable

VERSION = "joint01"
SIGNED01 = "c825850069ac163df33cddecc62261fed0f5be2809df9b4bcc0a04525f706ae5"
PRIORS = ("full_pole01","full_pole02")
REQUEST = {}
LEFT = CAM[0]
join = private("full_overlap_join")
core,driver = join.core,join.driver
join.VERSION = core.VERSION = driver.VERSION = VERSION
CONTROL = slice(core.STRIP,-core.STRIP)
SCOPE = ("Center x=204..627 preserves the selected same-raw ReCam RGB outside the signed "
         "front_left pole difference mask. Overlap correction preserves the whole post-pole center.")


def prior(case):
    run = {"right10":"full_guard01","right025":"full_guard025_01"}[case]
    binding = HERE/run/"tri"/VERSION/"binding.json"
    bound = read(binding)["pole"] if binding.exists() else {}
    key = REQUEST.get("pole") or bound.get("directory") or PRIORS[0]
    signature = REQUEST.get("sha256") or bound.get("summary_sha256")
    if key==PRIORS[0] and not signature:
        signature=SIGNED01
    require(key in PRIORS and re.fullmatch("[0-9a-f]{64}",signature or "") and
            (not bound or (bound["directory"]==key and bound["summary_sha256"]==signature)),
            "Need exact full.json SHA256 for this pole version. No prior replacement.")
    return HERE/key,signature


def ledger(case):
    folder,signature = prior(case)
    top = read(folder/"full.json",signature)
    code = dict(pole.CODE)
    if folder.name==PRIORS[1]:
        code.update({k:sha(HERE/k) for k in ("full_pole_clean.py","full_pole_clean_eval.py")})
    entry = top["results"][case]
    path = folder/case/"full.json"
    require(path.resolve(strict=True)==path==Path(entry["path"]), "Cross-case pole ledger")
    manifest = read(path,entry["sha256"])
    require(manifest["case"]==case and manifest["camera"]==pole.CAM==LEFT and
            manifest["checkpoint"]==top["checkpoint"]==MODEL and manifest["stage"]==top["stage"]=="full" and
            manifest["code"]==top["code"]==code and manifest["fit_sha256"]==top["fit_sha256"]==pole.FIT_SHA
            and manifest["metrics"]==entry["metrics"] and manifest["probes"]==entry["probes"] and
            [r["raw"] for r in manifest["rows"]]==list(range(COUNT)),"Unbound pole ledger")
    return manifest,entry["sha256"]


def verify_rows(case,doc,context,raw):
    folder,_ = prior(case)
    base,native,conditions,sources,frames,hashes = context
    require(base==HERE/("full_"+case+"_01")/"native"/case/LEFT and hashes==doc["inputs"] and
            hashes["stream"]==raw["streams"][LEFT],"Different parent ReCam stream")
    changes=[]
    for i,row in enumerate(doc["rows"]):
        d,f = native[i],frames[i]
        require(row["raw"]==i and row["timestamp_us"]==d["timestamp_us"]==raw["timestamp_us"][i] and
                row["camera_timestamp_s"]==d["camera_timestamp_s"] and row["original_sha256"]==f["sha256"]
                and row["source_sha256"]==sources[i]["source"]["sha256"]
                and row["condition_sha256"]==conditions[i]["sha256"] and
                row["owner_sha256"]==d["files"]["owner.png"] and
                row["owner_spill"]==row["exterior_spill"]==0,"Changed pole input at raw%03d"%i)
        if row["changed"]:
            expected = folder/case/"frames"/f"raw{i:03d}.png"
            require(i<78 and not sources[i]["same_pose"] and row["reason"]=="corrected" and
                    0<row["changed"]<=row["support"] and row["sha256"]!=f["sha256"] and
                    Path(row["path"])==expected==expected.resolve(strict=True),"Unexpected pole intervention")
            changes.append(i)
        else:
            require(row["reason"]!="corrected" and all(row[k]==f[k] for k in ("path","sha256","rgb_sha256")),
                    "Unmarked pole change")
    require(changes==doc["metrics"]["changes"] and len(changes)==doc["metrics"]["reason"]["corrected"],
            "Changed activation list")
    return changes


def settings(run):
    root,api,raw,pins = join.settings(run)
    case = raw["case"]
    folder,signature = prior(case)
    doc,stamp = ledger(case)
    changes = verify_rows(case,doc,pole.inputs(case),raw)
    for stage,ids in core.TIMES.items():
        mark = doc["probes"][stage]
        pilot = read(folder/case/(stage+".json"),mark["sha256"])
        require(pilot["inputs"]==doc["inputs"] and mark["identical"]==len(ids) and
                [r["raw"] for r in pilot["rows"]]==ids and
                all(r["rgb_sha256"]==doc["rows"][r["raw"]]["rgb_sha256"] for r in pilot["rows"]),
                "Changed signed pole pilot")
    pins.update(joint_driver_sha256=sha(__file__),center_scope=SCOPE,
                pole=dict(camera=LEFT,changes=changes,case=case,stage="before_overlap",
                          directory=folder.name,manifest_sha256=stamp,summary_sha256=signature,inputs=doc["inputs"],
                          fit_sha256=pole.FIT_SHA,code=doc["code"]))
    return root,api,raw,pins


def preflight(run):
    root,api,raw,base,samples,sign = original_preflight(run)
    pins = read(base/"binding.json",sign["binding_sha256"])
    sign.update({k:pins[k] for k in ("joint_driver_sha256","pole","center_scope")})
    return root,api,raw,base,samples,sign


def pole_input(c,i,start,f,target,owner,original):
    """Verify the signed PNG against the frozen method. Do not write or replace it."""
    case = c.scene.case
    if not hasattr(c,"pole_doc"):
        c.pole_doc = ledger(case)[0]
        require(c.pole_doc["inputs"]["stream"]==c.digest,"Alternate camera source")
    row = c.pole_doc["rows"][i]
    if not row["changed"]:
        # Outside the intervention, keep whichever same-raw window join01 chose.
        return original,None
    pair = c.windows[start][0][i-start]
    d = c.native[i]
    require(start==0 and row["reason"]=="corrected" and i==row["raw"]==pair["raw"]==d["raw"] and
            row["timestamp_us"]==pair["timestamp_us"]==c.scene.timestamps[i] and
            row["camera_timestamp_s"]==pair["exposure_s"]==d["camera_timestamp_s"] and
            pair["camera"]==LEFT and row["original_sha256"]==f["sha256"] and
            row["condition_sha256"]==pair["condition"]["sha256"] and
            row["source_sha256"]==pair["source"]["sha256"] and
            row["owner_sha256"]==d["files"]["owner.png"],"Wrong camera, clock or source")
    candidate=pole.pixel(row)
    fit=read(HERE/"lateral_surface01/review.json",pole.FIT_SHA)["pole"]["fit"]
    method=pole.g.correct
    if "full_pole_clean.py" in c.pole_doc["code"]:
        from full_pole_clean import correct as method
    replay,detail=method(pole.g.project(d,fit),target,pole.pixel(pair["source"]),original,owner)
    mask=np.any(candidate!=original,axis=2)
    require(np.array_equal(replay,candidate) and detail["reason"]=="corrected" and
            detail["changed"]==row["changed"]==int(mask.sum()) and not mask[owner!=0].any() and
            detail["owner_spill"]==detail["exterior_spill"]==0,"Pole pixels outside the verified support")
    return candidate,mask


def sample(streams,cam,i,cut):
    c = streams[cam]
    info = c.read_raw(i) if hasattr(c,"read_raw") else c.frame(i)
    start,cond,f = join.selected(c.windows,i,cut)
    target,original = pole.pixel(cond),pole.pixel(f)
    require(np.array_equal(visual.half(target),info["native"]) and
            (start!=(0 if i<99 else 78) or f["rgb_sha256"]==c.outputs[-1]),"Wrong joined input")
    owner = core.processed(png(c.folder/f"raw{i:03d}/owner.png",c.native[i]["files"]["owner.png"],True,NATIVE),True)
    y,mask = pole_input(c,i,start,f,target,owner,original) if cam==LEFT else (original,None)
    peers = visual.SIDES if cam=="front" else ["front"]
    poses = [c.scene.calibration(i,k,streams[k].native[i]) for k in peers]
    z,metrics = core.correct(info,poses,owner,target,y)
    trace = [i,start,f["sha256"],digest(y[:,CONTROL].tobytes())]
    if mask is not None:
        scope = mask[:,CONTROL]
        require(np.array_equal(z[:,CONTROL][~scope],original[:,CONTROL][~scope]),"Center spill")
        trace.append(dict(pole_sha256=c.pole_doc["rows"][i]["sha256"],
                          mask_sha256=digest(mask.tobytes()),pole_pixels=int(mask.sum()),
                          center_pole_pixels=int(scope.sum()),center_nonpole_changes=0,
                          pole_pixels_adjusted_by_overlap=int(np.sum(mask&np.any(z!=y,axis=2))),
                          original_center_sha256=digest(original[:,CONTROL].tobytes())))
    return info,original,z,metrics,trace


def pilot_view(streams,cam,i):
    # The frozen four/clip stages all lie outside the intersection of the windows.
    require(i<78 or i>120,"Unexpected overlapping pilot")
    return sample(streams,cam,i,99)[:4]


def selected_view(streams,cam,i,cut):
    info,_,z,metrics,trace = sample(streams,cam,i,cut)
    return info,z,metrics,trace


def annotations(base,r):
    rows=read(base/LEFT/"frames.json",r["aligned"][LEFT])["selection"]
    notes={str(t[0]):t[4] for t in rows if len(t)==5}
    require([int(i) for i in notes]==r["pole"]["changes"],"Unexpected pole frame list")
    return notes


def publish(path,obj):
    if path.name=="audit.json":
        obj=dict(obj,pole_frames=annotations(path.parent,obj),
                 correction="Common switch, signed left pole correction, per-camera 35K overlap refinement")
    immutable(path,obj)


class Observations(join.Observations):
    """Same physical packet as join01, with optional per-view pole metadata."""
    def __init__(self,run,*,review_only=False):
        super().__init__(run,review_only=review_only)
        self.notes = self.audit["pole_frames"]
        require(self.notes==annotations(HERE/run/"tri"/VERSION,self.audit),"Pole trace drift")
        doc,_ = ledger(self.case)
        for k,v in self.notes.items():
            i=int(k)
            row=doc["rows"][i]
            require(v["pole_sha256"]==row["sha256"] and v["pole_pixels"]==row["changed"] and
                    self.trace[LEFT][i][:3]==[i,0,row["original_sha256"]] and
                    self.trace[LEFT][i][3]==digest(pole.pixel(row)[:,CONTROL].tobytes()),
                    "Wrong signed pole or center")

    def __getitem__(self,raw):
        packet=super().__getitem__(raw)
        note=self.notes.get(str(raw))
        packet["views"][LEFT]["pole_correction"]=dict(note) if note else None
        return packet


original_preflight = join.preflight
core.settings = driver.settings = settings
core.view = pilot_view
join.preflight = preflight
join.selected_view = selected_view
join.immutable = publish
driver.Observations = Observations


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",choices=join.RUNS)
    cli.add_argument("stage",choices=("four","clip","full","all","read"))
    cli.add_argument("--pole",choices=PRIORS)
    cli.add_argument("--pole-sha256",type=str.lower,help="Digest of the aggregate full_poleNN/full.json")
    args=cli.parse_args()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    REQUEST.update(pole=args.pole,sha256=args.pole_sha256)
    for stage in (("four","clip","full") if args.stage=="all" else (args.stage,)):
        if stage in core.TIMES:
            core.trial(args.run,stage)
        elif (join.full if stage=="full" else driver.replay)(args.run)["review_only"]:
            raise SystemExit(2)
