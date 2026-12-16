"""R04 independent 35K overlap correction and unchanged triplet audit, CPU only.

  python -Bu full_overlap_refine.py full_right10_01 all
  python -Bu full_overlap_refine.py full_right025_01 all
  python -Bu full_overlap_refine.py full_guard01 all

Stages four, clip, full and read can also be invoked separately in order.
All output stays in ROOT/tri/overlap01. Read offline via
Observations("full_right10_01")[58]["views"]["front_right"]["rgb"].
For a flagged audit pass review_only=True explicitly. Never use in a causal loop.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

import full_overlap_refine_core as core
from full_overlap_refine_core import (
    CAM, COUNT, MODEL, RUNS, TIMES, VERSION, check_trial, digest, immutable,
    png, proof, read, require, settings, sha, tri_audit, trial, view, visual,
)


def folder(path):
    path.mkdir(exist_ok=True)
    require(path.resolve(strict=True)==path, "Unexpected link")
    return path


def preflight(run):
    root,api,raw,pins=settings(run)
    base=root/"tri"/VERSION
    require(base.resolve(strict=True)==base and read(base/"binding.json")==pins,"Changed experiment")
    samples={}
    for stage in TIMES:
        for row in check_trial(base,stage):
            require(samples.setdefault(row["raw"],row)==row,"Conflicting pilot runs")
    sign=dict(binding_sha256=sha(base/"binding.json"),raw_audit_sha256=pins["raw_audit_sha256"],
              alignment_code_sha256=pins["code"],alignment_driver_sha256=sha(__file__),
              pilots={k:sha(base/(k+".json")) for k in TIMES})
    return root,api,raw,base,samples,sign


def write_frame(path,image):
    if not path.exists():
        success,buf=cv2.imencode(".png",image[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
        require(success,"PNG encoding failed")
        part=path.with_suffix(f".{os.getpid()}.tmp")
        with part.open("xb") as f:
            f.write(buf.tobytes())
        os.link(part,path)
        part.unlink()
    h=sha(path)
    require(path.resolve(strict=True)==path and np.array_equal(png(path,h),image),"PNG replay mismatch")
    return h


def full(run):
    root,api,raw,base,samples,sign=preflight(run)
    if (base/"audit.json").exists():
        return replay(run)
    require(shutil.disk_usage(root).free>2<<30,"Insufficient free space")
    immutable(base/"driver.json",sign)
    media=folder(base/"media")
    streams,manifests,videos={},{},{}
    case=raw["case"]
    codec=tri_audit.gpu.CLIPS["recam"]
    exe=codec.ffmpeg_path()
    begin=time.monotonic()

    class Post(api.Camera):
        def __init__(self,root,scene,cam,done):
            super().__init__(root,scene,cam,done)
            require(self.digest==raw["streams"][cam],"Changed original camera")
            streams[cam]=self
            self.dest=folder(base/cam)
            self.rows,self.detail,self.temporal,self.preview=[],[],[],[]
            self.hash=hashlib.sha256()
            self.last=None

        def read_raw(self,i):
            return super().frame(i)

        def frame(self,i):
            info,source_rgb,z,stats=view(streams,self.cam,i)
            self.detail.append(stats)
            zhash=digest(z.tobytes())
            if i in samples:
                require(zhash==samples[i]["pixels"][self.cam],"Pilot pixels changed")
            path=self.dest/f"raw{i:03d}.png"
            h=write_frame(path,z)
            self.rows.append(dict(raw=i,path=str(path),sha256=h))
            self.outputs[-1]=zhash
            self.hash.update(z.tobytes())
            self.preview.append(z[::4,::4].copy())
            if self.last is not None:
                self.temporal.append(float(np.abs(z.astype("i2")-self.last).mean()))
            self.last=z
            info["output"]=visual.half(z)
            if i%25==0 and self.cam=="front":
                print(run,"frame",i,"elapsed",round(time.monotonic()-begin,1),flush=True)
            return info

        def finish(self):
            # The inherited checks still read and independently decode the
            # original video. self.rgb and self.samples hold raw ReCam only.
            old=super().finish()
            require(all(old[k]==raw["stream_stats"][self.cam][k] for k in old),"Original replay changed")
            meta=self.dest/"frames.json"
            immutable(meta,dict(case=case,camera=self.cam,rows=self.rows))
            manifests[self.cam]=sha(meta)
            name=f"{case}_{self.cam}_{VERSION}"
            files=[(Path(r["path"]),r["sha256"]) for r in self.rows]
            proof_path=self.dest/"video.json"
            if proof_path.exists():
                v=read(proof_path)
            else:
                require(not (media/(name+".mp4")).exists(),"Unexpected existing video")
                v=codec.encode(exe,media,name,[name],{name:files})
                v.update(case=case,camera=self.cam,method=VERSION,source="ReCam")
            target=media/(name+".mp4")
            require(v["file"]==target.name and sha(target)==v["sha256"] and v["frames"]==COUNT and
                    v["fps"]==10 and v["input_rgb_sha256"]==[self.hash.hexdigest()],"Video sequence mismatch")
            check=codec.decode(exe,target,832,self.preview)
            require(all(check[k]==v[k] for k in check),"Independent video decode mismatch")
            immutable(proof_path,v)
            videos[self.cam]=v
            return dict(method=VERSION,video_sha256=v["sha256"],input_rgb_sha256=self.hash.hexdigest(),
                original_video_sha256=old["video_sha256"],formal_windows=old["formal_windows"],
                correction_stats={k:visual.summary([x[k] for x in self.detail]) for k in self.detail[0]},
                frame_delta=visual.summary(self.temporal),cut_mae=self.temporal[98],pts_checked=COUNT)

    with api.bound():
        result=tri_audit.audit(root,Post)
    require(all(result[k]==raw[k] for k in ("streams","states_sha256","scene_binding","timestamp_us",
            "limits","checkpoint","case","cameras","run","first_of_second","fps","images","frames")),
            "Original state, sampling or camera mismatch")
    for side in visual.SIDES:
        for i,row in enumerate(result["pairs"][side]["rows"]):
            old=raw["pairs"][side]["rows"][i]
            require(all(row[group].get(k)==old[group].get(k) for group in ("all","static","dynamic")
                        for k in ("source","native","n")),"Native or source correspondence changed")
            if i in samples:
                require(all(samples[i]["after"][side][k]==v for k,v in row.items() if k!="raw"),"Pilot mismatch")
    require(sha(root/"tri/audit.json")==sign["raw_audit_sha256"],"Concurrent raw change")
    result.update(sign)
    result.update(aligned=manifests,videos=videos,version=VERSION,training_updates=0,
                  correction="Overlap-only, per-camera 35K condition and ReCam, raw center preserved",
                  registration={},handover={},original_sync_pass=raw["sync_pass"],
                  original_cross_view_pass=raw["cross_view_pass"],visual_acceptance=None)
    require(len(json.dumps(result))<1000000,"Oversize audit")
    immutable(base/"audit.json",result)
    print("seconds",round(time.monotonic()-begin,1),"cross alerts",result["cross_view_failures"][:4],
          "sync alerts",result["sync_failures"][:8],flush=True)
    return replay(run)


class Observations(core.full_audit.obs.Observations):
    """Inherit original 35K state, poses, ownership, calibration and time."""
    def __init__(self,run,*,review_only=False):
        root,api,original,base,_,sign=preflight(run)
        data=api.Observations(case=original["case"],version="raw",review_only=True)
        self.case,self.scene,self.root,self.native=data.case,data.scene,data.root,data.native
        self.audit=r=read(base/"audit.json")
        self.accepted=r["sync_pass"] is True and r["cross_view_pass"] is True
        require(read(base/"driver.json")==sign and all(r[k]==v for k,v in sign.items()) and
                r["verified"] and r["accepted"]==self.accepted and r["version"]==VERSION and
                r["offline_only"] and not r["causal"] and r["first_of_second"]==99 and
                r["sync_pass"]==(not r["sync_failures"]) and r["cross_view_pass"]==(not r["cross_view_failures"]) and
                r["states_sha256"]==proof(self.scene.state_sha) and r["timestamp_us"]==self.scene.timestamps and
                r["limits"]==visual.LIMITS and all(r[k]==original[k] for k in ("streams","checkpoint","cameras",
                "scene_binding","schema","fps","run","case","frames","images")),"Unverified readback")
        require(self.accepted or review_only is True,"Failed audit. Inspect with review_only=True")
        self.output={}
        for cam in CAM:
            manifest=read(base/cam/"frames.json",r["aligned"][cam])
            rows=manifest["rows"]
            v=read(base/cam/"video.json")
            name=f"{self.case}_{cam}_{VERSION}.mp4"
            require(manifest["case"]==self.case and manifest["camera"]==cam and len(rows)==COUNT and
                    all(x["raw"]==i and Path(x["path"])==base/cam/f"raw{i:03d}.png" for i,x in enumerate(rows))
                    and r["videos"][cam]==v and v["file"]==name and v["sha256"]==sha(base/"media"/name) and
                    r["stream_stats"][cam]["formal_windows"]==original["stream_stats"][cam]["formal_windows"],
                    "Changed frames or video")
            self.output[cam]=rows


def replay(run):
    data=Observations(run,review_only=True)
    base=core.HERE/run/"tri"/VERSION
    r=data.audit
    rows=[]
    pixels={k:hashlib.sha256() for k in CAM}
    for i in range(COUNT):
        x=data[i]
        require(x["raw"]==i and x["offline_only"] and not x["causal"] and x["audit_pass"]==data.accepted and
                x["frame_timestamp_us"]==r["timestamp_us"][i],"Readback mismatch")
        ids=[]
        for k in CAM:
            frame=x["views"][k]["rgb"]
            require(not frame.flags.writeable,"Mutable frame")
            payload=frame.tobytes()
            pixels[k].update(payload)
            ids.append(digest(payload))
        rows.append([i,x["frame_timestamp_us"],proof(x["world_state"]),*ids])
    require(all(r["videos"][k]["input_rgb_sha256"]==[pixels[k].hexdigest()] for k in CAM),"Readback pixels")
    summary=dict(case=data.case,run=run,version=VERSION,frames=len(rows),images=len(rows)*3,verified=True,
        frames_sha256=proof(rows),audit_sha256=sha(base/"audit.json"),offline_only=True,review_only=not data.accepted,
        sync_pass=r["sync_pass"],cross_view_pass=r["cross_view_pass"],visual_acceptance=None)
    immutable(base/"readback.json",summary)
    print(json.dumps(summary,allow_nan=False),flush=True)
    return summary


if __name__=="__main__":
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    cli=argparse.ArgumentParser()
    cli.add_argument("run",choices=RUNS)
    cli.add_argument("stage",choices=("all","four","clip","full","read"))
    args=cli.parse_args()
    for stage in (("four","clip","full") if args.stage=="all" else (args.stage,)):
        if stage in TIMES:
            trial(args.run,stage)
        else:
            result=(full if stage=="full" else replay)(args.run)
            if result["review_only"]:
                raise SystemExit(2)
