"""R16 offline overlap correction, preserving camera-specific cuts (99,100,99).

CUDA_VISIBLE_DEVICES='' python -Bu full_a7_overlap.py all
Stages four, clip, full and read are also available separately. Use
Observations()[raw] for read-only offline playback, review_only=True if flagged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import FunctionType

import numpy as np

import full_overlap_refine as writer
from full_a7_overlap_core import (BASE,CAM,CANVAS,CASE,COUNT,MODEL,ORIGINAL,SEAM,TIMES,VERSION,
                                  compact,core,digest,immutable,raw,read,require,settings,sha,trial,view,visual)

AUDIT = BASE/"audit.json"
RUN = raw.ROOT.name


def preflight():
    _,archive,pins = settings()
    require(BASE.resolve(strict=True)==BASE and read(BASE/"binding.json")==pins, "Pilot binding changed")
    samples = {}
    for stage in TIMES:
        for row in core.check_trial(BASE,stage):
            require(samples.setdefault(row["raw"],row)==row, "Conflicting pilot results")
    sign = dict(raw_audit_sha256=ORIGINAL,binding_sha256=sha(BASE/"binding.json"),
                alignment_code_sha256=pins["code"],alignment_driver_sha256=sha(__file__),
                adapter_sha256=pins["adapter"],writer_sha256=sha(writer.__file__),
                encoder_sha256=sha(raw.gpu.CLIPS["recam"].__file__),
                pilots={k:sha(BASE/(k+".json")) for k in TIMES})
    return archive,samples,sign


def frames(cam,expected):
    file = BASE/cam/"frames.json"
    data = read(file,expected)
    rows = data["rows"]
    require(file.resolve(strict=True)==file and data["case"]==CASE and data["camera"]==cam and len(rows)==COUNT
            and all(x["raw"]==i and Path(x["path"])==file.parent/f"raw{i:03d}.png" for i,x in enumerate(rows)),
            "Unbound corrected pixels")
    return rows


def read_pixels(dataset,expected=None):
    records = []
    pixels = {k:hashlib.sha256() for k in CAM}
    for i in range(COUNT):
        d = dataset[i]
        require(d["raw"]==i and d["offline_only"] and not d["causal"] and d["audit_pass"]==dataset.accepted
                and d["frame_timestamp_us"]==dataset.release.scene.stamps[i] and d["world_state"]["deleted"]==["a7"],
                "Unexpected readback")
        row = [i,d["frame_timestamp_us"],raw.physical.digest(d["world_state"])]
        for c in CAM:
            image = d["views"][c]["rgb"]
            require(not image.flags.writeable and not np.any(d["views"][c]["owner_native"]==8),
                    "Mutable RGB or resurrected A7")
            payload = image.tobytes()
            pixels[c].update(payload)
            row.append(digest(payload))
        require(expected is None or row==expected[i], f"Readback mismatch {i}")
        records.append(row)
    require(all(dataset.audit["videos"][c]["input_rgb_sha256"]==[pixels[c].hexdigest()] for c in CAM),
            "Input sequence changed")
    return dict(count=len(records),frames_sha256=raw.proof(records),offline_only=True,audit_pass=dataset.accepted)


def full():
    archive,samples,sign = preflight()
    if AUDIT.exists():
        return replay()
    require(shutil.disk_usage(BASE).free > 2*2**30, "Disk reserve")
    immutable(BASE/"driver.json",sign)
    media = writer.folder(BASE/"media")
    codec = raw.gpu.CLIPS["recam"]
    exe = codec.ffmpeg_path()
    manifests,videos = {},{}
    started = time.monotonic()

    class Post(raw.Camera):
        def __init__(self,release,cam):
            super().__init__(release,cam)
            self.dest = writer.folder(BASE/cam)
            self.rows,self.preview,self.detail,self.temporal = [],[],[],[]
            self.last = None
            self.aligned = hashlib.sha256()

        def frame(self,i):
            info,_,z,stats = view(self,i)
            h = digest(z.tobytes())
            if i in samples:
                require(h==samples[i]["pixels"][self.cam] and stats==samples[i]["detail"][self.cam],
                        "Pilot mismatch")
            path = self.dest/f"raw{i:03d}.png"
            self.rows.append(dict(raw=i,path=str(path),sha256=writer.write_frame(path,z)))
            self.aligned.update(z.tobytes())
            self.detail.append(stats)
            self.preview.append(z[::4,::4].copy())
            if self.last is not None:
                self.temporal.append(float(np.abs(z.astype("i2")-self.last).mean()))
            self.last = z
            # Apply the original lag, camera-swap and overlap tests to the
            # corrected output. Keep the two raw windows and their video intact.
            info["output"] = visual.half(z)
            self.output[-1] = visual.half(info["output"])
            if i%25==0 and self.cam=="front":
                print(RUN,i,round(time.monotonic()-started,1),flush=True)
            return info,h

        def finish(self,failures):
            r = super().finish(failures)
            cam = self.cam
            old = archive["stream_stats"][cam]
            require(all(r[k]==old[k] for k in ("native_sha256","video_sha256","video_receipt_sha256",
                    "input_rgb_sha256","overlap","first_of_second","cut_mae","formal_windows",
                    "exposure_offset_ms","deleted_owner_pixels","pts_checked")), "Original window or MP4 changed")
            path = self.dest/"frames.json"
            immutable(path,dict(case=CASE,camera=cam,rows=self.rows))
            manifests[cam] = sha(path)
            files = [(Path(f["path"]),f["sha256"]) for f in self.rows]
            name = f"{CASE}_{cam}_{VERSION}"
            receipt = self.dest/"video.json"
            target = media/(name+".mp4")
            if receipt.exists():
                v = read(receipt)
            else:
                require(not target.exists(),"Unregistered video")
                v = codec.encode(exe,media,name,[name],{name:files})
                v.update(case=CASE,camera=cam,method=VERSION,source="ReCam")
            require(v["file"]==target.name and sha(target)==v["sha256"] and v["frames"]==COUNT and
                    v["fps"]==10 and v["input_rgb_sha256"]==[self.aligned.hexdigest()] and
                    all(v[k]==x for k,x in codec.decode(exe,target,CANVAS[0],self.preview).items()),
                    "Independent video decode mismatch")
            immutable(receipt,v)
            videos[cam] = v
            r.update(method=VERSION,original_video_sha256=old["video_sha256"],video_sha256=v["sha256"],
                     original_input_rgb_sha256=old["input_rgb_sha256"],input_rgb_sha256=self.aligned.hexdigest(),
                     video_receipt_sha256=sha(receipt),original_cut_mae=old["cut_mae"],
                     cut_mae=self.temporal[SEAM[cam]-1],frame_delta=visual.summary(self.temporal),
                     correction_stats={k:visual.summary([x[k] for x in self.detail]) for k in self.detail[0]})
            return r

    def pairs(side,rows,cams):
        result = raw.pair_summary(side,rows,cams)
        for i,x in enumerate(result["rows"]):
            prior = archive["pairs"][side]["rows"][i]
            require(x[:4]==prior[:4] and x[6::2]==prior[6::2], "Native correspondence drift")
            if i in samples:
                require(x==compact(i,samples[i]["after"][side]), "Pilot scores changed")
        result.pop("columns")
        result["rows"] = rows
        return result

    def readback(release,expected,accepted):
        data = raw.Observations(review_only=True)
        require(data.release.manifest_sha==release.manifest_sha,"Changed A7 state")
        data.release.output = {k:frames(k,manifests[k]) for k in CAM}
        data.audit = dict(videos=videos)
        data.accepted = accepted
        return read_pixels(data,expected)

    # Only replace the output, summary representation and readback in a
    # private function namespace. The R16 scorer and its limits are unchanged.
    audit = FunctionType(raw.audit.__code__,dict(raw.audit.__globals__,Camera=Post,
                         pair_summary=pairs,readback=readback))
    result = audit(False)
    require(sha(raw.AUDIT)==ORIGINAL and all(result[k]==archive[k] for k in
            ("limits","schema","code","checkpoint","case","cameras","frames","images","fps","first_of_second",
             "scene_sha256","states_sha256","timestamp_us","manifest_sha256","stream_sha256","gate_sha256",
             "source_binding","deleted")) and preflight()[2]==sign,"Changed original audit")
    result.update(sign)
    result.update(run=RUN,version=VERSION,aligned=manifests,videos=videos,training_updates=0,
                  original_sync_pass=archive["sync_pass"],original_cross_view_pass=archive["cross_view_pass"],
                  correction="Overlap-only, same exposure 35K A7 deletion. Raw center columns 204..627 preserved.")
    require(len(raw.inputs.pack(result))<1_000_000,"Oversize receipt")
    immutable(AUDIT,result)
    print("elapsed",round(time.monotonic()-started,1),"sync",result["sync_failures"][:6],
          "cross",result["cross_view_failures"][:6],flush=True)
    return replay()


class Observations(raw.Observations):
    def __init__(self,*,review_only=False):
        original,_,sign = preflight()
        super().__init__(review_only=True)
        self.audit = r = read(AUDIT)
        self.accepted = r["sync_pass"] is True and r["cross_view_pass"] is True
        require(all(r[k]==v for k,v in sign.items()) and read(BASE/"driver.json")==sign
                and r["verified"] and r["version"]==VERSION and r["run"]==RUN and r["offline_only"]
                and not r["causal"] and r["accepted"]==self.accepted and r["review_only"]== (not self.accepted)
                and r["sync_pass"]==(not r["sync_failures"]) and r["cross_view_pass"]==(not r["cross_view_failures"])
                and all(r[k]==original[k] for k in ("schema","case","checkpoint","images","frames","fps","code",
                    "cameras","first_of_second","limits","timestamp_us","states_sha256","scene_sha256","deleted",
                    "source_binding","manifest_sha256","stream_sha256","gate_sha256")), "Unverified release")
        require(self.accepted or review_only is True, "Failed audit. Inspect with review_only=True")
        for c in CAM:
            self.release.output[c] = frames(c,r["aligned"][c])
            v = read(BASE/c/"video.json",r["stream_stats"][c]["video_receipt_sha256"])
            require(r["videos"][c]==v and v["file"]==f"{CASE}_{c}_{VERSION}.mp4" and v["frames"]==COUNT
                    and v["sha256"]==sha(BASE/"media"/v["file"]) and
                    r["stream_stats"][c]["formal_windows"]==original["stream_stats"][c]["formal_windows"],
                    "Unbound video")


def replay():
    d = Observations(review_only=True)
    validation = read_pixels(d)
    require(validation==d.audit["readback"],"Independent readback drift")
    summary = dict(case=CASE,run=RUN,version=VERSION,verified=True,frames=COUNT,images=3*COUNT,
                   audit_sha256=sha(AUDIT),frames_sha256=validation["frames_sha256"],offline_only=True,
                   review_only=not d.accepted,sync_pass=d.audit["sync_pass"],
                   cross_view_pass=d.audit["cross_view_pass"],visual_acceptance=None)
    immutable(BASE/"readback.json",summary)
    print(json.dumps(summary),flush=True)
    return summary


if __name__=="__main__":
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("four","clip","full","read","all"))
    stage = cli.parse_args().stage
    for step in (("four","clip","full") if stage=="all" else (stage,)):
        if step in TIMES:
            trial(step)
        elif (full if step=="full" else replay)()["review_only"]:
            raise SystemExit(2)
