"""One common window boundary and the unchanged overlap01 correction for R04 guards.

CPU only. From progressive, run with CUDA_VISIBLE_DEVICES="" and python -Bu.
    full_overlap_join.py full_guard01 all
    full_overlap_join.py full_guard025_01 all
Stages four, clip, full, read may be called separately. A flagged release
exits 2 and requires Observations(run, review_only=True). Output stays inside
RUN/tri/join01. All reads are offline and use the original physical state.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

import full_quarter_guard as quarter
import tri_cut
from tri_audit import CAM, COUNT, digest, png, proof, read, require, sha, visual
from tri_run import HERE, immutable

VERSION = "join01"
RUNS = ("full_guard01","full_guard025_01")
# Private module instances keep the previous release and its readers unchanged.
core = quarter.private("full_overlap_refine_core")
driver = quarter.private("full_overlap_refine")
core.VERSION = driver.VERSION = VERSION
original_settings = core.settings


def provider(run):
    require(run in RUNS, "Guard run required")
    if run == RUNS[0]:
        import full_guard_audit
        return full_guard_audit
    doc = quarter.geometry()
    s = quarter.stream(doc)
    require((quarter.ROOT/"launch.json").is_file(), "Missing quarter launch")
    quarter.launch(s)
    return quarter.audit_api(s,doc)


def choice(root, api, raw):
    require(raw["sync_pass"] is (not raw["sync_failures"]) and
            (raw["sync_pass"] or (tri_cut.eligible(raw) and tri_cut.allowed(raw))),
            "No single common switch can handle these sync alerts")
    with api.bound():
        cut, note = tri_cut.choose(root,raw)
    if raw["sync_pass"]:
        require(cut==99 and not note, "Changed default switch")
    else:
        require(cut in tri_cut.allowed(raw) and note["raw_alerts"]==raw["sync_failures"],
                "Invalid shared switch")
    return cut,note


def settings(run):
    root,api,raw,pins = original_settings(run)
    require(api.ROOT==root and api.CASE==raw["case"] and
            raw["geometry_sha256"]==sha(api.guard.SOURCE) and
            raw["guard_plan_sha256"]==sha(root/"recam_plan.json"), "Guard binding")
    cut,note = choice(root,api,raw)
    # Both historical pilot schedules lie outside the intersection of the
    # windows, so their raw selections remain valid for every eligible cut.
    require(all(i<78 or i>120 for times in core.TIMES.values() for i in times),"Pilot intersects splice")
    pins.update(first_of_second=cut,handover=note,join_driver_sha256=sha(__file__),
                selector_sha256=sha(tri_cut.__file__),encoder_sha256=sha(driver.__file__),
                guard_plan_sha256=raw["guard_plan_sha256"],geometry_sha256=raw["geometry_sha256"])
    return root,api,raw,pins


core.provider = provider
core.settings = driver.settings = settings


def preflight(run):
    root,api,raw,base,samples,sign = driver.preflight(run)
    pins = read(base/"binding.json",sign["binding_sha256"])
    sign.update(first_of_second=pins["first_of_second"],handover=pins["handover"],
                selector_sha256=pins["selector_sha256"],join_driver_sha256=pins["join_driver_sha256"])
    return root,api,raw,base,samples,sign


def selected(windows,i,cut):
    start = 0 if i<cut else 78
    j = i-start
    require(78<=cut<=120 and 0<=j<121 and 0<=i<COUNT, "Invalid window index")
    pair,frames = windows[start]
    source,frame = pair[j],frames[j]
    require(source["raw"]==i and source["step"]==j==frame["index"]==frame["step"] and
            source["key"]==frame["key"]==f"raw{i:03d}" and
            source["timestamp_s"]==frame["timestamp_s"]==i/10, "Window shifted the clock")
    return start,source["condition"],frame


def selected_view(streams,cam,i,cut):
    c = streams[cam]
    # The original reader verifies both samples and both inputs in the
    # intersection. Preserve its raw video, overlap and seam accumulators.
    info = c.read_raw(i)
    start,cond,f = selected(c.windows,i,cut)
    target,y = png(cond["path"],cond["sha256"]),png(f["path"],f["sha256"])
    require(np.array_equal(visual.half(target),info["native"]) and digest(y.tobytes())==f["rgb_sha256"]
            and (start!=(0 if i<99 else 78) or f["rgb_sha256"]==c.outputs[-1]),"Wrong joined input")
    owner = core.processed(png(c.folder/f"raw{i:03d}/owner.png",c.native[i]["files"]["owner.png"],
                               True,core.tri_audit.NATIVE),True)
    peers = visual.SIDES if cam=="front" else ["front"]
    poses = [c.scene.calibration(i,k,streams[k].native[i]) for k in peers]
    z,metrics = core.correct(info,poses,owner,target,y)
    center = digest(y[:,core.STRIP:-core.STRIP].tobytes())
    return info,z,metrics,[i,start,f["sha256"],center]


def video(camera,media,name):
    codec = core.tri_audit.gpu.CLIPS["recam"]
    exe = codec.ffmpeg_path()
    record = camera.dest/"video.json"
    file = media/(name+".mp4")
    if record.exists():
        v = read(record)
    else:
        require(not file.exists(),"Unbound existing MP4")
        files = [(Path(r["path"]),r["sha256"]) for r in camera.rows]
        v = codec.encode(exe,media,name,[name],{name:files})
        v.update(case=camera.scene.case,camera=camera.cam,method=VERSION,source="ReCam")
    require(v["file"]==file.name and sha(file)==v["sha256"] and v["frames"]==COUNT and
            v["input_rgb_sha256"]==[camera.hash.hexdigest()] and v["fps"]==10,"MP4 binding")
    require(all(v[k]==x for k,x in codec.decode(exe,file,832,camera.preview).items()),"MP4 decode")
    immutable(record,v)
    return v


def full(run):
    root,api,raw,base,samples,sign = preflight(run)
    if (base/"audit.json").exists():
        return driver.replay(run)
    require(shutil.disk_usage(root).free>2<<30,"Insufficient free space")
    immutable(base/"driver.json",sign)
    media = driver.folder(base/"media")
    streams,manifests,videos = {},{},{}
    cut,case = sign["first_of_second"],raw["case"]

    class Post(api.Camera):
        def __init__(self,root,scene,cam,done):
            super().__init__(root,scene,cam,done)
            require(self.digest==raw["streams"][cam],"Changed stream")
            streams[cam] = self
            self.dest = driver.folder(base/cam)
            self.rows,self.detail,self.trace,self.preview,self.temporal = [],[],[],[],[]
            self.hash,self.last = hashlib.sha256(),None

        def read_raw(self,i):
            return super().frame(i)

        def frame(self,i):
            info,z,metrics,trace = selected_view(streams,self.cam,i,cut)
            self.trace.append(trace)
            self.detail.append(metrics)
            self.outputs[-1] = digest(z.tobytes())
            if i in samples:
                require(self.outputs[-1]==samples[i]["pixels"][self.cam],"Pilot changed")
            path = self.dest/f"raw{i:03d}.png"
            self.rows.append(dict(raw=i,path=str(path),sha256=driver.write_frame(path,z)))
            self.hash.update(z.tobytes())
            self.preview.append(z[::4,::4].copy())
            if self.last is not None:
                self.temporal.append(float(np.abs(z.astype("i2")-self.last).mean()))
            self.last = z
            info["output"] = visual.half(z)
            if i%25==0 and self.cam=="front":
                print(run,"first_of_second",cut,"raw",i,flush=True)
            return info

        def finish(self):
            old = super().finish()
            require(all(raw["stream_stats"][self.cam][k]==v for k,v in old.items()),"Changed original")
            path = self.dest/"frames.json"
            immutable(path,dict(case=case,camera=self.cam,rows=self.rows,selection=self.trace))
            manifests[self.cam] = sha(path)
            videos[self.cam] = v = video(self,media,f"{case}_{self.cam}_{VERSION}")
            return dict(method=VERSION,video_sha256=v["sha256"],input_rgb_sha256=self.hash.hexdigest(),
                        original_video_sha256=old["video_sha256"],formal_windows=old["formal_windows"],
                        correction_stats={k:visual.summary([r[k] for r in self.detail]) for k in self.detail[0]},
                        frame_delta=visual.summary(self.temporal),cut_mae=self.temporal[cut-1],pts_checked=COUNT)

    with api.bound():
        result = core.tri_audit.audit(root,Post)
    require(all(result[k]==raw[k] for k in ("streams","states_sha256","scene_binding","timestamp_us",
            "limits","checkpoint","case","cameras","run","fps","images","frames")) and
            sha(root/"tri/audit.json")==sign["raw_audit_sha256"],"Changed source")
    for side in visual.SIDES:
        for i,row in enumerate(result["pairs"][side]["rows"]):
            before = raw["pairs"][side]["rows"][i]
            require(all(row[g].get(k)==before[g].get(k) for g in ("all","static","dynamic")
                        for k in ("source","native","n")),"Changed native correspondences")
            if i in samples:
                require(all(samples[i]["after"][side][k]==v for k,v in row.items() if k!="raw"),"Pilot score")
    result.update(sign)
    result.update(aligned=manifests,videos=videos,version=VERSION,training_updates=0,
                  correction="Common ReCam switch, same-camera 35K overlap refinement, unchanged central crop",
                  registration={},original_sync_pass=raw["sync_pass"],
                  original_cross_view_pass=raw["cross_view_pass"],visual_acceptance=None)
    require(not result["accepted"] or tri_cut.valid(raw,result),"Unverified handover")
    require(len(json.dumps(result))<1000000,"Oversize audit")
    immutable(base/"audit.json",result)
    return driver.replay(run)


class Observations(core.full_audit.obs.Observations):
    """Join01 reader. Revalidate selection, raw state, exposures and video."""
    def __init__(self,run,*,review_only=False):
        root,api,raw,base,_,sign = preflight(run)
        data = api.Observations(version="raw",review_only=True)
        self.root,self.scene,self.case,self.native = data.root,data.scene,data.case,data.native
        self.audit = r = read(base/"audit.json")
        self.accepted = r["sync_pass"] is True and r["cross_view_pass"] is True
        require(read(base/"driver.json")==sign and all(r[k]==v for k,v in sign.items()) and
                r["verified"] and r["version"]==VERSION and r["offline_only"] and not r["causal"] and
                r["accepted"]==self.accepted and not r["registration"] and
                r["sync_pass"]==(not r["sync_failures"]) and r["cross_view_pass"]==(not r["cross_view_failures"]) and
                r["states_sha256"]==proof(self.scene.state_sha) and r["timestamp_us"]==self.scene.timestamps and
                r["limits"]==visual.LIMITS and all(r[k]==raw[k] for k in ("streams","checkpoint","cameras",
                "scene_binding","schema","fps","run","case","frames","images")) and
                (not self.accepted or tri_cut.valid(raw,r)),"Unverified joined audit")
        require(self.accepted or review_only is True,"Inspect flagged release with review_only=True")
        self.output,self.trace = {},{}
        for cam in CAM:
            m = read(base/cam/"frames.json",r["aligned"][cam])
            rows,trace = m["rows"],m["selection"]
            v = read(base/cam/"video.json")
            name = f"{self.case}_{cam}_{VERSION}.mp4"
            require(m["case"]==self.case and m["camera"]==cam and len(rows)==len(trace)==COUNT and
                    r["videos"][cam]==v and v["file"]==name and v["sha256"]==sha(base/"media"/name) and
                    r["stream_stats"][cam]["formal_windows"]==raw["stream_stats"][cam]["formal_windows"],
                    "Changed frames or video")
            stream = read(root/"tri"/cam/"stream.json",raw["streams"][cam])
            windows = {w["start"]:(read(w["pair"],w["pair_sha256"])["rows"],
                                    read(w["path"],w["receipt_sha256"])["frames"]) for w in stream["windows"]}
            for i,x in enumerate(rows):
                st,_,f = selected(windows,i,r["first_of_second"])
                require(x["raw"]==i and Path(x["path"])==base/cam/f"raw{i:03d}.png" and
                        trace[i][:3]==[i,st,f["sha256"]],"Wrong window or timestamp")
            self.output[cam],self.trace[cam] = rows,trace

    def __getitem__(self,raw):
        packet = super().__getitem__(raw)
        for cam,v in packet["views"].items():
            require(digest(v["rgb"][:,core.STRIP:-core.STRIP].tobytes())==self.trace[cam][raw][3],
                    "Center changed after window selection")
        return packet


driver.Observations = Observations


if __name__=="__main__":
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    cli = argparse.ArgumentParser()
    cli.add_argument("run",choices=RUNS)
    cli.add_argument("stage",choices=("four","clip","full","all","read"))
    args = cli.parse_args()
    for stage in (("four","clip","full") if args.stage=="all" else (args.stage,)):
        if stage in core.TIMES:
            core.trial(args.run,stage)
        elif (full if stage=="full" else driver.replay)(args.run)["review_only"]:
            raise SystemExit(2)
