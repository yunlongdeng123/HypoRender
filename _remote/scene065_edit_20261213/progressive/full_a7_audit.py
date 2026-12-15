"""R16 offline triplet audit in the drivingeditor CPU environment.

python -Bu full_a7_audit.py --preflight   # source-only image tests, no writes
python -Bu full_a7_audit.py               # full ReCam checks and immutable receipt

Observations()[raw] requires passing sync and overlap checks. For a flagged
release use Observations(review_only=True)[raw] strictly for offline review.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

import full_a7_inputs as inputs
from tri_audit import (CAM, MODEL, NATIVE, CANVAS, COUNT, gpu, visual, processed,
                       lag_checks, require, read, sha, png, proof, digest)
from tri_observation import recam_K

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "full_state02"))
import full_state as physical

ROOT = HERE / "full_a7_01"
WORK = HERE / "full_a7_windows01"
TRI = ROOT / "tri"
MANIFEST = ROOT / "manifest.json"
AUDIT = TRI / "audit.json"
CASE, LEFT, FRONT, RIGHT = "a7_delete", *CAM
STREAM = TRI / RIGHT / "stream.json"
JOIN = ROOT / "outputs" / CASE / (RIGHT + ".json")
SCHEMA = "scene065.a7_delete.triplet.v1"
SEAM = {LEFT:99, FRONT:100, RIGHT:99}
STARTS = (0,78)


def image(row, size=CANVAS):
    require((row.get("width", size[0]),row.get("height",size[1])) == size, "Wrong image geometry")
    rgb = png(row["path"], row["sha256"], size=size)
    require(digest(rgb.tobytes()) == row["rgb_sha256"], "Image bytes changed " + row["path"])
    return rgb


def same(a,b):
    return a["sha256"] == b["sha256"] and a["path"] == b["path"]


class Release:
    """Rebuild the packet from the original scene, never from an image or policy."""
    def __init__(self, preflight=False):
        self.preflight = preflight
        self.manifest_sha = sha(MANIFEST)
        self.m = m = inputs.load()
        self.scene = s = physical.Scene()
        self.rows = m["rows"]
        self.state_ids = [x["world_sha256"] for x in self.rows]
        self.output = {}
        self.stream_sha = None
        require(m["checkpoint"] == MODEL and m["case"] == CASE and m["scene_sha256"] == s.identity
                and m["frames"] == COUNT and m["fps"] == 10 and m["controls"] == {"a7":"remove"}
                and m["lateral_offset_m"] == 0 and m["old_camera_basis_raw"] == 70
                and set(m["cameras"]) == set(CAM) and physical.NAMES["a7"] == 8
                and self.manifest_sha == read(ROOT/"summary.json")["manifest"]["sha256"],
                "Wrong scene, original camera basis or deletion")
        for i, r in enumerate(self.rows):
            require((r["raw"],r["key"],r["timestamp_s"],r["timestamp_us"],r["deleted"]) ==
                    (i,f"raw{i:03d}",i/10,s.stamps[i],["a7"]) and set(r["views"]) == set(CAM),
                    f"Invalid timestamp or roster {i}")
            for cam in CAM:
                v = r["views"][cam]
                require((v["raw"],v["key"],v["timestamp_s"],v["camera"]) == (i,r["key"],i/10,cam)
                        and v["lateral_offset_m"] == 0 and v["source"] == v["condition"]
                        and v["input_sha256"] == v["input"]["sha256"] and (v["recam"] is None) == (cam == RIGHT),
                        f"Unexpected input {cam}/{i}")
                self.calibration(i,cam)
        for cam in (LEFT,FRONT):
            self.output[cam] = [row["views"][cam]["recam"] for row in self.rows]
        if preflight:
            return
        self.stream_sha = sha(STREAM)
        self.stream = z = read(STREAM,self.stream_sha)
        require(z["verified"] is True and z["case"] == CASE and z["camera"] == RIGHT and
                z["frames"] == COUNT and z["checkpoint"] == MODEL and z["manifest_sha256"] == self.manifest_sha
                and z["native_sha256"] == inputs.NATIVE[RIGHT] and z["first_of_second"] == SEAM[RIGHT]
                and z["method"] == "candidate" and z["formal_steps"] == 100 and z["offline_only"]
                and z["training"] == 0 and [w["start"] for w in z["windows"]] == list(STARTS), "Bad right stream")
        self.gate = gate = read(ROOT/"recam_gate.json",z["gate_sha256"])
        pin = gate["binding"]
        require(gate["verified"] and gate["cold_frames"] == 121 and gate["cuda_seconds"] >= 600
                and pin["manifest_sha256"] == self.manifest_sha and pin["checkpoint"] == MODEL
                and pin["candidate"] == inputs.CANDIDATE[RIGHT] and pin["camera"] == RIGHT and pin["case"] == CASE
                and pin["pairs"] == {str(w["start"]):w["pair_sha256"] for w in z["windows"]}, "Gate mismatch")
        self.join = join = read(JOIN,z["joined_sha256"])
        require(join["gate"] == z["gate_sha256"] and join["fps"] == 10 and join["case"] == CASE
                and join["first_of_second"] == SEAM[RIGHT] and join["checkpoint"] == MODEL
                and join["camera"] == RIGHT and [f["raw"] for f in join["rows"]] == list(range(COUNT)),
                "Invalid right join")
        self.output[RIGHT] = join["rows"]

    def world(self,i):
        s = self.scene
        req = s.request(i)
        req["actors"]["a7"] = physical.removed()
        commit = s.compile(req)
        state = commit.read()
        require(commit.sha256 == self.state_ids[i] and state["deleted"] == ["a7"] and
                set(state["actors"]) == set(s.base[i])-{"a7"} and state["views"] == s.camera[i],
                f"World state changed at {i}")
        return state

    def calibration(self,i,cam):
        c,v = self.scene.camera[i][cam],self.rows[i]["views"][cam]
        K = np.asarray(c["K"])
        scaled = recam_K(K)
        require(v["camera_timestamp_s"] == c["timestamp_s"] and v["exposure_offset_ms"] == c["exposure_offset_ms"]
                and v["model_time"] == c["model_time"] and v["K"] == c["K"] and v["T_map_camera"] == c["T_map_camera"]
                and np.allclose(scaled,v["recam_K"],rtol=0,atol=1e-9), f"Bad calibration {i}/{cam}")
        return dict(K=scaled,K_native=K,T_map_camera=np.asarray(c["T_map_camera"]),
                    exposure_offset_ms=c["exposure_offset_ms"],exposure_timestamp_s=c["timestamp_s"],
                    model_timestamp=c["model_time"])


def windows(release,cam):
    """Check both original windows, including all non-selected seam frames."""
    meta = release.m["cameras"][cam]
    case,method = ("creep05","native") if cam==LEFT else (CASE,"candidate")
    if cam == RIGHT:
        ready = not release.preflight
        joined = release.join if ready else None
        records = release.stream["windows"] if ready else [None,None]
    else:
        ready = True
        j = meta["recam"]["joined"]
        joined = read(j["path"],inputs.JOINED[cam])
        records = meta["recam"]["windows"]
    if ready:
        require(joined["camera"] == cam and joined["case"] == case and joined["checkpoint"] == MODEL
                and joined.get("join",joined)["first_of_second"] == SEAM[cam]
                and [x["raw"] for x in joined["rows"]] == list(range(COUNT)) and
                [w["start"] for w in records] == list(STARTS), "Wrong seam or camera " + cam)
    result = {}
    for start,w in zip(STARTS,records):
        if cam == RIGHT:
            d = WORK/str(start)
            path = d/"inputs/pair.json"
            if not ready and not path.is_file():
                continue
            h = w["pair_sha256"] if ready else sha(path)
            if ready:
                report = d/"formal/complete.json"
                receipt = w["receipt_sha256"]
                require(w["path"] == str(report) and w["pair"] == str(path) and w["steps"] == 50
                        and w["job"] == "formal" and w["camera"] == cam, "Wrong formal receipt")
        else:
            path,h = Path(w["pair"]["path"]),w["pair"]["sha256"]
            report,receipt = Path(w["formal"]["path"]),w["formal"]["sha256"]
        p = read(path,h)
        require(p["raw_start"] == start and p["method"] == method and p["case"] == case and p["camera"] == cam
                and p["fps"] == 10 and p["checkpoint_sha256"] == MODEL and p["lateral_offset_m"] == 0
                and p["frame_count"] == len(p["rows"]) == 121
                and p["input_sha"] == (inputs.PAIR_NATIVE if cam==LEFT else inputs.CANDIDATE[cam])
                and p["raw_capture_sha"] == (inputs.PAIR_NATIVE if cam==LEFT else inputs.NATIVE[cam]), "Window inputs")
        frames = None
        if ready:
            r = read(report,receipt)
            x,frames = r["identity"],r["frames"]
            require(r["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and r["phase"] == "formal"
                    and x["steps"] == r["finite_model_outputs"] == len(r["calls"]) == 50 and len(frames) == 121
                    and r["optimizer_updates"] == 0 and not r["changed_neural_layers"]
                    and r["real_cuda_sampling_seconds"] > 0 and r["pair_path"] == str(path)
                    and x["seed"] == x["offset_m"] == 0 and x["pair_sha256"] == h and
                    all(x[k] == p[k] for k in ("route","case","camera","method","code","checkpoint_sha256","raw_start"))
                    and x["dependencies"] == release.m["cameras"][FRONT]["recam"]["windows"][0]["dependencies"]
                    and Path(r["attempt"]).parent == report.parent/"attempts", "Unbound ReCam output " + cam)
            if cam == RIGHT:
                require(r["hardware"] == release.gate["binding"]["device"]["hardware"] and
                        x["code"] == release.gate["binding"]["code"]["engine"], "Sampler changed after gate")
        for j,item in enumerate(p["rows"]):
            i = start+j
            key = f"raw{i:03d}"
            v = release.rows[i]["views"][cam]
            require((item["camera"],item["raw"],item["key"],item["step"],item["timestamp_s"]) == (cam,i,key,j,i/10)
                    and item["input_sha256"] == v["input_sha256"] and item["source"] == item["condition"]
                    and item["source"]["rgb_sha256"] == v["source"]["rgb_sha256"]
                    and Path(item["source"]["path"]) == path.parent/"frames"/(key+".png"), "Unpaired window input")
            if ready:
                f = frames[j]
                require(f["index"] == f["step"] == j and f["key"] == key and f["timestamp_s"] == i/10
                        and Path(f["path"]) == Path(r["attempt"])/"frames"/(key+".png"), "Wrong inference frame")
                if start == (0 if i < SEAM[cam] else 78):
                    require(same(f,joined["rows"][i]) and same(f,release.output[cam][i]), "Unexpected selected output")
                    if cam != RIGHT:
                        require(v["donor_window"] == start and v["donor_step"] == j and
                                v["recam"]["rgb_sha256"] == f["rgb_sha256"], "Wrong archive membership")
        result[start] = (p["rows"],frames,receipt if ready else None)
    return result, joined.get("join",joined) if ready else None


def owner_view(v):
    a = png(v["owner"]["path"],v["owner"]["sha256"],True,NATIVE)
    require(not np.any(a == 8),"a7 still owns pixels")
    return a


class Camera:
    def __init__(self,release,cam):
        self.release,self.cam = release,cam
        self.windows,self.join = windows(release,cam)
        meta = release.m["cameras"][cam]
        self.native = read(meta["native"]["path"],inputs.NATIVE[cam])["rows"]
        self.input = None if cam == LEFT else read(meta["candidate"]["path"],inputs.CANDIDATE[cam])["rows"]
        self.seam,self.overlap,self.samples = [],[],[]
        self.rgb = hashlib.sha256()
        self.archived = hashlib.sha256()
        self.exposure,self.own,self.other = [],[],[]
        self.swaps = 0
        self.source,self.output = [],[]

    def frame(self,i):
        cam,release = self.cam,self.release
        v = release.rows[i]["views"][cam]
        row = self.native[i]
        folder = inputs.ROOT/"native"/CASE/cam/f"raw{i:03d}"
        pose = np.array(row["camera"])
        pose[:3,3] += release.scene.offsets[i]-release.scene.offsets[70]
        require(read(folder/"receipt.json",v["receipt"]["sha256"]) == row and row["raw"] == i
                and row["edit"] == dict(actor="a7",remove=True) and row["gold_error"] == row["target"]["8"]["n"] == 0
                and abs(row["exposure"] - v["model_time"]) < 1e-7 and np.allclose(pose,v["T_map_camera"],rtol=0,atol=1e-8)
                and np.allclose(row["K"],v["K"],rtol=0,atol=1e-8)
                and all(Path(v[k]["path"]) == folder/(k+".png") and row["files"][k+".png"] == v[k]["sha256"]
                        for k in ("owner","native")) and row["rgb"] == v["native"]["rgb_sha256"], "Native identity")
        owner = owner_view(v)
        base = image(v["native"],NATIVE)
        if cam == LEFT:
            require(row["changed"] == 0 and row["base"] == row["rgb"] and v["native"] == v["input"],"Left donor")
            selected = base
        else:
            require(self.input[i]["raw"] == i and same(self.input[i],v["input"]), "Candidate source")
            selected = image(v["input"],NATIVE)
        src = image(v["source"])
        require(np.array_equal(processed(selected),src),"Incorrectly processed input")
        outputs = {}
        for start,(rows,frames,_) in self.windows.items():
            j = i-start
            if not 0 <= j < 121:
                continue
            source = rows[j]["source"]
            require(same(source,v["source"]) or np.array_equal(image(source),src),"Differing pair pixels")
            if frames is not None:
                output = image(frames[j])
                require(not np.array_equal(output,src),"Unprocessed ReCam image")
                outputs[start] = output
        cut = SEAM[cam]
        if len(outputs)==2:
            self.overlap.append(float(np.abs(outputs[0].astype("i2")-outputs[78]).mean()))
        if outputs:
            actual = outputs[0 if i<cut else 78]
            self.archived.update(actual.tobytes())
            if cut-2 <= i <= cut+1:
                self.seam.append(actual)
        result = src if release.preflight else actual
        self.rgb.update(result.tobytes())
        self.samples.append(result[::4,::4].copy())
        self.exposure.append(v["exposure_offset_ms"])
        item = dict(native=visual.half(processed(base)),source=visual.half(src),output=visual.half(result),
                    owner=processed(owner,True)[1::2,1::2],**release.calibration(i,cam))
        self.source.append(visual.half(item["source"]))
        self.output.append(visual.half(item["output"]))
        return item,digest(result.tobytes())

    def finish(self, failures):
        cam = self.cam
        report = dict(exposure_offset_ms=visual.summary(self.exposure),input_mae=visual.summary(self.own),
            nearest_other_camera_mae=visual.summary(self.other),swapped_negative_detected=self.swaps,
            timing=lag_checks(self.source,self.output,cam,failures),input_rgb_sha256=self.rgb.hexdigest(),
            native_sha256=inputs.NATIVE[cam],deleted_owner_pixels=0,source_is_condition=True)
        if self.join:
            delta = [float(np.abs(a.astype("i2")-b).mean()) for a,b in zip(self.seam,self.seam[1:])]
            expected = [self.join[k] for k in ("before_mae","cut_mae","after_mae")]
            # The old front-camera writer used float32 for the reduction.
            tolerance = 1e-5 if cam == FRONT else 1e-9
            require(len(self.overlap)==43 and len(delta)==3 and
                    np.allclose(self.overlap,self.join["overlap_mae"],atol=tolerance,rtol=0)
                    and np.allclose(delta,expected,atol=tolerance,rtol=0), "Seam or overlap mismatch " + cam)
            report.update(overlap=visual.summary(self.overlap),cut_mae=visual.rounded(delta[1]),
                          formal_windows=[self.windows[st][2] for st in STARTS],first_of_second=SEAM[cam])
        if self.release.preflight:
            return report
        directory = TRI / cam
        video = read(directory/"video.json")
        label = "r16_a7_delete_"+cam+"_recam"
        path = directory/"media"/(label+".mp4")
        require(video["file"] == path.name and video["case"] == CASE and video["camera"] == cam
                and video["manifest_sha256"] == self.release.manifest_sha and video["source"] == "ReCam"
                and video["stream_sha256"] == (self.release.stream_sha if cam == RIGHT else None)
                and video["method"] == ("candidate" if cam == RIGHT else "existing")
                and video["frames"] == COUNT and video["fps"] == 10 and (video["width"],video["height"]) == CANVAS
                and video["input_rgb_sha256"] == [self.rgb.hexdigest()] and video["bytes"] == path.stat().st_size
                and sha(path) == video["sha256"], "Wrong playback video " + cam)
        codec = gpu.CLIPS["recam"]
        checked = codec.decode(codec.ffmpeg_path(),path,CANVAS[0],self.samples)
        require(all(video[k] == x for k,x in checked.items()),"Playback pixels or time altered")
        report.update(video_sha256=video["sha256"],video_receipt_sha256=sha(directory/"video.json"),
                      pts_checked=COUNT,archive=cam!=RIGHT)
        return report


class Observations:
    def __init__(self,*,review_only=False):
        release = Release()
        a = read(AUDIT)
        require(a["schema"] == SCHEMA and a["verified"] and a["case"] == CASE and a["checkpoint"] == MODEL
                and a["offline_only"] and not a["causal"] and a["images"] == 597 and a["frames"] == COUNT
                and a["cameras"] == list(CAM) and a["stream_sha256"] == release.stream_sha
                and a["manifest_sha256"] == release.manifest_sha and a["states_sha256"] == proof(release.state_ids)
                and a["limits"] == visual.LIMITS and a["accepted"] == (a["sync_pass"] and a["cross_view_pass"])
                and a["accepted"] == (not (a["sync_failure_count"] or a["cross_view_failure_count"]))
                and a["review_only"] == (not a["accepted"]) and a["readback"]["count"] == COUNT
                and a["readback"]["audit_pass"] == a["accepted"],"Missing or inconsistent a7 audit")
        require(a["accepted"] or review_only is True,"Flagged triplet, inspect with review_only=True only")
        self.release,self.accepted,self.audit = release,a["accepted"],a

    def __len__(self):
        return COUNT

    def __getitem__(self,i):
        if type(i) is not int or not 0<=i<COUNT:
            raise IndexError("Expected raw 0..198")
        release = self.release
        views = {}
        for cam in CAM:
            v = release.rows[i]["views"][cam]
            f = v["source"] if release.preflight else release.output[cam][i]
            rgb = png(f["path"],f["sha256"])
            views[cam] = dict(rgb=rgb,owner_native=owner_view(v),**release.calibration(i,cam))
        return dict(raw=i,frame_timestamp_us=release.scene.stamps[i],time_s=i/10,world_state=release.world(i),
                    owner_ids=dict(physical.NAMES),views=views,offline_only=True,causal=False,audit_pass=self.accepted)


def readback(release,expected,accepted):
    # Reopen independently before publishing. No unfinished receipt is visible to callers.
    data = object.__new__(Observations)
    data.release,data.accepted = Release(release.preflight),accepted
    checks = []
    for i in range(len(data)):
        r = data[i]
        require(r["raw"]==i and all(not v["rgb"].flags.writeable for v in r["views"].values()),"Mutable RGB")
        checks.append([i,r["frame_timestamp_us"],physical.digest(r["world_state"]),
                       *[digest(r["views"][cam]["rgb"].tobytes()) for cam in CAM]])
        require(checks[-1] == expected[i], f"Readback mismatch {i}")
    return dict(count=len(checks),frames_sha256=proof(checks),offline_only=True,audit_pass=accepted)


def pair_summary(side,rows,cams):
    valid = [r for r in rows if r["matches"]]
    fields = ("n","native","source","output","excess")
    return dict(cameras=[FRONT,side],count=len(rows),supported=len(valid),
        stats={k:visual.summary([r["all"][k] for r in valid]) for k in fields} if valid else {},
        dynamic_supported=sum(r["dynamic"]["n"]>=visual.LIMITS["min_dynamic"] for r in valid),
        exposure_difference_ms=visual.summary(np.subtract(cams[side].exposure,cams[FRONT].exposure)),
        worst_excess_raw=[r["raw"] for r in sorted(valid,key=lambda r:-r["all"]["excess"])[:8]],
        swapped_mae=visual.summary([r["swapped_mae"] for r in valid]) if valid else {},
        columns=["raw","matches","native","source","output","excess","static_n","static_excess","dynamic_n","dynamic_excess"],
        rows=[[r["raw"],r["matches"],*[r.get("all",{}).get(k) for k in fields[1:]],
               *[r.get(kind,{}).get(k) for kind in ("static","dynamic") for k in ("n","excess")]] for r in rows])


def audit(preflight=False):
    release = Release(preflight)
    cams = {c:Camera(release,c) for c in CAM}
    pairs = {side:[] for side in visual.SIDES}
    sync,cross,checks,seen = [],[],[],{}
    for i in range(COUNT):
        state = release.world(i)
        views,keys = {},[]
        for c,stream in cams.items():
            views[c],h = stream.frame(i)
            if h in seen:
                sync.append(dict(raw=i,camera=c,issue="duplicate_rgb",other=seen[h]))
            seen[h] = [c,i]
            keys.append(h)
        checks.append([i,state["timestamp_us"],release.state_ids[i],*keys])
        current = {c:v.source[-1] for c,v in cams.items()}
        for j,c in enumerate(CAM):
            stream = cams[c]
            result,errors = visual.camera_score(c,current,stream.output[-1])
            stream.own.append(result["mae"])
            stream.other.append(result["other_mae"])
            sync.extend(dict(raw=i,camera=c,issue=e) for e in errors)
            _,errors = visual.camera_score(c,current,cams[CAM[(j+1)%3]].output[-1])
            stream.swaps += int(any(e.startswith("possible_camera_swap") for e in errors))
        for j,side in enumerate(visual.SIDES):
            result,errors = visual.pair_score(views[FRONT],views[side],side,views[visual.SIDES[1-j]])
            pairs[side].append(dict(raw=i,**result))
            cross.extend(dict(raw=i,pair=[FRONT,side],issue=e) for e in errors)
        if i%50 == 0 or i==198:
            print("Source preflight" if preflight else "ReCam audit",i+1,"of",COUNT,flush=True)
    stats = {c:v.finish(sync) for c,v in cams.items()}
    verified = not preflight
    accepted = verified and not sync and not cross
    replay = readback(release,checks,accepted)
    require(sha(MANIFEST) == release.manifest_sha and (preflight or sha(STREAM) == release.stream_sha),
            "Receipts changed during review")
    report = dict(schema=SCHEMA,case=CASE,checkpoint=MODEL,cameras=list(CAM),frames=COUNT,images=3*COUNT,fps=10,
        verified=verified,accepted=accepted,sync_pass=verified and not sync,cross_view_pass=verified and not cross,
        review_only=not accepted,offline_only=True,causal=False,visual_acceptance=None,human_verdict=None,
        scope="source_preflight_only" if preflight else "ReCam",manifest_sha256=release.manifest_sha,
        stream_sha256=release.stream_sha,states_sha256=proof(release.state_ids),scene_sha256=release.scene.identity,
        timestamp_us=release.scene.stamps,deleted=["a7"],first_of_second=SEAM,stream_stats=stats,
        limits=visual.LIMITS,pairs={side:pair_summary(side,rows,cams) for side,rows in pairs.items()},
        sync_failure_count=len(sync),cross_view_failure_count=len(cross),sync_failures=sync,cross_view_failures=cross,
        readback=replay,training=0,source_binding=dict(front_left="creep05 equal native inputs",
             front="existing a7 candidate",front_right="a7 candidate, front appearance reference",
             joined_sha256=dict(inputs.JOINED,**({} if preflight else {RIGHT:release.stream["joined_sha256"]}))),
        code={p.name:sha(p) for p in map(lambda m:Path(m.__file__),
                                      (inputs,physical,visual,sys.modules["tri_observation"],sys.modules["tri_audit"]))})
    report["code"]["full_a7_audit.py"] = sha(HERE/"full_a7_audit.py")
    if verified:
        report["gate_sha256"] = release.stream["gate_sha256"]
    # Retain every raw index even for a large collection of warnings.
    if len(inputs.pack(report)) >= 200_000:
        for k in ("sync_failures","cross_view_failures"):
            grouped = {}
            for x in report[k]:
                key = (x.get("camera") or x["pair"][1],x["issue"])
                grouped.setdefault(key,[]).append(x["raw"])
            report[k] = [dict(camera=k[0],issue=k[1],raws=v) for k,v in grouped.items()]
    return report


def publish(report):
    require(report["verified"] and report["scope"]=="ReCam" and report["stream_sha256"]==sha(STREAM)
            and report["manifest_sha256"]==sha(MANIFEST) and report["readback"]["count"]==COUNT,
            "Cannot release a preflight")
    payload = inputs.pack(report)+b"\n"
    require(len(payload)<200_000,"Oversized receipt")
    if AUDIT.exists():
        require(AUDIT.read_bytes()==payload,"Existing R16 audit changed")
        return
    with tempfile.NamedTemporaryFile(dir=TRI,delete=False) as f:
        path = Path(f.name)
        f.write(payload)
    try:
        os.link(path,AUDIT)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--strict",action="store_true",help="Exit 2 on a completed but flagged ReCam release")
    args = parser.parse_args()
    result = audit(args.preflight)
    if not args.preflight:
        publish(result)
        Observations(review_only=True)
    print(json.dumps(dict(scope=result["scope"],verified=result["verified"],accepted=result["accepted"],
        readback=result["readback"],bytes=len(inputs.pack(result))+1,
        sync=Counter(r["issue"] for r in result["sync_failures"]),
        cross=Counter(r["issue"] for r in result["cross_view_failures"])),sort_keys=True))
    if args.strict and not args.preflight and not result["accepted"]:
        raise SystemExit(2)
