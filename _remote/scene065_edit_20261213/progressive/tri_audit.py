"""Audit one full, synchronized 35K -> [Qwen] -> ReCam release on AutoDL.

    python -B tri_audit.py gpu_runs/creep05_full01 --out logs/creep05_tri_audit.json
    python -B tri_observation.py gpu_runs/creep05_full01 logs/creep05_tri_audit.json

CPU only. No model load, service or power changes. The optional --check-camera
checks one stream during construction and can never issue a triplet receipt.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import gpu_review as gpu
import tri_audit_vision as visual
from tri_observation import (Scene, CAM, CANVAS, CHECKS, COUNT, MODEL, NATIVE,
                             SCHEMA, digest, png, proof, read, require, sha)


def processed(image, owner=False):
    mode = Image.Resampling.NEAREST if owner else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(image).resize((832,555),mode))[38:518]


def local(path, expected):
    path = Path(path)
    require(path == expected and path.resolve(strict=True) == expected, "Wrong path "+str(path))
    return path


def verify_clock(record, start, j, cam, source):
    i = start+j
    require((record["key"],record["raw"],record["step"],record["timestamp_s"],record["camera"]) ==
            (f"raw{i:03d}",i,j,i/10,cam) and record["source"] == record["condition"]
            and record["input_sha256"] == source and record["condition"]["width"] == 832
            and record["condition"]["height"] == 480, f"{cam}/{i} key, input or clock")


def check_gate(root, base, stream):
    if "matrix_gate" in stream:
        from tri_fast import audit_gate
        audit_gate(root,base,stream)
        return
    legacy=stream["legacy"]
    gate_path=local(stream["gate"], (root if legacy else base)/"gate.json")
    gate=read(gate_path,stream["gate_sha256"])
    bound=root/"recam_binding.json" if legacy else base/"binding.json"
    binding=read(bound,gate["binding"])
    require(all(binding[k]==stream[k] for k in ("case","hardware","container","code","dependencies"))
            and gate["cuda_seconds"]==stream["smoke_seconds"]>=600, "Smoke release mismatch")
    if legacy:
        require(stream["camera"]=="front" and stream["method"]=="native"
                and binding["front"]==stream["native_sha256"] and binding["capture"]==stream["capture_sha256"],
                "Legacy front mismatch")
        pair,=gate["pairs"]
        start=pair["start"]
        expected=[(start,"smoke",pair["original"]),(start,"restore",pair["restore"]),
                  (gate["other_start"],"entry",gate["other_window"])]
    else:
        require(gate["verified"] and gate["replayed_frames"]==121 and gate["training"]==0
                and all(binding[k]==stream[k] for k in ("camera","method","native_sha256",
                                                       "source_sha256","capture_sha256")), "New stream gate")
        expected=[(w["start"],w["mode"],w["receipt_sha256"]) for w in gate["checks"]]
    require(len(expected)==3 and expected[0][0]==expected[1][0] and {r[0] for r in expected}=={0,78}
            and [r[1] for r in expected]==["smoke","restore","entry"], "Smoke and entry windows")
    receipts=[]
    for start,mode,h in expected:
        w=read(base/str(start)/mode/"complete.json",h)
        ident=w["identity"]
        require(w["hardware"]==stream["hardware"] and ident["camera"]==stream["camera"]
                and ident["case"]==stream["case"] and ident["raw_start"]==start
                and ident["steps"]==w["finite_model_outputs"]==(1 if mode=="entry" else 12)
                and ident["pair_sha256"]==sha(base/str(start)/"inputs/pair.json")
                and len(w["frames"])==121, "Invalid smoke")
        receipts.append(w)
    a,b,_=receipts
    require(b["cold_restore_receipt_sha256"]==expected[0][2] and b["cold_restore_all_frame_hashes_equal"]
            and a["identity"]==b["identity"] and
            [r["rgb_sha256"] for r in a["frames"]]==[r["rgb_sha256"] for r in b["frames"]]
            and a["real_cuda_sampling_seconds"]+b["real_cuda_sampling_seconds"]==gate["cuda_seconds"],
            "Invalid cold replay")


REUSABLE = {"creep10": ("front_left","front_right"), "delete_a3": ("front_left",)}
ORIGIN_KEYS = ("windows","gate","gate_sha256","hardware","container","code","dependencies",
               "smoke_seconds","formal_steps","legacy")


def donor_camera(root, case, cam):
    """Only one-hop native side cameras. Never the old actual + native keep route."""
    require(cam in REUSABLE.get(case,()) and root.name==case+"_full01", "Unsupported reuse target")
    origin=root.parent/"creep05_full01"
    local(origin,origin)
    done,scene=checks(origin)
    require(scene.case=="creep05","Wrong donor")
    path=origin/"tri"/cam/"stream.json"
    source=read(local(path,path))
    require("reuse" not in source and "matrix_gate" not in source and source["legacy"] is False
            and source["method"]=="native" and source["camera"]==cam, "Need an original donor")
    donor=Camera(origin,scene,cam,done)
    require(donor.stream==source,"Donor changed")
    return donor


def equivalent_row(scene, donor_scene, cam, i, target, origin):
    # Verify each intervention against its own world. Only the camera, visible
    # ownership and the actual network inputs must be identical.
    a,b=scene.calibration(i,cam,target),donor_scene.calibration(i,cam,origin)
    require(scene.timestamps[i]==donor_scene.timestamps[i]
            and all(np.array_equal(a[k],b[k]) for k in a)
            and all(target[k]==origin[k] for k in ("K","camera","exposure","target","source"))
            and target["changed"]==origin["changed"]==0
            and target["rgb"]==target["base"]==origin["rgb"]==origin["base"]
            and all(target["files"][k]==origin["files"][k] for k in ("native.png","owner.png")),
            f"Nonidentical side camera {cam}/raw{i:03d}")


def reuse_record(root, scene, cam, native, donor):
    require(cam in REUSABLE.get(scene.case,()) and cam==donor.cam and donor.scene.case=="creep05"
            and scene.scene==donor.scene.scene and len(native)==len(donor.native)==COUNT,
            "Reuse identity")
    folder=root/"native"/scene.case/cam
    for i,(row,ref) in enumerate(zip(native,donor.native)):
        equivalent_row(scene,donor.scene,cam,i,row,ref)
        for base,item in ((folder,row),(donor.folder,ref)):
            d=base/f"raw{i:03d}"
            require(read(d/"receipt.json")==item and all(sha(d/k)==item["files"][k]
                    for k in ("native.png","owner.png")), f"Reuse native file changed {d}")
        if scene.case=="delete_a3":
            owner=png(folder/f"raw{i:03d}"/"owner.png",row["files"]["owner.png"],True,NATIVE)
            require(not np.any(owner==scene.owner_ids["a3"]), "Residual a3 in reused view")
    pixels=[]
    for start in (0,78):
        inputs,_=donor.windows[start]
        require(len(inputs)==121,"Incomplete donor")
        for j,row in enumerate(inputs):
            verify_clock(row,start,j,cam,native[start+j]["files"]["native.png"])
            pixels.append([start,j,row["raw"],row["source"]["rgb_sha256"],row["condition"]["rgb_sha256"]])
    require(sha(donor.root/"tri"/cam/"stream.json")==donor.digest,"Donor stream changed")
    return dict(case=donor.scene.case,camera=cam,root=str(donor.root),stream_sha256=donor.digest,
                native_sha256=donor.stream["native_sha256"],gate_sha256=donor.stream["gate_sha256"],
                states_sha256=proof(donor.scene.state_sha),target_states_sha256=proof(scene.state_sha),
                frames=COUNT,window_frames=len(pixels),paired_rgb_sha256=proof(pixels),
                new_formal_steps=0,new_smoke_seconds=0,training=0)


def camera_origin(root,case,cam):
    """The second a3 composite replaces only the right camera. Check both generations."""
    if (root.name,case)!=("delete_a3_full02","delete_a3"):
        return root
    old=root.with_name("delete_a3_full01")
    work=root/"tri_a3_02"
    summary=read(work/"summary.json")
    review=read(work/"review.json",summary["refinement_sha256"])
    pairs=read(work/"paired.json",summary["paired_sha256"])
    previous=read(old/"tri_a3_01/summary.json",review["parent"])
    prior=read(old/"tri_a3_01/paired.json",previous["paired_sha256"])
    require(pairs["verified"] and pairs["checkpoint"]==summary["checkpoint"]==MODEL
            and summary["verified"] and summary["case"]==pairs["case"]==case
            and pairs["parent_sha256"]==previous["paired_sha256"]==summary["original_front_paired_sha256"]
            and review["source"]==previous["streams"]["front_right"]["complete_sha256"]
            and len(pairs["pairs"])==len(prior["pairs"])==COUNT
            and all(sha(root/k)==sha(old/k) for k in ("binding.json","complete.json","status.json")),
            "Unknown a3 revision")
    if cam!="front_left":
        source=read(root/"outputs"/case/"qwen"/cam/"complete.json",summary["streams"][cam]["complete_sha256"])
        require(source["paired_sha256"]==(summary["paired_sha256"] if cam=="front_right" else previous["paired_sha256"])
                and len(source["rows"])==COUNT,"Qwen pairing")
        for i,(p,b,r) in enumerate(zip(pairs["pairs"],prior["pairs"],source["rows"])):
            require(p["a3_active"] is False and p["raw"]==r["raw"]==b["raw"]==i
                and p["timestamp_us"]==b["timestamp_us"]==r["timestamp_us"] and p["front"]==b["front"]
                and p[cam]["route"]==b[cam]["route"]==r["route"] and p[cam]["sha256"]==r["sha256"]
                and p[cam]["offset_ms"]==b[cam]["offset_ms"]
                and (cam=="front" or r["parent_sha256"]==b[cam]["sha256"]),"Mismatched paired input")
    if cam=="front_right":
        return root
    paths=[f"tri/{cam}/{f}" for f in ("stream.json","video.json",f"media/{case}_{cam}_recam.mp4")]
    paths += [f"outputs/{case}/{cam}.json",f"native/{case}/{cam}/complete.json"]
    if cam=="front":
        paths.append(f"outputs/{case}/qwen/front/complete.json")
    require(all(sha(root/p)==sha(old/p) for p in paths)
            and all((root/"native"/case/cam/f"raw{i:03d}"/f).samefile(old/"native"/case/cam/f"raw{i:03d}"/f)
                    for i in range(COUNT) for f in ("owner.png","native.png","receipt.json")),
            "Different mirrored pixels or stream")
    return old


class Camera:
    def __init__(self, root, scene, cam, done):
        root=camera_origin(root,scene.case,cam)
        self.root,self.scene,self.cam=root,scene,cam
        case=scene.case
        dest=root/"tri"/cam
        self.folder=folder=root/"native"/case/cam
        self.digest=sha(dest/"stream.json")
        self.stream=stream=read(dest/"stream.json",self.digest)
        kind="qwen" if case=="delete_a3" and cam!="front_left" else "native"
        prep=read(CHECKS/"preprocessing.json", read(CHECKS/"ready.json")["preprocessing"])
        require(stream["case"]==case and stream["camera"]==cam and stream["method"]==kind
                and stream["root"]==str(root) and stream["checkpoint"]==MODEL and stream["verified"]
                and stream["frames"]==COUNT and stream["training"]==0 and stream["formal_steps"]==100
                and stream["capture_sha256"]==sha(root/"complete.json")
                and stream["native_sha256"]==done["receipts"][cam]
                and stream["dependencies"]==prep["dependencies"]
                and stream["first_of_second"]==99 and [w["start"] for w in stream["windows"]]==[0,78],
                "Stream binding "+cam)
        native=read(folder/"complete.json",stream["native_sha256"])
        require(native["pins"]==done["binding"] and native["case"]==case and native["camera"]==cam
                and native["checkpoint"]==MODEL and not native["probe"] and native["training"]==0
                and [r["raw"] for r in native["rows"]]==list(range(COUNT)), "Native manifest "+cam)
        self.native=native["rows"]
        self.qwen=None
        if kind=="qwen":
            source=read(root/"outputs"/case/kind/cam/"complete.json",stream["source_sha256"])
            require(source["checkpoint"]==MODEL and source["verified"] and source["method"]=="qwen"
                    and source["native_sha256"]==stream["native_sha256"] and source["case"]==case
                    and source["camera"]==cam and [r["raw"] for r in source["rows"]]==list(range(COUNT)),
                    "Unverified Qwen source")
            self.qwen=source["rows"]
        else:
            require(stream["native_sha256"]==stream["source_sha256"],"Mismatched native input")
        joined=local(stream["joined"],root/"outputs"/case/(cam+".json"))
        self.join=read(joined,stream["joined_sha256"])
        require(self.join["camera"]==cam and self.join["case"]==case and self.join["checkpoint"]==MODEL
                and self.join["gate"]==stream["gate_sha256"] and self.join["first_of_second"]==99
                and self.join["fps"]==10 and [r["raw"] for r in self.join["rows"]]==list(range(COUNT)),
                "Joined stream "+cam)
        if "reuse" in stream:
            donor=donor_camera(root,case,cam)
            require(kind=="native" and "matrix_gate" not in stream
                    and all(stream[k]==donor.stream[k] for k in ORIGIN_KEYS)
                    and stream["reuse"]==reuse_record(root,scene,cam,self.native,donor)
                    and self.join==dict(donor.join,case=case), "Reused evidence changed")
            self.base,self.windows=donor.base,donor.windows
        else:
            self.base=root/"recam"/case/cam/"native" if stream["legacy"] else dest/("boot_"+stream["container"])
            check_gate(root,self.base,stream)
            self.windows={w["start"]:self.window(w) for w in stream["windows"]}
        self.samples=[]
        self.seam=[]
        self.overlap=[]
        self.rgb=hashlib.sha256()
        self.outputs=[]

    def window(self,w):
        st=self.stream
        start=w["start"]
        folder=self.base/str(start)
        log=local(w["receipt"],folder/"formal/complete.json")
        pair_path=local(w["pair"],folder/"inputs/pair.json")
        report=read(log,w["receipt_sha256"])
        pair=read(pair_path,w["pair_sha256"])
        ident=report["identity"]
        require(report["phase"]==w["mode"]=="formal" and report["status"]=="DYNAMIC_RECAM_WINDOW_COMPLETE"
                and report["hardware"]==st["hardware"] and report["pair_path"]==str(pair_path)
                and w["steps"]==ident["steps"]==report["finite_model_outputs"]==len(report["calls"])==50
                and report["optimizer_updates"]==0 and not report["changed_neural_layers"]
                and report["peak_reserved_bytes"]==w["peak_bytes"]>0 and np.isfinite(w["cuda_s"])
                and w["cuda_s"]==report["real_cuda_sampling_seconds"]==sum(r["cuda_seconds"] for r in report["calls"])>0
                and ident["seed"]==0 and ident["offset_m"]==pair["lateral_offset_m"]==0
                and ident["dependencies"]==st["dependencies"] and ident["pair_sha256"]==w["pair_sha256"]
                and ident["route"]==pair["route"] and ident["checkpoint_sha256"]==pair["checkpoint_sha256"]==MODEL
                and ident["raw_start"]==start==pair["raw_start"] and pair["fps"]==10
                and all(ident[k]==pair[k]==st[k] for k in ("camera","case","method","code"))
                and pair["root"]==str(self.root) and pair["input_sha"]==st["source_sha256"]
                and pair["raw_capture_sha"]==st["native_sha256"]
                and len(pair["rows"])==len(report["frames"])==pair["frame_count"]==121,
                "Sampler or input changed "+str(log))
        attempt=local(report["attempt"],folder/"formal/attempts"/Path(report["attempt"]).name)
        require(read(attempt/"complete.json")==report,"Attempt mismatch")
        ck=read(local(report["checkpoint"]["path"],attempt/"checkpoint.json"),report["checkpoint"]["sha256"])
        require(ck["identity"]==ident and ck["encoded_latents_sha256"]==report["encoded_latents"]["sha256"],
                "Encoded inputs changed")
        for j,(f,r) in enumerate(zip(report["frames"],pair["rows"])):
            i=start+j
            expected=self.native[i]["files"]["native.png"] if self.qwen is None else self.qwen[i]["sha256"]
            verify_clock(r,start,j,self.cam,expected)
            require(f["key"]==r["key"] and f["index"]==f["step"]==j and f["timestamp_s"]==r["timestamp_s"]
                    and f["rgb_sha256"]!=r["source"]["rgb_sha256"],"Frame mismatch")
            local(f["path"],attempt/"frames"/f"raw{i:03d}.png")
            local(r["source"]["path"],pair_path.parent/"frames"/f"raw{i:03d}.png")
        return pair["rows"],report["frames"]

    def frame(self,i):
        cam=self.cam
        row=self.native[i]
        d=self.folder/f"raw{i:03d}"
        calib=self.scene.calibration(i,cam,row)
        require(read(d/"receipt.json")==row,"Native row changed")
        native=png(d/"native.png",row["files"]["native.png"],size=NATIVE)
        owner=png(d/"owner.png",row["files"]["owner.png"],owner=True,size=NATIVE)
        require(row["rgb"]==digest(native.tobytes()) and all(0<=stat["n"]<=int((owner==int(tag)).sum())
                for tag,stat in row["target"].items()), "Native RGB or owner changed")
        if self.scene.case=="delete_a3":
            require(not np.any(owner==self.scene.owner_ids["a3"]),"Residual 3D a3 ownership")
            if cam=="front_left":
                require(not row["changed"] and row["base"]==row["rgb"],"Left changed after a3 removal")
        base=processed(native)
        source=base
        if self.qwen is not None:
            r=self.qwen[i]
            path=Path(r["path"])
            require(path.resolve(strict=True)==path and self.root in path.parents,"Qwen image location")
            source=processed(png(path,r["sha256"],size=NATIVE))
        outputs={}
        for start,(inputs,frames) in self.windows.items():
            if not start<=i<start+121:
                continue
            item=inputs[i-start]["source"]
            f=frames[i-start]
            x=png(item["path"],item["sha256"])
            y=png(f["path"],f["sha256"])
            require(np.array_equal(x,source) and digest(x.tobytes())==item["rgb_sha256"]
                    and digest(y.tobytes())==f["rgb_sha256"],f"{cam}/{i} sampler pixels")
            outputs[start]=y
            if start==(0 if i<99 else 78):
                require(self.join["rows"][i]==dict(raw=i,path=f["path"],sha256=f["sha256"]), "Seam membership")
                self.outputs.append(f["rgb_sha256"])
                output=y
        if len(outputs)==2:
            self.overlap.append(float(np.abs(outputs[0].astype("i2")-outputs[78]).mean()))
        if 97<=i<=100:
            self.seam.append(output)
        self.samples.append(output[::4,::4].copy())
        self.rgb.update(output.tobytes())
        return dict(**calib,native=visual.half(base),source=visual.half(source),
                    owner=processed(owner,True)[1::2,1::2],output=visual.half(output))

    def finish(self):
        t=[np.abs(a.astype("i2")-b).mean() for a,b in zip(self.seam,self.seam[1:])]
        require(len(self.outputs)==COUNT and len(self.overlap)==43 and
                np.allclose(self.overlap,self.join["overlap_mae"],atol=1e-9,rtol=0)
                and np.allclose(t,[self.join[k] for k in ("before_mae","cut_mae","after_mae")],atol=1e-9,rtol=0),
                "Inconsistent overlap or cut")
        dest=self.root/"tri"/self.cam
        video=read(dest/"video.json")
        name=f"{self.scene.case}_{self.cam}_recam.mp4"
        path=dest/"media"/name
        require(video["file"]==name and video["case"]==self.scene.case and video["camera"]==self.cam
                and video["source"]=="ReCam" and video["frames"]==COUNT and video["fps"]==10
                and video["stream_sha256"]==self.digest and video["input_rgb_sha256"]==[self.rgb.hexdigest()]
                and video.get("reuse")==self.stream.get("reuse")
                and sha(path)==video["sha256"] and (video["width"],video["height"])==CANVAS, "Video release")
        codec=gpu.CLIPS["recam"]
        decoded=codec.decode(codec.ffmpeg_path(),path,832,self.samples)
        require(all(decoded[k]==video[k] for k in decoded), "MP4 timestamp or content mismatch")
        return dict(method=self.stream["method"], video_sha256=video["sha256"],input_rgb_sha256=self.rgb.hexdigest(),
                    **({"reuse":self.stream["reuse"]} if "reuse" in self.stream else {}),
                    formal_windows=[w["receipt_sha256"] for w in self.stream["windows"]],
                    overlap=visual.summary(self.overlap),cut_mae=visual.rounded(t[1]),pts_checked=COUNT)


def checks(root):
    done,indices,_=gpu.header(root)
    require(not done["probe"] and done["images"]==3*COUNT and indices==list(range(COUNT))
            and root.name.startswith(done["case"]+"_full"), "Full native capture required")
    scene=Scene(done["case"])
    return done,scene


def single(root, cam):
    """Parallel pipeline preflight, never a three-camera acceptance."""
    done,scene=checks(root)
    c=Camera(root,scene,cam,done)
    for i in range(COUNT):
        c.frame(i)
    return dict(case=scene.case, camera=cam, scope="single_camera_only", report=c.finish())


def lag_checks(source, output, cam, failures):
    rows=[]
    negatives=[]
    for i,y in enumerate(output):
        score=visual.lag_score(source,y,i)
        if score is not None:
            rows.append(dict(raw=i,**score))
            if score["mismatch"]:
                failures.append(dict(raw=i,camera=cam,issue="motion_matches_shifted_input",lag=score["lag"]))
        if i+1<len(source):
            wrong=visual.lag_score(source,output[i+1],i)
            if wrong is not None:
                negatives.append(wrong)
    return dict(informative=len(rows),abstained=len(source)-len(rows),suspects=sum(r["mismatch"] for r in rows),
                lag_one_negative=dict(informative=len(negatives),
                    detected=sum(r["mismatch"] and r["lag"]==1 for r in negatives)),
                worst=sorted(rows,key=lambda r:r["ratio"])[:8])


def audit(root, camera_factory=Camera):
    done,scene=checks(root)
    cameras={k:camera_factory(root,scene,k,done) for k in CAM}
    src={cam:[] for cam in CAM}
    dst={cam:[] for cam in CAM}
    exposure={cam:[] for cam in CAM}
    same={cam:[] for cam in CAM}
    swapped={cam:0 for cam in CAM}
    pairs={k:[] for k in visual.SIDES}
    sync_failures,visual_failures=[],[]
    seen={}
    for raw in range(COUNT):
        views={cam:c.frame(raw) for cam,c in cameras.items()}
        for cam in CAM:
            h=cameras[cam].outputs[-1]
            if h in seen:
                sync_failures.append(dict(raw=raw,camera=cam,issue="duplicate_rgb",other=seen[h]))
            seen[h]=[cam,raw]
            exposure[cam].append(views[cam]["exposure_offset_ms"])
            src[cam].append(visual.half(views[cam]["source"]))
            dst[cam].append(visual.half(views[cam]["output"]))
        current={cam:src[cam][-1] for cam in CAM}
        for j,cam in enumerate(CAM):
            result,errors=visual.camera_score(cam,current,dst[cam][-1])
            same[cam].append(result)
            for error in errors:
                sync_failures.append(dict(raw=raw,camera=cam,issue=error))
            _,errors=visual.camera_score(cam,current,dst[CAM[(j+1)%3]][-1])
            swapped[cam]+=int(any(e.startswith("possible_camera_swap") for e in errors))
        for j,side in enumerate(visual.SIDES):
            result,errors=visual.pair_score(views["front"],views[side],side,views[visual.SIDES[1-j]])
            pairs[side].append(dict(raw=raw,**result))
            for error in errors:
                visual_failures.append(dict(raw=raw,pair=["front",side],issue=error))
    report={}
    for cam,c in cameras.items():
        report[cam]=c.finish()
        timing=lag_checks(src[cam],dst[cam],cam,sync_failures)
        report[cam].update(exposure_offset_ms=visual.summary(exposure[cam]),
                input_mae=visual.summary([r["mae"] for r in same[cam]]),
                nearest_other_camera_mae=visual.summary([r["other_mae"] for r in same[cam]]),
                swapped_negative_detected=swapped[cam], timing=timing)
        require(sha(root/"tri"/cam/"stream.json")==c.digest and
                sha(root/"outputs"/scene.case/(cam+".json"))==c.stream["joined_sha256"], "Changed during audit")
    results={}
    for side,rows in pairs.items():
        valid=[r for r in rows if r["matches"]]
        stats={k:visual.summary([r["all"][k] for r in valid]) for k in ("n","native","source","output","excess")} if valid else {}
        results[side]=dict(cameras=["front",side],count=len(rows),supported=len(valid),stats=stats,
                exposure_difference_ms=visual.summary(np.subtract(exposure[side],exposure["front"])),
                dynamic_supported=sum(r["dynamic"]["n"]>=visual.LIMITS["min_dynamic"] for r in valid),
                worst_excess_raw=[r["raw"] for r in sorted(valid,key=lambda r:-r["all"]["excess"])[:8]],
                swapped_mae=visual.summary([r["swapped_mae"] for r in valid]) if valid else {}, rows=rows)
    return dict(schema=SCHEMA,verified=True,offline_only=True,causal=False,human_verdict=None,
            sync_pass=not sync_failures,cross_view_pass=not visual_failures,
            accepted=not (sync_failures or visual_failures),case=scene.case,run=root.name,
            checkpoint=MODEL,cameras=list(CAM),frames=COUNT,images=COUNT*len(CAM),fps=10,first_of_second=99,
            streams={cam:c.digest for cam,c in cameras.items()},stream_stats=report,pairs=results,
            scene_binding=scene.scene,states_sha256=proof(scene.state_sha),timestamp_us=scene.timestamps,
            sync_failures=sync_failures,cross_view_failures=visual_failures,limits=visual.LIMITS,
            code={f:sha(Path(__file__).with_name(f)) for f in ("tri_audit.py","tri_audit_vision.py","tri_observation.py")},
            method=dict(units="8-bit RGB MAE",projection="416x240, front rays, 17 inverse-depth planes (3m to infinity), "
                "5-point patch, matched centre owner, native MAE <=22. Exclude flat upper field. "
                "Freeze native correspondences before measuring model input and output.",
                timing="208x120, compare to same camera and lags +/-1, +/-2 on changed pixels. "
                "Low motion can be uninformative. Check transport separately with hashes and MP4 PTS.",
                limits="Engineering alarms. No independent depth truth or causal interpretation."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-camera",choices=CAM)
    g.add_argument("--out",type=Path)
    args=p.parse_args()
    root=args.root.resolve(strict=True)
    if args.check_camera:
        print(json.dumps(single(root,args.check_camera),allow_nan=False))
    else:
        require(args.out.suffix==".json" and not args.out.exists(), "Use a fresh audit path")
        result=audit(root)
        data=(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode()
        require(len(data)<1_000_000,"Review report size")
        with args.out.open("xb") as f:
            f.write(data)
        print(args.out,digest(data),result["case"],"sync",result["sync_pass"],"cross_view",result["cross_view_pass"])
        if not result["accepted"]:
            raise SystemExit(2)
